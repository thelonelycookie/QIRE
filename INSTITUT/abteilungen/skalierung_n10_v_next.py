"""Abteilung Skalierung -- VERBESSERTER ENTWURF fuer I-041 („Skalierung n=8 -> 10“), Datei `skalierung_n10_v_next`.
Das Original `skalierung_n10.py` bleibt unveraendert und wird importiert (Matrizen, Merkmale, Kopf, FWHT, Operationszaehlung).
Dieses Modul rechnet nichts von selbst; es liefert die geaenderten Bausteine und einen Plan. Regeln: INSTITUT/METHODIK.md.

SCHWAECHEN von I-041: (a) 32x32 bei MNIST/Fashion ist nur bilinear hochgerechnet (kein neuer Bildinhalt); (b) Zeit nur mit 1 Thread und nur
  numpy; (c) die Randwahl der L2-Staerke wurde zwar vermerkt (`am_rand`), floss aber nicht ins Urteil ein; (d) keine Kontrolle mit gleichem
  Mischungsbudget; (e) nur 2 Datensaetze.
AENDERUNGEN
  1. Echte 32x32-Daten: `cifar10_grau` (CIFAR-10, Luminanz 0,299 R + 0,587 G + 0,114 B, 32x32 echt; 16x16 per Flaechenmittel daraus).
     Dritter Datensatz von Anfang an in der Familie (METHODIK 3); MNIST/Fashion bleiben (bilinear) fuer den Vergleich mit I-041.
  2. Zeit mit mehreren Threads (1, 2, 4) fuer dichte Matmul gegen FWHT, numpy UND torch; FWHT in torch als reshape-Butterfly
     (`fwht_torch`; echter kompilierter Kernel bleibt offen -- die Zeitaussage gilt nur fuer diese Implementierungen).
  3. Zaehlungen je (Arm, Aufloesung): Parameter, Bytes (inkl. Skalen), ideale Ops, Matmul-FLOPs, Zeit (`zaehle`).
  4. Rate je Zelle (L2 je Datensatz, Aufloesung, Arm) mit Gitter nach beiden Seiten (Faktor 10^0,5) und Randwarnung im Urteil.
  5. Staerkste Kontrolle zuerst: `haar_klein_sq` (dichte Haar-Mischung mit nur d/16 Zeilen; gleiche Bytes wie Fastfood sind unmoeglich, eine dichte Zeile kostet schon 16x mehr, die Bytes werden ausgewiesen),
     dann pix (linearer Arm). Beide stehen in der Aufgabenreihenfolge VOR den Strukturarmen.
  6. Vorzeichen: A − B, positiv = besser.
Begründung zur Ratensuche: eine Suche je Zelle über methodik_next.lr_suche_je_zelle (Gitter nach beiden Seiten, Randwarnung); der Tuning-Seed wird vom Aufrufer vergeben und liegt nie bei den Mess-Seeds.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from abteilungen import skalierung_n10 as s0
from abteilungen import struktur_gross as sg
from abteilungen.clifford_suche import kopf_logistisch
from abteilungen.clifford_suche_v2 import waehle_l2
from labor import methodik_next as mn
from labor.gemeinsam import bilder

KARTE = "I-041-v-next"
DATENSAETZE = ("mnist", "fashion_mnist", "cifar10_grau")
ECHT32 = ("cifar10_grau",)
AUFLOESUNGEN = s0.AUFLOESUNGEN
KONTROLLEN = ("haar_klein_sq", "pix")
ARME_NEXT = KONTROLLEN + tuple(a for a in s0.ARME if a != "pix")
L2_GITTER = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
L2_FAKTOR = 10 ** 0.5
ZEIT_THREADS = (1, 2, 4)


# ------------------------------------------------------------------ echte 32x32-Daten
def _grau(x):
    """uint8 (n,32,32,3) -> float (n,1,32,32) in [0,1], Luminanz."""
    t = torch.tensor(x).float().div(255)
    g = 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
    return g.unsqueeze(1)


def bilder_aufl_next(name, seed, seite, n_train, n_test):
    """Wie s0.bilder_aufl; `cifar10_grau` echt (32) bzw. Flaechenmittel (16). Gleiche Bildauswahl je Seed bei beiden Aufloesungen."""
    if name not in ECHT32:
        return s0.bilder_aufl(name, seed, seite, n_train, n_test)
    xtr, ytr, xte, yte = sg._cifar_laden()
    g = torch.Generator().manual_seed(seed)
    tr = torch.randperm(len(ytr), generator=g)[:n_train]
    te = torch.randperm(len(yte), generator=g)[:n_test]
    a, b = _grau(xtr[tr.numpy()]), _grau(xte[te.numpy()])
    if seite != 32:
        a = torch.nn.functional.interpolate(a, size=(seite, seite), mode="area")
        b = torch.nn.functional.interpolate(b, size=(seite, seite), mode="area")
    return a.reshape(len(a), -1), torch.tensor(ytr)[tr].long(), b.reshape(len(b), -1), torch.tensor(yte)[te].long()


def daten_next(ds, seed, res, klein):
    return bilder_aufl_next(ds, seed, res, 600 if klein else 6_000, 500 if klein else 5_000)


# ------------------------------------------------------------------ Arme
def zeilen_klein(d: int) -> int:
    """Zeilenzahl der dichten Kontrollmischung: d/16 Zeilen (16x weniger Merkmale). Gleiche Bytes wie Fastfood-2 (2d Vorzeichenbits = d/4 Byte)
    sind NICHT erreichbar: schon eine dichte fp32-Zeile kostet 4d Byte (16x mehr). `zaehle` weist die echten Bytes aus."""
    return max(1, d // 16)


def _merkmale_next(arm, xa, xb, M):
    if arm == "haar_klein_sq":
        na, nb = s0.normiere(xa), s0.normiere(xb)
        r = zeilen_klein(na.shape[1])
        U = M["haar"][:r]
        return (na @ U.T) ** 2, (nb @ U.T) ** 2
    return s0._merkmale(arm, xa, xb, M)


def _acc_next(arm, xa, ya, xb, yb, M, l2):
    fa, fb = _merkmale_next(arm, xa, xb, M)
    a = kopf_logistisch(fa, ya, fb, yb, l2=l2)[0]
    return a if math.isfinite(a) else 0.1


# ------------------------------------------------------------------ Rate je Zelle
def zellen(datensaetze=DATENSAETZE, arme=ARME_NEXT) -> list:
    mn.pruefe_familie(datensaetze)
    reihenfolge = mn.kontrollen_zuerst(list(arme), [k for k in KONTROLLEN if k in arme])
    return [(ds, res, a) for a in reihenfolge for ds in datensaetze for res in AUFLOESUNGEN]


def tuning_je_zelle(zell, seed, klein=False) -> dict:
    """L2 je (Datensatz, Aufloesung, Arm) auf dem Tuning-Seed (Validierung = letztes Sechstel der Trainingsbilder)."""
    cache = {}

    def val(z, l2):
        ds, res, arm = z
        if (ds, res) not in cache:
            xtr, ytr, _, _ = daten_next(ds, seed, res, klein)
            nv = len(ytr) // 6
            cache[(ds, res)] = (xtr[:-nv], ytr[:-nv], xtr[-nv:], ytr[-nv:], s0._matrizen(seed, res))
        xa, ya, xb, yb, M = cache[(ds, res)]
        return _acc_next(arm, xa, ya, xb, yb, M, l2)
    return mn.lr_suche_je_zelle(zell, val, L2_GITTER, L2_FAKTOR)


def urteil_zusatz(tuning: dict, urteil_text: str) -> str:
    return mn.urteil_mit_warnung(urteil_text, mn.warnungen_aus_tuning({str(k): v for k, v in tuning.items()}))


# ------------------------------------------------------------------ Zaehlungen
def zaehle(arm: str, res: int, zeit_s: float | None = None) -> dict:
    """Pflichtzaehlung der MISCHUNG je Vektor (Kopf identisch in allen Armen, daher getrennt). d = res². Bytes: fp32; Fastfood: 2d Vorzeichenbits."""
    d = res * res
    lg = int(round(math.log2(d)))
    if arm == "pix":
        return mn.zaehlung(0, 0.0, 0.0, 0, 0, zeit_s)
    if arm == "ident_sq":
        return mn.zaehlung(0, 0.0, 0.0, d, d, zeit_s)
    if arm == "fastfood2":
        ideal = 2 * d * lg + 3 * d
        return mn.zaehlung(0, 2 * d / 8.0, 0.0, ideal, 2 * d * d - d, zeit_s)      # umgesetzt als dichte d x d-Matrix (I-041)
    if arm == "haar_klein_sq":
        r = zeilen_klein(d)
        return mn.zaehlung(r * d, 4.0 * r * d, 0.0, 2 * r * d, 2 * r * d, zeit_s)
    return mn.zaehlung(d * d, 4.0 * d * d, 0.0, 2 * d * d - d, 2 * d * d - d, zeit_s)       # haar_sq, haar_abs: dicht


# ------------------------------------------------------------------ Zeit (Threads)
def fwht_torch(x: torch.Tensor) -> torch.Tensor:
    """Normierte Walsh-Hadamard-Transformation ueber die letzte Achse (Laenge Zweierpotenz), reshape-Butterfly."""
    B, N = x.shape
    h = 1
    while h < N:
        x = x.reshape(B, -1, 2, h)
        x = torch.stack((x[:, :, 0, :] + x[:, :, 1, :], x[:, :, 0, :] - x[:, :, 1, :]), dim=2)
        h *= 2
    return x.reshape(B, N) / math.sqrt(N)


def zeit_next(N: int, batch: int = 64, threads=ZEIT_THREADS, seed: int = 0) -> dict:
    """Sekunden je Aufruf: dichte Matmul gegen FWHT-Fastfood (torch), je Thread-Zahl. Minimum ueber Wiederholungen."""
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(N, N, generator=g)
    d1 = (torch.randint(0, 2, (N,), generator=g) * 2 - 1).float()
    d2 = (torch.randint(0, 2, (N,), generator=g) * 2 - 1).float()
    x = torch.randn(batch, N, generator=g)
    out = {"N": N, "batch": batch}
    with torch.no_grad():
        for t in threads:
            td = mn.stoppuhr(lambda: x @ W.T, mindest=0.03, threads=t)
            tf = mn.stoppuhr(lambda: fwht_torch(fwht_torch(x * d1) * d2), mindest=0.03, threads=t)
            out[f"threads{t}"] = {"dicht_s": td, "fastfood_s": tf, "verhaeltnis": td / tf}
    torch.set_num_threads(1)
    return out


def plan() -> dict:
    return {"karte": KARTE, "datensaetze": list(DATENSAETZE), "echt32": list(ECHT32), "aufloesungen": list(AUFLOESUNGEN),
            "arme": list(ARME_NEXT), "kontrollen_zuerst": list(KONTROLLEN), "l2_gitter": list(L2_GITTER), "l2_faktor": L2_FAKTOR,
            "zeit_threads": list(ZEIT_THREADS), "zellen": len(zellen()),
            "zaehlungen": {str(res): {a: zaehle(a, res) for a in ARME_NEXT} for res in AUFLOESUNGEN}}
