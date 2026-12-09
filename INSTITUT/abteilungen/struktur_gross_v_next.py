"""Abteilung Struktur -- VERBESSERTER ENTWURF fuer I-042 / I-042-r („Strukturschicht in gross“), Datei `struktur_gross_v_next`.
Das Original `struktur_gross.py` bleibt unveraendert und wird nur importiert (Netz, Daten, Zaehlungen, Schichten).
Dieses Modul rechnet nichts von selbst. Es stellt die geaenderten Bausteine bereit und einen Plan (`plan`), den eine spaetere
Vorregistrierung uebernehmen kann. Regeln: INSTITUT/METHODIK.md.

SCHWAECHEN der Originale (RUECKSCHAU_2026-12-08 §3):  5 Epochen, keine Augmentierung, Tuning auf 1 Seed, I-042-r uebernimmt feste Raten;
  nur 2 Datensaetze, kein linearer Arm, keine Zufalls-Orthogonale, kein kleines dichtes Modell gleicher Bytes.
AENDERUNGEN
  1. Zeitreihe in T:   Epochen (5, 15, 40), mindestens 3 Punkte (methodik_next.zeitreihe_pruefen).
  2. Rate je Zelle:    Zelle = (Datensatz, N, Arm, Epochen); Gitter nach BEIDEN Seiten (Faktor 3), Randwarnung im Urteil.
  3. Zaehlungen:       je Arm Parameter, Bytes (fp32 Gewichte; Fastfood-Vorzeichen als 1 Bit je Eintrag, Skalen = Bias), ideale Ops (FWHT),
                       Matmul-FLOPs (wie umgesetzt), Zeit (1 und mehrere Threads).
  4. Zweiter Datensatz von Anfang an: cifar10, fashion32 UND svhn (alle 3 in der Familie, 10 Klassen wie der Kopf).
  5. Staerkste Kontrolle zuerst: LIN (linearer Arm), Q (feste Zufalls-Orthogonale + z²), Akl (dichtes Modell mit den Bytes von E) laufen
     als Aufgaben VOR den Strukturarmen (kontrollen_zuerst); ein Rauchtest dieser Arme gehoert vor jeden teuren Aufbau.
  6. Augmentierung (optional, Standard an): zufaelliger Spiegel + Verschiebung um bis zu 4 Pixel (nur Training).
  7. Vorzeichen: Differenzen immer „A − B“, positiv = besser (methodik_next.differenz).
Begründung zur Ratensuche: eine Suche je Zelle über methodik_next.lr_suche_je_zelle (Gitter nach beiden Seiten, Randwarnung); der Tuning-Seed wird vom Aufrufer vergeben und liegt nie bei den Mess-Seeds.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from abteilungen import struktur_gross as sg
from labor import methodik_next as mn

KARTE = "I-042-v-next"
DATENSAETZE = ("cifar10", "fashion32", "svhn")
EPOCHEN_REIHE = (5, 15, 40)
LR_BASIS = (3e-4, 1e-3, 3e-3)
LR_FAKTOR = 3
KONTROLLEN = ("LIN", "Q", "Akl")             # staerkste zuerst: linear, Zufalls-Orthogonale, kleines dichtes Modell gleicher Bytes
STRUKTUR = ("A", "B", "E", "K")              # Original-Arme der tragenden Vergleiche
ARME_NEXT = KONTROLLEN + STRUKTUR
SEITE = 32
KANAELE = {1024: 1, 3072: 3}
SHIFT = 4


# ------------------------------------------------------------------ Kontrollarme
class LinearArm(nn.Module):
    """Softmax-Regression auf den Rohpixeln (ohne versteckte Schicht)."""

    def __init__(self, din, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.kopf = nn.Linear(din, 10)

    def forward(self, x):
        return self.kopf(x)


class ZufallOrth(nn.Module):
    """Feste Zufalls-Orthogonale (Haar, je Block D x D) + z² + LayerNorm + Kopf. 0 trainierte Mischparameter wie B."""

    def __init__(self, din, N, seed):
        super().__init__()
        self.D, self.N = sg.pad2(din), N
        self.m = max(1, N // self.D)
        g = torch.Generator().manual_seed(seed * 37 + N)
        bloecke = []
        for _ in range(self.m):
            q, r = torch.linalg.qr(torch.randn(self.D, self.D, generator=g))
            bloecke.append(q * torch.sign(torch.diagonal(r))[None, :])
        self.register_buffer("Q", torch.cat(bloecke, 1))                # (D, m*D)
        self.register_buffer("idx", torch.randperm(self.D, generator=g)[:N] if N < self.D else torch.arange(0))
        self.kopf = nn.Linear(N, 10)

    def forward(self, x):
        if x.shape[1] < self.D:
            x = F.pad(x, (0, self.D - x.shape[1]))
        with torch.no_grad():
            z = x @ self.Q
            z = z[:, self.idx] if self.N < self.D else z
            z = torch.square(z)
        return self.kopf(F.layer_norm(z, z.shape[-1:]))


def bytes_arm(arm: str, din: int, N: int) -> float:
    """Gespeicherte Bytes der ERSTEN Schicht inkl. Skalen/Bias (ohne Kopf). fp32 fuer trainierte Gewichte; Fastfood-Vorzeichen
    (feste Diagonalen) 1 Bit je Eintrag (aus dem Seed ableitbar, hier als obere Schranke gezaehlt); E speichert D1, D2 als fp32."""
    D = sg.pad2(din)
    m = max(1, N // D)
    if arm in ("A", "Akl"):
        return 4.0 * (din * N) + 4.0 * N              # Gewichte + Bias (fp32)
    if arm in ("B",):
        return 2 * m * D / 8.0
    if arm == "E":
        return 4.0 * 2 * m * D
    if arm == "Q":
        return 0.0                                  # aus dem Seed erzeugbar; zur Vorsicht ausgewiesen als 0, Rechen-Bytes siehe matmul
    if arm == "LIN":
        return 0.0
    return 4.0 * sg.param_schicht(arm, din, N)


def bytes_gesamt(arm: str, din: int, N: int) -> float:
    """Erste Schicht + Kopf (Gewichte und Bias, fp32), fuer den Bytevergleich der Kontrolle Akl."""
    return bytes_arm(arm, din, N) + 4.0 * N * 10 + 40.0


def breite_gleiche_bytes(din: int, ziel_bytes: float) -> int:
    """Breite N' des dichten Arms (A) mit hoechstens `ziel_bytes` GESAMT-Bytes (erste Schicht + Bias + Kopf):
    4·(din + 1 + 10)·N' + 40 <= ziel. Mindestens 1."""
    return max(1, int((ziel_bytes - 40.0) // (4.0 * (din + 11))))


def baue_netz(arm: str, din: int, N: int, seed: int):
    if arm == "LIN":
        return LinearArm(din, seed)
    if arm == "Q":
        return ZufallOrth(din, N, seed)
    if arm == "Akl":
        n_kl = breite_gleiche_bytes(din, bytes_gesamt("E", din, N))
        return sg.Netz("A", din, n_kl, seed)
    return sg.Netz(arm, din, N, seed)


def zaehle(arm: str, din: int, N: int, zeit_s: float | None = None) -> dict:
    """Pflichtzaehlung (METHODIK 2) je Arm. Parameter und FLOPs beziehen den Kopf ein, Bytes nur die erste Schicht plus Kopf (fp32)."""
    netz_n = breite_gleiche_bytes(din, bytes_gesamt("E", din, N)) if arm == "Akl" else N
    if arm == "LIN":
        par, fl, ideal = din * 10 + 10, 2 * din * 10, 2 * din * 10
        skalen = 4.0 * 10
        return mn.zaehlung(par, 4.0 * din * 10, skalen, ideal, fl, zeit_s)
    if arm == "Q":
        D = sg.pad2(din)
        m = max(1, N // D)
        fl = 2 * D * m * D + 20 * N
        return mn.zaehlung(N * 10 + 10, 4.0 * N * 10, 4.0 * 10, fl, fl, zeit_s)
    a = "A" if arm == "Akl" else arm
    f = sg.flops(a, din, netz_n)
    par = sg.param_schicht(a, din, netz_n) + netz_n * 10 + 10
    if a == "A":
        gew, skalen = 4.0 * din * netz_n, 4.0 * netz_n + 40.0          # Gewichte; Bias der Schicht + Kopf-Bias
    else:
        gew, skalen = bytes_arm(arm, din, N), 40.0
    return mn.zaehlung(par, gew + 4.0 * netz_n * 10, skalen, f["fwht"], f["impl"], zeit_s)


# ------------------------------------------------------------------ Training (Augmentierung, freie Epochen)
def augmentiere(xb: torch.Tensor, kanaele: int, gen: torch.Generator, shift: int = SHIFT) -> torch.Tensor:
    """Zufaelliger Horizontalspiegel + Verschiebung (Nullauffuellung) je Batch-Element; xb (B, C*32*32) -> gleiche Form."""
    B = xb.shape[0]
    x = xb.reshape(B, kanaele, SEITE, SEITE)
    spiegel = torch.rand(B, generator=gen) < 0.5
    x = torch.where(spiegel[:, None, None, None], x.flip(3), x)
    p = F.pad(x, (shift, shift, shift, shift))
    dx = torch.randint(0, 2 * shift + 1, (B,), generator=gen)
    dy = torch.randint(0, 2 * shift + 1, (B,), generator=gen)
    out = torch.empty_like(x)
    for i in range(B):
        out[i] = p[i, :, dy[i]:dy[i] + SEITE, dx[i]:dx[i] + SEITE]
    return out.reshape(B, -1)


def trainiere_next(ds, arm, N, lr, seed, epochen, klein=False, val=False, permutiert=False, augment=True) -> dict:
    """Wie struktur_gross.trainiere, aber mit den neuen Armen, freier Epochenzahl und optionaler Augmentierung (nur Training)."""
    torch.set_num_threads(1)
    xtr, ytr, xte, yte = sg.daten(ds, klein)
    if val:
        nv = len(ytr) // 10
        xtr, ytr, xte, yte = xtr[:-nv], ytr[:-nv], xtr[-nv:], ytr[-nv:]
    din = xtr.shape[1]
    kan = KANAELE.get(din)
    g = torch.Generator().manual_seed(seed + 5)
    ga = torch.Generator().manual_seed(seed + 9)
    if permutiert:
        ytr = ytr[torch.randperm(len(ytr), generator=torch.Generator().manual_seed(seed + 5 + 100 * sum(map(ord, arm))))]
    torch.manual_seed(seed)
    netz = baue_netz(arm, din, N, seed)
    params = [p for p in netz.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    n = len(ytr)
    schritte = epochen * math.ceil(n / sg.BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, schritte)
    verlust = float("nan")
    for _ in range(epochen):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, sg.BATCH):
            j = perm[i:i + sg.BATCH]
            xb = xtr[j]
            if augment and kan:
                xb = augmentiere(xb, kan, ga)
            l = F.cross_entropy(netz(xb), ytr[j])
            if not torch.isfinite(l):
                return {"acc": 0.1, "verlust": float("nan"), "instabil": True}
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sched.step()
            verlust = float(l.detach())
    netz.eval()
    with torch.no_grad():
        richtig = sum(int((netz(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum()) for i in range(0, len(yte), 1000))
    return {"acc": richtig / len(yte), "verlust": verlust, "instabil": False}


# ------------------------------------------------------------------ Lernrate je Zelle, Randwarnung
def zellen(datensaetze=DATENSAETZE, breiten=sg.BREITEN, arme=ARME_NEXT, epochen=EPOCHEN_REIHE) -> list:
    """Alle Tuning-Zellen (Datensatz, N, Arm, Epochen); Kontrollen zuerst (METHODIK 4)."""
    mn.pruefe_familie(datensaetze)
    mn.zeitreihe_pruefen(epochen)
    reihenfolge = mn.kontrollen_zuerst(list(arme), [k for k in KONTROLLEN if k in arme])
    return [(ds, N, a, ep) for a in reihenfolge for ds in datensaetze for N in breiten for ep in epochen]


def tuning_je_zelle(zell, tseed, klein=False, augment=True, basis=LR_BASIS, faktor=LR_FAKTOR) -> dict:
    """Eine Lernratensuche je Zelle auf dem Tuning-Seed (Validierung = letzte 10 % des Trainings, nie Test)."""
    def val(z, lr):
        ds, N, arm, ep = z
        return trainiere_next(ds, arm, N, lr, tseed, ep, klein=klein, val=True, augment=augment)["acc"]
    return mn.lr_suche_je_zelle(zell, val, basis, faktor)


def urteil_zusatz(tuning: dict, urteil_text: str) -> str:
    """Haengt die Randwarnungen aller Zellen an ein Urteil (METHODIK 1)."""
    return mn.urteil_mit_warnung(urteil_text, mn.warnungen_aus_tuning({str(k): v for k, v in tuning.items()}))


# ------------------------------------------------------------------ Zeit (1 und mehrere Threads)
def zeit_next(din: int, N: int, arm: str, batch: int = 64, threads=(1, 4)) -> dict:
    """Sekunden je Vorwaertsaufruf je Thread-Zahl (Minimum ueber Wiederholungen)."""
    netz = baue_netz(arm, din, N, 0).eval()
    x = torch.randn(batch, din)
    aus = {}
    with torch.no_grad():
        for t in threads:
            aus[f"threads{t}_s"] = mn.stoppuhr(lambda: netz(x), mindest=0.05, threads=t)
    torch.set_num_threads(1)
    return aus


def plan(klein: bool = False) -> dict:
    """Beschreibt den Lauf (keine Rechnung). Eine Vorregistrierung uebernimmt diese Felder und ergaenzt Seeds/Gates."""
    dss = DATENSAETZE
    return {"karte": KARTE, "datensaetze": list(dss), "breiten": list(sg.BREITEN), "arme": list(ARME_NEXT),
            "kontrollen_zuerst": list(KONTROLLEN), "epochen_reihe": list(EPOCHEN_REIHE), "lr_basis": list(LR_BASIS),
            "lr_faktor": LR_FAKTOR, "augmentierung": True, "zellen": len(zellen(dss)),
            "zaehlungen": {ds: {str(N): {a: zaehle(a, d, N) for a in ARME_NEXT}
                                for N in sg.BREITEN} for ds, d in (("cifar10", 3072), ("fashion32", 1024), ("svhn", 3072))}}
