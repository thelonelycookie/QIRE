"""Abteilung Struktur -- VERBESSERTER ENTWURF fuer I-044-r (CNN-Kopf mit Strukturschicht, Replikation), Datei `struktur_tief_v_next`.
Das Original `struktur_tief.py` bleibt unveraendert und wird importiert (Netz, Schichten). Dieses Modul rechnet nichts von selbst.
Regeln: INSTITUT/METHODIK.md.

SCHWAECHEN von I-044-r (RUECKSCHAU_2026-12-08 §3): nur 4 Epochen, keine Augmentierung, Lernrate ueber alle Seeds fest auf 3e-3 aus einem
  Tuning-Seed (Gitter (1e-3, 3e-3, 1e-2): 3e-3 liegt innen, aber nur 3 Punkte und nur 1 Epochenzahl), nur CIFAR-10, keine starke Kontrolle.
AENDERUNGEN
  1. Zeitreihe in T: Epochen (4, 12, 30), mindestens 3 Punkte; Rate wird je Epochenzahl neu gesucht (wie I-044-v4 / I-053).
  2. Rate je Zelle (Datensatz, Arm, Epochen); Gitter nach beiden Seiten (Faktor 3), Randwarnung im Urteil.
  3. Zaehlungen je Arm: Parameter, Bytes, ideale Ops, Matmul-FLOPs, Zeit (1 und mehrere Threads) -> `zaehle`.
  4. Zweiter Datensatz in der Familie: cifar10 UND svhn (beide 3x32x32, 10 Klassen; Netz unveraendert nutzbar).
  5. Staerkste Kontrollen zuerst: Klin (CNN-Merkmale + linearer Kopf, keine breite Schicht), Kq (feste Zufalls-Orthogonale statt Fastfood,
     z²), Kdk (dichter Kopf mit den Bytes von Ks) laufen VOR Kd/Ks/Kcd/Kcs.
  6. Augmentierung (Spiegel + Verschiebung bis 4 Pixel, nur Training), Standard an.
  7. Vorzeichen: A − B, positiv = besser.
Begründung zur Ratensuche: eine Suche je Zelle über methodik_next.lr_suche_je_zelle (Gitter nach beiden Seiten, Randwarnung); der Tuning-Seed wird vom Aufrufer vergeben und liegt nie bei den Mess-Seeds.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from abteilungen import struktur_tief as st
from abteilungen import struktur_gross as sg
from abteilungen.struktur_gross_v_next import augmentiere
from labor import methodik_next as mn

KARTE = "I-044-r-v-next"
DATENSAETZE = ("cifar10", "svhn")
EPOCHEN_REIHE = (4, 12, 30)
LR_BASIS = (1e-3, 3e-3, 1e-2)
LR_FAKTOR = 3
KONTROLLEN = ("Klin", "Kq", "Kdk")
ORIGINAL = ("Kd", "Ks", "Kcd", "Kcs")
ARME_NEXT = KONTROLLEN + ORIGINAL
FEAT = 1024                              # 64 Kanaele x 4 x 4 nach dem dritten Pooling
N = st.N_BREIT


class NetzNext(nn.Module):
    """Kontrollarme auf demselben CNN-Rumpf wie Kd/Ks (gleicher Seed -> gleiche Conv-Initialisierung)."""

    def __init__(self, arm, seed, akt):
        super().__init__()
        self.arm = arm
        self.conv = st.Netz("Kd", seed, akt).conv
        if arm == "Klin":
            self.kopf = nn.Linear(FEAT, 10)
        elif arm == "Kq":
            g = torch.Generator().manual_seed(seed * 31 + 11)
            m = N // FEAT
            bl = []
            for _ in range(m):
                q, r = torch.linalg.qr(torch.randn(FEAT, FEAT, generator=g))
                bl.append(q * torch.sign(torch.diagonal(r))[None, :])
            self.register_buffer("Q", torch.cat(bl, 1))
            self.kopf = nn.Linear(N, 10)
        elif arm == "Kdk":
            n_kl = breite_kdk()
            self.breit = st.Breit(FEAT, n_kl, True, ("relu",), seed)
            self.kopf = nn.Linear(n_kl, 10)
        else:
            raise ValueError(arm)

    def forward(self, x):
        z = F.max_pool2d(self.conv(x.reshape(-1, 3, 32, 32)), 2).flatten(1)
        if self.arm == "Klin":
            return self.kopf(z)
        if self.arm == "Kq":
            with torch.no_grad():
                h = torch.square(z @ self.Q)
            return self.kopf(F.layer_norm(h, h.shape[-1:]))
        return self.kopf(self.breit(z))


def baue(arm, seed, akt):
    return NetzNext(arm, seed, akt) if arm in KONTROLLEN else st.Netz(arm, seed, akt)


def bytes_ks() -> float:
    """Bytes des Ks-Kopfes (breite Schicht + Klassifikator): trainierte Diagonalen D1, D2 (m·D je, fp32) + Kopf 4096->10 (fp32)."""
    m = N // FEAT
    return 4.0 * 2 * m * FEAT + 4.0 * (N * 10 + 10)


def breite_kdk() -> int:
    """Breite des dichten Kopfes mit hoechstens den Bytes von Ks: 4·((FEAT+1)·n + 10·n + 10) <= bytes_ks, mindestens 1."""
    return max(1, int((bytes_ks() - 40.0) // (4.0 * (FEAT + 11))))


def conv_flops() -> int:
    """Matmul-FLOPs (Mul+Add) des Conv-Rumpfes je Bild: 3->16 @32², 16->32 @16², 32->64 @8²; 3x3."""
    return 2 * 9 * (3 * 16 * 32 * 32 + 16 * 32 * 16 * 16 + 32 * 64 * 8 * 8)


def zaehle(arm: str, zeit_s: float | None = None) -> dict:
    """Pflichtzaehlung je Arm (Gesamtnetz). Bytes fp32 (trainierte Gewichte + Skalen/Bias); Orthogonale aus Seed = 0 Bytes."""
    netz = baue(arm, 0, {"Ks": ("z2",)})
    par = st.param_gesamt(netz)
    gew = 4.0 * sum(p.numel() for n_, p in netz.named_parameters() if p.requires_grad and p.dim() > 1)
    skal = 4.0 * sum(p.numel() for n_, p in netz.named_parameters() if p.requires_grad and p.dim() <= 1)
    cf = conv_flops()
    if arm == "Klin":
        kopf_f = 2 * FEAT * 10
        ideal = matm = cf + kopf_f
    elif arm == "Kq":
        matm = cf + 2 * FEAT * N + 20 * N
        ideal = matm
    elif arm == "Kdk":
        n_kl = breite_kdk()
        matm = ideal = cf + 2 * FEAT * n_kl + 20 * n_kl
    elif arm == "Kd":
        matm = ideal = cf + 2 * FEAT * N + 20 * N
    elif arm == "Ks":
        m = N // FEAT
        a, b = sg._faktoren(FEAT)
        ideal = cf + m * (2 * FEAT * int(math.log2(FEAT)) + 2 * FEAT) + 20 * N
        matm = cf + m * (2 * 2 * FEAT * (a + b) + 2 * FEAT) + 20 * N
    elif arm == "Kcd":
        ideal = matm = cf + 2 * 64 * 64 * 64 + 2 * 1024 * 10
    else:       # Kcs: Hadamard je Pixel (8x8 Pixel, 64 Kanaele): ideal 2·64·log2(64)+128 je Pixel; Matmul 2·2·64·64+128
        ideal = cf + 64 * (2 * 64 * 6 + 2 * 64) + 2 * 1024 * 10
        matm = cf + 64 * (2 * 2 * 64 * 64 + 2 * 64) + 2 * 1024 * 10
    return mn.zaehlung(par, gew, skal, ideal, matm, zeit_s)


def trainiere_next(ds, arm, lr, seed, epochen, akt=None, klein=False, val=False, permutiert=False, augment=True) -> dict:
    """Wie struktur_tief.trainiere, aber: beliebiger Datensatz (3x32x32), Kontrollarme, Augmentierung."""
    torch.set_num_threads(1)
    akt = akt or {"Ks": ("z2",)}
    xtr, ytr, xte, yte = sg.daten(ds, klein)
    if val:
        nv = len(ytr) // 10
        xtr, ytr, xte, yte = xtr[:-nv], ytr[:-nv], xtr[-nv:], ytr[-nv:]
    g = torch.Generator().manual_seed(seed + 5)
    ga = torch.Generator().manual_seed(seed + 9)
    if permutiert:
        ytr = ytr[torch.randperm(len(ytr), generator=torch.Generator().manual_seed(seed + 5 + 100 * ord(arm[0]) + ord(arm[-1])))]
    torch.manual_seed(seed)
    netz = baue(arm, seed, akt)
    opt = torch.optim.Adam([p for p in netz.parameters() if p.requires_grad], lr=lr)
    n = len(ytr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochen * math.ceil(n / st.BATCH))
    netz.train()
    for _ in range(epochen):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, st.BATCH):
            j = perm[i:i + st.BATCH]
            xb = augmentiere(xtr[j], 3, ga) if augment else xtr[j]
            l = F.cross_entropy(netz(xb), ytr[j])
            if not torch.isfinite(l):
                return {"acc": 0.1, "instabil": True}
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sched.step()
    netz.eval()
    with torch.no_grad():
        richtig = sum(int((netz(xte[i:i + 1000]).argmax(1) == yte[i:i + 1000]).sum()) for i in range(0, len(yte), 1000))
    return {"acc": richtig / len(yte), "instabil": False}


def zellen(datensaetze=DATENSAETZE, arme=ARME_NEXT, epochen=EPOCHEN_REIHE) -> list:
    """Tuning-Zellen (Datensatz, Arm, Epochen), Kontrollen zuerst."""
    mn.pruefe_familie(datensaetze)
    mn.zeitreihe_pruefen(epochen)
    reihenfolge = mn.kontrollen_zuerst(list(arme), [k for k in KONTROLLEN if k in arme])
    return [(ds, a, ep) for a in reihenfolge for ds in datensaetze for ep in epochen]


def tuning_je_zelle(zell, tseed, akt=None, klein=False, augment=True) -> dict:
    def val(z, lr):
        ds, arm, ep = z
        return trainiere_next(ds, arm, lr, tseed, ep, akt, klein=klein, val=True, augment=augment)["acc"]
    return mn.lr_suche_je_zelle(zell, val, LR_BASIS, LR_FAKTOR)


def urteil_zusatz(tuning: dict, urteil_text: str) -> str:
    return mn.urteil_mit_warnung(urteil_text, mn.warnungen_aus_tuning({str(k): v for k, v in tuning.items()}))


def zeit_next(arm: str, batch: int = 64, threads=(1, 4)) -> dict:
    netz = baue(arm, 0, {"Ks": ("z2",)}).eval()
    x = torch.randn(batch, 3072)
    aus = {}
    with torch.no_grad():
        for t in threads:
            aus[f"threads{t}_s"] = mn.stoppuhr(lambda: netz(x), mindest=0.05, threads=t)
    torch.set_num_threads(1)
    return aus


def plan() -> dict:
    return {"karte": KARTE, "datensaetze": list(DATENSAETZE), "arme": list(ARME_NEXT), "kontrollen_zuerst": list(KONTROLLEN),
            "epochen_reihe": list(EPOCHEN_REIHE), "lr_basis": list(LR_BASIS), "lr_faktor": LR_FAKTOR, "augmentierung": True,
            "zellen": len(zellen()), "zaehlungen": {a: zaehle(a) for a in ARME_NEXT}}
