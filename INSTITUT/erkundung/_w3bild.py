"""Gemeinsame Hilfen der Bild-Erkundungen W01, W02, W04, W05, W08, W09, W11 (Welle 3, 08.12.2026). Erkundung, kein Befund.
Enthält: Datenlader (16x16 MNIST/Fashion über labor.gemeinsam.bilder, 32x32 CIFAR-10/-100/SVHN/Fashion über abteilungen.struktur_gross),
ResNet-18-Merkmale mit Cache (W01, W05, W09), Kopftraining mit Lernratenwahl auf der Validierung, Parameter-/FLOP-Zähler."""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
if str(HIER) not in sys.path:
    sys.path.insert(0, str(HIER))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import _basis as B  # noqa: E402  (setzt Threads, sys.path)
from abteilungen import struktur_gross as sg  # noqa: E402
from labor.gemeinsam import bilder, WURZEL  # noqa: E402

DATEN = WURZEL / "daten"
LR_GITTER = (3e-4, 1e-3, 3e-3, 1e-2)
KLASSEN = {"mnist": 10, "fashion_mnist": 10, "cifar10": 10, "cifar100": 100, "svhn": 10, "fashion32": 10}


# ------------------------------------------------------------------ Daten
def bild16(ds, seed, schnell=False, n_train=10_000, n_val=2_000, n_test=5_000):
    """MNIST/Fashion 16x16 -> (xtr,ytr,xva,yva,xte,yte), skalar standardisiert mit Trainingsstatistik. Seed: Teilmenge."""
    if schnell:
        n_train, n_val, n_test = 1_500, 500, 1_000
    x, y, xt, yt = bilder(ds, seed, n_train=n_train + n_val, n_test=n_test)
    mu, sd = x[:n_train].mean(), x[:n_train].std()
    f = lambda a: (a - mu) / sd
    return f(x[:n_train]), y[:n_train], f(x[n_train:]), y[n_train:], f(xt), yt


def bild32(ds, schnell=False, n_train=None, n_val=None, n_test=None):
    """32x32-Daten (CIFAR-10/-100, SVHN, fashion32), je Kanal standardisiert, flach (n, C*32*32). Validierung = letzte n_val des Trainingsteils."""
    xtr, ytr, xte, yte = sg.daten(ds, schnell)
    if n_test:
        xte, yte = xte[:n_test], yte[:n_test]
    if n_train:
        nv = n_val or 0
        xtr, ytr = xtr[:n_train + nv], ytr[:n_train + nv]
    nv = n_val if n_val is not None else len(ytr) // 10
    return xtr[:-nv], ytr[:-nv], xtr[-nv:], ytr[-nv:], xte, yte


# ------------------------------------------------------------------ ResNet-18-Merkmale (W01-Cache)
def resnet_pfad(ds, schnell):
    return DATEN / f"merkmale_resnet18_{ds}{'_klein' if schnell else ''}.npz"


def resnet_merkmale(ds, schnell=False, n_train=20_000, n_test=5_000, batch=64, nur_cache=False):
    """512-d-Merkmale (vor dem Klassifikator) eines ImageNet-ResNet-18, Bilder 32x32 -> 224x224 bilinear hochskaliert, ImageNet-Normierung.
    Gewichte: Datei in $QIRE_RESNET18 (state_dict, Rechenknoten offline), sonst torchvision-Download. Cache daten/merkmale_resnet18_<ds>.npz
    (Train = erste n_train gemischte Trainingsbilder, Test = erste n_test; schnell: 600/300, Cache *_klein). Auflösung $QIRE_W01_RES (Standard 224).
    Rückgabe (ftr, ytr, fte, yte) als float32-Tensoren (roh, nicht standardisiert) oder None bei nur_cache und fehlendem Cache."""
    p = resnet_pfad(ds, schnell)
    if not p.exists():
        if nur_cache:
            return None
        import torchvision
        res = int(os.environ.get("QIRE_W01_RES", "224"))
        nt, ne = (600, 300) if schnell else (n_train, n_test)
        xtr, ytr, xte, yte = sg._LADER_V5[ds]() if ds in sg._LADER_V5 else (sg._cifar_laden() if ds == "cifar10" else sg._fashion_laden())
        pfad = os.environ.get("QIRE_RESNET18")
        m = torchvision.models.resnet18(weights=None if pfad else "IMAGENET1K_V1")
        if pfad:
            m.load_state_dict(torch.load(pfad, map_location="cpu"))
        m.fc = nn.Identity()
        m.eval()
        mu = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        sd = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        nth = int(os.environ.get("QIRE_FEAT_THREADS", "0")) or torch.get_num_threads()
        alt = torch.get_num_threads()
        torch.set_num_threads(nth)

        def feat(x):
            out = []
            with torch.no_grad():
                for i in range(0, len(x), batch):
                    a = torch.from_numpy(np.ascontiguousarray(x[i:i + batch])).float().div(255).permute(0, 3, 1, 2)
                    if a.shape[1] == 1:
                        a = a.expand(-1, 3, -1, -1)
                    a = F.interpolate(a, size=(res, res), mode="bilinear", align_corners=False)
                    out.append(m((a - mu) / sd))
            return torch.cat(out).numpy().astype(np.float32)

        t = time.time()
        ftr, fte = feat(xtr[:nt]), feat(xte[:ne])
        torch.set_num_threads(alt)
        DATEN.mkdir(exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(tmp, ftr=ftr, ytr=np.asarray(ytr[:nt]), fte=fte, yte=np.asarray(yte[:ne]), res=res, sek=time.time() - t)
        os.replace(tmp, p)
    b = np.load(p)
    return (torch.from_numpy(b["ftr"]), torch.from_numpy(b["ytr"]).long(), torch.from_numpy(b["fte"]), torch.from_numpy(b["yte"]).long())


def merkmale_split(ds, schnell, n_val=2_000):
    """ResNet-Merkmale standardisiert (je Dimension, Trainingsstatistik), Validierung = letzte n_val des Trainingsteils. None, falls kein Cache."""
    r = resnet_merkmale(ds, schnell)
    ftr, ytr, fte, yte = r
    nv = 200 if schnell else n_val
    mu, sd = ftr[:-nv].mean(0, keepdim=True), ftr[:-nv].std(0, keepdim=True) + 1e-6
    g = lambda a: (a - mu) / sd
    return g(ftr[:-nv]), ytr[:-nv], g(ftr[-nv:]), ytr[-nv:], g(fte), yte


# ------------------------------------------------------------------ Training mit Lernratenwahl
def kopf_trainiere(bauer, daten, seed, ep, lrs=LR_GITTER, bs=128):
    """bauer() -> frisches nn.Module (nach torch.manual_seed(seed)). daten = (xtr,ytr,xva,yva,xte,yte).
    Je Lernrate volles Training (ep Epochen, Adam, Aufwärmen+Kosinus) auf dem Trainingsteil; gewählt wird die Rate mit bester Validierung,
    berichtet wird die Test-Genauigkeit (in %) dieser Rate. Test hat keinen Einfluss auf die Wahl."""
    xtr, ytr, xva, yva, xte, yte = daten
    tab, best = {}, None
    for lr in lrs:
        torch.manual_seed(seed)
        n = bauer()
        B.mlp_trainiere(n, "x", seed, ep, lr=lr, daten=(xtr, ytr), bs=bs)
        va, te = B.acc(n, xva, yva), B.acc(n, xte, yte)
        tab[str(lr)] = {"val": 100 * va, "test": 100 * te}
        if best is None or va > best[0]:
            best = (va, te, lr, zaehle(n))
    return {"acc_test": 100 * best[1], "acc_val": 100 * best[0], "lr": best[2], "param": best[3], "lr_tabelle": tab, "epochen": ep}


def zaehle(netz):
    return B.zaehle_param(netz)


# ------------------------------------------------------------------ Bausteine
class KopfLN(nn.Module):
    """LayerNorm (ohne Parameter) + linearer Kopf."""

    def __init__(self, n, c):
        super().__init__()
        self.l = nn.Linear(n, c)

    def forward(self, z):
        return self.l(F.layer_norm(z, z.shape[-1:]))


class DichtNetz(nn.Module):
    """x -> Linear(din,h) -> Aktivierung -> LayerNorm -> Linear(h,c)."""

    def __init__(self, din, h, c, akt="relu"):
        super().__init__()
        self.a, self.k, self.akt = nn.Linear(din, h), KopfLN(h, c), {"relu": F.relu, "z2": torch.square, "abs": torch.abs}[akt]

    def forward(self, x):
        return self.k(self.akt(self.a(x)))


class FastfoodNetz(nn.Module):
    """Fastfood-2 (sg.Fastfood) -> Aktivierung -> LayerNorm -> linear. trainiert = Diagonalen trainierbar."""

    def __init__(self, din, N, c, trainiert, seed, akt="z2", davor=None):
        super().__init__()
        self.ff = sg.Fastfood(din, N, trainiert, torch.Generator().manual_seed(seed * 31 + N))
        if not trainiert:
            for p in self.ff.parameters():
                p.requires_grad_(False)
        self.k, self.akt, self.davor = KopfLN(N, c), {"relu": F.relu, "z2": torch.square, "abs": torch.abs}[akt], davor

    def forward(self, x):
        if self.davor is not None:
            x = self.davor(x)
        return self.k(self.akt(self.ff(x)))


def dichte_breite(din, c, ziel_param):
    """Breite h so, dass Parameter von DichtNetz (din*h+h + h*c+c) möglichst nahe bei ziel_param liegen."""
    return max(1, round((ziel_param - c) / (din + 1 + c)))


def feste_merkmale(f, x, chunk=2000):
    with torch.no_grad():
        return torch.cat([f(x[i:i + chunk]) for i in range(0, len(x), chunk)])


def kopf_auf_merkmalen(zs, ys, seed, ep, c, lrs=LR_GITTER, ln=True, bs=128):
    """Linearer Kopf (mit/ohne LayerNorm) auf bereits berechneten festen Merkmalen. zs = (ztr,ytr,zva,yva,zte,yte)."""
    n = zs[0].shape[1]

    class K(nn.Module):
        def __init__(s):
            super().__init__()
            s.l = nn.Linear(n, c)

        def forward(s, z):
            return s.l(F.layer_norm(z, z.shape[-1:]) if ln else z)

    return kopf_trainiere(K, zs, seed, ep, lrs, bs)


def flops_dicht(din, h, c):
    return 2 * (din * h + h * c)


def flops_fastfood(D, N, c, m=None):
    """FWHT algorithmisch: je Block 2 Transformationen à D·log2(D) Add + 2 Diagonalen (je D) ; Kopf 2·N·c."""
    m = m or max(1, N // D)
    return int(m * (2 * D * math.log2(D) + 2 * D) + 2 * N * c)


def haupt(idee, kontrollen, einheit="pp", kleiner_besser=False, schwelle=0.5, **extra):
    return {"idee": idee, "kontrollen": kontrollen, "einheit": einheit, "kleiner_besser": kleiner_besser, "schwelle": schwelle, **extra}


def mittel(d):
    return float(np.mean(list(d)))
