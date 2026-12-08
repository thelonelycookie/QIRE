"""Gemeinsame Hilfen der Welle-3-Skripte W03/W06/W07/W10 (08.12.2026). Erkundung, kein Befund.
Baut auf _basis.py (rahmen, MLP-Training) und _bytelm.py (Byte-LM, Lernratenwahl, FLOP-Zählung) auf.
Inhalt: Born-Ausgabe (log(z^2+eps), so dass F.cross_entropy genau -log p_Born ergibt), Köpfe für _bytelm.LM,
Zeitmessung der Ausgabeschicht, lineare Interpolation, Zusammenbau des Ergebnisses."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

EPS_BORN = 1e-4


class BornAusgabe(nn.Module):
    """Wandelt Logits z in 'Logits' q = beta*log((s z)^2 + eps) um. Dann ist softmax(q) = (s z)^2+eps)^beta / Summe, also
    für beta = 1: p_i = (z_i^2 + eps) / Summe_j (z_j^2 + eps) (Born-Regel); F.cross_entropy(q, y) = -log p_y (stabil im Log-Raum).
    variante 'born': s = beta = 1 fest.  'born_skala': s und beta gelernt (Skala und Temperatur der Born-Verteilung)."""

    def __init__(self, variante="born", eps=EPS_BORN):
        super().__init__()
        self.eps = eps
        self.skala = variante == "born_skala"
        if self.skala:
            self.ls = nn.Parameter(torch.zeros(()))
            self.lb = nn.Parameter(torch.zeros(()))

    def forward(self, z):
        if self.skala:
            return self.lb.exp() * torch.log((self.ls.exp() * z) ** 2 + self.eps)
        return torch.log(z * z + self.eps)


class KopfAusgabe(nn.Module):
    """Ausgabekopf für _bytelm.LM / Kaskade: gebundene Einbettung, Logits z = h E^T, Art 'softmax' | 'born' | 'born_skala'.
    logits(h) liefert die Logits (nach Born-Umformung), logp(h) die normierte Log-Verteilung, nll(h, y) den Verlust je Token."""

    def __init__(self, d, emb, art="softmax"):
        super().__init__()
        self.emb = [emb]                  # Liste: kein doppelter Parameter-Eintrag
        self.art = art
        self.umform = None if art == "softmax" else BornAusgabe(art)
        self.flops = 2 * 256 * d + (0 if art == "softmax" else 4 * 256)      # Matmul + je Logit Quadrat, Log (grob)
        self.eff_param = 256 * d + (2 if art == "born_skala" else 0)

    def logits(self, h):
        z = h @ self.emb[0].weight.T
        return z if self.umform is None else self.umform(z)

    def logp(self, h):
        return F.log_softmax(self.logits(h), -1)

    def nll(self, h, y):
        return F.cross_entropy(self.logits(h), y, reduction="none")


def kopf_zeit(kopf, d, n=1024, reps=15) -> dict:
    """Zeit (ms, Median, 1 Thread) für Vorwärts + Rückwärts der Ausgabeschicht (Logits + Verlust) bei n Token."""
    h = torch.randn(n, d, requires_grad=True)
    y = torch.randint(0, 256, (n,))
    ts = []
    for r in range(reps + 2):
        t = time.perf_counter()
        l = kopf.nll(h, y).mean()
        l.backward()
        if r >= 2:
            ts.append(time.perf_counter() - t)
    return {"ms_vor_rueck": float(np.median(ts) * 1000), "n_token": n}


def zeit_ausgabe_mnist(akt, reps=200) -> dict:
    """Zeit (ms) der reinen Ausgabeumformung (Softmax-Verlust vs. Born-Umformung + Verlust) für 128 x 10 Logits."""
    z = torch.randn(128, 10, requires_grad=True)
    y = torch.randint(0, 10, (128,))
    ts = []
    for r in range(reps + 5):
        t = time.perf_counter()
        l = F.cross_entropy(akt(z), y)
        l.backward()
        if r >= 5:
            ts.append(time.perf_counter() - t)
    return {"ms_vor_rueck": float(np.median(ts) * 1000)}


def interp(punkte, x0):
    """punkte: Liste (x, y); lineare Interpolation von y bei x0 (nach x sortiert). None, wenn x0 außerhalb."""
    p = sorted(punkte)
    xs, ys = [a for a, _ in p], [b for _, b in p]
    if not (xs[0] <= x0 <= xs[-1]):
        return None
    return float(np.interp(x0, xs, ys))


def lage_flops(d, ctx=128) -> int:
    """FLOPs je Token und Lage ohne FFN (qkv 6d^2, proj 2d^2, Attention 4*(ctx/2)*d wie _bytelm.zahlen)."""
    return 8 * d * d + 4 * (ctx // 2) * d


def lm_ergebnis_kurz(z: dict) -> dict:
    """Schlanke Zusammenfassung einer Zelle aus arm_lauf."""
    return {k: z.get(k) for k in ("bpc_val", "bpc_test", "lr", "param_gesamt", "flops_gesamt", "flops_kopf", "sekunden_training", "instabil")}
