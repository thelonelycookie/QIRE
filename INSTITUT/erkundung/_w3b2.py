"""Gemeinsame Hilfen der Welle-3-Skripte W14 (Born-Wichtigkeit) und W15 (Walsh-komprimiertes Training), 08.12.2026. Erkundung, kein Befund.
Baut auf _basis.py (rahmen, MLP-/LM-Training, fwht) und _w3bild.py (Daten, Kopftraining) auf.
Inhalt W14: maskierbares MLP und maskierbare Byte-LM-FFN, Statistiken (mittleres z², |a|, a², Gewichtsnorm), Rangfolgen, Ausdünnen ohne Nachtraining.
Inhalt W15: Walsh-Rangfolge nach mittlerer Energie, PCA, Flächenmittel auf feste Dimension, Zufallsprojektion, Trainings-FLOPs."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

import _basis as B  # noqa: E402

# ------------------------------------------------------------------ W14: Ausdünnen
METHODEN = ("born_z2", "gewicht", "zufall", "aktiv_betrag")          # Idee, dann drei Kontrollen
NEBEN_METHODEN = ("aktiv_quadrat", "gewicht_ein_aus")                  # Nebenarme (nicht in kontrollen)
STUFEN = (0.5, 0.75)


class StatMLP(nn.Module):
    """784-512-512-10 (ReLU). maske1/maske2 (0/1) multiplizieren die Aktivierungen der beiden Zwischenschichten (Entfernen eines Neurons = Maske 0).
    Mit stat=True werden Summen von z² (Vor-Aktivierung), |a|, a² je Neuron über alle durchlaufenen Beispiele gesammelt."""

    def __init__(self, din=784, h=512, c=10):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(din, h), nn.Linear(h, h), nn.Linear(h, c)
        self.register_buffer("m1", torch.ones(h))
        self.register_buffer("m2", torch.ones(h))
        self.stat = None

    def _sammle(self, i, z, a):
        s = self.stat.setdefault(i, {"z2": 0.0, "abs": 0.0, "a2": 0.0, "n": 0})
        s["z2"] = s["z2"] + (z * z).sum(0)
        s["abs"] = s["abs"] + a.abs().sum(0)
        s["a2"] = s["a2"] + (a * a).sum(0)
        s["n"] += z.shape[0]

    def forward(self, x):
        z1 = self.l1(x)
        a1 = F.relu(z1)
        if self.stat is not None:
            self._sammle(1, z1, a1)
        z2 = self.l2(a1 * self.m1)
        a2 = F.relu(z2)
        if self.stat is not None:
            self._sammle(2, z2, a2)
        return self.l3(a2 * self.m2)


class FFNMaske(B.FFNDichtX):
    """Byte-LM-FFN d -> f -> d (GELU) mit Neuronenmaske und Statistik wie StatMLP."""

    def __init__(self, d, f):
        super().__init__(d, f)
        self.register_buffer("maske", torch.ones(f))
        self.stat = None

    def forward(self, x):
        z = self.a(x)
        a = self.akt(z)
        if self.stat is not None:
            za, aa = z.reshape(-1, z.shape[-1]), a.reshape(-1, a.shape[-1])
            s = self.stat.setdefault(0, {"z2": 0.0, "abs": 0.0, "a2": 0.0, "n": 0})
            s["z2"] = s["z2"] + (za * za).sum(0)
            s["abs"] = s["abs"] + aa.abs().sum(0)
            s["a2"] = s["a2"] + (aa * aa).sum(0)
            s["n"] += za.shape[0]
        return self.b(a * self.maske)


def gewicht_spalte(ausgang):
    """Spaltennorm der ausgehenden Gewichte: ausgang hat Form (aus, ein=Neuronen) -> L2-Norm je Spalte."""
    return ausgang.detach().norm(dim=0)


def gewicht_ein_aus(eingang, ausgang):
    return eingang.detach().norm(dim=1) * ausgang.detach().norm(dim=0)


def wichtigkeit(methode, stat, eingang, ausgang, gen):
    """Wichtigkeit je Neuron (größer = wichtiger). stat = gesammelte Summen einer Schicht; eingang (f, din), ausgang (dout, f)."""
    n = stat["n"]
    if methode == "born_z2":
        return (stat["z2"] / n).detach()
    if methode == "aktiv_betrag":
        return (stat["abs"] / n).detach()
    if methode == "aktiv_quadrat":
        return (stat["a2"] / n).detach()
    if methode == "gewicht":
        return gewicht_spalte(ausgang)
    if methode == "gewicht_ein_aus":
        return gewicht_ein_aus(eingang, ausgang)
    if methode == "zufall":
        return torch.rand(len(stat["z2"]), generator=gen)
    raise ValueError(methode)


def maske_aus(wicht, anteil, gen=None):
    """0/1-Maske, die den Anteil `anteil` der unwichtigsten Neuronen entfernt (Gleichstand: stabile Sortierung)."""
    f = len(wicht)
    k = int(round(anteil * f))
    m = torch.ones(f)
    if k > 0:
        m[torch.argsort(wicht, stable=True)[:k]] = 0.0
    return m


def sammle_stat_mlp(netz, x, bs=2000):
    netz.eval()
    netz.stat = {}
    with torch.no_grad():
        for i in range(0, len(x), bs):
            netz(x[i:i + bs])
    s, netz.stat = netz.stat, None
    return s


def mlp_flops(h_ein, h1, h2, c=10):
    """FLOPs je Beispiel (Vorwärts, 2 je Multiplikation-Addition) bei h1/h2 verbleibenden Neuronen."""
    return 2 * (h_ein * h1 + h1 * h2 + h2 * c)


# ------------------------------------------------------------------ W15: Walsh-Kompression
def walsh_rang(xtr):
    """Rangfolge der Walsh-Koeffizienten (orthonormale FWHT, natürliche Ordnung) nach mittlerer Energie E[c²] auf den Trainingsdaten (absteigend)."""
    c = B.fwht(xtr)
    return torch.argsort((c * c).mean(0), descending=True), c


def pca_basis(xtr, k):
    """(Mittelwert, (k, D)-Matrix der ersten k Hauptrichtungen) über die Kovarianz der Trainingsdaten."""
    mu = xtr.mean(0, keepdim=True)
    xc = xtr - mu
    kov = xc.T @ xc / (len(xc) - 1)
    w, v = torch.linalg.eigh(kov.double())
    idx = torch.argsort(w, descending=True)[:k]
    return mu, v[:, idx].T.float()


def zufall_basis(D, k, gen):
    """k orthonormale Zufallsrichtungen (Haar, QR einer Gauß-Matrix)."""
    q, _ = torch.linalg.qr(torch.randn(D, k, generator=gen))
    return q.T.contiguous()


FORMEN = {32: (4, 8), 64: (8, 8), 128: (8, 16)}


def flaeche_dim(x, k, hoehe=None):
    """Herunterskalierte Pixel gleicher Dimension k: Bild (H x H, flach) per Flächenmittel auf FORMEN[k] (z. B. 16x16 -> 8x8 bei k = 64).
    hoehe = None: Vektor (keine Bildform, z. B. ResNet-Merkmale): Mittel über benachbarte Gruppen der Länge D/k (1-D-Flächenmittel)."""
    if hoehe is None:
        D = x.shape[1]
        return x.reshape(len(x), k, D // k).mean(-1)
    img = x.reshape(len(x), 1, hoehe, hoehe)
    return F.adaptive_avg_pool2d(img, FORMEN[k]).reshape(len(x), -1)


def skala_global(a, ref):
    """Eine skalare Skala (Wurzel der mittleren Varianz je Merkmal der Trainingsdaten) für alle Splits: keine Merkmals-Normierung, Struktur bleibt."""
    s = ref.std(0).pow(2).mean().sqrt() + 1e-8
    return a / s


def mlp_train_flops(k, h, c, n, ep):
    """Trainings-FLOPs: je Beispiel Vorwärts 2·(k·h + h·h + h·c), Rückwärts ≈ 2× Vorwärts; mal n Beispiele und ep Epochen."""
    return int(3 * 2 * (k * h + h * h + h * c) * n * ep)


class MLPk(nn.Module):
    """Gleiches MLP für alle Arme: k -> h -> h -> c (ReLU), nur die Eingangsdimension k ändert sich."""

    def __init__(self, k, h, c):
        super().__init__()
        self.n = nn.Sequential(nn.Linear(k, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, c))

    def forward(self, x):
        return self.n(x)
