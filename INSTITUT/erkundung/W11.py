"""W11 Haar-Interferenz-Pooling im CNN (Erkundung Welle 3, kein Befund).
Idee: Das Pooling eines kleinen CNN (3 Blöcke Conv3x3 -> BatchNorm -> ReLU -> Pooling, Kanäle 16-32-64, globales Mittel, linearer Kopf) wird durch ein 2x2-Walsh-Pooling ersetzt:
je 2x2-Fenster die 4 Walsh-Koeffizienten (Summe, horizontale, vertikale, diagonale Differenz; = Haar-Wavelet-Stufe) als 4C Kanäle, danach 1x1-Faltung 4C -> C (gelernt). Nichts geht verloren (orthogonal),
die Differenzkanäle sind "Interferenz" benachbarter Pixel.
Quanten-Bild: Hadamard auf zwei Qubits (Zeile/Spalte des Fensters) = Interferenz der vier Pixelamplituden; die Messung (1x1-Faltung + ReLU) liest Summe und Differenzen aus.
Arme (alle: Parameter ausgewiesen):
  walsh    2x2-Walsh + 1x1-Faltung 4C -> C  (4C² Parameter je Pooling)       <- Idee
  max      Max-Pooling 2x2 (0 Parameter; Kontrolle, Standard)
  strided  gelernte Faltung 2x2, Schrittweite 2, C -> C (4C² Parameter = gleich viele wie walsh; Kontrolle)
  Nebenarm avg (Mittelungspooling).
Hauptvergleich: walsh gegen max(max, strided), Test-Genauigkeit % CIFAR-10 (50000 Training abzgl. 5000 Validierung, 10000 Test), 12 Epochen, Adam, Kosinus, Batch 128, Spiegelung als Augmentierung,
feste Lernrate 3e-3 für alle Arme (kein Gitter; wegen der Rechenzeit; vorab festgelegt). Schwelle 0,5 pp. Vorab-P 30 %.
Ausgewiesen: Parameter, MACs je Bild. --schnell: 2560 Bilder, 1 Epoche, Kanäle 8-16-32.
Rechenzeit je Seed auf 1 Kern: ca. 21 Minuten (gemessen je Epoche: walsh 43 s, max 21 s, strided 18 s, avg ca. 20 s; x 12 Epochen).
Aufruf: python3 erkundung/W11.py --seed 950 [--schnell]   ->   erkundung/roh/W11_s<seed>.json"""
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W11"
LR = 3e-3


class Walsh2x2(nn.Module):
    """(B,C,H,W) -> (B,C,H/2,W/2): 4 Walsh-Kanäle je Fenster (orthonormiert), dann 1x1-Faltung 4C -> C."""

    def __init__(self, c):
        super().__init__()
        self.mix = nn.Conv2d(4 * c, c, 1, bias=False)

    def forward(self, x):
        a, b, c, d = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2], x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        return self.mix(torch.cat([(a + b + c + d) / 2, (a - b + c - d) / 2, (a + b - c - d) / 2, (a - b - c + d) / 2], 1))


def pool(art, c):
    return {"walsh": lambda: Walsh2x2(c), "max": lambda: nn.MaxPool2d(2), "avg": lambda: nn.AvgPool2d(2),
            "strided": lambda: nn.Conv2d(c, c, 2, stride=2, bias=False)}[art]()


class CNN(nn.Module):
    def __init__(self, art, ch=(16, 32, 64)):
        super().__init__()
        bl, cin = [], 3
        for c in ch:
            bl += [nn.Conv2d(cin, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(), pool(art, c)]
            cin = c
        self.f, self.k = nn.Sequential(*bl), nn.Linear(cin, 10)

    def forward(self, x):
        return self.k(self.f(x).mean((2, 3)))


def macs(art, ch, s=32):
    m, cin = 0, 3
    for c in ch:
        m += s * s * cin * 9 * c
        if art == "walsh":
            m += (s // 2) ** 2 * 4 * c * c
        elif art == "strided":
            m += (s // 2) ** 2 * 4 * c * c
        cin, s = c, s // 2
    return m + cin * 10


def trainiere(art, seed, daten, ep, ch):
    xtr, ytr, xva, yva, xte, yte = daten
    torch.manual_seed(seed)
    n = CNN(art, ch)
    opt = torch.optim.Adam(n.parameters(), LR)
    bs, N = 128, len(ytr)
    T = ep * ((N + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=T, pct_start=0.15)
    g = torch.Generator().manual_seed(seed + 5)
    t0 = time.time()
    for e in range(ep):
        n.train()
        perm = torch.randperm(N, generator=g)
        for i in range(0, N, bs):
            b = perm[i:i + bs]
            x = xtr[b]
            fl = torch.rand(len(b), generator=g) < 0.5
            x = torch.where(fl[:, None, None, None], x.flip(3), x)
            l = F.cross_entropy(n(x), ytr[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sch.step()
    sek = time.time() - t0
    n.eval()
    with torch.no_grad():
        ac = lambda x, y: 100 * sum(int((n(x[i:i + 500]).argmax(1) == y[i:i + 500]).sum()) for i in range(0, len(y), 500)) / len(y)
        return {"acc_test": ac(xte, yte), "acc_val": ac(xva, yva), "param": B.zaehle_param(n), "macs": macs(art, ch), "sekunden": sek, "sek_je_epoche": sek / ep, "epochen": ep}


def main(seed: int, schnell: bool = False) -> dict:
    ep, ch = (1, (8, 16, 32)) if schnell else (12, (16, 32, 64))
    d = W.bild32("cifar10", schnell, n_val=500 if schnell else 5000)
    d = tuple(a.reshape(-1, 3, 32, 32) if a.dim() == 2 else a for a in d)
    arme = {a: trainiere(a, seed, d, ep, ch) for a in ("walsh", "max", "strided", "avg")}
    return {"beschreibung": __doc__, "arme": arme, "kanaele": ch, "lr": LR,
            "haupt": W.haupt(arme["walsh"]["acc_test"], {"max": arme["max"]["acc_test"], "strided": arme["strided"]["acc_test"]}, varianten={"avg": arme["avg"]["acc_test"]})}


if __name__ == "__main__":
    B.rahmen(KID, main)
