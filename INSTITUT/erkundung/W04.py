"""W04 1-Bit-Fastfood: Diagonalen fest ±1, Eingang nur Vorzeichen (Erkundung Welle 3, kein Befund).
Idee: Eingang x -> sign(x) in {±1}, dann Fastfood-2 (H D2 H D1) mit festen Vorzeichen-Diagonalen und ungenormter Hadamard-Matrix (nur Vorzeichenwechsel und Additionen),
Aktivierung |z| (≡ Born-Quadrat, I-041; kein Multiplizieren), dann LayerNorm + gelernter linearer Kopf. Im Merkmalsteil sind 0 Multiplikationen nötig.
Quanten-Bild: Clifford-Gatter (H, Vorzeichen/Pauli-Z) allein sind klassisch simulierbar, "ohne Magie" -- hier: Schaltkreis nur aus H und Z.
Arme (MNIST, Fashion, 16x16, N = 1024 Merkmale, 256 Eingänge):
  idee            sign-Eingang, Fastfood fest, |z|, Kopf fp32
  idee_1bit       wie idee, aber die Merkmale |z| werden auf 1 Bit (Schwelle = Median je Merkmal, Trainingsstatistik) gerundet -> auch der Kopf braucht 0 Multiplikationen
  xnor_breite     sign-Eingang, dichte Binärschicht 256 -> 1024 (Gewichte sign(W), Latentgewichte per Straight-Through trainiert), |z|, Kopf fp32 (gleiche Breite, 128x mehr Bits)
  xnor_bits       dichte Binärschicht mit gleich vielen Gewichts-Bits wie idee (2·m·D = 2048 Bit -> 8 Merkmale)
  fastfood_fp32   reeller Eingang, Fastfood fest, z² (= I-042 Arm B), Kopf fp32
  Nebenarm dicht_fp32: Linear 256 -> 1024, ReLU, Kopf (Referenz, nicht in kontrollen).
Hauptvergleich: idee gegen max(xnor_breite, xnor_bits, fastfood_fp32), Test-Genauigkeit % (Mittel über MNIST/Fashion; je Datensatz haupt_<ds>). Schwelle 0,5 pp. Vorab-P 30 %.
Ausgewiesen: Gewichts-Bits der Mischschicht, Multiplikationen (Merkmalsteil, Kopf), FLOPs, Parameter des Kopfes. (Umsetzung rechnet die Walsh-Transformation als Kronecker-Matmul; gezählt wird die algorithmische Fassung.)
Training: 10000/2000/5000, 30 Epochen Adam, Batch 128, Lernrate je Arm aus (3e-4,1e-3,3e-3,1e-2) auf der Validierung.
Rechenzeit je Seed auf 1 Kern: ca. 12 Minuten (XNOR-Arme Ende-zu-Ende mit 4 Lernraten).
Aufruf: python3 erkundung/W04.py --seed 950 [--schnell]   ->   erkundung/roh/W04_s<seed>.json"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W04"
D, N = 256, 1024


class _Sign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w):
        ctx.save_for_backward(w)
        return torch.where(w >= 0, torch.ones_like(w), -torch.ones_like(w))

    @staticmethod
    def backward(ctx, g):
        (w,) = ctx.saved_tensors
        return g * (w.abs() <= 1).float()


def vz(x):
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


class XnorNetz(nn.Module):
    """sign(x) @ sign(W) / sqrt(D) -> |z| -> LayerNorm -> linear."""

    def __init__(self, h, c=10):
        super().__init__()
        self.w = nn.Parameter(torch.randn(D, h) * 0.5)
        self.k = W.KopfLN(h, c)

    def forward(self, x):
        return self.k(torch.abs(vz(x) @ _Sign.apply(self.w) / math.sqrt(D)))


def main(seed: int, schnell: bool = False) -> dict:
    ep = 3 if schnell else 30
    lrs = (1e-3, 1e-2) if schnell else W.LR_GITTER
    gen = lambda: torch.Generator().manual_seed(seed * 31 + N)
    ff = W.sg.Fastfood(D, N, False, gen())
    bits_ff = 2 * (N // D) * D
    h_bits = max(1, bits_ff // D)
    je = {}
    for ds in ("mnist", "fashion_mnist"):
        d = W.bild16(ds, seed, schnell)
        res = {}
        ftr = lambda f: tuple(W.feste_merkmale(f, d[i]) if i % 2 == 0 else d[i] for i in range(6))
        res["idee"] = W.kopf_auf_merkmalen(ftr(lambda x: ff(vz(x)).abs()), None, seed, ep, 10, lrs)
        z = ftr(lambda x: ff(vz(x)).abs())
        med = z[0].median(0).values
        zb = tuple(torch.where(a > med, 1.0, -1.0) if i % 2 == 0 else a for i, a in enumerate(z))
        res["idee_1bit"] = W.kopf_auf_merkmalen(zb, None, seed, ep, 10, lrs, ln=False)
        res["fastfood_fp32"] = W.kopf_auf_merkmalen(ftr(lambda x: ff(x) ** 2), None, seed, ep, 10, lrs)
        res["xnor_breite"] = W.kopf_trainiere(lambda: XnorNetz(N), d, seed, ep, lrs)
        res["xnor_bits"] = W.kopf_trainiere(lambda: XnorNetz(h_bits), d, seed, ep, lrs)
        res["dicht_fp32"] = W.kopf_trainiere(lambda: W.DichtNetz(D, N, 10, "relu"), d, seed, ep, lrs)
        kopf = N * 10 + 10
        fl_ff = int(N // D * (2 * D * 8 + 2 * D))
        zus = {"idee": dict(bits_mischschicht=bits_ff, mult_merkmale=0, mult_kopf=N * 10, flops=fl_ff + 2 * N * 10, param_kopf=kopf),
               "idee_1bit": dict(bits_mischschicht=bits_ff + N, mult_merkmale=0, mult_kopf=0, flops=fl_ff + N * 10, param_kopf=kopf),
               "fastfood_fp32": dict(bits_mischschicht=bits_ff, mult_merkmale=N, mult_kopf=N * 10, flops=fl_ff + N + 2 * N * 10, param_kopf=kopf),
               "xnor_breite": dict(bits_mischschicht=D * N, mult_merkmale=0, mult_kopf=N * 10, flops=2 * D * N + 2 * N * 10, param_kopf=kopf),
               "xnor_bits": dict(bits_mischschicht=D * h_bits, mult_merkmale=0, mult_kopf=h_bits * 10, flops=2 * D * h_bits + 2 * h_bits * 10, param_kopf=h_bits * 10 + 10),
               "dicht_fp32": dict(bits_mischschicht=32 * D * N, mult_merkmale=D * N, mult_kopf=N * 10, flops=W.flops_dicht(D, N, 10), param_kopf=kopf)}
        for k, v in zus.items():
            res[k].update(v)
        je[ds] = res
    KO = ("xnor_breite", "xnor_bits", "fastfood_fp32")
    mw = lambda k: sum(je[ds][k]["acc_test"] for ds in je) / len(je)
    mk = lambda ds: W.haupt(je[ds]["idee"]["acc_test"], {k: je[ds][k]["acc_test"] for k in KO},
                            varianten={k: je[ds][k]["acc_test"] for k in ("idee_1bit", "dicht_fp32")})
    return {"beschreibung": __doc__, "arme": je, "epochen": ep, "bits_fastfood": bits_ff, "xnor_bits_breite": h_bits,
            "haupt": W.haupt(mw("idee"), {k: mw(k) for k in KO}, varianten={k: mw(k) for k in ("idee_1bit", "dicht_fp32")}),
            "haupt_mnist": mk("mnist"), "haupt_fashion": mk("fashion_mnist")}


if __name__ == "__main__":
    B.rahmen(KID, main)
