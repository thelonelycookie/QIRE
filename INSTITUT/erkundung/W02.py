"""W02 Komplementäre Messbasen: Pixel-z² ⊕ Hadamard-z² (Erkundung Welle 3, kein Befund).
Idee: Dasselbe Bild in zwei zueinander "unverträglichen" Basen messen (Z-Basis = Pixel, X-Basis = Hadamard mit festen Zufallsvorzeichen) und beide z²-Merkmale
verketten. Pixel und Walsh-Basis sind maximal unverträglich (|<Pixel|Walsh>|² = 1/n), die Messungen ergänzen sich wie in der Quantentomografie.
Quanten-Bild: Tomografie, Messung in zwei komplementären Basen.
Merkmale (16x16 = 256 Eingänge, je Arm 512 Merkmale, feste Merkmale + LayerNorm + linearer Kopf, nur Kopf trainiert):
  idee            [x² ; (H D1 x)²]                        Pixel-z² ⊕ Hadamard-z²
  zwei_hadamard   [(H D1 x)² ; (H D2 x)²]                 zwei verschiedene Hadamard-Basen gleicher Merkmalzahl (härteste Kontrolle 1)
  doppelt_breit   Fastfood-2 (H D2 H D1) mit 2 Blöcken, z²   eine Basis doppelter Breite (N = 512, Kontrolle 2)
  zwei_zufall     [(Q1 x)² ; (Q2 x)²] mit Haar-Zufallsorthogonalmatrizen (Kontrolle 3, keine Walsh-Struktur)
  Nebenarme (nicht in kontrollen): nur_pixel (256), nur_hadamard (256), linear (x direkt), dicht_relu (Breite so, dass Parameter ≈ idee-Kopf).
Hauptvergleich: idee gegen max(zwei_hadamard, doppelt_breit, zwei_zufall), Test-Genauigkeit in %, gemittelt über MNIST und Fashion (je Datensatz getrennt in haupt_<ds>).
Schwelle 0,5 pp. Vorab-P 35 %. Wirkung klassisch (I-038): "quanten-inspiriert".
Training: 10000 Train / 2000 Val / 5000 Test, 40 Epochen Adam, Batch 128, Lernrate je Arm aus (3e-4,1e-3,3e-3,1e-2) auf der Validierung. Seed: Teilmenge, Vorzeichen, Zufallsbasen.
Ausgewiesen: Parameter des Kopfes (gelernt), FLOPs je Bild (Merkmale algorithmisch + Kopf).
Rechenzeit je Seed auf 1 Kern: ca. 6 Minuten (2 Datensätze x 8 Arme x 4 Lernraten, nur lineare Köpfe).
Aufruf: python3 erkundung/W02.py --seed 950 [--schnell]   ->   erkundung/roh/W02_s<seed>.json"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W02"
D = 256
ARME_K = ("zwei_hadamard", "doppelt_breit", "zwei_zufall")


def vorz(seed, tag):
    return (torch.randint(0, 2, (D,), generator=torch.Generator().manual_seed(seed * 101 + tag)) * 2 - 1).float()


def main(seed: int, schnell: bool = False) -> dict:
    ep = 3 if schnell else 40
    lrs = (1e-3, 1e-2) if schnell else W.LR_GITTER
    Q = [torch.linalg.qr(torch.randn(D, D, generator=torch.Generator().manual_seed(seed * 7 + j)))[0] for j in (1, 2)]
    had = lambda x, d: B.fwht(x * d) ** 2          # (H D x)², H normiert
    fest = {
        "idee": lambda x: torch.cat([x ** 2, had(x, vorz(seed, 1))], 1),
        "zwei_hadamard": lambda x: torch.cat([had(x, vorz(seed, 1)), had(x, vorz(seed, 2))], 1),
        "zwei_zufall": lambda x: torch.cat([(x @ Q[0]) ** 2, (x @ Q[1]) ** 2], 1),
        "nur_pixel": lambda x: x ** 2,
        "nur_hadamard": lambda x: had(x, vorz(seed, 1)),
        "linear": lambda x: x,
    }
    ff = W.sg.Fastfood(D, 2 * D, False, torch.Generator().manual_seed(seed * 31 + 2 * D))
    fest["doppelt_breit"] = lambda x: ff(x) ** 2
    nfeat = {"idee": 512, "zwei_hadamard": 512, "zwei_zufall": 512, "nur_pixel": 256, "nur_hadamard": 256, "linear": 256, "doppelt_breit": 512}
    flop_merk = {"idee": 2 * D * 8 + D, "zwei_hadamard": 2 * (2 * D * 8 + D), "zwei_zufall": 2 * 2 * D * D, "nur_pixel": D, "nur_hadamard": 2 * D * 8 + D,
                 "linear": 0, "doppelt_breit": W.flops_fastfood(D, 2 * D, 0)}
    out, je = {}, {}
    for ds in ("mnist", "fashion_mnist"):
        d = W.bild16(ds, seed, schnell)
        res = {}
        for arm, f in fest.items():
            z = [W.feste_merkmale(f, d[i]) if i % 2 == 0 else d[i] for i in range(6)]
            z = (z[0], d[1], z[2], d[3], z[4], d[5])
            r = W.kopf_auf_merkmalen(z, None, seed, ep, 10, lrs, ln=arm != "linear")
            r.update(param_kopf=nfeat[arm] * 10 + 10, flops=flop_merk[arm] + 2 * nfeat[arm] * 10, merkmale=nfeat[arm])
            res[arm] = r
        # dichte Kontrolle mit gleicher gelernter Parameterzahl wie der Kopf von idee (nur Nebenarm)
        hb = W.dichte_breite(D, 10, res["idee"]["param_kopf"])
        torch.manual_seed(seed)
        res["dicht_relu"] = W.kopf_trainiere(lambda: W.DichtNetz(D, hb, 10, "relu"), d, seed, ep, lrs)
        res["dicht_relu"].update(breite=hb, flops=W.flops_dicht(D, hb, 10))
        je[ds] = res
        out[ds] = W.haupt(res["idee"]["acc_test"], {k: res[k]["acc_test"] for k in ARME_K},
                          varianten={k: res[k]["acc_test"] for k in ("nur_pixel", "nur_hadamard", "linear", "dicht_relu")})
    mw = lambda k: sum(je[ds][k]["acc_test"] for ds in je) / len(je)
    return {"beschreibung": __doc__, "arme": je, "epochen": ep, "lr_gitter": lrs,
            "haupt": W.haupt(mw("idee"), {k: mw(k) for k in ARME_K}, varianten={k: mw(k) for k in ("nur_pixel", "nur_hadamard", "linear", "dicht_relu")}),
            "haupt_mnist": out["mnist"], "haupt_fashion": out["fashion_mnist"]}


if __name__ == "__main__":
    B.rahmen(KID, main)
