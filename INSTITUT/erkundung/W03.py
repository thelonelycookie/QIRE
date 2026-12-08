"""W03 Born-Softmax: Ausgabe p_i = (z_i^2 + eps) / Summe_j (z_j^2 + eps) statt exp (Erkundung Welle 3, kein Befund).
Idee: Die Born-Regel (Wahrscheinlichkeit = Amplitude zum Quadrat) als Ausgabeschicht; Verlust -log p (im Log-Raum: log(z^2+eps), dann Kreuzentropie).
Quanten-Bild: Messung eines Zustands; die Wahrscheinlichkeit ist das Betragsquadrat der Amplitude, kein exp.
Arme je Aufgabe: softmax (Kontrolle) | born (eps = 1e-4, Skala 1) | born_skala (gelernte Skala s und Temperatur beta: p ~ ((s z)^2 + eps)^beta).
Aufgaben: (a) Byte-LM d = 128, 4 Lagen, deutscher Text, gebundene Einbettung, 4000 Schritte, Lernrate je Arm gewählt (Gitter auf Validierung, Tuning-Seed);
          (b) MNIST-MLP 784-256-10, 20 volle Epochen, Lernrate je Arm gewählt (Gitter 3e-4/1e-3/3e-3/1e-2 auf Validierung, 5 Epochen).
Gemessen: bpc bzw. Test-Genauigkeit und Test-Verlust, Zeit der Ausgabeschicht (ms vor+rück), Parameter, FLOPs.
Hauptvergleich: born gegen softmax. `haupt` = Byte-LM (bpc, kleiner besser), `haupt_mnist` = Test-Genauigkeit in % (pp, größer besser).
Schwelle: 0,010 bpc bzw. 0,5 pp. Vorab-P: 30 % Vorsprung, 50 % gleichauf. Wirkung klassisch (I-038): "quanten-inspiriert".
Rechenzeit je Seed auf 1 Kern: ca. 20 Minuten (LM 3 Arme je ca. 6 Min, MNIST 3 Arme je ca. 1 Min).
Aufruf: python3 erkundung/W03.py --seed 950 [--schnell]   ->   erkundung/roh/W03_s<seed>.json"""
import functools
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
from _bytelm import LM, FFNDicht, lauf_zellen  # noqa: E402
from _w3lm import BornAusgabe, KopfAusgabe, kopf_zeit, zeit_ausgabe_mnist  # noqa: E402

KID = "W03"
ARME = ("softmax", "born", "born_skala")
ML_GITTER = (3e-4, 1e-3, 3e-3, 1e-2)


def lm_bauer(d, art, seed):
    torch.manual_seed(seed)
    return LM(d, lambda dd, i: FFNDicht(dd, 4 * dd, "gelu"), lambda dd, e: KopfAusgabe(dd, e, art))


class MLP(nn.Module):
    def __init__(self, art, h=256):
        super().__init__()
        self.a, self.b = nn.Linear(784, h), nn.Linear(h, 10)
        self.um = None if art == "softmax" else BornAusgabe(art)

    def forward(self, x):
        z = self.b(F.relu(self.a(x)))
        return z if self.um is None else self.um(z)


def mnist_arm(art, seed, schnell):
    xtr, ytr, xva, yva, xte, yte = B.kb.bild_daten("mnist", schnell)
    ep_t, ep_f = (1, 2) if schnell else (5, 20)
    tab = {}

    def bau():
        torch.manual_seed(seed)
        return MLP(art)

    for lr in ML_GITTER:
        n = bau()
        B.mlp_trainiere(n, "mnist", seed, ep_t, lr=lr, klein=schnell)
        tab[lr] = B.acc(n, xva, yva)
    lr = max(tab, key=tab.get)
    n = bau()
    B.mlp_trainiere(n, "mnist", seed, ep_f, lr=lr, klein=schnell)
    n.eval()
    with torch.no_grad():
        lt = float(F.cross_entropy(n(xte), yte))
        # Born-Verlust = -log p_Born; für softmax = Kreuzentropie (beides vom Netz-Ausgang)
    return {"lr": lr, "tuning_val_acc": {str(k): v for k, v in tab.items()}, "acc_val": B.acc(n, xva, yva), "acc_test": 100 * B.acc(n, xte, yte),
            "nll_test": lt, "param": B.zaehle_param(n), "flops_je_beispiel": 2 * (784 * 256 + 256 * 10),
            "zeit_ausgabe": zeit_ausgabe_mnist(n.um if n.um is not None else (lambda z: z)), "epochen": ep_f}


def main(seed: int, schnell: bool = False) -> dict:
    d, tt, tf = (64, 40, 80) if schnell else (128, 250, 4000)
    zellen = [(f"lm_d{d}/{a}", functools.partial(lm_bauer, d, a), tt, tf, None) for a in ARME]
    lm = lauf_zellen(KID, seed, schnell, zellen, __doc__)["zellen"]
    zeit = {}
    for a in ARME:
        torch.manual_seed(seed)
        m = lm_bauer(d, a, seed)
        zeit[a] = kopf_zeit(m.kopf, d)
    mn = {a: mnist_arm(a, seed, schnell) for a in ARME}
    bp = {a: lm[f"lm_d{d}/{a}"]["bpc_val"] for a in ARME}
    ac = {a: mn[a]["acc_test"] for a in ARME}
    return {"beschreibung": __doc__, "arme": ARME, "lm": lm, "lm_kopf_zeit": zeit, "mnist": mn,
            "haupt": {"idee": bp["born"], "kontrollen": {"softmax": bp["softmax"]}, "einheit": "bpc", "kleiner_besser": True,
                      "varianten": {"born_skala": bp["born_skala"]}, "schwelle": 0.010},
            "haupt_mnist": {"idee": ac["born"], "kontrollen": {"softmax": ac["softmax"]}, "einheit": "pp", "kleiner_besser": False,
                            "varianten": {"born_skala": ac["born_skala"]}, "schwelle": 0.5}}


if __name__ == "__main__":
    B.rahmen(KID, main)
