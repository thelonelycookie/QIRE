"""W09 Amplituden-Normierung vor der Mischung (Erkundung Welle 3, kein Befund).
Idee: Ein Quantenzustand hat Länge 1. Die Eingabe wird vor Fastfood + z² auf L2-Norm 1 gebracht (|ψ|² summiert sich dann zu 1, Born-Regel). Kontrollen: LayerNorm
(Mittelwert 0, Varianz 1 je Beispiel) vor der Mischung und keine Normierung. Danach identisch: Fastfood-2 fest (0 gelernte Mischparameter) + z² + LayerNorm + linearer Kopf.
Quanten-Bild: Zustandsnormierung <ψ|ψ> = 1 vor der Messung.
Arme je Datensatz: ohne | l2 (Idee, x/||x||) | ln_davor (LayerNorm) | Nebenarme: l2_zentriert (erst Mittelwert je Beispiel abziehen, dann L2), l2_ohne_ln (Idee, aber ohne LayerNorm nach z²: die z² sind dann Wahrscheinlichkeiten).
Datensätze: MNIST und Fashion (16x16, N = 1024) sowie CIFAR-10-Merkmale des ResNet-18 aus dem W01-Cache (512 -> 2048); fehlt der Cache, wird er (sofern Gewichte erreichbar) berechnet, in --schnell nur der kleine.
Hauptvergleich: l2 gegen max(ohne, ln_davor), Test-Genauigkeit %, Mittel über die Datensätze (je Datensatz haupt_<ds>). Schwelle 0,5 pp. Vorab-P 25 %.
Training: nur der lineare Kopf auf festen Merkmalen, 30 Epochen Adam, Lernrate aus (3e-4,1e-3,3e-3,1e-2) auf Validierung. 16x16: 10000/2000/5000.
Rechenzeit je Seed auf 1 Kern: ca. 5 Minuten (ohne die einmalige Merkmalsberechnung von W01).
Aufruf: python3 erkundung/W09.py --seed 950 [--schnell]   ->   erkundung/roh/W09_s<seed>.json"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W09"
NORM = {
    "ohne": lambda x: x,
    "l2": lambda x: x / (x.norm(dim=1, keepdim=True) + 1e-8),
    "ln_davor": lambda x: F.layer_norm(x, x.shape[-1:]),
    "l2_zentriert": lambda x: (lambda y: y / (y.norm(dim=1, keepdim=True) + 1e-8))(x - x.mean(1, keepdim=True)),
    "l2_ohne_ln": lambda x: x / (x.norm(dim=1, keepdim=True) + 1e-8),
}


def arme_fuer(d, din, N, c, seed, ep, lrs):
    ff = W.sg.Fastfood(din, N, False, torch.Generator().manual_seed(seed * 31 + N))
    res = {}
    for a, nf in NORM.items():
        f = lambda x, nf=nf: ff(nf(x)) ** 2
        z = tuple(W.feste_merkmale(f, d[i]) if i % 2 == 0 else d[i] for i in range(6))
        if a == "l2_ohne_ln":      # z² sind Wahrscheinlichkeiten (Summe 1); zur Skalierung mit N multipliziert, damit die Lernrate vergleichbar bleibt
            z = tuple(v * N if i % 2 == 0 else v for i, v in enumerate(z))
        res[a] = W.kopf_auf_merkmalen(z, None, seed, ep, c, lrs, ln=a != "l2_ohne_ln")
        res[a]["flops"] = W.flops_fastfood(din, N, c) + 3 * din
    return res


def main(seed: int, schnell: bool = False) -> dict:
    ep = 3 if schnell else 30
    lrs = (1e-3, 1e-2) if schnell else W.LR_GITTER
    je = {}
    for ds in ("mnist", "fashion_mnist"):
        je[ds] = arme_fuer(W.bild16(ds, seed, schnell), 256, 1024, 10, seed, ep, lrs)
    try:
        d = W.merkmale_split("cifar10", schnell)
        je["cifar10_resnet"] = arme_fuer(d, 512, 2048, 10, seed, ep, lrs)
    except Exception as e:       # kein Cache und keine Gewichte
        je["cifar10_resnet"] = {"fehler": repr(e)[:200]}
    dss = [k for k, v in je.items() if "fehler" not in v]
    KO = ("ohne", "ln_davor")
    mw = lambda k: sum(je[ds][k]["acc_test"] for ds in dss) / len(dss)
    out = {"beschreibung": __doc__, "arme": je, "epochen": ep, "datensaetze": dss,
           "haupt": W.haupt(mw("l2"), {k: mw(k) for k in KO}, varianten={k: mw(k) for k in ("l2_zentriert", "l2_ohne_ln")})}
    for ds in dss:
        out[f"haupt_{ds}"] = W.haupt(je[ds]["l2"]["acc_test"], {k: je[ds][k]["acc_test"] for k in KO},
                                     varianten={k: je[ds][k]["acc_test"] for k in ("l2_zentriert", "l2_ohne_ln")})
    return out


if __name__ == "__main__":
    B.rahmen(KID, main)
