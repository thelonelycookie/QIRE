"""K03 (Phase 2): Codebuch ohne Speicher -- Wrapper um erkundung/K03.py (Aufbau/Kontrollen dort). MNIST-MLP 784-512-512-10, 30 Epochen, PTQ auf 2 Bit/Gewicht in 8er-Bloecken mit
seed-erzeugtem Codebuch (0 Bytes) gegen Skalar-4-Stufen / ternaer, mit und ohne Hadamard, gleiche Bytes. Phase 2 ergaenzt den zweiten Datensatz Fashion-MNIST (gleiche Arme).
Aufruf: python3 erkundung/phase2/K03.py --seed 950 [--schnell]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
import importlib

CB = ("zufall_rot", "rm_rot", "e8_rot", "hex_rot", "zufall_roh", "e8_roh")
SK = ("skalar4_rot", "skalar2_rot (I-048, ternaer)", "skalar4_roh", "skalar2_roh")


def main(seed, schnell=False):
    m = importlib.import_module("K03")
    orig = P.kb.bild_daten
    out = {}
    out["mnist"] = m.main(seed, schnell)
    try:
        P.kb.bild_daten = lambda ds, klein=False: orig("fashion" if ds == "mnist" else ds, klein)
        out["fashion"] = m.main(seed, schnell)
    finally:
        P.kb.bild_daten = orig
    return out


def haupt_fn(r):
    je, idee_w, kon_w = {}, [], []
    for ds in ("mnist", "fashion"):
        a = r[ds]["arme"]
        ic = max((k for k in CB if k in a and k.endswith("_rot")), key=lambda k: a[k]["acc"])
        kc = max((k for k in SK if k in a), key=lambda k: a[k]["acc"])
        je[ds] = dict(bestes_codebuch=ic, acc=a[ic]["acc"], beste_skalar=kc, acc_skalar=a[kc]["acc"], fp32=r[ds]["acc_fp32"],
                      alle={k: v["acc"] for k, v in a.items()}, bytes_codebuch=a[ic]["bytes"], bytes_skalar=a[kc]["bytes"])
        idee_w.append(100 * a[ic]["acc"]); kon_w.append(100 * a[kc]["acc"])
    import numpy as np
    return P.haupt("Seed-Codebuch (8er-Bloecke, 2 Bit, gedreht)", ["Skalar 4 Stufen gedreht/roh", "ternaer"], "Val-Acc pp (Mittel MNIST/Fashion)", False, 0.3,
                   float(np.mean(idee_w)), float(np.mean(kon_w)), "bester Skalar", je_datensatz=je)


if __name__ == "__main__":
    P.lauf("K03", main, haupt_fn)
