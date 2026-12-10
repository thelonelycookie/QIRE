"""K06 (Phase 2): Haar/Walsh-Basis fuer Gewichte, gleiche Bytes -- Wrapper um erkundung/K06.py (Arme: roh, had, walsh, orth, haar_unif, haar_alloc, orth_alloc, orth_profil, topm*, svd, haar2d).
MNIST- und Fashion-MLP 784-512-512-10 (30 Epochen), PTQ ohne Nachtraining, 2 und 3 Bit, Umfang alle Schichten bzw. nur W1. Hauptzahl: alle Schichten, 2 Bit, bester Haar/Walsh-Arm
(haar_alloc, walsh, topm*_haar/walsh, haar2d) gegen beste Kontrolle (roh, had, orth, svd, haar_unif, topm*_betrag/orth), Mittel ueber beide Datensaetze.
Aufruf: python3 erkundung/phase2/K06.py --seed 950 [--schnell]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
import numpy as np


def haupt_fn(r):
    je, iw, kw = {}, [], []
    for ds, d in r["datensaetze"].items():
        z = {k.split("|")[2]: v["acc"] for k, v in d["zeilen"].items() if k.startswith("alle|2|")}
        kand = {k: v for k, v in z.items() if k in ("haar_alloc", "walsh") or (k.startswith("topm") and ("haar" in k or "walsh" in k))}
        kont = {k: v for k, v in z.items() if k in ("roh", "had", "orth", "svd", "haar_unif", "orth_alloc", "orth_profil") or (k.startswith("topm") and ("betrag" in k or "orth" in k))}
        a, b = max(kand, key=kand.get), max(kont, key=kont.get)
        je[ds] = dict(arm=a, acc=kand[a], kontrolle=b, acc_kontrolle=kont[b], fp=d["acc_fp"], alle_2bit_alle=z)
        iw.append(100 * kand[a]); kw.append(100 * kont[b])
    return P.haupt("Haar/Walsh-Basis mit Bitverteilung (2 Bit, alle Schichten)", ["roh", "had", "orth", "svd", "haar_unif", "orth_profil", "topm betrag/orth"], "Val-Acc pp (Mittel MNIST/Fashion)", False, 0.3,
                   float(np.mean(iw)), float(np.mean(kw)), "beste Kontrolle", je_datensatz=je)


if __name__ == "__main__":
    P.alt_lauf("K06", "K06", haupt_fn)
