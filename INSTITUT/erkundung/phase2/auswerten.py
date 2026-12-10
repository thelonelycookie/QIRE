"""Auswertung Cluster 2 (Phase 2): liest erkundung/roh/phase2_<ID>_s<seed>.json und druckt Tabellen (Mittel über Seeds, Einzelwerte)."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROH = Path(__file__).resolve().parent.parent / "roh"


def lade(kid):
    d = {}
    for p in sorted(glob.glob(str(ROH / f"phase2_{kid}_s9*.json"))):
        if "schnell" in p or "partial" in p:
            continue
        j = json.load(open(p))
        d[j["seed"]] = j
    return d


def tab(kid, feld, zellfilter=None, fmt="{:.4f}", zusatz=None):
    d = lade(kid)
    seeds = sorted(d)
    namen = [k for k in d[seeds[0]]["zellen"] if not k.startswith("_") and (zellfilter is None or zellfilter(k))]
    print(f"| Arm | " + " | ".join(f"s{s}" for s in seeds) + " | Mittel |")
    print("|---|" + "---|" * (len(seeds) + 1))
    for n in namen:
        w = [d[s]["zellen"][n].get(feld) for s in seeds if n in d[s]["zellen"]]
        if any(x is None for x in w):
            continue
        print(f"| {n} | " + " | ".join(fmt.format(x) for x in w) + f" | {fmt.format(np.mean(w))} |")


if __name__ == "__main__":
    kid, feld = sys.argv[1], sys.argv[2]
    tab(kid, feld)
