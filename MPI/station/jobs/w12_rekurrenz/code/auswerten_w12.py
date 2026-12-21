#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auswertung Job w12_rekurrenz. Regeln stehen vor dem Lauf fest.

    python MPI/station/auswerten_w12.py <ergebnisse-Ordner> [--aus <ordner>]

Stufe A: je Aufgabe und Lücke Gewinn von ff gegenüber (a) dicht und (b) bester bekannter Methode (dicht, gru, lru, dicht_klein; bester Mittelwert), gepaart je Seed, Bootstrap-95-%-KI
(positiv = ff besser). Grenzen: Kopie 0,02 Genauigkeit, Addition 0,01 MSE. Placebo-Rauschen = Mittel |dicht - dicht_b|. Positivkontrolle je Aufgabe (bei der kleinsten Lücke):
dicht schlägt tanh_zufall (Mittel > 2 x Rauschen). "Ratenniveau": kein Arm besser als Zufall (Kopie 0,125, Addition MSE 0,167) -> grau.
Stufe B: je d Gewinn von ff gegenüber bester von dicht, lru, gru (bpc, Grenze 0,010), Placebo |dicht - dicht_b|.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HIER = Path(__file__).resolve().parent
sys.path[:0] = [str(HIER), str(HIER / "quellen")]
import station_gemeinsam as G  # noqa: E402

EPS_KOPIE, EPS_ADD = 0.02, 0.01


def fmt(d):
    m, lo, hi = G.bootstrap_ki(d)
    return f"{m:+.4f} [{lo:+.4f}; {hi:+.4f}]", [m, lo, hi]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ergebnisse")
    ap.add_argument("--aus", default=None)
    a = ap.parse_args()
    erg = Path(a.ergebnisse)
    aus = Path(a.aus) if a.aus else erg / "auswertung"
    A, B = {}, {}
    for f in sorted((erg / "zwischen").glob("*.json")):
        r = G.lies(f)
        sp = r["spec"]
        if f.name.startswith("a_"):
            A.setdefault((sp["aufgabe"], sp["T"]), {}).setdefault(sp["arm"], {})[sp["seed"]] = r
        elif f.name.startswith("b_"):
            B.setdefault(sp["d"], {}).setdefault(sp["arm"], {})[sp["seed"]] = r
    md = ["# W12: Fastfood-Rekurrenz (Erkundung, kein Befund)", "", "## Stufe A (Kopie: Genauigkeit, Addition: MSE)", "",
          "| Aufgabe | T | Mittel je Arm | ff − dicht [KI] | ff − beste (Name) | Placebo | Urteil |", "|---|---|---|---|---|---|---|"]
    res = {"a": [], "b": [], "positivkontrolle": {}}
    kleinste = {auf: min(T for a_, T in A if a_ == auf) for auf, _ in A}
    for (auf, T), d in sorted(A.items()):
        vz, eps = (1, EPS_KOPIE) if auf == "kopie" else (-1, EPS_ADD)
        seeds = sorted(set.intersection(*[set(v) for v in d.values()]))
        W = {arm: [v[s]["test"] for s in seeds] for arm, v in d.items()}
        m = {arm: float(np.mean(v)) for arm, v in W.items()}
        rausch = float(np.mean(np.abs(np.subtract(W["dicht"], W["dicht_b"]))))
        best = max(("dicht", "gru", "lru", "dicht_klein"), key=lambda k: vz * m[k])
        d1 = [vz * (x - y) for x, y in zip(W["ff"], W["dicht"])]
        d2 = [vz * (x - y) for x, y in zip(W["ff"], W[best])]
        u = G.urteil(d2, rausch, eps)
        raten = all((v <= 0.125 + eps) if auf == "kopie" else (v >= 0.167 - eps) for v in m.values())
        if raten:
            u = "grau (alle Arme auf Ratenniveau)"
        if any(d[k][seeds[0]]["am_rand"] for k in d):
            u += " (lr am Rand: " + ",".join(k for k in d if d[k][seeds[0]]["am_rand"]) + ")"
        if T == kleinste[auf]:
            ok = vz * (m["dicht"] - m["tanh_zufall"]) > 2 * rausch
            res["positivkontrolle"][auf] = bool(ok)
        t1, v1 = fmt(d1)
        t2, v2 = fmt(d2)
        md.append(f"| {auf} | {T} | " + " ".join(f"{k}={v:.4f}" for k, v in m.items()) + f" | {t1} | {t2} ({best}) | {rausch:.4f} | {u} |")
        res["a"].append({"aufgabe": auf, "T": T, "mittel": m, "gewinn_vs_dicht": v1, "gewinn_vs_beste": v2, "beste": best, "rauschen": rausch, "urteil": u})
    md += ["", f"Positivkontrolle (dicht orthogonal schlägt tanh-Zufall, kleinste Lücke): {res['positivkontrolle']} -> "
           + ("bestanden" if res["positivkontrolle"] and all(res["positivkontrolle"].values()) else "NICHT (ganz) bestanden: betroffene Aufgabe gilt als grau"),
           "", "## Stufe B: Byte-LM (bpc, parametergleich)", "", "| d | Mittel je Arm | ff − beste (Name) | ff − dicht | Placebo | Urteil | FLOPs Mischer je Token |", "|---|---|---|---|---|---|---|"]
    for d, v in sorted(B.items()):
        seeds = sorted(set.intersection(*[set(x) for x in v.values()]))
        W = {arm: [x[s]["test"] for s in seeds] for arm, x in v.items()}
        m = {arm: float(np.mean(x)) for arm, x in W.items()}
        rausch = float(np.mean(np.abs(np.subtract(W["dicht"], W["dicht_b"]))))
        best = min(("dicht", "lru", "gru"), key=m.get)
        t2, v2 = fmt([y - x for x, y in zip(W["ff"], W[best])])
        t1, v1 = fmt([y - x for x, y in zip(W["ff"], W["dicht"])])
        u = G.urteil([y - x for x, y in zip(W["ff"], W[best])], rausch, G.EPS_BPC)
        rand = [k for k in v if (erg / "zwischen" / f"bwahl_d{d}_{k}.json").exists() and G.lies(erg / "zwischen" / f"bwahl_d{d}_{k}.json")["am_rand"]]
        if rand:
            u += f" (lr am Rand: {','.join(rand)})"
        md.append(f"| {d} | " + " ".join(f"{k}={x:.4f}" for k, x in m.items()) + f" | {t2} ({best}) | {t1} | {rausch:.4f} | {u} | "
                  + " ".join(f"{k}={v[k][seeds[0]]['flops_mischer_je_token']}" for k in ("ff", "dicht", "gru", "lru")) + " |")
        res["b"].append({"d": d, "mittel": m, "gewinn_vs_beste": v2, "gewinn_vs_dicht": v1, "beste": best, "rauschen": rausch, "urteil": u})
    aus.mkdir(parents=True, exist_ok=True)
    (aus / "tabellen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    G.schreibe(aus / "auswertung.json", res)
    print(f"geschrieben: {aus / 'tabellen.md'}")


if __name__ == "__main__":
    main()
