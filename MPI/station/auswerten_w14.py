#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auswertung Job w14_ausduennen. Regeln stehen vor dem Lauf fest.

    python MPI/station/auswerten_w14.py <ergebnisse-Ordner> [--aus <ordner>]

Je Aufgabe, Stufe und Phase (ohne/mit Nachtraining): Gewinn von a2_w2 gegenüber der BESTEN bekannten Methode (bester Mittelwert aller Arme außer a2_w2 und Placebo;
bei „mit“ inkl. klein_neu), gepaart je Seed, Bootstrap-95-%-KI. Positiv = a2_w2 besser. Grenze 0,5 pp (MLP) bzw. 0,010 bpc (LM). Placebo-Rauschen = Mittel |taylor - taylor_placebo|.
grün: KI-Untergrenze > Grenze und Mittel > 2 x Rauschen; rot: KI-Obergrenze < -Grenze; gelb: KI ganz innerhalb; sonst unentschieden.
Gesamturteil grau, wenn die Positivkontrolle (Recall a2_w2 und taylor >= 0,99) nicht besteht oder die Lernrate am Rand liegt (wird je Zelle markiert).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HIER = Path(__file__).resolve().parent
sys.path[:0] = [str(HIER), str(HIER / "quellen")]
import station_gemeinsam as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ergebnisse")
    ap.add_argument("--aus", default=None)
    a = ap.parse_args()
    erg = Path(a.ergebnisse)
    aus = Path(a.aus) if a.aus else erg / "auswertung"
    basis, stufen = {}, {}
    for f in sorted((erg / "zwischen").glob("*.json")):
        r = G.lies(f)
        sp = r["spec"]
        if "arm" in sp:
            stufen.setdefault((sp["aufgabe"], sp["stufe"]), {}).setdefault(sp["arm"], {})[sp["seed"]] = r
        else:
            basis.setdefault(sp["aufgabe"], {})[sp["seed"]] = r
    md = ["# W14: Ausdünnen nach a²·‖w_aus‖² (Erkundung, kein Befund)", ""]
    res = {"zellen": [], "positivkontrolle": {}}
    for auf, d in basis.items():
        rec = {k: float(np.mean([r["positivkontrolle"]["recall"][k] for r in d.values()])) for k in next(iter(d.values()))["positivkontrolle"]["recall"]}
        res["positivkontrolle"][auf] = {"recall": rec, "bestanden": rec["a2_w2"] >= 0.99 and rec["taylor"] >= 0.99}
        md += [f"- {auf}: volles Netz Test {np.mean([r['test'] for r in d.values()]):.4f}; Basis-lr {next(iter(d.values()))['lr']:.2g}"
               f"{' (RAND!)' if any(r['am_rand'] for r in d.values()) else ''}; Positivkontrolle Recall "
               + ", ".join(f"{k} {v:.2f}" for k, v in rec.items()) + (" -> bestanden" if res["positivkontrolle"][auf]["bestanden"] else " -> NICHT bestanden")]
    for phase in ("ohne", "mit"):
        md += ["", f"## {phase} Nachtraining (MLP: Genauigkeit, LM: bpc; Mittel über Seeds)", "",
               "| Aufgabe | Stufe | a2_w2 | beste andere (Name) | Gewinn [95 %-KI] | Placebo-Rauschen | Urteil | alle Arme | FLOPs |", "|---|---|---|---|---|---|---|---|---|"]
        for (auf, st), d in sorted(stufen.items()):
            lm = auf.startswith("lm")
            vz = -1 if lm else 1                                     # positiv = besser
            eps = G.EPS_BPC if lm else G.EPS_ACC
            werte = {arm: {s: r[phase]["test"] for s, r in v.items() if phase in r} for arm, v in d.items()}
            werte = {k: v for k, v in werte.items() if v}
            seeds = sorted(set.intersection(*[set(v) for v in werte.values()]))
            mittel = {k: float(np.mean([v[s] for s in seeds])) for k, v in werte.items()}
            andere = [k for k in mittel if k not in ("a2_w2", "taylor_placebo")]
            best = max(andere, key=lambda k: vz * mittel[k])
            diff = [vz * (werte["a2_w2"][s] - werte[best][s]) for s in seeds]
            rausch = float(np.mean([abs(werte["taylor"][s] - werte["taylor_placebo"][s]) for s in seeds]))
            u = G.urteil(diff, rausch, eps)
            m, lo, hi = G.bootstrap_ki(diff)
            rand = [k for k in werte if phase == "mit" and any(r["mit"]["am_rand"] for r in d[k].values())]
            if rand:
                u += f" (lr am Rand: {','.join(rand)})"
            flops = d["a2_w2"][seeds[0]]["flops"]
            md.append(f"| {auf} | {st:.3f} | {mittel['a2_w2']:.4f} | {mittel[best]:.4f} ({best}) | {m:+.4f} [{lo:+.4f}; {hi:+.4f}] | {rausch:.4f} | {u} | "
                      + " ".join(f"{k}={v:.4f}" for k, v in mittel.items()) + f" | {flops} |")
            res["zellen"].append({"aufgabe": auf, "stufe": st, "phase": phase, "mittel": mittel, "beste_andere": best, "gewinn": m, "ki": [lo, hi], "rauschen": rausch, "urteil": u, "seeds": seeds})
    pk = all(v["bestanden"] for v in res["positivkontrolle"].values())
    for phase in ("ohne", "mit"):
        z = [c for c in res["zellen"] if c["phase"] == phase]
        md += ["", f"Zählung {phase}: " + ", ".join(f"{u} {sum(c['urteil'].startswith(u) for c in z)}" for u in ("grün", "gelb", "rot", "unentschieden", "grau")) + f" von {len(z)} Zellen"]
    md += ["", "Positivkontrolle " + ("bestanden." if pk else "NICHT bestanden -> Gesamturteil grau.")]
    aus.mkdir(parents=True, exist_ok=True)
    (aus / "tabellen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    G.schreibe(aus / "auswertung.json", res)
    print(f"geschrieben: {aus / 'tabellen.md'}")


if __name__ == "__main__":
    main()
