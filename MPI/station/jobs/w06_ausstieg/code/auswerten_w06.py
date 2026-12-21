#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auswertung Job w06_ausstieg. Regeln stehen vor dem Lauf fest.

    python MPI/station/auswerten_w06.py <ergebnisse-Ordner> [--aus <ordner>]

Je Größe und Ersparnis: Gewinn von sp2 gegenüber max p und gegenüber dem besten bekannten Kriterium (maxp, entropie, maxp_T, entropie_T), gepaart je Seed
(positiv = sp2 hat kleineres bpc), Bootstrap-95-%-KI, Grenze 0,010 bpc. Placebo-Rauschen = Mittel |maxp(kask) - maxp(kask_b)|.
Positivkontrolle: Orakel schlägt max p UND max p schlägt Zufall (je Mittel > 2 x Rauschen) bei 30 %. Sonst Urteil grau.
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
    d_ = {}
    for f in sorted((erg / "zwischen").glob("*.json")):
        r = G.lies(f)
        sp = r["spec"]
        d_.setdefault(sp["d"], {}).setdefault(sp["netz"], {})[sp["seed"]] = r
    md = ["# W06: Born-Sicherheit Σp² als Ausstiegskriterium (Erkundung, kein Befund)", ""]
    res = {}
    for d, netze in sorted(d_.items()):
        seeds = sorted(set.intersection(*[set(v) for v in netze.values()]))
        K = netze["kask"]
        md += [f"## d = {d}, Seeds {seeds}", "", "Volle Tiefe (Test-bpc): " + ", ".join(
            f"{n} {np.mean([netze[n][s]['bpc_test'] for s in seeds]):.4f} (lr {netze[n][seeds[0]]['lr']:.2g}{', RAND' if netze[n][seeds[0]]['am_rand'] else ''})" for n in netze),
            "", "| Ersparnis | " + " | ".join(("maxp", "sp2", "entropie", "z2", "zufall", "orakel", "maxp_T", "sp2_T", "entropie_T", "klein (interp.)"))
            + " | sp2 − maxp: Gewinn [KI] | sp2 − beste bekannte | Placebo | Urteil |", "|" + "---|" * 15]
        res[d] = {"seeds": seeds, "punkte": {}}
        for s in ("10", "20", "30", "40", "50"):
            W = {}
            for c in ("maxp", "sp2", "entropie", "z2", "zufall", "orakel", "maxp_T", "sp2_T", "entropie_T"):
                W[c] = [K[x]["kriterien"][c][s] for x in seeds]
            kl = []
            for x in seeds:
                pk = sorted((netze[n][x]["flops_anteil_voll4"], netze[n][x]["bpc_test"]) for n in ("klein2", "klein3", "voll4"))
                an = 1 - int(s) / 100
                xs, ys = zip(*pk)
                kl.append(float(np.interp(an, xs, ys)) if xs[0] - 1e-9 <= an <= xs[-1] + 1e-9 else None)
            W["klein"] = kl
            fehlt = [c for c, v in W.items() if any(x is None for x in v)]
            W = {c: v for c, v in W.items() if c not in fehlt}
            mit = {c: float(np.mean(v)) for c, v in W.items()}
            rausch = float(np.mean([abs(K[x]["kriterien"]["maxp"][s] - netze["kask_b"][x]["kriterien"]["maxp"][s]) for x in seeds
                                    if K[x]["kriterien"]["maxp"][s] is not None and netze["kask_b"][x]["kriterien"]["maxp"][s] is not None] or [np.nan]))
            zeile = [f"{s} %"] + [f"{mit[c]:.4f}" if c in mit else "–" for c in ("maxp", "sp2", "entropie", "z2", "zufall", "orakel", "maxp_T", "sp2_T", "entropie_T", "klein")]
            if "sp2" not in mit or "maxp" not in mit:
                md.append("| " + " | ".join(zeile + ["–", "–", "–", "grau (außerhalb der Kurve)"]) + " |")
                continue
            d1 = [m - b for m, b in zip(W["maxp"], W["sp2"])]
            bekannte = [c for c in ("maxp", "entropie", "maxp_T", "entropie_T") if c in mit]
            best = min(bekannte, key=mit.get)
            d2 = [m - b for m, b in zip(W[best], W["sp2"])]
            pk_ok = "orakel" in mit and "zufall" in mit and mit["maxp"] - mit["orakel"] > 2 * rausch and mit["zufall"] - mit["maxp"] > 2 * rausch
            u = G.urteil(d2, rausch, G.EPS_BPC)
            if not pk_ok:
                u = "grau (Positivkontrolle nicht bestanden)" if s == "30" else u + " (Positivkontrolle hier nicht klar)"
            m1, l1, h1 = G.bootstrap_ki(d1)
            m2, l2, h2 = G.bootstrap_ki(d2)
            md.append("| " + " | ".join(zeile + [f"{m1:+.4f} [{l1:+.4f}; {h1:+.4f}]", f"{m2:+.4f} [{l2:+.4f}; {h2:+.4f}] ({best})", f"{rausch:.4f}", u]) + " |")
            res[d]["punkte"][s] = {"mittel": mit, "gewinn_vs_maxp": [m1, l1, h1], "gewinn_vs_beste": [m2, l2, h2], "beste": best, "rauschen": rausch, "urteil": u, "positivkontrolle": bool(pk_ok)}
        md += ["", f"Zusatzoperationen je Prüfung (V = 256): {K[seeds[0]]['kriterium_ops']}", ""]
    aus.mkdir(parents=True, exist_ok=True)
    (aus / "tabellen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    G.schreibe(aus / "auswertung.json", {str(k): v for k, v in res.items()})
    print(f"geschrieben: {aus / 'tabellen.md'}")


if __name__ == "__main__":
    main()
