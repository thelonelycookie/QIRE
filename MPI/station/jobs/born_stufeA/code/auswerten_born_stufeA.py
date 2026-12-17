#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auswertung Job born_stufeA (Born-Sampling Stufe A: Landkarte, Training MLP/Byte-LM, Mischung). Regeln stehen VOR dem Lauf fest (Protokoll v2 §4.12).

    python MPI/station/auswerten_born_stufeA.py <ergebnisse-Ordner> [--aus <ordner>] [--vortest]

Feste Regeln:
  * Differenzen „B − A“ = Gewinn von B gegenüber A, positiv = B besser (Genauigkeit: +; bpc: Vorzeichen gedreht).
  * Äquivalenzgrenze EPS: Landkarte 10 % relativer Fehler; MLP 0,3 Prozentpunkte; Byte-LM 0,02 bpc.
  * Training: Klasse je Paar über die Seed-Paare d_s: besser (alle d_s > EPS und Mittel > 2 x Placebo-Rauschen), schlechter (alle d_s < -EPS), gleichauf (alle |d_s| <= EPS),
    sonst unentschieden. Placebo-Rauschen = Mittel |dicht - dicht_b| über Seeds. Teststärke: n = 7,85 sigma_d^2 / EPS^2 Seeds nötig (sigma_d = Streuung der d_s).
  * Landkarte: Vergleich bei gleichem k UND bei gleichen Gesamtmultiplikationen (Log-Log-Interpolation der Fehlerkurve über f = 2 ... 64), Kosten inkl. Normen und Rotation;
    Auswahlvergleiche (Sortieren) werden in eigener Spalte ausgewiesen. Born "schlägt" X, wenn rms_born < 0,9 rms_X in allen Seeds.
  * Positivkontrolle: RMS der unverzerrten Verfahren (born, optimal, uniform) gleich DKM-Formel (Median-Verhältnis 1 ± 0,10; Median über viele Zellen, R=40 Ziehungen je Zelle); Placebo uniform_b gegen uniform.
  * grau, solange Positivkontrolle oder Placebo oder >= 5 Betriebspunkte oder >= 3 Zeitpunkte fehlen; sonst grün/gelb/rot je Zelle nach den Klassen oben.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

EPS_REL = 0.10
EPS_ACC = 0.003
EPS_BPC = 0.02


def lies(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def loglog(punkte, c):
    """punkte [(kosten, fehler)]; Interpolation in log-log; None außerhalb."""
    pts = sorted(p for p in punkte if p[0] > 0 and p[1] > 0)
    if len(pts) < 2 or c < pts[0][0] or c > pts[-1][0]:
        return None
    for (c0, e0), (c1, e1) in zip(pts, pts[1:]):
        if c0 <= c <= c1:
            t = (math.log(c) - math.log(c0)) / max(math.log(c1) - math.log(c0), 1e-12)
            return math.exp(math.log(e0) + t * (math.log(e1) - math.log(e0)))
    return None


# ================================================================================================ Landkarte
def landkarte(erg: Path, md: list, res: dict):
    dat = []
    for f in sorted((erg / "zwischen").glob("landkarte_s*.json")):
        dat += lies(f)["zellen"]
    if not dat:
        return
    seeds = sorted({z["seed"] for z in dat})
    meth = list(dat[0]["verfahren"])
    md += ["# (a) Landkarte: synthetische Matmul-Reihe", "", f"Seeds {seeds}; {len(dat)} Zellen; Verfahren {meth}", ""]
    # Positivkontrolle / Placebo
    for v in ("born", "optimal", "uniform"):
        r = [z["verfahren"][v]["rms"] / z["verfahren"][v]["rms_theorie"] for z in dat if z["verfahren"][v]["rms_theorie"]]
        res.setdefault("positivkontrolle", {})[v] = float(np.median(r)) if r else None
    pl = [abs(z["verfahren"]["uniform_b"]["rms"] / z["verfahren"]["uniform"]["rms"] - 1) for z in dat if z["verfahren"]["uniform"]["rms"] > 0]
    res["placebo_landkarte"] = float(np.median(pl))
    nz = [z["verfahren"][v]["bias_rel"] / (z["verfahren"][v]["rms"] / math.sqrt(40)) for z in dat for v in ("born", "optimal", "uniform", "born_ohne", "mix25", "mix50") if z["verfahren"][v]["rms"] > 0]
    res["unverzerrtheit_median_in_MC_fehlern"] = float(np.median(nz))
    res["topk_bias_median"] = float(np.median([z["verfahren"]["topk"]["bias_rel"] for z in dat]))
    md += [f"Positivkontrolle (Median RMS/DKM-Theorie): {res['positivkontrolle']} -> {'bestanden' if all(v and abs(v - 1) < 0.10 for v in res['positivkontrolle'].values()) else 'NICHT bestanden'}",
           f"Placebo uniform_b gegen uniform: Median relative Abweichung {res['placebo_landkarte']:.3f} (Rauschniveau der Landkarte)",
           f"Unverzerrtheit: Median |Verzerrung| in Monte-Carlo-Fehlern {res['unverzerrtheit_median_in_MC_fehlern']:.2f} (unverzerrte Verfahren); topk: Median Verzerrung {res['topk_bias_median']:.3f} (relativ zu ||C||)", ""]
    zellen = sorted({(z["alpha"], z["kopplung"], z["dichte"]) for z in dat})
    md += ["## Wer gewinnt wo? (relativer Fehler RMS/||C||, Mittel über Seeds; Gewinner nur unter gleichem k; Kohärenz = n·max p)", "",
           "| alpha | Kopplung | Dichte | Kohärenz A | f=2 beste | f=8 beste | f=32 beste | f=64 beste | Born schlägt uniform (f=8/32/64) | Born schlägt topk (f=8/32/64) | bei gleichen Kosten: born<uniform | born<topk | mix50<topk |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    karte = []
    for (a, kp, d) in zellen:
        zz = [z for z in dat if (z["alpha"], z["kopplung"], z["dichte"]) == (a, kp, d)]
        fs = sorted({z["f"] for z in zz})

        def rms(v, f):
            return [z["verfahren"][v]["rms"] for z in zz if z["f"] == f]

        def best(f):
            m = {v: float(np.mean(rms(v, f))) for v in meth if v != "uniform_b"}
            return min(m, key=m.get)

        def schlaegt(x, y, f):
            return all(a_ < (1 - EPS_REL) * b_ for a_, b_ in zip(rms(x, f), rms(y, f)))
        flags_u = "/".join("J" if schlaegt("born", "uniform", f) else "n" for f in (8, 32, 64) if f in fs)
        flags_t = "/".join("J" if schlaegt("born", "topk", f) else "n" for f in (8, 32, 64) if f in fs)

        def kurve(v):
            return [(float(np.mean([z["verfahren"][v]["mult"] for z in zz if z["f"] == f])), float(np.mean(rms(v, f)))) for f in fs]
        kb, ku, kt, km = kurve("born"), kurve("uniform"), kurve("topk"), kurve("mix50")

        def gleich_kosten(k1, k2):
            ws = []
            for c, e in k2:
                e1 = loglog(k1, c)
                if e1 is not None:
                    ws.append(e1 < (1 - EPS_REL) * e)
            return "-" if not ws else f"{sum(ws)}/{len(ws)}"
        coh = float(np.mean([z["kohaerenz_A"] for z in zz]))
        bf = {f: best(f) for f in (2, 8, 32, 64) if f in fs}
        karte.append({"alpha": a, "kopplung": kp, "dichte": d, "koh": coh, "beste": bf, "born_vs_uniform": flags_u, "born_vs_topk": flags_t,
                      "kosten_born_uniform": gleich_kosten(kb, ku), "kosten_born_topk": gleich_kosten(kb, kt), "kosten_mix_topk": gleich_kosten(km, kt)})
        md.append(f"| {a} | {kp} | {d} | {coh:.1f} | " + " | ".join(bf.get(f, "-") for f in (2, 8, 32, 64)) + f" | {flags_u} | {flags_t} | {gleich_kosten(kb, ku)} | {gleich_kosten(kb, kt)} | {gleich_kosten(km, kt)} |")
    res["karte"] = karte
    md += ["", "„J/n“: Born schlägt (Fehler < 0,9 x) in allen Seeds. „x/y“: an x von y Kostenpunkten schlägt das erste das zweite bei gleichen Gesamtmultiplikationen (inkl. Normen).", ""]
    # Kosten Auswahl
    z0 = [z for z in dat if z["f"] == 32][:1]
    if z0:
        md += ["Beispiel Kosten (f=32, erste Zelle): " + "; ".join(f"{v}: {z0[0]['verfahren'][v]['mult']:.0f} Mult., {z0[0]['verfahren'][v]['auswahl']:.0f} Vergleiche" for v in ("born", "optimal", "uniform", "topk", "mix50", "born+H")), ""]


# ================================================================================================ Training
def lade_training(erg: Path, art: str):
    ordner = erg / "zwischen" / art
    L = {}
    for p in sorted(ordner.glob("lauf_*.json")):
        r = lies(p)
        s = r["spec"]
        if "divergiert" in r and not r["zeit"]:
            continue
        L.setdefault((s["daten"], s["regime"]), {}).setdefault(s["arm_name"], {})[s["seed"]] = r
    tune = {}
    for p in sorted(ordner.glob("tune_*.json")):
        r = lies(p)
        s = r["spec"]
        tune[(s["daten"], s["regime"], s["arm_name"])] = r
    return L, tune


def wert(r, art, zeit=None):
    zs = r["zeit"]
    if not zs:
        return None
    t = zeit or str(max(map(int, zs)))
    if t not in zs:
        return None
    return zs[t]["test"] if art == "mlp" else -zs[t]["test_bpc"]


def training(erg: Path, art: str, md: list, res: dict):
    L, tune = lade_training(erg, art)
    if not L:
        return
    eps = EPS_ACC if art == "mlp" else EPS_BPC
    einheit = "Genauigkeit" if art == "mlp" else "−bpc (höher = besser)"
    titel = "MLP auf MNIST/Fashion" if art == "mlp" else "Byte-LM (UD_German-GSD)"
    md += [f"# (b) Training: {titel}", "", f"Maß: {einheit}; EPS {eps}; Teststärke und Klassen nach den festen Regeln im Kopf des Skripts.", ""]
    rand = [t["am_rand"] for t in tune.values()]
    res.setdefault(art, {})["tuning_am_rand_anteil"] = float(np.mean(rand)) if rand else None
    md += [f"Lernratensuche: {len(rand)} Arme/Zellen, davon am Gitterrand (nach max. 2 Verlängerungen je Seite): {sum(rand)} ({100 * np.mean(rand) if rand else 0:.0f} %) -> bei Rand: Urteil dieser Zelle mit Warnung.", ""]
    res[art]["zellen"] = {}
    for zelle, arme in sorted(L.items()):
        name = "/".join(zelle)
        seeds = sorted({s for a in arme.values() for s in a})
        md += [f"## {name} (Seeds {seeds})", ""]
        # Zeitreihe, Sättigung, Placebo
        dr = arme.get("dicht", {})
        zeiten = sorted({int(t) for r in dr.values() for t in r["zeit"]})
        md += ["| Zeitpunkt (Schritte) | dicht | dicht_b (Placebo) |", "|---|---|---|"]
        for t in zeiten:
            a = [wert(r, art, str(t)) for r in dr.values()]
            b = [wert(r, art, str(t)) for r in arme.get("dicht_b", {}).values()]
            md.append(f"| {t} | {np.mean([x for x in a if x is not None]):.4f} | {np.mean([x for x in b if x is not None]) if b else float('nan'):.4f} |")
        sat = None
        if len(zeiten) >= 2:
            a1 = np.mean([wert(r, art, str(zeiten[-1])) for r in dr.values()])
            a0 = np.mean([wert(r, art, str(zeiten[-2])) for r in dr.values()])
            sat = float(a1 - a0)
        plac = [abs(wert(dr[s], art) - wert(arme["dicht_b"][s], art)) for s in seeds if s in dr and s in arme.get("dicht_b", {})]
        rausch = float(np.mean(plac)) if plac else None
        md += ["", f"Sättigung dicht (letzter minus vorletzter Zeitpunkt): {sat if sat is None else round(sat, 4)} ({'gesättigt' if sat is not None and abs(sat) < eps else 'NICHT gesättigt -> Urteil grau für Aussagen über das Ende'}). "
                  f"Placebo-Rauschen |dicht − dicht_b|: {rausch if rausch is None else round(rausch, 4)}", ""]
        kz = {}
        for n, a in arme.items():
            if n.startswith("dicht"):
                continue
            r0 = next(iter(a.values()))
            kz[n] = r0["kosten_schritt"]
        kd = next(iter(dr.values()))["kosten_schritt"] if dr else None
        md += ["| Budget 1/F | Arm | Schritt-Kosten rel. dicht (inkl. Auswahl) | Wert (Mittel) | Streuung | gegen klein@F (Gewinn, Seed-Paare) | Klasse vs klein | gegen dicht | Zeitpunkte ok |", "|---|---|---|---|---|---|---|---|---|"]
        zeilen = []
        for f in sorted({int(n.split("@")[1]) for n in arme if "@" in n}):
            kl = arme.get(f"klein@{f}", {})
            for n in sorted(a for a in arme if a.endswith(f"@{f}") and not a.startswith("klein")):
                w = {s: wert(r, art) for s, r in arme[n].items()}
                ds = [w[s] - wert(kl[s], art) for s in w if s in kl and w[s] is not None and wert(kl[s], art) is not None]
                dd = [w[s] - wert(dr[s], art) for s in w if s in dr and w[s] is not None]
                if not ds:
                    continue
                kl_ = ("besser" if min(ds) > eps and np.mean(ds) > 2 * (rausch or 0) else "schlechter" if max(ds) < -eps else "gleichauf" if max(abs(x) for x in ds) <= eps else "unentschieden")
                kost = arme[n][next(iter(arme[n]))]["kosten_schritt"]
                rel = (kost["mult"] + kost["auswahl"]) / (kd["mult"] + kd["auswahl"]) if kd else float("nan")
                zok = all(len(r["zeit"]) >= 3 for r in arme[n].values())
                sd = float(np.std(ds, ddof=1)) if len(ds) > 1 else float("nan")
                n_noetig = 7.85 * sd ** 2 / eps ** 2 if len(ds) > 1 else float("nan")
                zeilen.append({"f": f, "arm": n, "kosten_rel": rel, "wert": float(np.mean([x for x in w.values() if x is not None])), "gewinn_vs_klein": float(np.mean(ds)), "ds": ds,
                               "klasse_klein": kl_, "gewinn_vs_dicht": float(np.mean(dd)) if dd else None, "zeitpunkte_ok": zok, "n_noetig": n_noetig})
                md.append(f"| 1/{f} | {n.split('@')[0]} | {rel:.2f} | {np.mean([x for x in w.values() if x is not None]):.4f} | {np.std([x for x in w.values() if x is not None]):.4f} | {np.mean(ds):+.4f} "
                          f"[{', '.join(f'{x:+.3f}' for x in ds)}] | {kl_} | {np.mean(dd) if dd else float('nan'):+.4f} | {zok} |")
        md.append("")
        # Zusammenfassung: gewinnt irgendein genäherter Arm gegen klein@F? Unterschied nach Variante und Verfahren
        gew = [z for z in zeilen if z["klasse_klein"] == "besser"]
        md += [f"Zusammenfassung {name}: {len(gew)} von {len(zeilen)} Arm/Budget-Paaren schlagen das dichte Netz gleicher Kosten (klein@F) nach Regel; "
               f"davon Verfahren: {sorted({z['arm'].split('_')[0] for z in gew})}, Budgets: {sorted({z['f'] for z in gew})}", ""]
        for v in ("born", "optimal", "uniform", "topk", "mix"):
            for var in ("fwd", "bwd", "fwdbwd"):
                zz = [z for z in zeilen if z["arm"] == f"{v}_{var}@{z['f']}"]
                if zz:
                    md.append(f"- {v}_{var}: Gewinn gegen klein@F je Budget " + ", ".join(f"1/{z['f']}: {z['gewinn_vs_klein']:+.3f}" for z in sorted(zz, key=lambda z: z["f"])))
        md.append("")
        res[art]["zellen"][name] = {"saettigung": sat, "placebo_rauschen": rausch, "zeilen": zeilen}


def checkliste(erg: Path, res: dict, md: list):
    c = {"positivkontrolle_dkm": all(v and abs(v - 1) < 0.10 for v in res.get("positivkontrolle", {}).values()) if res.get("positivkontrolle") else None,
         "placebo_landkarte_klein": res.get("placebo_landkarte", 1) < 0.1,
         "unverzerrt": (res.get("unverzerrtheit_median_in_MC_fehlern", 99) < 3.0)}
    for art in ("mlp", "lm"):
        if art in res and res[art].get("zellen"):
            z = res[art]["zellen"]
            c[f"{art}_placebo_vorhanden"] = all(v["placebo_rauschen"] is not None for v in z.values())
            c[f"{art}_gesaettigt"] = all(v["saettigung"] is not None and abs(v["saettigung"]) < (EPS_ACC if art == "mlp" else EPS_BPC) for v in z.values())
            c[f"{art}_zeitpunkte_ge3"] = all(zz["zeitpunkte_ok"] for v in z.values() for zz in v["zeilen"])
            c[f"{art}_betriebspunkte_ge5"] = all(len({zz["f"] for zz in v["zeilen"]}) >= 5 for v in z.values())
    res["checkliste"] = c
    md += ["# Checkliste Protokoll v2 §4 (automatischer Teil)", "", *(f"- {k}: {v}" for k, v in c.items()), "",
           "Urteil: Ist ein Punkt „False/None“, gilt für die betreffende Aussage **grau**. Sonst je Zelle: Klasse „besser“ gegen klein@F und gegen die besten Kontrollen (topk, uniform, optimal) = grün; "
           "„gleichauf“ in allen Heimatzellen (flach, dicht, große Budgets bis 1/8) = gelb; „schlechter“ bei bestandener Checkliste auch in den Heimatzellen = rot (Stufe B nicht freigeben).", ""]


def auswerten(erg: Path, aus: Path | None = None):
    if (erg / "ergebnisse").is_dir() and not (erg / "zwischen").exists():      # zurückgeholter Job-Ordner: Daten liegen in ergebnisse/
        erg = erg / "ergebnisse"
    aus = aus or (erg / "auswertung")
    aus.mkdir(parents=True, exist_ok=True)
    md, res = ["# Auswertung born_stufeA (Protokoll v2, Stufe A, Heimatregime)", ""], {"eps": {"rel": EPS_REL, "acc": EPS_ACC, "bpc": EPS_BPC}}
    landkarte(erg, md, res)
    for art in ("mlp", "lm"):
        training(erg, art, md, res)
    checkliste(erg, res, md)
    (aus / "tabellen.md").write_text("\n".join(md), encoding="utf-8")
    (aus / "auswertung.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Auswertung geschrieben: {aus}/tabellen.md ({len(md)} Zeilen)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ergebnisse")
    ap.add_argument("--aus", default=None)
    ap.add_argument("--vortest", action="store_true")
    a = ap.parse_args()
    auswerten(Path(a.ergebnisse), Path(a.aus) if a.aus else None)


if __name__ == "__main__":
    sys.exit(main())
