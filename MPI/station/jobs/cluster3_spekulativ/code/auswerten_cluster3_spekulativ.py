#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auswertung Job cluster3_spekulativ (spekulatives Dekodieren LLäMmlein-1B mit Entwurf 120M fp16/rotiert 2-4 Bit, Frühausstieg am 1B). Regeln stehen VOR dem Lauf fest.

    python MPI/station/auswerten_cluster3_spekulativ.py <ergebnisse-Ordner> [--aus <ordner>] [--vortest]

Feste Regeln:
  * Hauptmaß: Tokens pro Runde (exakte Simulation für gieriges Dekodieren) und daraus erwartete Beschleunigung = Tokens/Runde / (gamma c + 1) (Leviathan 2023, exakte Rundenstatistik).
    c_Zeit = gemessene Entwurfszeit je Token / gemessene Zielzeit je Token (beide Thread-Zahlen getrennt); c_Bytes = Bytes Entwurf / Bytes Ziel (fp16), Annahme: Speicherbandbreite begrenzt.
  * „Gemessen“ sind nur die echten Läufe (Token/s, Annahmerate, Identität der Ausgabe). Das Bytemodell ist eine Rechnung (es gibt keine Low-Bit-Kerne in diesem Aufbau).
  * Qualität exakt erhalten: Ausgabe der spekulativen Läufe == Ausgabe ohne Spekulation (gleiche Thread-Zahl). Abweichungen werden mit dem Top1-Top2-Abstand (< 0,01 Logits = Rundungsrauschen) erklärt.
  * Vergleiche zwischen Entwürfen: seedgepaarte Differenz der Tokens/Runde (gamma = 4) und der Übereinstimmung; „besser“ wenn alle Seed-Differenzen > EPS (0,02 Tokens/Runde) und
    Mittel > 2 x Placebo-Rauschen (|GPTQ+H4 − PLAC_GPTQ+H4|); „schlechter“ analog; „gleichauf“ wenn alle |d| <= EPS.
  * grau, wenn Positivkontrolle (fp16-Entwurf schlägt die Basis im Zeit- und im Bytemodell), Placebo, >= 5 gamma, 3 Seeds oder die Identitätsprüfung fehlen.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EPS = 0.02
GAMMAS_T = ("2", "4", "8")


def lies(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def lade(erg: Path):
    z = erg / "zwischen"
    basis = {int(p.stem.split("_s")[1]): lies(p) for p in sorted(z.glob("basis_s*.json"))}
    arme = {}
    for p in sorted(z.glob("arm_*_s*.json")):
        r = lies(p)
        arme.setdefault(r["name"], {})[r["seed"]] = r
    frueh = {int(p.stem.split("_s")[1]): lies(p) for p in sorted(z.glob("frueh_s*.json"))}
    return basis, arme, frueh


def m(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else float("nan")


def auswerten(erg: Path, aus: Path | None = None):
    if (erg / "ergebnisse").is_dir() and not (erg / "zwischen").exists():      # zurückgeholter Job-Ordner: Daten liegen in ergebnisse/
        erg = erg / "ergebnisse"
    aus = aus or (erg / "auswertung")
    aus.mkdir(parents=True, exist_ok=True)
    basis, arme, frueh = lade(erg)
    seeds = sorted(basis)
    md = ["# Auswertung cluster3_spekulativ (Protokoll v2, Stufe B)", "", f"Seeds {seeds}; Entwürfe {list(arme)}", ""]
    res = {"eps": EPS, "arme": {}, "checkliste": {}}
    ths = sorted({int(t) for b in basis.values() for t in b["tps_basis"]})
    md += ["## 1B ohne Spekulation (Token/s, gierig, KV-Cache, CPU fp32)", "", "| Threads | Token/s (Mittel über Seeds) | je Seed |", "|---|---|---|"]
    for t in ths:
        v = [b["tps_basis"][str(t)] for b in basis.values()]
        md.append(f"| {t} | {m(v):.2f} | {', '.join(f'{x:.2f}' for x in v)} |")
    md.append("")
    tps0 = {t: m([b["tps_basis"][str(t)] for b in basis.values()]) for t in ths}
    # ---- Annahme (exakte Simulation)
    md += ["## Annahme je Entwurf (Mittel über Seeds; exakte Simulation auf der 1B-Fortsetzung, gierig)", "",
           "| Entwurf | MB | c_Bytes | α_Text gierig | α_Text sample (Σmin(p,q)) | Übereinst. Fortsetzung | Tok/Runde γ=2 | γ=4 | γ=8 | Annahmerate γ=4 | Speedup Bytemodell γ=2/4/8 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, a in arme.items():
        s = [a[k] for k in seeds if k in a]
        if "sim" not in s[0]:
            md.append(f"| {n} | - | - | - | - | - | (n-Gramm: nur Zeitläufe) | | | | |")
            continue
        tpr = {g: m([r["sim"][g]["tokens_pro_runde"] for r in s]) for g in ("1", "2", "3", "4", "6", "8")}
        ar4 = m([r["sim"]["4"]["annahmerate"] for r in s])
        cb = m([r["c_bytes"] for r in s])
        sp = {g: tpr[g] / (int(g) * cb + 1) for g in ("2", "4", "8")}
        res["arme"][n] = {"c_bytes": cb, "mb": m([r["bytes"] for r in s]) / 1e6, "alpha_text_greedy": m([r["alpha_text_greedy"] for r in s]), "alpha_text_sample": m([r["alpha_text_sample"] for r in s]),
                          "agree": m([r["agree_anteil"] for r in s]), "tokens_pro_runde": tpr, "annahmerate4": ar4, "speedup_bytes": sp,
                          "tpr4_seeds": [r["sim"]["4"]["tokens_pro_runde"] for r in s]}
        md.append(f"| {n} | {m([r['bytes'] for r in s]) / 1e6:.0f} | {cb:.3f} | {res['arme'][n]['alpha_text_greedy']:.3f} | {res['arme'][n]['alpha_text_sample']:.3f} | {res['arme'][n]['agree']:.3f} | "
                  f"{tpr['2']:.2f} | {tpr['4']:.2f} | {tpr['8']:.2f} | {ar4:.3f} | {sp['2']:.2f} / {sp['4']:.2f} / {sp['8']:.2f} |")
    md.append("")
    # ---- gemessene Zeiten und Zeitmodell
    md += ["## Echte spekulative Läufe: gemessene Token/s gegen Zeitmodell", "", "| Entwurf | Threads | γ | gemessen Token/s | Speedup gemessen | Annahmerate gemessen | Tok/Runde gemessen | c_Zeit | erwartet Speedup (Zeitmodell, exakte Tok/Runde) | identisch mit Basis |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    ident_ges = erklaert = ident_von = 0
    gemessen = {}
    for n, a in arme.items():
        s = [a[k] for k in seeds if k in a]
        if "zeit" not in s[0]:
            continue
        for key in sorted(s[0]["zeit"], key=lambda k: (int(k.split("|")[0]), int(k.split("|")[1]))):
            th, g = key.split("|")
            z = [r["zeit"][key] for r in s if "zeit" in r and key in r["zeit"]]
            tps = m([x["tps"] for x in z])
            c_zeit = m([x["t_entwurf_je_token"] for x in z]) / (1.0 / tps0[int(th)])
            if n != "ngram":                               # simulierte Quantisierung: gleiche Rechnung wie fp16 -> c aus dem fp16-Lauf (robuster)
                f16 = arme.get("fp16", {})
                zz = [r["zeit"][f"{th}|{k2}"]["t_entwurf_je_token"] for r in f16.values() for k2 in ZEIT_G if f"{th}|{k2}" in r.get("zeit", {})]
                if zz:
                    c_zeit = m(zz) / (1.0 / tps0[int(th)])
            tpr = res["arme"].get(n, {}).get("tokens_pro_runde", {}).get(g) if n in res["arme"] else None
            tpr_m = m([x["tokens_pro_runde"] for x in z])
            erw = (tpr or tpr_m) / (int(g) * c_zeit + 1)
            sp_m = tps / tps0[int(th)]
            ident = sum(x["identisch"] for x in z)
            von = sum(x["von"] for x in z)
            ident_ges += ident
            ident_von += von
            erklaert += sum(x["numerisch_erklaert"] for x in z)
            gemessen[f"{n}|{th}|{g}"] = {"tps": tps, "speedup": sp_m, "erwartet": erw, "c_zeit": c_zeit, "identisch": ident, "von": von}
            md.append(f"| {n} | {th} | {g} | {tps:.2f} | {sp_m:.2f} | {m([x['annahmerate'] for x in z]):.2f} | {tpr_m:.2f} | {c_zeit:.3f} | {erw:.2f} | {ident}/{von} |")
    md += ["", f"Identitätsprüfung (Ausgabe == Ausgabe ohne Spekulation, gleiche Thread-Zahl): {ident_ges}/{ident_von} identisch; Abweichungen {ident_von - ident_ges}, davon mit Top1-Top2-Abstand < 0,01 erklärt: {erklaert}.", "",
           "Hinweis: Quantisierte Entwürfe sind hier als Werte nachgebildet (fp32-Rechnung); ihre gemessene Zeit entspricht der des fp16-Entwurfs. Ein Zeitvorteil niedriger Bits wäre nur im Bytemodell (Tabelle oben) zu sehen.", ""]
    res["gemessen"] = gemessen
    res["identitaet"] = {"identisch": ident_ges, "von": ident_von, "erklaert": erklaert}
    # ---- Vergleiche zwischen Entwürfen
    md += ["## Vergleich der Entwürfe (Tokens/Runde bei γ=4, seedgepaart; Differenz = A − B, positiv = A mehr)", "", "| A | B | Differenz je Seed | Mittel | Klasse |", "|---|---|---|---|---|"]
    plac = None
    if "GPTQ+H4" in res["arme"] and "PLAC_GPTQ+H4" in res["arme"]:
        plac = float(np.mean(np.abs(np.array(res["arme"]["GPTQ+H4"]["tpr4_seeds"]) - np.array(res["arme"]["PLAC_GPTQ+H4"]["tpr4_seeds"]))))
    res["placebo_tpr4"] = plac
    paare = [("GPTQ+H4", "GPTQ4"), ("RTN+H4", "RTN4"), ("GPTQ+H3", "GPTQ3"), ("GPTQ+H4", "RTN+H4"), ("GPTQ+H4", "fp16"), ("GPTQ+H3", "GPTQ+H4"), ("GPTQ+H2", "GPTQ+H3"), ("GPTQ+H3", "fp16")]
    res["vergleiche"] = []
    for A, B in paare:
        if A in res["arme"] and B in res["arme"] and len(res["arme"][A]["tpr4_seeds"]) == len(res["arme"][B]["tpr4_seeds"]):
            d = np.array(res["arme"][A]["tpr4_seeds"]) - np.array(res["arme"][B]["tpr4_seeds"])
            kl = ("besser" if d.min() > EPS and d.mean() > 2 * (plac or 0) else "schlechter" if d.max() < -EPS and abs(d.mean()) > 2 * (plac or 0) else "gleichauf" if np.abs(d).max() <= EPS else "unentschieden")
            res["vergleiche"].append({"A": A, "B": B, "d": d.tolist(), "klasse": kl})
            md.append(f"| {A} | {B} | {', '.join(f'{x:+.3f}' for x in d)} | {d.mean():+.3f} | {kl} |")
    md += ["", f"Placebo-Rauschen (|GPTQ+H4 − PLAC_GPTQ+H4|, Tokens/Runde): {plac}", ""]
    # ---- Frühausstieg
    if frueh:
        md += ["# Frühausstieg am 1B (Logit-Lens ohne Training, Teacher-Forcing auf Wikipedia)", ""]
        f0 = next(iter(frueh.values()))
        md += [f"Lagen {f0['lagen_gesamt']}, FLOPs je Lage {f0['flops_lage'] / 1e6:.0f} M, Kopf {f0['flops_kopf'] / 1e6:.0f} M, voll {f0['flops_voll'] / 1e9:.2f} G je Token; NLL des vollen Modells {m([f['nll_final'] for f in frueh.values()]):.3f}", "",
               "| Lage l | Übereinst. mit Endausgabe | NLL (Lens) | Kosten rel. (l Lagen + Kopf) |", "|---|---|---|---|"]
        for l in f0["pro_lage"]:
            md.append(f"| {l} | {m([f['pro_lage'][l]['uebereinstimmung_final'] for f in frueh.values()]):.3f} | {m([f['pro_lage'][l]['nll'] for f in frueh.values()]):.3f} | {f0['pro_lage'][l]['kosten_rel']:.2f} |")
        md += ["", "| Sicherheit | Schwelle (Seed 1) | Anteil früh | mittlere Lagen | Übereinst. | NLL | Kosten rel. (Köpfe mitgezählt) | Zufallsausstieg: Übereinst. | Zufall NLL |", "|---|---|---|---|---|---|---|---|---|"]
        pol = {}
        for i in range(len(f0["ausstieg"])):
            e = [f["ausstieg"][i] for f in frueh.values()]
            pol[(e[0]["sicherheit"], i)] = {k: m([x[k] for x in e]) for k in ("anteil_frueh", "mittlere_lagen", "uebereinstimmung_final", "nll", "kosten_rel", "zufall_uebereinstimmung", "zufall_nll")}
            q = pol[(e[0]["sicherheit"], i)]
            md.append(f"| {e[0]['sicherheit']} | {e[0]['tau']:.4g} | {q['anteil_frueh']:.2f} | {q['mittlere_lagen']:.1f} | {q['uebereinstimmung_final']:.3f} | {q['nll']:.3f} | {q['kosten_rel']:.2f} | {q['zufall_uebereinstimmung']:.3f} | {q['zufall_nll']:.3f} |")
        res["frueh"] = {f"{k[0]}|{k[1]}": v for k, v in pol.items()}
        md += ["", "Kontrolle: Der Zufallsausstieg hat dieselbe Lagenverteilung ohne Information der Sicherheit; trägt die Sicherheit Information, ist ihre Übereinstimmung deutlich höher. "
                   "Frühausstieg ohne trainierte Köpfe ist nicht qualitätserhaltend (NLL steigt); selbst-spekulativ bleibt die Ausgabe exakt (Prüfung durch das volle Modell).", "",
               "## Selbst-spekulativ (Entwurf = erste l Lagen + Kopf, Prüfung = ganzes Modell; erwartet, nicht gemessen)", "", "| l | c_FLOPs | Übereinst. | Tok/Runde γ=2 | γ=4 | γ=6 | Speedup FLOP-Modell γ=2 | γ=4 | γ=6 |", "|---|---|---|---|---|---|---|---|---|"]
        for l in f0["selbstspek"]:
            ss = [f["selbstspek"][l] for f in frueh.values()]
            c = ss[0]["c_flops"]
            tp = {g: m([x["gamma"][g]["tokens_pro_runde"] for x in ss]) for g in ("2", "4", "6")}
            sp = {g: m([x["gamma"][g]["speedup_flops"] for x in ss]) for g in ("2", "4", "6")}
            md.append(f"| {l} | {c:.2f} | {m([x['agree'] for x in ss]):.3f} | {tp['2']:.2f} | {tp['4']:.2f} | {tp['6']:.2f} | {sp['2']:.2f} | {sp['4']:.2f} | {sp['6']:.2f} |")
            res.setdefault("selbstspek", {})[l] = {"c": c, "tpr": tp, "speedup": sp}
        md.append("")
    # ---- Checkliste
    fp = res["arme"].get("fp16")
    c = {"positivkontrolle_fp16_schlaegt_basis": bool(fp and fp["speedup_bytes"]["4"] > 1.05 and any(v["speedup"] > 1.05 for k, v in gemessen.items() if k.startswith("fp16|"))),
         "placebo": plac is not None, "seeds_ge3": len(seeds) >= 3, "gamma_ge5": bool(arme) and len(next(iter(arme.values()))[seeds[0]].get("sim", {"a": 0})) >= 5,
         "identitaet_geprueft": ident_von > 0 and ident_ges + erklaert >= ident_von, "kosten_c_bytes_und_zeit": bool(gemessen) and bool(res["arme"]),
         "kontrollen_ngram_und_ohne_spekulation": "ngram" in arme and bool(tps0)}
    res["checkliste"] = c
    md += ["# Checkliste Protokoll v2 §4 (automatischer Teil)", "", *(f"- {k}: {v}" for k, v in c.items()), "",
           "Urteil: Ist ein Punkt False, gilt **grau**. Sonst: grün = Entwurf (rotiert, 3/4 Bit) hat im Bytemodell mehr Speedup als der fp16-Entwurf UND die Klasse gegen die unrotierte Kontrolle ist „besser/gleichauf“ "
           "UND der Speedup übersteigt den des n-Gramm-Entwurfs; gelb = gleichauf mit fp16-Entwurf bei kleineren Bytes; rot nur bei bestandener Checkliste und klar weniger Annahme als fp16 ohne Byte-Vorteil.", ""]
    (aus / "tabellen.md").write_text("\n".join(md), encoding="utf-8")
    (aus / "auswertung.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Auswertung geschrieben: {aus}/tabellen.md ({len(md)} Zeilen)")


ZEIT_G = ("2", "4", "8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ergebnisse")
    ap.add_argument("--aus", default=None)
    ap.add_argument("--vortest", action="store_true")
    a = ap.parse_args()
    auswerten(Path(a.ergebnisse), Path(a.aus) if a.aus else None)


if __name__ == "__main__":
    sys.exit(main())
