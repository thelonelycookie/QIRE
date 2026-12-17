#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auswertung Job pruefstand_v2_skala (Skalierungsreihe Rotation/Quantisierung, 120M und 1B). Regeln stehen VOR dem Lauf fest (Protokoll v2 §4.12).

    python MPI/station/auswerten_skala_v2.py <ergebnisse-Ordner> [--aus <ordner>] [--vortest]

Liest <ergebnisse>/<modell>/zwischen/skala_s*.json und ausreisser.json, schreibt <ergebnisse>/auswertung/{tabellen.md,auswertung.json}.

Feste Regeln:
  * Maß: Test-NLL je Abschnitt (nats/Token), Hauptkorpus wiki_test, Zweitkorpus ws_test. Differenzen immer „A − B“ als Gewinn von B gegenüber A, positiv = B besser.
  * Konfidenzintervall 95 %: Bootstrap über Abschnitte (gleiche Abschnittsindizes in allen Seeds, Mittel über Seeds), 2000 Ziehungen, feste Ziehung 52.
  * Äquivalenzgrenze EPS = 0,01 nats (ca. 1 % Perplexität). Klasse: besser (CI-Untergrenze > EPS), schlechter (CI-Obergrenze < −EPS), gleichauf (CI in [−EPS, EPS]),
    sonst unentschieden. „rot“ nur, wenn die Checkliste erfüllt ist (Positivkontrolle, Placebo, >= 5 Betriebspunkte, 3 Seeds) UND Klasse „schlechter/gleichauf“ auch bei 2/3 Bit.
  * Placebo-Rauschen: |Placebo − Arm| (andere Kalibrierstichprobe); Effekte unter dem 2-fachen Rauschen gelten nicht.
  * Gleiche Bytes: Paare (1B-Punkt, 120M-Punkt) mit MB(120M) <= MB(1B) nach Pareto; Überlappung der Byte-Bereiche wird ausgewiesen (oft keine).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EPS = 0.01
RNG_SEED = 52
N_BOOT = 2000


def lade(erg: Path):
    daten = {}
    for md in sorted(p for p in erg.iterdir() if p.is_dir() and (p / "zwischen").exists()):
        z = {}
        for f in sorted((md / "zwischen").glob("skala_s*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            for k, row in d["zeilen"].items():
                z.setdefault(k, {})[int(row["seed"])] = row
        a = md / "zwischen" / "ausreisser.json"
        daten[md.name] = {"zeilen": z, "ausreisser": json.loads(a.read_text(encoding="utf-8")) if a.exists() else None}
    return daten


def abschnitte(zeilen, k, korpus):
    """[Seeds x Abschnitte] NLL; seedfreie Arme (nur Seed 1 vorhanden) werden für alle Seeds wiederverwendet."""
    s = zeilen.get(k)
    if not s:
        return None
    return np.array([np.asarray(r["nll"][korpus], dtype=float) for _, r in sorted(s.items())])


def mit_seeds(zeilen, k, seeds):
    s = zeilen.get(k, {})
    if not s:
        return None
    return {sd: (s[sd] if sd in s else next(iter(s.values()))) for sd in seeds}


def matrix(zeilen, k, korpus, seeds):
    r = mit_seeds(zeilen, k, seeds)
    return None if r is None else np.array([np.asarray(r[sd]["nll"][korpus], dtype=float) for sd in seeds])


def boot_diff(A, B, rng_seed=RNG_SEED):
    """Gewinn von B gegenüber A: mean(A) − mean(B) (positiv = B besser), CI über Abschnitte. A, B: [Seeds x Abschnitte]."""
    d = (A - B)                                              # Seeds x Abschnitte
    n = d.shape[1]
    g = np.random.default_rng(rng_seed)
    idx = g.integers(0, n, (N_BOOT, n))
    m = d[:, idx].mean(axis=(0, 2))
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), [float(x) for x in d.mean(axis=1)]


def klasse(m, lo, hi):
    if lo > EPS:
        return "besser"
    if hi < -EPS:
        return "schlechter"
    if lo >= -EPS and hi <= EPS:
        return "gleichauf"
    return "unentschieden"


def fmt(x, n=4):
    return "-" if x is None else f"{x:.{n}f}"


def auswerten(erg: Path, aus: Path | None = None):
    if (erg / "ergebnisse").is_dir() and not (erg / "zwischen").exists():      # zurückgeholter Job-Ordner: Daten liegen in ergebnisse/
        erg = erg / "ergebnisse"
    aus = aus or (erg / "auswertung")
    aus.mkdir(parents=True, exist_ok=True)
    D = lade(erg)
    if not D:
        raise SystemExit(f"Keine Ergebnisse unter {erg}")
    md = ["# Auswertung Skalierungsreihe (Protokoll v2, Stufe B)", "", f"Regeln: Äquivalenzgrenze ±{EPS} nats, Bootstrap-KI 95 % über Abschnitte, Differenz = Gewinn von B gegenüber A (positiv = B besser).", ""]
    res = {"eps": EPS, "modelle": {}, "rotation": [], "placebo": [], "pareto": [], "gleiche_bytes": [], "checkliste": {}}
    punkte = []                                                # (modell, arm, bits, mb, nll_wiki, flops)
    for mn, d in D.items():
        z = d["zeilen"]
        seeds = sorted({sd for s in z.values() for sd in s})
        md += [f"## Modell {mn}", "", f"Seeds: {seeds}; Konfigurationen: {len(z)}", ""]
        md += ["| Arm | Bits | MB (inkl. Skalen) | Bit/Gewicht (linear) | NLL wiki | NLL ws | PPL wiki | Wort-Acc | Seed-Streuung NLL wiki |", "|---|---|---|---|---|---|---|---|---|"]
        for k in sorted(z, key=lambda k: (k.split("|")[0], float(k.split("|")[1]))):
            r = mit_seeds(z, k, seeds)
            w = matrix(z, k, "wiki_test", seeds)
            s2 = matrix(z, k, "ws_test", seeds) if "ws_test" in next(iter(r.values()))["nll"] else None
            row = next(iter(r.values()))
            nl = float(w.mean())
            punkte.append((mn, row["arm"], row["bits"], row["mb"], nl, row["flops_je_token"]))
            wort = np.mean([v["wort"] for v in r.values()])
            md.append(f"| {row['arm']} | {row['bits']} | {row['mb']:.1f} | {row['bytes']['bit_je_gewicht_linear']:.2f} | {nl:.4f} | {fmt(float(s2.mean()) if s2 is not None else None)} | "
                      f"{np.exp(nl):.2f} | {wort:.3f} | {w.mean(axis=1).std():.4f} |")
        md.append("")
        if d["ausreisser"]:
            kz = d["ausreisser"]["kurz"]
            md += [f"Ausreißerstatistik {mn}: max. Aktivierungs-Kurtosis roh {kz['max_aktivierungs_kurtosis_roh']:.1f}, nach Hadamard {fmt(kz['max_aktivierungs_kurtosis_had'], 1)}, "
                   f"max. Gewichts-Kurtosis {kz['max_gewichts_kurtosis']:.2f}, Massive-Activation-Verhältnis {kz['max_massive_ratio']:.0f}", ""]
            res["modelle"][mn] = kz
    # ---- Rotationsgewinn je Modell/Bitbreite, Placebo
    md += ["## Rotationsgewinn (A = ohne Drehung, B = mit Hadamard; positiv = Drehung hilft)", "",
           "| Modell | Paar | Bits | Gewinn NLL | KI 95 % | Seed-Gewinne | Klasse | Placebo-Rauschen | über 2x Rauschen |", "|---|---|---|---|---|---|---|---|---|"]
    for mn, d in D.items():
        z = d["zeilen"]
        seeds = sorted({sd for s in z.values() for sd in s})
        for ohne, mit, plac, bl in (("RTN", "RTN+H", "PLAC_RTN+H", (1.58, 2, 3, 4, 8)), ("GPTQ", "GPTQ+H", "PLAC_GPTQ", (2, 3, 4))):
            for b in bl:
                A, B = matrix(z, f"{ohne}|{b}|64", "wiki_test", seeds), matrix(z, f"{mit}|{b}|64", "wiki_test", seeds)
                if A is None or B is None:
                    continue
                m, lo, hi, per = boot_diff(A, B)
                rausch = None
                P_ = matrix(z, f"{plac}|{b}|64", "wiki_test", seeds)
                if P_ is not None:
                    ref = B if plac == "PLAC_RTN+H" else A
                    rausch = abs(boot_diff(ref, P_)[0])
                ueber = (abs(m) > 2 * rausch) if rausch is not None else None
                kl = klasse(m, lo, hi)
                res["rotation"].append({"modell": mn, "paar": f"{ohne}->{mit}", "bits": b, "gewinn": m, "ki": [lo, hi], "seeds": per, "klasse": kl, "rauschen": rausch})
                md.append(f"| {mn} | {ohne}→{mit} | {b} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {', '.join(f'{x:+.3f}' for x in per)} | {kl} | {fmt(rausch)} | {ueber} |")
    md.append("")
    # ---- Skalierung des Rotationsgewinns
    md += ["## Skalierung: wächst der Rotationsgewinn mit der Größe?", "", "| Paar | Bits | " + " | ".join(D) + " | Verlauf |", "|---|---|" + "---|" * (len(D) + 1)]
    for paar in sorted({r["paar"] for r in res["rotation"]}):
        for b in sorted({r["bits"] for r in res["rotation"] if r["paar"] == paar}):
            vals = [next((r["gewinn"] for r in res["rotation"] if r["modell"] == mn and r["paar"] == paar and r["bits"] == b), None) for mn in D]
            if all(v is not None for v in vals) and len(vals) > 1:
                verl = "wächst" if vals[-1] > vals[0] + EPS else ("schrumpft" if vals[-1] < vals[0] - EPS else "etwa gleich")
            else:
                verl = "-"
            md.append(f"| {paar} | {b} | " + " | ".join(fmt(v) for v in vals) + f" | {verl} |")
    md.append("")
    # ---- Pareto und gleiche Bytes
    md += ["## Pareto-Front NLL(wiki_test) gegen MB (alle Modelle zusammen)", "", "| Modell | Arm | Bits | MB | NLL | FLOPs/Token (M) |", "|---|---|---|---|---|---|"]
    front = []
    for p in sorted(punkte, key=lambda p: p[3]):
        if not front or p[4] < front[-1][4] - 1e-9:
            front.append(p)
    for p in front:
        md.append(f"| {p[0]} | {p[1]} | {p[2]} | {p[3]:.1f} | {p[4]:.4f} | {p[5] / 1e6:.0f} |")
        res["pareto"].append(list(p))
    md.append("")
    namen = list(D)
    if len(namen) >= 2:
        klein, gross = namen[0], namen[-1]
        pk = [p for p in punkte if p[0] == klein]
        pg = [p for p in punkte if p[0] == gross]
        lo_g, hi_k = min(p[3] for p in pg), max(p[3] for p in pk)
        md += [f"## „Kleineres Modell gleicher Bytes“ ({klein} gegen {gross})", "",
               f"Byte-Bereiche: {klein} {min(p[3] for p in pk):.0f}–{hi_k:.0f} MB, {gross} {lo_g:.0f}–{max(p[3] for p in pg):.0f} MB. "
               + ("Sie überlappen." if lo_g <= hi_k else f"**Keine Überlappung**: {gross} braucht mindestens {lo_g:.0f} MB, {klein} gibt es höchstens mit {hi_k:.0f} MB (fp32 wäre ~2x fp16 ohne Gewinn). "
                  "Ein Paar mit gleichen Bytes existiert nicht; verglichen wird, ob der kleinste Punkt des großen Modells besser ist als der beste Punkt des kleinen."), "",
               "| Punkt des großen Modells | MB | NLL | bester Punkt des kleinen Modells mit MB <= | MB | NLL | Vorsprung groß (kleine NLL besser) |", "|---|---|---|---|---|---|---|"]
        for p in sorted(pg, key=lambda p: p[3]):
            kand = [q for q in pk if q[3] <= p[3]]
            if not kand:
                continue
            q = min(kand, key=lambda q: q[4])
            md.append(f"| {p[1]} {p[2]} Bit | {p[3]:.0f} | {p[4]:.4f} | {q[1]} {q[2]} Bit | {q[3]:.0f} | {q[4]:.4f} | {q[4] - p[4]:+.4f} |")
            res["gleiche_bytes"].append({"gross": list(p), "klein_bester": list(q), "vorsprung": q[4] - p[4]})
        md.append("")
    # ---- Checkliste
    seeds_alle = sorted({sd for d in D.values() for s in d["zeilen"].values() for sd in s})
    bits_alle = sorted({float(k.split("|")[1]) for d in D.values() for k in d["zeilen"] if k.startswith("RTN+H")})
    pos = [r for r in res["rotation"] if r["paar"] == "RTN->RTN+H" and r["bits"] in (1.58, 2)]
    res["checkliste"] = {"seeds": len(seeds_alle), "betriebspunkte": len(bits_alle), "placebo_vorhanden": any(r["rauschen"] is not None for r in res["rotation"]),
                         "positivkontrolle_gesehen": any(r["klasse"] == "besser" for r in pos), "ausreisserstatistik": all(d["ausreisser"] for d in D.values())}
    c = res["checkliste"]
    md += ["## Checkliste Protokoll v2 §4 (automatischer Teil)", "", *(f"- {k}: {v}" for k, v in c.items()), "",
           "Urteilsregel: Fehlt Positivkontrolle oder Placebo oder sind < 5 Betriebspunkte/3 Seeds -> Urteil grau. Sonst je Modell/Bits die Klasse aus der Tabelle; „rot“ für Rotation nur, "
           "wenn bei 1,58/2 Bit die Klasse „gleichauf“ oder „schlechter“ ist und die Positivkontrolle an anderer Stelle (RTN, 2 Bit) funktioniert hat. Kleinmodell-Ergebnisse zur Rotation sind nie endgültig rot (Dettmers 2022).", ""]
    (aus / "tabellen.md").write_text("\n".join(md), encoding="utf-8")
    (aus / "auswertung.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Auswertung geschrieben: {aus}/tabellen.md ({len(md)} Zeilen)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ergebnisse")
    ap.add_argument("--aus", default=None)
    ap.add_argument("--vortest", action="store_true", help="nur Format prüfen; Zahlen ohne Aussage")
    a = ap.parse_args()
    auswerten(Path(a.ergebnisse), Path(a.aus) if a.aus else None)


if __name__ == "__main__":
    sys.exit(main())
