#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Auswertung Prüfstand v2 (Job pruefstand_v2_rotation, Bewertungsprotokoll v2 Stufe B).

Liest die von Malte zurückgeholten Ergebnisse (Ordner `ergebnisse/` des Jobs, darin `zwischen/*.json`) und erzeugt
  <ordner>/auswertung/tabellen.md       alle Tabellen (Markdown)
  <ordner>/auswertung/auswertung.json   Kennzahlen maschinenlesbar
  <ordner>/auswertung/*.csv             Tabellen als CSV
  <ordner>/auswertung/pareto_*.png      Pareto-Kurven (Güte gegen Megabyte)
Aufruf:  python MPI/station/auswerten_pruefstand_v2.py <ergebnis-ordner> [--b 2000]

Statistik (Protokoll v2 §4 Nr. 11): Mittelwert mit 95 %-Bootstrap-KI. Zweistufig: Seeds (= Kalibrierstichproben/Drehungen) UND Abschnitte werden
neu gezogen, gepaart (gleiche Ziehung für beide Arme). Placebo-Arme messen das Rauschniveau. Vorzeichen (METHODIK 7):
Δ = NLL(Kontrolle) − NLL(Arm), positiv = Arm besser. Kein grün/rot: Stufe B ist Erkundung (Protokoll v2 §5b: ein Kleinmodell-Ergebnis
zur Rotation ist höchstens gelb oder grau).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ARMFOLGE = ["F32", "F16", "RTN", "RTN+H", "RTN+ZO", "GPTQ", "GPTQ+H", "GPTQ+ZO", "PLAC_GPTQ", "PLAC_RTN+H"]
KORPORA = {"wiki": "Wikipedia-de", "ws": "Wikisource-de"}


# ============================================================================ Laden
def finde_zwischen(pfad: Path) -> Path:
    for c in (pfad / "zwischen", pfad / "ergebnisse" / "zwischen"):
        if c.is_dir():
            return c
    treffer = sorted(pfad.rglob("zwischen"))
    if treffer:
        return treffer[0]
    raise SystemExit(f"FEHLER: kein Ordner 'zwischen' unter {pfad}")


def lade_stufe(zw: Path, stufe: str) -> dict:
    """{seed: {schluessel: zeile}}"""
    out = {}
    for f in sorted(zw.glob(f"{stufe}_s*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        out[int(d["kennung"]["seed"])] = d["zeilen"]
    return out


def lade_json(zw: Path, name: str):
    p = zw / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def zeile_fuer(daten: dict, seed: int, schluessel: str):
    """Seed-spezifische Zeile, sonst seedfreie (z. B. RTN, F16) aus irgendeinem Seed."""
    z = daten.get(seed, {}).get(schluessel)
    if z is not None:
        return z
    for s, d in daten.items():
        if schluessel in d and d[schluessel].get("seedfrei"):
            return d[schluessel]
    return None


def alle_schluessel(daten: dict):
    ks = {}
    for s, d in daten.items():
        for k in d:
            ks.setdefault(k, []).append(s)
    return ks


# ============================================================================ Statistik
class Boot:
    """Zweistufiger gepaarter Bootstrap: Seeds und Abschnitte. Arrays haben die Form (Seeds, Abschnitte)."""

    def __init__(self, S: int, C: int, B: int = 2000, seed: int = 20261214):
        g = np.random.default_rng(seed)
        self.si = g.integers(S, size=(B, S)) if S > 1 else np.zeros((B, 1), dtype=int)
        self.ci = g.integers(C, size=(B, C))
        self.B = B

    def mean(self, A: np.ndarray):
        m = A.mean()
        reps = np.array([A[self.si[b][:, None], self.ci[b][None, :]].mean() for b in range(self.B)])
        return float(m), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))

    def diff(self, A: np.ndarray, Bm: np.ndarray):
        """Δ = mean(A) - mean(B), gepaart."""
        D = A - Bm
        return self.mean(D)


def fmt(m, lo=None, hi=None, nd=4):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "–"
    if lo is None:
        return f"{m:.{nd}f}"
    return f"{m:.{nd}f} [{lo:.{nd}f}; {hi:.{nd}f}]"


def md_tabelle(kopf, zeilen):
    s = "| " + " | ".join(kopf) + " |\n|" + "|".join("---" for _ in kopf) + "|\n"
    for z in zeilen:
        s += "| " + " | ".join(str(x) for x in z) + " |\n"
    return s


def schreibe_csv(pfad: Path, kopf, zeilen):
    with open(pfad, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kopf)
        w.writerows(zeilen)


# ============================================================================ Gewichte
def matrix_nll(daten, seeds, schluessel, split):
    """(Seeds, Abschnitte)-Array der Abschnitts-NLL für einen Schlüssel; None, wenn irgendein Seed fehlt."""
    zs = [zeile_fuer(daten, s, schluessel) for s in seeds]
    if any(z is None or split not in z["nll"] for z in zs):
        return None
    return np.array([z["nll"][split] for z in zs], dtype=np.float64)


def auswertung_gewichte(zw: Path, out: Path, B: int, md: list, res: dict):
    daten = lade_stufe(zw, "gewichte")
    if not daten:
        md.append("## Gewichte\nKeine Ergebnisse gefunden.\n")
        return
    seeds = sorted(daten)
    ks = alle_schluessel(daten)
    splits = sorted({sp for d in daten.values() for z in d.values() for sp in z["nll"]})
    test_splits = [s for s in splits if s.endswith("_test")]
    md.append(f"## Stufe gewichte (Seeds {seeds}, {len(ks)} Konfigurationen)\n")
    md.append("Kennzahl: mittlere NLL je Token (nats) auf dem **Test**-Teil; Val-Teile liegen in den Rohdaten (für Auswahl, nicht für Berichte). "
              "Differenz Δ = NLL(Kontrolle) − NLL(Arm), **positiv = Arm besser**. KI = zweistufiger gepaarter Bootstrap (Seeds + Abschnitte), "
              f"B = {B}. Bei nur einem Seed fehlt die Kalibrier-Streuung im KI.\n")

    def teile(schl):
        arm, bits, g = schl.split("|")
        return arm, bits, g
    bootcache = {}

    def boot_fuer(A):
        key = A.shape
        if key not in bootcache:
            bootcache[key] = Boot(A.shape[0], A.shape[1], B)
        return bootcache[key]

    kopf_pareto = []
    ergebnis = {}
    for split in test_splits:
        korp = split.split("_")[0]
        md.append(f"### Tabelle G1 – {KORPORA.get(korp, korp)} (Test), Gruppengröße 64\n")
        zeilen_t, csv_z = [], []
        ref = matrix_nll(daten, seeds, "F16|16|None", split)
        rtn = {}
        for bits in ("2", "3", "4", "8", "1.58"):
            rtn[bits] = matrix_nll(daten, seeds, f"RTN|{bits}|64", split)
        for bits in ("8", "4", "3", "2", "1.58"):
            for arm in ("RTN", "RTN+H", "RTN+ZO", "GPTQ", "GPTQ+H", "GPTQ+ZO", "PLAC_GPTQ", "PLAC_RTN+H"):
                k = f"{arm}|{bits}|64"
                A = matrix_nll(daten, seeds, k, split)
                if A is None:
                    continue
                bt = boot_fuer(A)
                m, lo, hi = bt.mean(A)
                z0 = zeile_fuer(daten, seeds[0], k)
                dr = "–"
                if rtn[bits] is not None and arm != "RTN":
                    dm, dlo, dhi = bt.diff(rtn[bits], A)
                    dr = fmt(dm, dlo, dhi, 4)
                    ergebnis[(split, arm, bits, "delta_rtn")] = (dm, dlo, dhi)
                dref = "–"
                if ref is not None:
                    dm2, dlo2, dhi2 = bt.diff(A, ref)
                    dref = fmt(dm2, nd=4)
                wo = [zeile_fuer(daten, s, k)["wort"] for s in seeds if zeile_fuer(daten, s, k) and zeile_fuer(daten, s, k).get("wort") is not None]
                zeilen_t.append([bits, arm, f"{z0['mb']:.1f}", f"{z0['bytes']['bit_je_gewicht_linear']:.2f}", fmt(m, lo, hi), f"{math.exp(m):.2f}", dr, dref,
                                 f"{np.mean(wo):.3f}" if wo else "–"])
                csv_z.append([split, bits, arm, 64, z0["mb"], z0["mb_explizit"], z0["bytes"]["bit_je_gewicht_linear"], m, lo, hi, math.exp(m)])
                ergebnis[(split, arm, bits, "nll")] = (m, lo, hi)
        if ref is not None:
            bt = boot_fuer(ref)
            m, lo, hi = bt.mean(ref)
            zeilen_t.append(["16", "F16 (Referenz)", f"{daten[seeds[0]]['F16|16|None']['mb']:.1f}" if "F16|16|None" in daten[seeds[0]] else "–", "16", fmt(m, lo, hi), f"{math.exp(m):.2f}", "–", "–", "–"])
        md.append(md_tabelle(["Bit", "Arm", "MB", "Bit/Gew. (Linear, inkl. Skalen)", "NLL [95 %-KI]", "PPL", "Δ gegen RTN (>0: Arm besser)", "NLL − F16", "Wort-Acc."], zeilen_t))
        schreibe_csv(out / f"G1_{split}.csv", ["split", "bits", "arm", "gruppe", "mb", "mb_explizit", "bit_je_gewicht", "nll", "lo", "hi", "ppl"], csv_z)
        kopf_pareto.append(split)

    # ---- Positivkontrolle und Placebo
    md.append("### Tabelle G2 – Positivkontrolle und Placebo-Rauschen (Test-NLL, Mittel aus allen Test-Korpora)\n")
    zeilen = []
    pk_ok = {}
    for bits in ("2", "3", "4", "8", "1.58"):
        eff, plac = [], []
        for split in test_splits:
            a, b = matrix_nll(daten, seeds, f"RTN|{bits}|64", split), matrix_nll(daten, seeds, f"RTN+H|{bits}|64", split)
            if a is not None and b is not None:
                eff.append(a - b)
            for (k1, k2) in (("GPTQ", "PLAC_GPTQ"), ("RTN+H", "PLAC_RTN+H")):
                p1, p2 = matrix_nll(daten, seeds, f"{k1}|{bits}|64", split), matrix_nll(daten, seeds, f"{k2}|{bits}|64", split)
                if p1 is not None and p2 is not None:
                    plac.append(p1 - p2)
        if not eff:
            continue
        E = np.mean(eff, axis=0)
        bt = Boot(E.shape[0], E.shape[1], B)
        m, lo, hi = bt.mean(E)
        if plac:
            P = [p.mean(axis=1) for p in plac]                    # je Placebo-Paar der Seed-Mittel der Differenz
            pm = np.concatenate(P)
            rms, mx = float(np.sqrt(np.mean(pm ** 2))), float(np.abs(pm).max())
        else:
            rms = mx = float("nan")
        feuert = (lo > 0) and (not math.isnan(rms)) and (m > 3 * rms)
        pk_ok[bits] = {"delta": m, "lo": lo, "hi": hi, "placebo_rms": rms, "placebo_max": mx, "feuert": bool(feuert)}
        zeilen.append([bits, fmt(m, lo, hi), fmt(rms), fmt(mx), "ja" if feuert else ("nein" if lo <= 0 else "KI > 0, aber nicht > 3×Placebo-RMS")])
    md.append(md_tabelle(["Bit", "Δ RTN − RTN+H [KI]", "Placebo-RMS |Δ|", "Placebo-Max |Δ|", "Positivkontrolle feuert?"], zeilen))
    md.append("Regel (vorab): Effekt zählt nur, wenn KI-Untergrenze > 0 **und** Δ > 3 × Placebo-RMS (Protokoll v2 §4 Nr. 3). Placebo-Paare: GPTQ gegen GPTQ mit anderer "
              "Kalibrierstichprobe; RTN+H gegen RTN+H mit anderen Vorzeichen. Mit 3 Seeds ist das Rauschniveau nur grob bekannt.\n")
    res["positivkontrolle"] = pk_ok

    # ---- Kontroll-Leiter
    md.append("### Tabelle G3 – Kontroll-Leiter (Δ > 0: erster Arm besser), Test-NLL gemittelt über Test-Korpora\n")
    paare = [("RTN", "RTN+H", "Drehung hilft RTN"), ("RTN+ZO", "RTN+H", "Hadamard gegen dichte Zufallsdrehung (RTN)"), ("GPTQ", "GPTQ+H", "Drehung hilft GPTQ"),
             ("GPTQ+ZO", "GPTQ+H", "Hadamard gegen Zufallsdrehung (GPTQ)"), ("RTN+H", "GPTQ+H", "GPTQ hilft gedrehtem RTN"), ("RTN", "GPTQ", "GPTQ gegen RTN (ohne Drehung)"),
             ("GPTQ", "RTN+H", "Stand der Technik ohne Drehung gegen billiges RTN+H"), ("GPTQ", "GPTQ+H", "Kombination (QuaRot-artig) gegen GPTQ")]
    zeilen = []
    for k1, k2, txt in paare:
        for bits in ("2", "3", "4", "8", "1.58"):
            ds = []
            for split in test_splits:
                a, b = matrix_nll(daten, seeds, f"{k1}|{bits}|64", split), matrix_nll(daten, seeds, f"{k2}|{bits}|64", split)
                if a is not None and b is not None:
                    ds.append(a - b)
            if not ds:
                continue
            D = np.mean(ds, axis=0)
            m, lo, hi = Boot(D.shape[0], D.shape[1], B).mean(D)
            zeilen.append([txt, f"{k1} − {k2}", bits, fmt(m, lo, hi)])
    md.append(md_tabelle(["Frage", "Differenz (Kontrolle − Arm)", "Bit", "Δ NLL [KI]"], zeilen))

    # ---- Gruppengröße
    md.append("### Tabelle G4 – Gruppengröße ehrlich mitgezählt (Bytes inkl. Skalen), Test-NLL Wikipedia\n")
    zeilen = []
    split0 = "wiki_test" if "wiki_test" in test_splits else test_splits[0]
    for bits in ("2", "3"):
        for arm in ("RTN", "RTN+H", "GPTQ", "GPTQ+H"):
            for g in ("32", "64", "128"):
                k = f"{arm}|{bits}|{g}"
                A = matrix_nll(daten, seeds, k, split0)
                if A is None:
                    continue
                z0 = zeile_fuer(daten, seeds[0], k)
                m, lo, hi = Boot(A.shape[0], A.shape[1], B).mean(A)
                zeilen.append([bits, arm, g, f"{z0['mb']:.1f}", f"{z0['bytes']['bit_je_gewicht_linear']:.2f}", fmt(m, lo, hi)])
    md.append(md_tabelle(["Bit", "Arm", "Gruppe", "MB", "Bit/Gew.", "NLL [KI]"], zeilen))

    # ---- Pareto
    pareto(daten, seeds, test_splits, out, md, res)
    md.append("Hinweis: Die dichte Zufalls-Orthogonale (ZO) braucht, falls die Matrix gespeichert statt aus dem Seed erzeugt wird, zusätzlich "
              "n²·2 Byte je Breite (`mb_explizit`, in den CSV-Dateien); die Tabellen oben zählen wie I-052 den Seed als bekannt.\n")
    md.append("Fehlend nach Absprache: **kleineres Modell gleicher Bytes** – es gibt kein kleineres LLäMmlein als 120M (Familie: 120M, 300M, 1B). "
              "Die Umkehrung (LLäMmlein-300M, gleiche Bytes wie 120M-fp16) wäre ein möglicher Folgelauf.\n")


def pareto_front(punkte):
    """Nicht dominierte Punkte (MB klein, NLL klein)."""
    p = sorted(punkte, key=lambda t: (t[0], t[1]))
    best, front = float("inf"), []
    for mb, nll, name in p:
        if nll < best - 1e-12:
            front.append((mb, nll, name))
            best = nll
    return front


def pareto(daten, seeds, test_splits, out: Path, md: list, res: dict):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None
    ks = alle_schluessel(daten)
    for split in test_splits:
        pts = []
        for k in ks:
            arm, bits, g = k.split("|")
            A = matrix_nll(daten, seeds, k, split)
            if A is None:
                continue
            z0 = zeile_fuer(daten, seeds[0], k)
            pts.append((z0["mb"], float(A.mean()), f"{arm} {bits}b g{g}", arm, bits, g))
        if not pts:
            continue
        fr = pareto_front([(a, b, c) for a, b, c, *_ in pts if not c.startswith("PLAC") and not c.startswith("F32")])
        md.append(f"### Pareto-Front {KORPORA.get(split.split('_')[0], split)} (Test): nicht dominierte Punkte (MB aufsteigend)\n")
        md.append(md_tabelle(["MB", "NLL", "Konfiguration"], [[f"{a:.1f}", f"{b:.4f}", c] for a, b, c in fr]))
        res.setdefault("pareto_front", {})[split] = [{"mb": a, "nll": b, "konfig": c} for a, b, c in fr]
        schreibe_csv(out / f"pareto_{split}.csv", ["mb", "nll", "konfiguration"], [[a, b, c] for a, b, c, *_ in pts])
        if plt is None:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 5))
        farben = {"RTN": "#888888", "RTN+H": "#1f77b4", "RTN+ZO": "#17becf", "GPTQ": "#d62728", "GPTQ+H": "#2ca02c", "GPTQ+ZO": "#98df8a"}
        for arm, fa in farben.items():
            xs = sorted([(p[0], p[1], p[4]) for p in pts if p[3] == arm and p[5] == "64"])
            if xs:
                ax.plot([x[0] for x in xs], [x[1] for x in xs], "-o", color=fa, label=arm, ms=4)
        ex = [(p[0], p[1]) for p in pts if p[5] in ("32", "128")]
        if ex:
            ax.scatter([e[0] for e in ex], [e[1] for e in ex], marker="x", color="k", label="Gruppe 32/128", s=25)
        ref = [p for p in pts if p[2].startswith("F16")]
        if ref:
            ax.scatter([ref[0][0]], [ref[0][1]], marker="*", s=140, color="gold", edgecolor="k", label="fp16", zorder=5)
        ax.set_xscale("log")
        ax.set_xlabel("Modellgröße in MB (alle Gewichte inkl. Skalen, Einbettung fp16)")
        ax.set_ylabel("Test-NLL (nats/Token)")
        ax.set_title(f"LLäMmlein-120M, {KORPORA.get(split.split('_')[0], split)}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ymax = max(p[1] for p in pts if p[3] in farben)
        ax.set_ylim(top=min(ymax, (ref[0][1] + 2.5) if ref else ymax))
        fig.tight_layout()
        fig.savefig(out / f"pareto_{split}.png", dpi=140)
        plt.close(fig)


# ============================================================================ Ausreißer
def auswertung_ausreisser(zw: Path, md: list, res: dict):
    a = lade_json(zw, "ausreisser.json")
    if a is None:
        md.append("## Ausreißer-Statistik\nNicht vorhanden.\n")
        return
    k = a["kurz"]
    md.append("## Ausreißer-Statistik (Kalibrierstichprobe, ungequantelt)\n")
    md.append(md_tabelle(["Größe", "Wert"], [
        ["max. Überschuss-Kurtosis eines Aktivierungskanals (roh)", f"{k['max_aktivierungs_kurtosis_roh']:.1f}"],
        ["dasselbe nach Hadamard-Drehung", f"{k['max_aktivierungs_kurtosis_had']:.1f}" if k["max_aktivierungs_kurtosis_had"] is not None else "–"],
        ["max. Gewichts-Kurtosis (alle Einträge einer Matrix)", f"{k['max_gewichts_kurtosis']:.1f}"],
        ["max. Verhältnis max|h| / Median|h| im Zwischenzustand (Massive Activations)", f"{k['max_massive_ratio']:.0f}"]]))
    zeilen = []
    for z in a["aktivierungen"]:
        if z["schicht"] % 3 == 0 or z["schicht"] == max(y["schicht"] for y in a["aktivierungen"]):
            zeilen.append([z["schicht"], z["gruppe"], f"{z['kurtosis_roh']['median']:.1f}", f"{z['kurtosis_roh']['max']:.1f}", f"{z['rms_max_zu_median_roh']:.1f}",
                           f"{z['kurtosis_had']['max']:.1f}" if "kurtosis_had" in z else "–", f"{z['rms_max_zu_median_had']:.1f}" if "rms_max_zu_median_had" in z else "–", f"{z['absmax_roh']:.1f}"])
    md.append("Aktivierungen am Eingang der Linearschichten (jede 3. Schicht; Kanal-Kurtosis über Tokens):\n")
    md.append(md_tabelle(["Schicht", "Gruppe", "Kurtosis Median", "Kurtosis Max", "RMS max/Median", "Kurtosis Max (Had)", "RMS max/Median (Had)", "max|x|"], zeilen))
    h = max(z["absmax_zu_median"] for z in a["zwischenzustaende"])
    deutung = ("Das Modell zeigt deutliche Ausreißer (Kurtosis oder Kanalverhältnis hoch): Rotation hat Angriffsfläche." if k["max_aktivierungs_kurtosis_roh"] > 50 or k["max_massive_ratio"] > 100
               else "Das Modell hat nur schwache Ausreißer: ein kleiner oder fehlender Rotationseffekt ist hier erwartbar (Dettmers 2022; Protokoll v2 §5b).")
    md.append(f"Einordnung: {deutung}\n")
    res["ausreisser"] = {"kurz": k, "massive_ratio_max": h, "deutung": deutung}
    kv = lade_json(zw, "ausreisser_kv.json")
    if kv:
        zeilen = []
        for z in kv["schichten"]:
            zeilen.append([z["schicht"], f"{z['K_roh_kurtosis']['max']:.1f}", f"{z['K_had_kurtosis']['max']:.1f}", f"{z['V_roh_kurtosis']['max']:.1f}", f"{z['V_had_kurtosis']['max']:.1f}",
                           f"{z['K_roh_rms_max_zu_median']:.1f}"])
        md.append(f"KV-Cache (Kontext {kv['kontext']}, Kurtosis je Kanal; K nach RoPE):\n")
        md.append(md_tabelle(["Schicht", "K roh max", "K Had max", "V roh max", "V Had max", "K RMS max/Median"], zeilen))


# ============================================================================ K05
def auswertung_k05(zw: Path, out: Path, B: int, md: list, res: dict):
    daten = lade_stufe(zw, "k05")
    if not daten:
        return
    seeds = sorted(daten)
    md.append(f"## Stufe k05 – KV-Cache-Quantisierung (Seeds {seeds})\n")
    md.append("NLL der letzten 25 % jedes Kontexts (Präfix in fp berechnet, danach Cache quantisiert 2–4 Bit, asymmetrisch je Kopf-Vektor, "
              f"fp16-Skala + -Nullpunkt gezählt). Fenster = letzte W Token bleiben fp16. Simulationsartefakt: der laufende Block (16 Token) bleibt fp. "
              "Differenz Δ gegen fp-Cache; kleiner = besser.\n")
    ks = alle_schluessel(daten)
    kontexte = sorted({int(k.split("|")[3][1:]) for k in ks})
    for T in kontexte:
        fp = f"FP|None|0|T{T}"
        zeilen = []
        fpA = np.array([zeile_fuer(daten, s, fp)["nll_seq"] for s in seeds]) if zeile_fuer(daten, seeds[0], fp) else None
        for k in sorted((k for k in ks if k.endswith(f"|T{T}")), key=lambda k: (int(k.split("|")[1]) if k.split("|")[1] != "None" else 99, int(k.split("|")[2]), k)):
            zs = [zeile_fuer(daten, s, k) for s in seeds]
            if any(z is None for z in zs):
                continue
            A = np.array([z["nll_seq"] for z in zs])
            bt = Boot(A.shape[0], A.shape[1], B)
            m, lo, hi = bt.mean(A)
            d = "–"
            if fpA is not None and fpA.shape == A.shape:
                dm, dlo, dhi = bt.diff(A, fpA)
                d = fmt(dm, dlo, dhi)
            z0 = zs[0]
            zeilen.append([z0["arm"], z0["bits"], z0["fenster"], f"{z0['kv_bytes_pro_token']:.0f}", f"{z0['kv_bytes_pro_token_fp16'] / max(z0['kv_bytes_pro_token'], 1):.1f}×", fmt(m, lo, hi), d])
        md.append(f"### Kontext {T}\n")
        md.append(md_tabelle(["Arm", "Bit", "Fenster", "KV-B/Token (alle Schichten)", "Kompression", "NLL [KI]", "Δ NLL gegen fp-Cache [KI]"], zeilen))
        schreibe_csv(out / f"K05_T{T}.csv", ["arm", "bits", "fenster", "kv_bytes", "kompression", "nll", "delta"], zeilen)
    md.append("Zu K05 gehört noch die KIVI-Kontrolle (Schlüssel pro Kanal quantisiert), die in diesem Lauf **nicht** enthalten ist (Audit Phase 2, Nachtest 3).\n")


# ============================================================================ L01 / K20
def beste_wahl(daten, seeds, name, clips_key_prefix=None):
    """Wählt für einen Arm den Clip mit kleinster Val-NLL (Mittel Val-Korpora, Seeds). Rückgabe (clip, test-Array je Split, Rand?)."""
    ks = [k for k in alle_schluessel(daten) if k.split("|")[0] == name]
    if not ks:
        return None
    clips = sorted({float(k.split("|")[1]) for k in ks})
    best, bv = None, float("inf")
    for c in clips:
        k = f"{name}|{c}"
        vals = []
        for s in seeds:
            z = zeile_fuer(daten, s, k)
            if z is None:
                vals = None
                break
            vals.append(np.mean([np.mean(v) for sp, v in z["nll"].items() if sp.endswith("_val")]))
        if vals is None:
            continue
        v = float(np.mean(vals))
        if v < bv:
            best, bv = c, v
    if best is None:
        return None
    rand = (best == clips[0] or best == clips[-1]) and len(clips) > 1
    return best, bv, rand, clips


def auswertung_akt(zw: Path, out: Path, B: int, md: list, res: dict, stufe: str, titel: str):
    daten = lade_stufe(zw, stufe)
    if not daten:
        return
    seeds = sorted(daten)
    md.append(f"## Stufe {stufe} – {titel} (Seeds {seeds})\n")
    md.append("Auswahl des Clips je Arm auf **Val** (Tuning-Parität: jeder Arm hat dasselbe Gitter); berichtet wird Test. "
              "**Randwarnung**, wenn der gewählte Clip am Gitterrand liegt (Gitter dann verlängern). Δ gegen Referenz: positiv = Arm besser.\n")
    namen = sorted({k.split("|")[0] for k in alle_schluessel(daten)} - {"F16"})
    test_splits = sorted({sp for d in daten.values() for z in d.values() for sp in z["nll"] if sp.endswith("_test")})
    f16 = {sp: np.array([zeile_fuer(daten, s, "F16")["nll"][sp] for s in seeds]) for sp in test_splits if zeile_fuer(daten, seeds[0], "F16")}
    # SmoothQuant: bestes Alpha zusätzlich als eigener Eintrag
    wahl = {n: beste_wahl(daten, seeds, n) for n in namen}
    sq = [n for n in namen if "_SQ" in n and wahl[n]]
    if sq:
        bestsq = min(sq, key=lambda n: wahl[n][1])
        wahl["SmoothQuant (bestes α auf Val)"] = wahl[bestsq]
        wahl["SmoothQuant (bestes α auf Val)"] = (wahl[bestsq][0], wahl[bestsq][1], wahl[bestsq][2], wahl[bestsq][3], bestsq)
    bezug_name = {"l01": "W4A4_RTN", "k20": "A_keine"}[stufe]
    zeilen = []
    for n, w in sorted(wahl.items(), key=lambda kv: (kv[1][1] if kv[1] else 99)):
        if not w:
            continue
        clip, vv, rand, clips = w[:4]
        echt = w[4] if len(w) > 4 else n
        row = [n if echt == n else f"{n} = {echt}", clip, f"{vv:.4f}", "RAND" if rand else "ok"]
        mts, ds = [], []
        for sp in test_splits:
            A = np.array([zeile_fuer(daten, s, f"{echt}|{clip}")["nll"][sp] for s in seeds])
            m, lo, hi = Boot(A.shape[0], A.shape[1], B).mean(A)
            mts.append(fmt(m, lo, hi))
        wv = None
        bw = wahl.get(bezug_name) or wahl.get(bezug_name.replace("0", "0"))
        if bw:
            sp = test_splits[0]
            Aa = np.array([zeile_fuer(daten, s, f"{echt}|{clip}")["nll"][sp] for s in seeds])
            Bb = np.array([zeile_fuer(daten, s, f"{bezug_name}|{bw[0]}")["nll"][sp] for s in seeds])
            dm, dlo, dhi = Boot(Aa.shape[0], Aa.shape[1], B).diff(Bb, Aa)
            wv = fmt(dm, dlo, dhi)
        z0 = zeile_fuer(daten, seeds[0], f"{echt}|{clip}")
        row += mts + [wv or "–", f"{z0['mb']:.1f}"]
        zeilen.append(row)
        res.setdefault(stufe, {})[n] = {"clip": clip, "val": vv, "rand": bool(rand)}
    kopf = ["Arm", "Clip (Val)", "Val-NLL", "Gitter"] + [f"Test-NLL {s.split('_')[0]} [KI]" for s in test_splits] + [f"Δ gegen {bezug_name} ({test_splits[0].split('_')[0]})", "MB Gewichte"]
    md.append(md_tabelle(kopf, zeilen))
    if f16:
        md.append("fp16-Referenz (Test): " + ", ".join(f"{sp.split('_')[0]} {a.mean():.4f}" for sp, a in f16.items()) + "\n")
    schreibe_csv(out / f"{stufe}.csv", kopf, zeilen)
    md.append("A2/A3 ohne Rotation brechen bei vortrainierten Modellen meist ein; die Frage ist, ob Rotation (oder Clip) die Lücke schließt. "
              "Simulation: Rotation als dichte Matrix, die Kosten (n log n gegen n²) sind analytisch, nicht gemessen.\n")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description="Auswertung Prüfstand v2")
    ap.add_argument("ordner", help="zurückgeholter Ergebnisordner (enthält 'zwischen/')")
    ap.add_argument("--b", type=int, default=2000, help="Bootstrap-Wiederholungen")
    ap.add_argument("--vortest", action="store_true", help="nur Funktionsprüfung (wenige Wiederholungen)")
    a = ap.parse_args()
    B = 100 if a.vortest else a.b
    wurzel = Path(a.ordner)
    zw = finde_zwischen(wurzel)
    out = zw.parent / "auswertung"
    out.mkdir(exist_ok=True)
    md, res = ["# Auswertung Prüfstand v2 – Rotation an LLäMmlein-120M (Stufe B, Tuning-Seeds)\n"], {}
    md.append("Erkundung nach Bewertungsprotokoll v2; **kein** vorregistrierter Lauf, kein Urteil grün/rot. Ein Kleinmodell-Ergebnis zur Rotation ist höchstens "
              "gelb oder grau (Protokoll v2 §5b). Wirkung klassisch (I-038): „quanten-inspirierter Vorteil“, nicht „Quantenvorteil“.\n")
    meta = sorted(zw.parent.glob("meta_*.json"))
    if meta:
        m = json.loads(meta[-1].read_text(encoding="utf-8"))
        md.append(f"Lauf: Host {m.get('host')}, Job {m.get('slurm_job')}, torch {m.get('torch')}, transformers {m.get('transformers')}, Code {m.get('code_version')}.\n")
    auswertung_ausreisser(zw, md, res)
    auswertung_gewichte(zw, out, B, md, res)
    auswertung_k05(zw, out, B, md, res)
    auswertung_akt(zw, out, B, md, res, "l01", "W4A4: Hadamard gegen SmoothQuant gegen Zufalls-Orthogonale")
    auswertung_akt(zw, out, B, md, res, "k20", "Aktivierungsquantisierung 2/3/4 Bit (Gewichte fp16)")
    (out / "tabellen.md").write_text("\n".join(md), encoding="utf-8")
    (out / "auswertung.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: None if isinstance(o, tuple) else str(o)), encoding="utf-8")
    print("\n".join(md))
    print(f"\nGeschrieben: {out}/tabellen.md, auswertung.json, *.csv, pareto_*.png", file=sys.stderr)


if __name__ == "__main__":
    main()
