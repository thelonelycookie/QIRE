#!/usr/bin/env python3
"""Abbildungen für die schriftliche Arbeit (Jugend forscht 2027), Kapitel 1 bis 10.

Aufruf (aus beliebigem Ordner):  python3 JUGEND_FORSCHT/arbeit/abbildungen/erzeuge.py
Ausgabe: je Abbildung <name>.pdf (Vektor) und <name>.png (150 dpi) im Ordner dieses Skripts.

Regeln:
  * Nur Darstellung. Alle Zahlen kommen aus INSTITUT/ergebnisse/*.json (die jeweils neueste Datei je ID),
    nichts wird neu trainiert oder neu gemessen. Konfidenzintervalle: labor.statistik.t_ki (90 %, gepaart je Seed).
  * Breite 3,5 Zoll (≈ 8,9 cm = halbe Seitenbreite), Schrift 8 pt, Dezimalkomma, Farben nach Okabe-Ito;
    Farbe trägt nie allein die Aussage (Beschriftung, Marker).
  * Stil und Hilfsfunktionen kommen aus INSTITUT/labor/abbildungen.py (komma, FARBEN, stil).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter

HIER = Path(__file__).resolve().parent
WURZEL = HIER.parents[2]
sys.path.insert(0, str(WURZEL / "INSTITUT"))
from labor import abbildungen as basis  # noqa: E402
from labor import statistik as S  # noqa: E402

ERG = WURZEL / "INSTITUT" / "ergebnisse"
F = basis.FARBEN
komma = basis.komma
BREITE = 3.5          # Zoll, halbe Seitenbreite


def stil8():
    basis.stil()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})


def fmt(stellen=0):
    return FuncFormatter(lambda v, _: komma(v, stellen))


def lade(karte: str) -> dict:
    pfade = sorted(ERG.glob(f"{karte}__*.json"))
    if not pfade:
        raise FileNotFoundError(karte)
    return json.loads(pfade[-1].read_text())


def speichern(fig, name: str):
    pdf, png = HIER / f"{name}.pdf", HIER / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    print("geschrieben:", pdf.name, png.name)


def diff_pp(zeilen, a, b):
    return np.array([(z[a] - z[b]) * 100 for z in zeilen if a in z and b in z], float)


def ki(x):
    lo, hi = S.t_ki(np.asarray(x, float))
    return float(lo), float(hi)


# ------------------------------------------------------------------ Abb. 1: QIRE-Zelle (Skizze, ohne Daten)
def abb01_zelle():
    stil8()
    fig, ax = plt.subplots(figsize=(BREITE, 3.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def kasten(x, y, b, h, text, farbe, fett=False, textfarbe="#222222", gestrichelt=False):
        ax.add_patch(FancyBboxPatch((x, y), b, h, boxstyle="round,pad=0.04,rounding_size=0.18", fc=farbe,
                                    ec="#222222", lw=0.9, ls="--" if gestrichelt else "-"))
        ax.text(x + b / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2, color=textfarbe,
                fontweight="bold" if fett else "normal", linespacing=1.15)

    def pfeil(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#222222"))

    spalten = [(0.1, 1.7), (2.45, 2.7), (5.8, 1.85), (8.2, 1.7)]
    ueberschriften = ["Eingabe", "Mischung", "Auslese", "Kopf"]
    for (x, b), u in zip(spalten, ueberschriften):
        ax.text(x + b / 2, 9.6, u, ha="center", va="center", fontsize=8, fontweight="bold")

    # Zeile 1: gelernte QIRE-Zelle
    y1, h = 5.6, 2.5
    ax.text(0.1, 8.65, "(a) QIRE-Zelle, gelernt", fontsize=7.5, style="italic", va="center")
    kasten(0.1, y1, 1.7, h, "Bild x\n16×16 = 256\nAmplituden", "#F2F2F2")
    kasten(2.45, y1, 2.7, h, "Ry(θ)-Lagen\n+ CNOT-Ring\n(32 Winkel gelernt)", "#CFE7F5")
    kasten(5.8, y1, 1.85, h, "Born-Regel\np = |ψ|²", "#F9E3B0")
    kasten(8.2, y1, 1.7, h, "linear\n→ 10 Klassen", "#F2F2F2")
    for (x0, x1) in [(1.8, 2.45), (5.15, 5.8), (7.65, 8.2)]:
        pfeil(x0, y1 + h / 2, x1, y1 + h / 2)

    # Zeile 2: feste Mischung
    y2 = 1.55
    ax.text(0.1, 4.75, "(b) feste Mischung (Fastfood)", fontsize=7.5, style="italic", va="center")
    kasten(0.1, y2, 1.7, h, "Bild x\n16×16 = 256", "#F2F2F2")
    kasten(2.45, y2, 2.7, h, "H · D₂ · H · D₁\n(Hadamard, feste\nVorzeichen, O(N log N))", "#CDEBDD")
    kasten(5.8, y2, 1.85, h, "Quadrat\nz²", "#F9E3B0")
    kasten(8.2, y2, 1.7, h, "linear\n→ 10 Klassen", "#F2F2F2")
    for (x0, x1) in [(1.8, 2.45), (5.15, 5.8), (7.65, 8.2)]:
        pfeil(x0, y2 + h / 2, x1, y2 + h / 2)

    ax.text(5.0, 0.55, "gleichwertig (TOST ±0,5 pp): Wirkung klassisch erklärbar (I-038)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=F["rot"])
    ax.annotate("", xy=(3.8, 5.0), xytext=(3.8, 4.55), arrowprops=dict(arrowstyle="<->", lw=1.1, color=F["rot"]))
    ax.text(3.95, 4.78, "≡", fontsize=11, va="center", color=F["rot"], fontweight="bold")
    speichern(fig, "abb01_qire_zelle")


# ------------------------------------------------------------------ Abb. 2: Äquivalenz (I-038 H-A, H-B, H-C)
def abb02_aequivalenz():
    stil8()
    d = lade("I-038")
    paare = [("qire", "haar_sq", "QIRE gelernt − Haar²"), ("qire", "qire_zufall", "QIRE gelernt − Zufallswinkel"),
             ("fastfood2", "haar_sq", "Fastfood-2 − Haar²")]
    fig, ax = plt.subplots(figsize=(BREITE, 2.35))
    ax.axvspan(-0.5, 0.5, color=F["himmel"], alpha=0.25, lw=0, label="Äquivalenzband ±0,5 pp")
    ax.axvline(0, color=F["schwarz"], lw=0.8)
    spez = [("mnist", "MNIST", "o", F["blau"], 0.17), ("fashion_mnist", "Fashion-MNIST", "s", F["orange"], -0.17)]
    for i, (a, b, name) in enumerate(paare):
        y = len(paare) - 1 - i
        for ds, dsname, mk, farbe, off in spez:
            x = diff_pp(d["zeilen"][ds], a, b)
            lo, hi = ki(x)
            ax.errorbar(x.mean(), y + off, xerr=[[x.mean() - lo], [hi - x.mean()]], fmt=mk, color=farbe, ms=4.5,
                        capsize=2.5, lw=1.1, label=dsname if i == 0 else None)
    ax.set_yticks(range(len(paare)), [p[2] for p in paare][::-1])
    ax.set_xlim(-0.8, 0.8)
    ax.set_xlabel("Differenz der Testgenauigkeit in Prozentpunkten\n(Mittel, 90-%-KI, 20 Seeds)")
    ax.xaxis.set_major_formatter(fmt(1))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.34), ncol=3, frameon=False, handletextpad=0.3,
              columnspacing=0.8, fontsize=7)
    speichern(fig, "abb02_aequivalenz")


# ------------------------------------------------------------------ Abb. 3: Nichtlinearität (I-038)
def abb03_nichtlinearitaet():
    stil8()
    d = lade("I-038")
    arme = [("pix_softmax", "Pixel-Softmax, ohne Mischung"), ("ident_sq", "Quadrat, ohne Mischung"),
            ("haar_lin", "Mischung, linear"), ("haar_relu", "Mischung + ReLU"), ("haar_tanh", "Mischung + tanh"),
            ("haar_abs", "Mischung + |z|")]
    fig, ax = plt.subplots(figsize=(BREITE, 2.75))
    ax.axvline(0, color=F["schwarz"], lw=0.8)
    spez = [("mnist", "MNIST", "o", F["blau"], 0.17), ("fashion_mnist", "Fashion-MNIST", "s", F["orange"], -0.17)]
    for i, (a, name) in enumerate(arme):
        y = len(arme) - 1 - i
        for ds, dsname, mk, farbe, off in spez:
            x = diff_pp(d["zeilen"][ds], a, "haar_sq")
            lo, hi = ki(x)
            ax.errorbar(x.mean(), y + off, xerr=[[x.mean() - lo], [hi - x.mean()]], fmt=mk, color=farbe, ms=4.5,
                        capsize=2.5, lw=1.1, label=dsname if i == 0 else None)
    ax.set_yticks(range(len(arme)), [a[1] for a in arme][::-1])
    ax.set_xlabel("Differenz zu „Mischung + Quadrat (Haar²)“ in Prozentpunkten\n(Mittel, 90-%-KI, 20 Seeds; < 0 heißt schlechter)")
    ax.xaxis.set_major_formatter(fmt(0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    speichern(fig, "abb03_nichtlinearitaet")


# ------------------------------------------------------------------ Abb. 4: Effizienz (I-039, I-041)
def abb04_effizienz():
    stil8()
    d = lade("I-039")
    z = d["zeilen"]
    arme = [("b_ff", "Born + Fastfood\n(110 Parameter)", F["gruen"]),
            ("b_haar", "Born + Haar\n(110 Parameter)", F["himmel"]),
            ("c", "Quadrat ohne Mischung\n(110 Parameter)", F["grau"]),
            ("d", "klassisch 5×5→3→10\n(118 Parameter)", F["orange"]),
            ("e", "9 beste Pixel\n(100 Parameter)", F["purpur"])]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(BREITE, 5.1), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.62})
    for i, (a, name, farbe) in enumerate(arme):
        x = np.array([r["acc"][a] for r in z]) * 100
        lo, hi = ki(x)
        y = len(arme) - 1 - i
        ax1.barh(y, x.mean(), color=farbe, height=0.62, xerr=[[x.mean() - lo], [hi - x.mean()]],
                 error_kw={"ecolor": F["schwarz"], "capsize": 2.5, "lw": 1})
        ax1.text(x.mean() - 1.2, y, komma(x.mean(), 1), ha="right", va="center", fontsize=7, color="white",
                 fontweight="bold")
    ax1.axvline(70, color=F["schwarz"], ls="--", lw=0.9)
    ax1.text(70.4, len(arme) - 0.45, "Ziel 70 %", fontsize=7, va="center")
    ax1.set_yticks(range(len(arme)), [a[1] for a in arme][::-1])
    ax1.set_xlim(40, 90)
    ax1.set_xlabel("Testgenauigkeit MNIST in % (Mittel, 90-%-KI, 20 Seeds)")
    ax1.xaxis.set_major_formatter(fmt(0))
    ax1.grid(axis="y", visible=False)
    ax1.set_title("(a) Genauigkeit bei etwa 100 trainierten Parametern")
    # b) Zeit
    zm = lade("I-041")["zeitmessung"]["zusammenfassung"]
    Ns = sorted(int(k) for k in zm["batch1"]["verhaeltnis"])
    ax2.axhline(1, color=F["schwarz"], lw=0.8, ls="--")
    ax2.plot(Ns, [zm["batch1"]["verhaeltnis"][str(n)] for n in Ns], "o-", color=F["blau"], ms=3.5, lw=1.4,
             label="gemessene Zeit, Batch 1")
    ax2.plot(Ns, [zm["batch64"]["verhaeltnis"][str(n)] for n in Ns], "s-", color=F["orange"], ms=3.5, lw=1.4,
             label="gemessene Zeit, Batch 64")
    ax2.plot(Ns, [zm["operationen_verhaeltnis"][str(n)] for n in Ns], "^:", color=F["grau"], ms=3.5, lw=1.2,
             label="Rechenoperationen (gezählt)")
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(Ns, [f"{n // 1024}k" if n >= 1024 else str(n) for n in Ns])
    ax2.minorticks_off()
    ax2.set_xlabel("Breite N der Schicht")
    ax2.set_ylabel("dicht ÷ Fastfood\n(> 1: Fastfood schneller)")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: komma(v, 0 if v >= 1 else 1)))
    ax2.legend(loc="upper left", frameon=False, fontsize=7)
    ax2.set_title("(b) Rechenzeit (CPU, 1 Thread)")
    speichern(fig, "abb04_effizienz")


# ------------------------------------------------------------------ Abb. 5: Grenzen (I-042-r, I-044-v3)
def abb05_grenzen():
    stil8()
    r = lade("I-042-r")["zeilen"]
    v3 = lade("I-044-v3")["zeilen"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(BREITE, 5.0), gridspec_kw={"hspace": 0.55})
    gruppen = [("CIFAR-10", r["cifar10"]["16384"], [("A", "dicht", F["grau"]), ("B", "Fastfood + z²", F["gruen"])]),
               ("Fashion-MNIST 32×32", r["fashion32"]["16384"], [("A", "dicht", F["grau"]), ("B", "Fastfood + z²", F["gruen"])])]
    breite = 0.36
    for gi, (name, zz, arme) in enumerate(gruppen):
        for ai, (k, lab, farbe) in enumerate(arme):
            x = np.array([row[k] for row in zz]) * 100
            lo, hi = ki(x)
            pos = gi + (ai - 0.5) * (breite + 0.04)
            ax1.bar(pos, x.mean(), breite, color=farbe, yerr=[[x.mean() - lo], [hi - x.mean()]],
                    error_kw={"ecolor": F["schwarz"], "capsize": 2.5, "lw": 1},
                    label=lab if gi == 0 else None)
            ax1.text(pos, 3, komma(x.mean(), 1), ha="center", va="bottom", fontsize=7, color="white",
                     fontweight="bold", rotation=90)
    ax1.set_xticks(range(len(gruppen)), [g[0] for g in gruppen])
    ax1.set_ylabel("Testgenauigkeit in %")
    ax1.set_ylim(0, 105)
    ax1.yaxis.set_major_formatter(fmt(0))
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left", frameon=False, ncol=2, fontsize=7, bbox_to_anchor=(0.0, 1.0))
    ax1.set_title("(a) Erste Schicht N = 16.384, Rohpixel (15 Seeds)")
    # b) Epochenreihe CNN-Kopf
    eps = [4, 12, 24]
    serien = [("Ks", "Strukturkopf (Fastfood + z²)", F["gruen"], "o"), ("Klin", "linearer Kopf", F["blau"], "s"),
              ("Kklein", "kleiner dichter Kopf", F["orange"], "^")]
    for k, lab, farbe, mk in serien:
        m, lo, hi = [], [], []
        for e in eps:
            x = np.array([row["acc"] for row in v3 if row["teil"] == f"e{e}" and row["arm"] == k]) * 100
            m.append(x.mean())
            l, h = ki(x)
            lo.append(l)
            hi.append(h)
        ax2.fill_between(eps, lo, hi, color=farbe, alpha=0.18, lw=0)
        ax2.plot(eps, m, marker=mk, color=farbe, lw=1.4, ms=4, label=lab)
    ax2.set_xticks(eps)
    ax2.set_xlabel("Trainingsepochen")
    ax2.set_ylabel("Testgenauigkeit CIFAR-10 in %")
    ax2.yaxis.set_major_formatter(fmt(0))
    ax2.legend(loc="lower right", frameon=False, fontsize=7)
    ax2.set_title("(b) CNN-Kopf: Vorsprung schrumpft (8 Seeds)")
    speichern(fig, "abb05_grenzen")


# ------------------------------------------------------------------ Abb. 6: Pareto Genauigkeit × Information (I-046)
def abb06_pareto():
    stil8()
    z = [row for row in lade("I-046")["zeilen"] if row["teil"] == "t"]
    namen = {"id": "Identität (fest)", "haar": "Haar (fest)", "L0": "gelernt λ = 0", "L25": "λ = 0,25", "L50": "λ = 0,5",
             "L75": "λ = 0,75", "L90": "λ = 0,9", "L100": "gelernt λ = 1"}
    fest = {"id", "haar"}
    fig, ax = plt.subplots(figsize=(BREITE, 3.3))
    punkte = {}
    for a in namen:
        zz = [row for row in z if row["arm"] == a]
        acc = np.array([row["acc_inf"] for row in zz]) * 100
        info = np.array([row["I_C"] for row in zz])
        punkte[a] = (info.mean(), acc.mean())
        lx, hx = ki(info)
        ly, hy = ki(acc)
        farbe = F["schwarz"] if a in fest else F["gruen"]
        mk = "D" if a in fest else "o"
        ax.errorbar(info.mean(), acc.mean(), xerr=[[info.mean() - lx], [hx - info.mean()]],
                    yerr=[[acc.mean() - ly], [hy - acc.mean()]], fmt=mk, color=farbe, ms=4.5, lw=0.9, capsize=1.8,
                    mfc=farbe if a in fest else "white")
    verschiebung = {"id": (0.0, -0.75, "center"), "haar": (0.012, -0.55, "left"), "L0": (0.012, 0.35, "left"),
                    "L25": (-0.012, -0.55, "right"), "L50": (-0.012, -0.3, "right"), "L75": (-0.012, 0.3, "right"),
                    "L90": (0.0, 0.5, "center"), "L100": (0.0, -0.8, "center")}
    for a, (dx, dy, ha) in verschiebung.items():
        x, y = punkte[a]
        ax.text(x + dx, y + dy, namen[a], fontsize=6.8, ha=ha, va="center")
    ax.set_xlabel("Information pro Schuss in Bit (Mittel, 90-%-KI)")
    ax.set_ylabel("Genauigkeit bei exakter Auslese in %")
    ax.xaxis.set_major_formatter(fmt(1))
    ax.yaxis.set_major_formatter(fmt(0))
    ax.set_xlim(0.05, 0.72)
    ax.set_ylim(87.5, 98)
    ax.set_title("MNIST, 10 Seeds: Zielkonflikt Genauigkeit gegen Information")
    speichern(fig, "abb06_pareto_schuss")


# ------------------------------------------------------------------ Abb. 7: Sprachmodell (I-045-v2)
def abb07_sprache():
    stil8()
    d = lade("I-045-v2")
    z = [row for row in d["zeilen"] if row["teil"] == "mess"]
    par = d["auswertung"]["parameter"]
    arme = [("D_gelu", "dicht, GELU"), ("D_relu2", "dicht, ReLU²"), ("D_z2", "dicht, Quadrat z²"),
            ("L_z2", "niedriger Rang, z²"), ("S_gelu", "Fastfood, GELU"), ("Sz", "Fastfood, z²")]
    farben = {"D_gelu": F["grau"], "D_relu2": F["grau"], "D_z2": F["grau"], "L_z2": F["orange"], "S_gelu": F["himmel"],
              "Sz": F["gruen"]}
    fig, ax = plt.subplots(figsize=(BREITE, 2.9))
    for i, (a, name) in enumerate(arme):
        x = np.array([row["bpc"] for row in z if row["arm"] == a])
        lo, hi = ki(x)
        y = len(arme) - 1 - i
        ax.errorbar(x.mean(), y, xerr=[[x.mean() - lo], [hi - x.mean()]], fmt="o", color=farben[a], ms=5, lw=1.2,
                    capsize=2.5, mec=F["schwarz"], mew=0.6)
        ffn = par[a]["ffn"]
        ax.text(3.64, y, f"{komma(ffn / 1000, 1)} k" if ffn < 1e5 else f"{komma(ffn / 1e6, 1)} Mio.", fontsize=7,
                va="center", ha="right")
    ax.text(3.64, len(arme) - 0.35, "FFN-Parameter", fontsize=7, ha="right", va="center", fontweight="bold")
    ax.set_yticks(range(len(arme)), [a[1] for a in arme][::-1])
    ax.set_xlim(3.30, 3.66)
    ax.set_ylim(-0.6, len(arme) - 0.1)
    ax.set_xlabel("Testverlust in Bit je Zeichen (kleiner ist besser)\nMittel, 90-%-KI, 10 Seeds")
    ax.xaxis.set_major_formatter(fmt(1))
    ax.grid(axis="y", visible=False)
    ax.set_title("Kleines Sprachmodell (4 Lagen, d = 256, Deutsch)")
    speichern(fig, "abb07_sprachmodell")


if __name__ == "__main__":
    for fkt in (abb01_zelle, abb02_aequivalenz, abb03_nichtlinearitaet, abb04_effizienz, abb05_grenzen, abb06_pareto,
                abb07_sprache):
        fkt()
