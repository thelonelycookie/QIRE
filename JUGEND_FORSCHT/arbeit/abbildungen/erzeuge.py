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
    fig, ax = plt.subplots(figsize=(BREITE, 3.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fs = 6.1

    def kasten(x, y, b, h, text, farbe):
        ax.add_patch(FancyBboxPatch((x, y), b, h, boxstyle="round,pad=0.03,rounding_size=0.15", fc=farbe,
                                    ec="#222222", lw=0.9))
        ax.text(x + b / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#222222", linespacing=1.2)

    def pfeil(x0, y0, x1, y1, farbe="#222222", beide=False):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="<|-|>" if beide else "-|>", mutation_scale=8,
                                     lw=1.0, color=farbe))

    spalten = [(0.05, 1.75), (2.35, 3.05), (6.0, 1.9), (8.5, 1.45)]
    for (x, b), u in zip(spalten, ["Eingabe", "Mischung", "Auslese", "Kopf"]):
        ax.text(x + b / 2, 9.65, u, ha="center", va="center", fontsize=7.6, fontweight="bold")
    h = 2.3
    zeilen = [
        (6.1, "(a) QIRE-Zelle, gelernt", 8.7,
         ["Bild x\n256 Werte\n(16×16)", "Ry(θ)-Lagen\n+ CNOT-Ring\n32 Winkel\ngelernt", "Born-Regel\np = |ψ|²", "linear\n10 Klassen"],
         "#CFE7F5"),
        (1.7, "(b) feste Mischung (Fastfood)", 4.55,
         ["Bild x\n256 Werte\n(16×16)", "H · D₂ · H · D₁\nHadamard, feste\nVorzeichen,\n0 gelernt", "Quadrat\nz²", "linear\n10 Klassen"],
         "#CDEBDD"),
    ]
    for y, titel, ytitel, texte, mischfarbe in zeilen:
        ax.text(0.05, ytitel, titel, fontsize=7, style="italic", va="center")
        farben = ["#F2F2F2", mischfarbe, "#F9E3B0", "#F2F2F2"]
        for (x, b), t, fc in zip(spalten, texte, farben):
            kasten(x, y, b, h, t, fc)
        for i in range(3):
            x0 = spalten[i][0] + spalten[i][1]
            x1 = spalten[i + 1][0]
            pfeil(x0 + 0.03, y + h / 2, x1 - 0.03, y + h / 2)
    xm = spalten[1][0] + spalten[1][1] / 2
    pfeil(xm, 4.05, xm, 6.05, F["rot"], beide=True)
    ax.text(xm + 0.3, 5.05, "≡", fontsize=12, va="center", color=F["rot"], fontweight="bold")
    ax.text(5.0, 0.65, "gleich gut (Unterschied < 0,5 Prozentpunkte),\nWirkung klassisch",
            ha="center", va="center", fontsize=6.8, fontweight="bold", color=F["rot"], linespacing=1.3)
    speichern(fig, "abb01_qire_zelle")


# ------------------------------------------------------------------ Abb. 2: Äquivalenz (I-038 H-A, H-B, H-C)
def abb02_aequivalenz():
    stil8()
    d = lade("I-038")
    paare = [("qire", "haar_sq", "QIRE gelernt − Zufallsmischung"), ("qire", "qire_zufall", "QIRE gelernt − Zufallswinkel"),
             ("fastfood2", "haar_sq", "Fastfood − Zufallsmischung")]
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
    ax.set_xlabel("Differenz zu „Zufallsmischung + Quadrat“ in Prozentpunkten\n(Mittel, 90-%-KI, 20 Seeds; < 0 heißt schlechter)")
    ax.xaxis.set_major_formatter(fmt(0))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    speichern(fig, "abb03_nichtlinearitaet")


# ------------------------------------------------------------------ Abb. 4: Effizienz (I-039, I-041)
def abb04_effizienz():
    stil8()
    d = lade("I-039-v2")
    z = d["zeilen"]
    arme = [("b_ff", "Fastfood + Quadrat\n(110 Parameter, 882 Strukturbit)", F["gruen"], None),
            ("k3_abs", "gleiche Mischung, |z| statt Quadrat\n(882 Strukturbit)", F["himmel"], None),
            ("k1_lin", "lineare Schicht, gleiche\nPixelgruppierung (850 Bit)", F["grau"], None),
            ("d", "klassisch 5×5→3→10, 118 Param.\nkein fairer Vergleich (ohne Bits)", F["orange"], "///")]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(BREITE, 5.1), gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.62})
    for i, (a, name, farbe, schraff) in enumerate(arme):
        x = np.array([r["acc"][a] for r in z]) * 100
        lo, hi = ki(x)
        y = len(arme) - 1 - i
        ax1.barh(y, x.mean(), color=farbe, height=0.62, xerr=[[x.mean() - lo], [hi - x.mean()]], hatch=schraff,
                 edgecolor="white" if schraff else None,
                 error_kw={"ecolor": F["schwarz"], "capsize": 2.5, "lw": 1})
        ax1.text(x.mean() - 1.2, y, komma(x.mean(), 1), ha="right", va="center", fontsize=7, color="white",
                 fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="#333333", ec="none", alpha=0.55) if schraff else None)
    ax1.set_yticks(range(len(arme)), [a[1] for a in arme][::-1])
    ax1.set_xlim(60, 90)
    ax1.set_ylim(-0.6, len(arme) - 0.45)
    ax1.set_xlabel("Testgenauigkeit MNIST in % (Mittel, 90-%-KI, 20 Seeds)")
    ax1.xaxis.set_major_formatter(fmt(0))
    ax1.grid(axis="y", visible=False)
    ax1.set_title("(a) Genauigkeit bei gleichem Bitbudget")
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
    ax2.set_xlabel("Breite N der Schicht (Anzahl Eingänge)")
    ax2.set_ylabel("dicht ÷ Fastfood\n(> 1: Fastfood schneller)")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: komma(v, 0 if v >= 1 else 1)))
    ax2.set_ylim(0.03, 2e5)
    ax2.set_yticks([0.1, 1, 10, 100, 1000])
    ax2.legend(loc="upper left", frameon=False, fontsize=7)
    ax2.set_title("(b) Rechenzeit (CPU, 1 Thread)")
    speichern(fig, "abb04_effizienz")


# ------------------------------------------------------------------ Abb. 5: Grenzen (I-042-r, I-044-v3)
def abb05_grenzen():
    stil8()
    r = lade("I-042-r")["zeilen"]
    v3 = lade("I-044-v4")["zeilen"]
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
    ax1.set_title("(a) Eine Schicht mit N = 16.384 (15 Seeds)")
    # b) Epochenreihe CNN-Kopf
    eps = [4, 12, 24, 48]
    serien = [("Ks", "Strukturkopf (≈ 49 k Parameter)", F["gruen"], "o"), ("Klin", "linearer Kopf (≈ 10 k)", F["blau"], "s"),
              ("Kklein", "dichter Kopf, gleich groß (≈ 49,7 k)", F["orange"], "^")]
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
    ax2.set_title("(b) CNN mit strukturiertem Kopf (10 Seeds)")
    speichern(fig, "abb05_grenzen")


# ------------------------------------------------------------------ Abb. 6: Pareto Genauigkeit × Information (I-046)
def abb06_pareto():
    stil8()
    z = [row for row in lade("I-046")["zeilen"] if row["teil"] == "t"]
    z2 = [row for row in lade("I-046-v2")["zeilen"] if row["teil"] == "t"]

    def pkt(zz, a):
        zz = [row for row in zz if row["arm"] == a]
        return (np.array([row["I_C"] for row in zz]), np.array([row["acc_inf"] for row in zz]) * 100)

    fig, ax = plt.subplots(figsize=(BREITE, 3.6))

    def zeichne(zz, a, farbe, mk, voll, label=None):
        info, acc = pkt(zz, a)
        lx, hx = ki(info)
        ly, hy = ki(acc)
        ax.errorbar(info.mean(), acc.mean(), xerr=[[info.mean() - lx], [hx - info.mean()]],
                    yerr=[[acc.mean() - ly], [hy - acc.mean()]], fmt=mk, color=farbe, ms=4.8, lw=0.9, capsize=1.8,
                    mfc=farbe if voll else "white", label=label)
        return info.mean(), acc.mean()

    lam = {a: zeichne(z, a, F["gruen"], "o", False) for a in ("L0", "L25", "L50", "L75", "L90", "L100")}
    ax.plot([lam[a][0] for a in lam], [lam[a][1] for a in lam], "-", color=F["gruen"], lw=0.8, alpha=0.7, zorder=0)
    ax.errorbar([], [], fmt="o", color=F["gruen"], mfc="white", ms=4.8,
                label="gelernte Basis, 32.640 Parameter\n(kein fairer Gegner)")
    fest = {a: zeichne(z, a, F["schwarz"], "D", True) for a in ("id", "haar")}
    ax.errorbar([], [], fmt="D", color=F["schwarz"], ms=4.8, label="feste Basen, 0 Parameter")
    ff = {a: zeichne(z2, a, F["orange"], "s", True) for a in ("ff0", "ff25", "ff100")}
    ax.plot([ff[a][0] for a in ff], [ff[a][1] for a in ff], "-", color=F["orange"], lw=0.8, alpha=0.7, zorder=0)
    ax.errorbar([], [], fmt="s", color=F["orange"], ms=4.8, label="Fastfood-Basis, 384 Parameter\n(fairer Gegner)")
    notiz = [(lam["L0"], "stärker auf Genauigkeit", (6, 7)), (lam["L100"], "stärker auf Information", (-10, -16)),
             (fest["id"], "Pixelbasis", (6, -12)), (fest["haar"], "Zufallsbasis", (6, -12))]
    for (x, y), s, (dx, dy) in notiz:
        ax.annotate(s, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.8, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=F["grau"], shrinkA=0, shrinkB=3))
    ax.set_xlabel("Information pro Schuss in Bit (Mittel, 90-%-KI)")
    ax.set_ylabel("Genauigkeit bei exakter Auslese in %")
    ax.xaxis.set_major_formatter(fmt(1))
    ax.yaxis.set_major_formatter(fmt(0))
    ax.set_xlim(0.05, 0.75)
    ax.set_ylim(84.2, 98.5)
    ax.legend(loc="lower left", frameon=False, fontsize=6.6, labelspacing=0.5, bbox_to_anchor=(0.0, -0.01))
    ax.set_title("MNIST, 10 Seeds: Genauigkeit gegen Information")
    speichern(fig, "abb06_pareto_schuss")


# ------------------------------------------------------------------ Abb. 7: Sprachmodell (I-045-v2, I-045-v5)
def _sprache_panel(ax, zeilen, par, arme, farben, xlim, xticks, titel, xlabel, xtxt):
    for i, (a, name) in enumerate(arme):
        x = np.array([row["bpc"] for row in zeilen(a)])
        lo, hi = ki(x)
        y = len(arme) - 1 - i
        ax.errorbar(x.mean(), y, xerr=[[x.mean() - lo], [hi - x.mean()]], fmt="o", color=farben[a], ms=5, lw=1.2,
                    capsize=2.5, mec=F["schwarz"], mew=0.6)
        ffn = par[a]["ffn"]
        ax.text(xtxt, y, f"{komma(ffn / 1000, 1)} k" if ffn < 1e6 else f"{komma(ffn / 1e6, 1)} Mio.", fontsize=7,
                va="center", ha="right")
    ax.text(xtxt, len(arme) - 0.35, "FFN-Parameter", fontsize=7, ha="right", va="center", fontweight="bold")
    ax.set_yticks(range(len(arme)), [a[1] for a in arme][::-1])
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(-0.6, len(arme) - 0.1)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(fmt(1))
    ax.grid(axis="y", visible=False)
    ax.set_title(titel)


def abb07_sprache():
    stil8()
    d = lade("I-045-v2")
    z = [row for row in d["zeilen"] if row["teil"] == "mess"]
    arme = [("D_gelu", "dicht + GELU"), ("D_relu2", "dicht + ReLU²"), ("D_z2", "dicht + z²"),
            ("L_z2", "niedriger Rang + z²"), ("S_gelu", "Fastfood + GELU"), ("Sz", "Fastfood + z²")]
    farben = {"D_gelu": F["grau"], "D_relu2": F["grau"], "D_z2": F["grau"], "L_z2": F["orange"], "S_gelu": F["himmel"],
              "Sz": F["gruen"]}
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(BREITE, 5.6), gridspec_kw={"hspace": 0.78})
    _sprache_panel(ax1, lambda a: [r for r in z if r["arm"] == a], d["auswertung"]["parameter"], arme, farben,
                   (3.30, 3.80), [3.3, 3.4, 3.5, 3.6],
                   "(a) Früh im Training: 1.000 Schritte",
                   "Testverlust in Bit je Zeichen (kleiner ist besser)\nMittel, 90-%-KI, 10 Seeds", 3.79)
    v5 = lade("I-045-v5")
    z5 = [row for row in v5["zeilen"] if row["teil"] == "mess" and row["d"] == 256 and row["T"] == 16000
          and row["anteil"] == 1.0]
    par5 = {a: v5["auswertung"]["parameter"][f"{a}|256"] for a in ("Sz", "Df_z2", "Di_z2", "Dk_z2", "D_gelu")}
    arme5 = [("D_gelu", "dicht + GELU"), ("Df_z2", "dicht + z², gleicher Rechenaufwand"), ("Di_z2", "dicht + z², gleiche Operationszahl"),
             ("Dk_z2", "dicht + z², gleiche Parameter"), ("Sz", "Fastfood + z²")]
    farben5 = {"D_gelu": F["grau"], "Df_z2": F["grau"], "Di_z2": F["orange"], "Dk_z2": F["himmel"], "Sz": F["gruen"]}
    _sprache_panel(ax2, lambda a: [r for r in z5 if r["arm"] == a], par5, arme5, farben5,
                   (2.0, 2.55), [2.0, 2.1, 2.2, 2.3, 2.4],
                   "(b) Volles Training: 16.000 Schritte",
                   "Testverlust in Bit je Zeichen (kleiner ist besser)\nMittel, 90-%-KI, 8 Seeds", 2.54)
    speichern(fig, "abb07_sprachmodell")


if __name__ == "__main__":
    for fkt in (abb01_zelle, abb02_aequivalenz, abb03_nichtlinearitaet, abb04_effizienz, abb05_grenzen, abb06_pareto,
                abb07_sprache):
        fkt()
