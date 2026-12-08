#!/usr/bin/env python3
"""Bilder für den QIRE-Vortrag in der Jugend-forscht-AG (Stand 07.12.2026).

Aufruf:
    python3 JUGEND_FORSCHT/praesentation/bilder.py            # zeichnet alle 16 PNGs nach bilder/
    python3 JUGEND_FORSCHT/praesentation/bilder.py --pruefe   # druckt die Kernzahlen aus den JSONs

Regeln (STYLESHEET.md): 12,0 x 5,6 Zoll, 300 dpi, Schrift Carlito >= 18 pt, keine Legenden, kein Bildtitel,
Farben nur Orange (QIRE), Blau (dicht), Grau (neutral), Rot (versagt); Pastell nur in Ablaufbildern.
Alle Zahlen kommen aus INSTITUT/ergebnisse/*.json (neueste Datei je ID, über lade()) oder sind in
KERNAUSSAGE_2026-11-15.md / LABORBUCH.md / agenda.json / ZEITLEISTE.md belegt (Quelle jeweils im Kommentar).
Nichts wird neu gerechnet außer Mittelwerten und 90-%-KIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HIER = Path(__file__).resolve().parent
WURZEL = HIER.parents[1]
AUS = HIER / "bilder"
sys.path.insert(0, str(WURZEL / "JUGEND_FORSCHT" / "arbeit" / "abbildungen"))
import erzeuge as E  # noqa: E402  (lade, ki, diff_pp)

lade, ki, diff_pp = E.lade, E.ki, E.diff_pp

# ---------------------------------------------------------------- Farben (STYLESHEET §3)
ORANGE, BLAU, GRAU, ROT = "#F28E2B", "#4A72A8", "#BBBBBB", "#D62728"
P_EIN, P_AUS, P_NEU = "#BFE4F7", "#CDE8D0", "#FFE0B5"
DUNKEL = "#444444"
SCHWARZ = "#000000"

B, H = 12.0, 5.6  # Zoll


def stil():
    plt.rcParams.update({"savefig.bbox": "standard", "savefig.pad_inches": 0.0,
        "font.family": "Carlito", "font.size": 18, "axes.labelsize": 20, "xtick.labelsize": 18,
        "ytick.labelsize": 18, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": DUNKEL, "axes.linewidth": 1.5, "xtick.color": SCHWARZ, "ytick.color": SCHWARZ,
        "text.color": SCHWARZ, "axes.labelcolor": SCHWARZ, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "mathtext.fontset": "custom", "mathtext.rm": "Carlito", "mathtext.it": "Carlito:italic",
        "mathtext.bf": "Carlito:bold", "mathtext.cal": "Carlito", "mathtext.sf": "Carlito", "mathtext.tt": "Carlito", "mathtext.default": "regular",
    })


def komma(x, st=1):
    return f"{x:.{st}f}".replace(".", ",").replace("-", "−")


def punkte(n):
    """Tausenderpunkt: 16384 -> '16.384'."""
    return f"{int(round(n)):,}".replace(",", ".")


def vz(x, st=2, einheit=""):
    return ("+" if x > 0 else "") + komma(x, st).replace("-", "−") + einheit


def leinwand():
    """Zeichenfläche in Zoll-Koordinaten (0..12, 0..5.6) ohne Achsen."""
    fig = plt.figure(figsize=(B, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, B)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def daten_achse(links=2.6, unten=1.0, rechts=0.3, oben=0.3):
    fig = plt.figure(figsize=(B, H))
    ax = fig.add_axes([links / B, unten / H, (B - links - rechts) / B, (H - unten - oben) / H])
    return fig, ax


def speichern(fig, name):
    AUS.mkdir(exist_ok=True)
    fig.savefig(AUS / f"{name}.png", dpi=300)
    plt.close(fig)
    print("geschrieben:", name)


def kasten(ax, x, y, w, h, text="", fc="white", ec=DUNKEL, lw=1.5, fs=20, bold=False, farbe=SCHWARZ, r=0.12):
    """Abgerundeter Kasten, (x, y) = Mitte."""
    ax.add_patch(FancyBboxPatch((x - w / 2 + r, y - h / 2 + r), w - 2 * r, h - 2 * r,
                                boxstyle=f"round,pad={r},rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=2))
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
                color=farbe, zorder=3, linespacing=1.15)


def pfeil(ax, x0, y0, x1, y1, lw=2.2, farbe=SCHWARZ, stil_="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=stil_, mutation_scale=22, lw=lw, color=farbe,
                                 shrinkA=0, shrinkB=0, zorder=4))


def hadamard(n):
    h = np.array([[1]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def raster(ax, x0, y0, seite, matrix, farbe_voll, farbe_leer="white", gitter=GRAU, lw=1.0):
    """Matrix als Kästchen; matrix: Werte 0..1 (Füllstärke) oder bool. Linke untere Ecke (x0, y0), Gesamtseite `seite`."""
    n = matrix.shape[0]
    z = seite / n
    for i in range(n):
        for j in range(n):
            v = float(matrix[i, j])
            fc = farbe_leer if v <= 0 else farbe_voll
            alpha = 1.0 if v <= 0 else v
            ax.add_patch(Rectangle((x0 + j * z, y0 + seite - (i + 1) * z), z, z, fc=fc, ec=gitter, lw=lw,
                                   alpha=1.0, zorder=2))
            if 0 < v < 1:  # abgestufte Füllung: Kästchen weiß überdecken, dann getönt füllen
                ax.add_patch(Rectangle((x0 + j * z, y0 + seite - (i + 1) * z), z, z, fc="white", ec="none", zorder=2.1))
                ax.add_patch(Rectangle((x0 + j * z, y0 + seite - (i + 1) * z), z, z, fc=farbe_voll, ec=gitter, lw=lw,
                                       alpha=alpha, zorder=2.2))


# ============================================================== Bilder
def f01_titel():
    fig, ax = leinwand()
    had = (hadamard(16) > 0).astype(float)
    seite = 5.0
    raster(ax, 0.9, 0.3, seite, had, ORANGE, gitter=GRAU, lw=0.8)
    ax.text(6.9, 3.35, "QIRE", fontsize=96, fontweight="bold", va="center", ha="left")
    ax.text(6.95, 2.2, "feste Mischung statt\ngelernter Zahlen", fontsize=30, va="center", ha="left",
            linespacing=1.2, color=DUNKEL)
    speichern(fig, "f01_titel")


def f02_problem():
    fig, ax = leinwand()
    ns = [(256, "65.536"), (1024, "1,05 Mio."), (4096, "16,8 Mio.")]
    maxseite = 3.5
    mitten = [1.35, 4.05, 8.6]
    unten = 1.55
    for (n, zahl), xm in zip(ns, mitten):
        s = maxseite * n / 4096
        ax.add_patch(Rectangle((xm - s / 2, unten), s, s, fc=BLAU, ec="none", zorder=2))
        ax.text(xm, unten - 0.3, f"N = {punkte(n)}", ha="center", va="top", fontsize=22, fontweight="bold")
        ax.text(xm, unten - 0.78, f"{zahl} Zahlen", ha="center", va="top", fontsize=22)
    ax.text(0.2, 5.2, "Eine Schicht des Netzes: N × N gelernte Zahlen", fontsize=22, va="center", ha="left", color=DUNKEL)
    speichern(fig, "f02_problem")


def f03_inspiration():
    fig, ax = leinwand()
    ys = [3.55, 2.65, 1.75]
    x_ein, x_h, x_m, x_z = 1.2, 4.3, 7.2, 10.6
    # Leitungen
    for y in ys:
        ax.plot([1.7, x_m + 0.4], [y, y], color=DUNKEL, lw=2, zorder=1)
    kasten(ax, 0.95, 2.65, 1.5, 2.6, "Ein-\ngabe", fc=P_EIN, fs=22, bold=True)
    for y in ys:
        kasten(ax, x_h, y, 0.8, 0.7, "H", fc="white", fs=26, bold=True)
        kasten(ax, x_m, y, 0.8, 0.7, "", fc="white")
        # Messsymbol: Halbkreis plus Zeiger
        t = np.linspace(0, np.pi, 40)
        ax.plot(x_m + 0.26 * np.cos(t), y - 0.12 + 0.26 * np.sin(t), color=SCHWARZ, lw=2, zorder=5)
        ax.plot([x_m, x_m + 0.2], [y - 0.12, y + 0.14], color=SCHWARZ, lw=2, zorder=5)
    ax.text(x_h, 4.45, "mischen", ha="center", va="center", fontsize=24, fontweight="bold")
    ax.text(x_m, 4.45, "messen", ha="center", va="center", fontsize=24, fontweight="bold")
    pfeil(ax, 7.9, 2.65, 9.25, 2.65)
    kasten(ax, x_z, 2.65, 2.2, 1.3, "$|z|^2$", fc=P_AUS, fs=40)
    ax.text(x_z, 1.55, "Wahrscheinlichkeit", ha="center", va="center", fontsize=22)
    ax.text(6.0, 0.5, "Quantenschaltkreis (Schema)", ha="center", va="center", fontsize=22, color=DUNKEL)
    speichern(fig, "f03_inspiration")


def f04_idee():
    fig, ax = leinwand()
    rng = np.random.default_rng(7)
    n = 8
    dicht = rng.uniform(0.25, 1.0, (n, n))
    had = (hadamard(n) > 0).astype(float)
    seite = 3.2
    y0 = 1.45
    xl, xr = 0.9, 7.8
    raster(ax, xl, y0, seite, dicht, BLAU)
    raster(ax, xr, y0, seite, had, ORANGE)
    pfeil(ax, xl + seite + 0.35, y0 + seite / 2, xr - 0.35, y0 + seite / 2, lw=3)
    ax.text(xl + seite / 2, y0 + seite + 0.45, "dicht", ha="center", va="center", fontsize=28, fontweight="bold", color=BLAU)
    ax.text(xr + seite / 2, y0 + seite + 0.45, "festes Muster", ha="center", va="center", fontsize=28,
            fontweight="bold", color=ORANGE)
    ax.text(xl + seite / 2, y0 - 0.38, "jede Zahl gelernt", ha="center", va="center", fontsize=22)
    ax.text(xl + seite / 2, y0 - 0.88, "$N^2$ Parameter", ha="center", va="center", fontsize=24, fontweight="bold")
    ax.text(xr + seite / 2, y0 - 0.38, "nichts gelernt", ha="center", va="center", fontsize=22)
    ax.text(xr + seite / 2, y0 - 0.88, "0 Parameter · N log N Rechnungen", ha="center", va="center",
            fontsize=24, fontweight="bold")
    speichern(fig, "f04_idee")


def _punkte_zeilen(ax, zeilen, d, xlim):
    """Zeilen: (Beschriftung, [(a, b), ...] je Datensatz)."""


def f05_aequivalenz():
    d = lade("I-038")
    paare = [("qire", "haar_sq", "gelernte QIRE-Zelle\nvs. feste Mischung"),
             ("qire", "qire_zufall", "gelernte Winkel\nvs. zufällige Winkel"),
             ("fastfood2", "haar_sq", "Fastfood (billig)\nvs. feste Mischung")]
    fig, ax = daten_achse(links=4.0, unten=1.15, rechts=0.4, oben=0.2)
    ax.axvspan(-0.5, 0.5, color=GRAU, alpha=0.35, lw=0, zorder=0)
    ax.axvline(0, color=DUNKEL, lw=1.5, zorder=1)
    spez = [("mnist", "MNIST", "o", 0.2), ("fashion_mnist", "Fashion", "s", -0.2)]
    for i, (a, b, name) in enumerate(paare):
        y = len(paare) - 1 - i
        for ds, dsname, mk, off in spez:
            x = diff_pp(d["zeilen"][ds], a, b)
            lo, hi = ki(x)
            ax.errorbar(x.mean(), y + off, xerr=[[x.mean() - lo], [hi - x.mean()]], fmt=mk, color=ORANGE, ms=11,
                        capsize=5, lw=2.6, capthick=2.6, mec=ORANGE, zorder=3)
            if i == 0:
                ax.text(0.56, y + off, dsname, va="center", ha="left", fontsize=18, color=DUNKEL)
        ax.text(-0.9, y, name, ha="right", va="center", fontsize=20)
    ax.text(0, 2.62, "kein Unterschied (±0,5)", ha="center", va="bottom", fontsize=20, color=DUNKEL)
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(-0.6, 2.95)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_xticklabels(["−0,5", "0", "+0,5"])
    ax.set_xlabel("Unterschied in Genauigkeit (Prozentpunkte)", fontsize=20)
    speichern(fig, "f05_aequivalenz")


def f06_struktur():
    d = lade("I-038")
    arme = [("pix_softmax", "ohne Mischung\n(Pixel direkt)", BLAU),
            ("ident_sq", "ohne Mischung\n+ Quadrat", BLAU),
            ("haar_lin", "nur Mischung", GRAU),
            ("haar_relu", "Mischung + ReLU", ORANGE),
            ("haar_tanh", "Mischung + tanh", ORANGE),
            ("haar_abs", "Mischung + $|z|$", ORANGE)]
    fig, ax = daten_achse(links=3.7, unten=1.15, rechts=0.3, oben=0.2)
    ax.axvline(0, color=DUNKEL, lw=1.5, zorder=1)
    spez = [("mnist", "MNIST", "o", 0.2), ("fashion_mnist", "Fashion", "s", -0.2)]
    for i, (a, name, farbe) in enumerate(arme):
        y = len(arme) - 1 - i
        for ds, dsname, mk, off in spez:
            x = diff_pp(d["zeilen"][ds], a, "haar_sq")
            lo, hi = ki(x)
            ax.errorbar(x.mean(), y + off, xerr=[[x.mean() - lo], [hi - x.mean()]], fmt=mk, color=farbe, ms=10,
                        capsize=4.5, lw=2.4, capthick=2.4, mec=farbe, zorder=3)
            if i == 0:
                ax.text(x.mean() + 0.35 if ds == "mnist" else x.mean() + 0.35, y + off, dsname, va="center", ha="left",
                        fontsize=18, color=DUNKEL)
        ax.text(-4.65, y, name, ha="right", va="center", fontsize=20)
    ax.text(0.12, 5.55, "Mischung + Quadrat\n(Vergleichswert 0)", ha="left", va="center", fontsize=18, color=DUNKEL)
    ax.set_xlim(-4.6, 1.8)
    ax.set_ylim(-0.6, 6.1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-4, -3, -2, -1, 0, 1])
    ax.set_xticklabels(["−4", "−3", "−2", "−1", "0", "+1"])
    ax.set_xlabel("schlechter als „Mischung + Quadrat“ (Prozentpunkte)", fontsize=20)
    speichern(fig, "f06_struktur")


def _fashion16384():
    """I-042-r (15 Seeds), Fashion 32x32, N = 16384: A = dicht, B = Fastfood + z²."""
    z = lade("I-042-r")["zeilen"]["fashion32"]["16384"]
    a = np.array([r["A"] for r in z]) * 100
    b = np.array([r["B"] for r in z]) * 100
    return a, b


def _param_dicht16384():
    """I-042 Zeitmessung: parameter_schicht der dichten Schicht (A) bei N = 16384 (Fashion): 16.793.600."""
    for r in lade("I-042")["zeitmessung"]["roh"]:
        if r["datensatz"] == "fashion32" and r["N"] == 16384 and r["arm"] == "A":
            return r["parameter_schicht"]
    raise KeyError


def f07_fashion():
    a, b = _fashion16384()
    pa = _param_dicht16384()
    fig = plt.figure(figsize=(B, H))
    axl = fig.add_axes([0.8 / B, 1.35 / H, 4.6 / B, 3.55 / H])
    axr = fig.add_axes([7.0 / B, 1.35 / H, 4.6 / B, 3.55 / H])
    # links: Parameter der Schicht
    axl.bar([0], [pa / 1e6], 0.7, color=BLAU)
    axl.bar([1], [0.0], 0.7, color=ORANGE)
    axl.plot([0.65, 1.35], [0.0, 0.0], color=ORANGE, lw=7, solid_capstyle="butt", zorder=3)
    axl.text(0, pa / 1e6 + 0.5, f"{komma(pa / 1e6, 1)} Mio.", ha="center", va="bottom", fontsize=30, fontweight="bold")
    axl.text(1, 0.8, "0", ha="center", va="bottom", fontsize=30, fontweight="bold")
    axl.grid(False)
    axl.set_ylim(0, 21)
    axl.set_xlim(-0.6, 1.6)
    axl.set_yticks([])
    axl.spines["left"].set_visible(False)
    axl.set_xticks([0, 1])
    axl.set_xticklabels(["dicht", "fest (Fastfood)"], fontsize=22)
    axl.set_title("gelernte Parameter", fontsize=24, fontweight="bold", loc="center", pad=14)
    # rechts: Genauigkeit
    for x, w, f in ((0, a, BLAU), (1, b, ORANGE)):
        lo, hi = ki(w)
        axr.bar([x], [w.mean()], 0.7, color=f, yerr=[[w.mean() - lo], [hi - w.mean()]],
                error_kw={"ecolor": SCHWARZ, "capsize": 6, "lw": 2})
        axr.text(x, 8, komma(w.mean(), 1) + " %", ha="center", va="bottom", fontsize=30, fontweight="bold",
                 color="white")
    axr.grid(False)
    axr.set_ylim(0, 100)
    axr.set_xlim(-0.6, 1.6)
    axr.set_yticks([])
    axr.spines["left"].set_visible(False)
    axr.set_xticks([0, 1])
    axr.set_xticklabels(["dicht", "fest (Fastfood)"], fontsize=22)
    axr.set_title("Genauigkeit (Fashion-MNIST)", fontsize=24, fontweight="bold", loc="center", pad=14)
    diff = float((b - a).mean())
    fig.text(6.05 / B, 4.3 / H, f"{vz(diff, 2)} pp", ha="center", va="center", fontsize=34, fontweight="bold")
    fig.text(6.05 / B, 3.7 / H, "gleich gut", ha="center", va="center", fontsize=22, color=DUNKEL)
    speichern(fig, "f07_fashion")


def f08_zeit():
    zm = lade("I-041")["zeitmessung"]["zusammenfassung"]
    Ns = sorted(int(k) for k in zm["batch1"]["verhaeltnis"])
    v1 = [zm["batch1"]["verhaeltnis"][str(n)] for n in Ns]
    v64 = [zm["batch64"]["verhaeltnis"][str(n)] for n in Ns]
    fig, ax = daten_achse(links=1.45, unten=1.3, rechts=2.5, oben=0.25)
    ax.axhspan(1, 400, color=ORANGE, alpha=0.10, lw=0, zorder=0)
    ax.axhline(1, color=DUNKEL, lw=2, zorder=1)
    ax.plot(Ns, v1, "o-", color=ORANGE, lw=4, ms=11, zorder=3)
    ax.plot(Ns, v64, "s--", color=ORANGE, lw=3, ms=10, zorder=3, mfc="white", mew=2.5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_ylim(0.03, 400)
    ax.set_xlim(180, 20000)
    ax.set_xticks(Ns)
    ax.set_xticklabels([punkte(n) if n >= 4096 else "" for n in Ns])
    ax.minorticks_off()
    for n in (256, 1024):
        ax.text(n, 0.0185, punkte(n), ha="center", va="top", fontsize=18)
    ax.set_yticks([0.1, 1, 10, 100])
    ax.set_yticklabels(["0,1", "1", "10", "100"])
    ax.set_xlabel("Breite N der Schicht", fontsize=20, labelpad=14)
    ax.set_ylabel("dicht ÷ Fastfood (Zeit)", fontsize=20)
    ax.text(300, 3.2, "Fastfood schneller", fontsize=22, fontweight="bold", color=ORANGE, va="center")
    ax.text(3500, 0.12, "dicht schneller", fontsize=22, color=DUNKEL, va="center")
    ax.text(Ns[-1] * 1.12, v1[-1], f"{komma(v1[-1], 0)}×\nein Beispiel", fontsize=22, fontweight="bold", va="center",
            color=ORANGE, linespacing=0.95)
    ax.text(Ns[-1] * 1.12, v64[-1] * 0.78, f"{komma(v64[-1], 1)}×\n64 Beispiele", fontsize=22, fontweight="bold",
            va="center", color=ORANGE, linespacing=0.95)
    ax.text(1000, 1.0, "", fontsize=1)
    speichern(fig, "f08_zeit")


def _sprache_v5(d=512, T=16000):
    v5 = lade("I-045-v5")
    z = [r for r in v5["zeilen"] if r["teil"] == "mess" and r["d"] == d and r["T"] == T and r["anteil"] == 1.0]
    return v5, z


def f09_sprache():
    v5, z = _sprache_v5(512, 16000)
    # Parameterzahlen d = 512: Sz 43.008 (= "43 k"), Df_z2 2.380.048 (= "2,38 Mio."), D_gelu 8.398.848 (KERNAUSSAGE §2 Nr. 6)
    arme = [("D_gelu", "dicht", BLAU), ("Df_z2", "dicht, gleicher\nRechenaufwand", BLAU), ("Sz", "Fastfood", ORANGE)]
    fig, ax = daten_achse(links=3.0, unten=1.2, rechts=3.2, oben=0.3)
    for i, (a, name, f) in enumerate(arme):
        y = len(arme) - 1 - i
        x = np.array([r["bpc"] for r in z if r["arm"] == a])
        lo, hi = ki(x)
        ax.errorbar(x.mean(), y, xerr=[[x.mean() - lo], [hi - x.mean()]], fmt="o", color=f, ms=18, capsize=7, lw=3,
                    mec=f, zorder=3)
        ax.text(x.mean(), y + 0.33, komma(x.mean(), 2), ha="center", va="bottom", fontsize=22, fontweight="bold", color=f)
        ffn = v5["auswertung"]["parameter"][f"{a}|512"]["ffn"]
        txt = f"{komma(ffn / 1e6, 2)} Mio." if ffn >= 1e6 else f"{komma(ffn / 1e3, 0)} k"
        ax.text(2.268, y, txt, ha="left", va="center", fontsize=28, fontweight="bold", color=f, clip_on=False)
        ax.text(1.975, y, name, ha="right", va="center", fontsize=22, clip_on=False)
    ax.text(2.268, 2.55, "Parameter der\nFFN-Schicht", ha="left", va="center", fontsize=20, color=DUNKEL, clip_on=False)
    ax.set_xlim(2.0, 2.26)
    ax.set_ylim(-0.6, 2.9)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([2.0, 2.1, 2.2])
    ax.set_xticklabels(["2,0", "2,1", "2,2"])
    ax.set_xlabel("Fehler in Bit je Zeichen (kleiner ist besser)", fontsize=20)
    speichern(fig, "f09_sprache")


def f10_kein_quanten():
    fig, ax = leinwand()
    y = 3.35
    kasten(ax, 1.9, y, 3.0, 1.5, "Quanten-\nschaltkreis", fc="white", fs=24, bold=True)
    ax.text(3.95, y, "=", ha="center", va="center", fontsize=48, fontweight="bold")
    kasten(ax, 6.25, y, 3.5, 1.5, "Hadamard-Matrix\n× Vektor", fc=P_NEU, ec=ORANGE, fs=24, bold=True)
    pfeil(ax, 8.1, y, 9.0, y)
    kasten(ax, 10.45, y, 2.6, 1.5, "klassisch\nnachrechenbar", fc=P_AUS, fs=24, bold=True)
    ax.text(6.0, 1.55, "Wirkung klassisch erklärbar (I-038)", ha="center", va="center", fontsize=32,
            fontweight="bold", color=ROT)
    ax.text(6.0, 0.75, "kein Quantenvorteil belegt", ha="center", va="center", fontsize=26, color=ROT)
    speichern(fig, "f10_kein_quanten")


def f11_cifar():
    r = lade("I-042-r")["zeilen"]
    fig = plt.figure(figsize=(B, H))
    ax = fig.add_axes([0.7 / B, 1.55 / H, 10.6 / B, 3.7 / H])
    gruppen = [("CIFAR-10 (Farbfotos)", r["cifar10"]["16384"], 0.0), ("Fashion-MNIST (Kleidung)", r["fashion32"]["16384"], 4.4)]
    br = 1.35
    diffs = []
    for name, zz, x0 in gruppen:
        a = np.array([q["A"] for q in zz]) * 100
        b = np.array([q["B"] for q in zz]) * 100
        diffs.append(float((b - a).mean()))
        for dx, w, f, lab in ((-0.75, a, BLAU, "dicht"), (0.75, b, ORANGE, "Fastfood")):
            lo, hi = ki(w)
            ax.bar([x0 + dx], [w.mean()], br, color=f, yerr=[[w.mean() - lo], [hi - w.mean()]],
                   error_kw={"ecolor": SCHWARZ, "capsize": 6, "lw": 2})
            ax.text(x0 + dx, 6, komma(w.mean(), 1) + " %", ha="center", va="bottom", fontsize=26, fontweight="bold",
                    color="white")
            ax.text(x0 + dx, -4, lab, ha="center", va="top", fontsize=22)
        ax.text(x0, -17, name, ha="center", va="top", fontsize=22, fontweight="bold")
    ax.text(0.0, 80, f"{vz(diffs[0], 2)} pp", ha="center", va="center", fontsize=40, fontweight="bold", color=ROT)
    ax.text(4.4, 115, f"{vz(diffs[1], 2)} pp", ha="center", va="center", fontsize=40, fontweight="bold", color=DUNKEL)
    ax.text(4.4, 101, "gleichauf", ha="center", va="center", fontsize=22, color=DUNKEL)
    ax.set_ylim(0, 126)
    ax.set_xlim(-1.9, 6.3)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_clip_on(False)
    speichern(fig, "f11_cifar")


def f12_frueh():
    v2 = lade("I-045-v2")
    z2 = [r for r in v2["zeilen"] if r["teil"] == "mess"]
    v5 = lade("I-045-v5")
    z5 = [r for r in v5["zeilen"] if r["teil"] == "mess" and r["d"] == 256 and r["anteil"] == 1.0]

    def mw(zz, a):
        x = np.array([r["bpc"] for r in zz if r["arm"] == a])
        return x.mean(), ki(x)

    t = [1000, 4000, 16000]
    dicht, ff = [], []
    # 1.000 Schritte (I-045-v2, 10 Seeds): bestes dichtes Modell = niedrigster Mittelwert aus D_gelu/D_relu2/D_z2
    best = min(("D_gelu", "D_relu2", "D_z2"), key=lambda a: mw(z2, a)[0])
    dicht.append(mw(z2, best)[0])
    ff.append(mw(z2, "Sz")[0])
    # 4.000 und 16.000 Schritte (I-045-v5, d = 256, 8 Seeds): dichtes Modell = D_gelu (volle Breite)
    for T in (4000, 16000):
        zz = [r for r in z5 if r["T"] == T]
        dicht.append(mw(zz, "D_gelu")[0])
        ff.append(mw(zz, "Sz")[0])
    fig, ax = daten_achse(links=1.3, unten=1.15, rechts=2.9, oben=0.3)
    ax.plot(t, dicht, "o-", color=BLAU, lw=4, ms=13, zorder=3)
    ax.plot(t, ff, "o-", color=ORANGE, lw=4, ms=13, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks(t)
    ax.set_xticklabels([punkte(x) for x in t])
    ax.minorticks_off()
    ax.set_xlim(650, 24000)
    ax.set_ylim(1.9, 3.7)
    ax.set_yticks([2, 2.5, 3, 3.5])
    ax.set_yticklabels(["2,0", "2,5", "3,0", "3,5"])
    ax.set_xlabel("Trainingsschritte", fontsize=20)
    ax.set_ylabel("Fehler (Bit je Zeichen,\nkleiner ist besser)", fontsize=20)
    ax.text(16000 * 1.12, ff[2], "Fastfood", fontsize=24, fontweight="bold", color=ORANGE, va="center")
    ax.text(16000 * 1.12, dicht[2] - 0.05, "dicht", fontsize=24, fontweight="bold", color=BLAU, va="center")
    ax.annotate("Fastfood vorn", (1000, ff[0]), xytext=(1000, ff[0] - 0.33), fontsize=22, color=ORANGE, ha="center",
                va="center", fontweight="bold")
    ax.annotate("dicht vorn", (16000, dicht[2]), xytext=(5200, 2.12), fontsize=22, color=BLAU, ha="center",
                va="center", fontweight="bold")
    speichern(fig, "f12_frueh")
    return t, dicht, ff, best


def f13_arbeitsweise():
    fig, ax = leinwand()
    n_erledigt = sum(1 for p in json.loads((WURZEL / "INSTITUT" / "agenda.json").read_text())["punkte"]
                     if p["status"] == "erledigt")
    xs = [1.65, 4.55, 7.45, 10.35]
    y = 3.9
    texte = ["Vorregistrierung", "Lauf", "Auswertung", "Laborbuch"]
    fcs = [P_EIN, P_NEU, P_NEU, P_AUS]
    ecs = [DUNKEL, ORANGE, ORANGE, DUNKEL]
    for x, t, f, e in zip(xs, texte, fcs, ecs):
        kasten(ax, x, y, 2.55, 1.15, t, fc=f, ec=e, fs=22, bold=True)
    for a, b in zip(xs[:-1], xs[1:]):
        pfeil(ax, a + 1.32, y, b - 1.32, y)
    unter = ["Frage und Maßstab\nvor dem Rechnen", "4 Kerne · PC · Raven\n(Rechenzentrum)", "nach festen Regeln",
             "auch Fehlschläge\nstehen drin"]
    for x, t in zip(xs, unter):
        ax.text(x, 2.85, t, ha="center", va="top", fontsize=19, color=DUNKEL, linespacing=1.15)
    ax.text(6.0, 1.05, f"{n_erledigt} Versuche abgeschlossen", ha="center", va="center", fontsize=40, fontweight="bold")
    speichern(fig, "f13_arbeitsweise")
    return n_erledigt


def f14_offen():
    fig, ax = leinwand()
    karten = [("I-053", "Strukturkopf im Bild-\nnetz: stimmt der\nfrühere Vorsprung?", "offen", "Ergebnis steht aus"),
              ("I-043-1B", "Fastfood-Adapter im\n1-Mrd.-Sprachmodell\ngegen LoRA", "fertig", "knapp schlechter\n(−0,002 nats)"),
              ("I-050 / I-051", "Gewichte des Sprach-\nmodells komprimieren", "fertig", "Mischung hilft\nbei 2 Bit")]
    xs = [2.15, 6.0, 9.85]
    for x, (kid, was, status, erg) in zip(xs, karten):
        kasten(ax, x, 2.9, 3.5, 4.5, "", fc="white", ec=DUNKEL, lw=2, r=0.15)
        ax.text(x, 4.6, kid, ha="center", va="center", fontsize=30, fontweight="bold")
        ax.text(x, 3.45, was, ha="center", va="center", fontsize=19, linespacing=1.2)
        ax.text(x, 2.35, status, ha="center", va="center", fontsize=28, fontweight="bold",
                color=ORANGE if status == "offen" else DUNKEL)
        ax.text(x, 1.45, erg, ha="center", va="center", fontsize=19, color=DUNKEL, linespacing=1.2)
    speichern(fig, "f14_offen")


def f15_zeitstrahl():
    fig, ax = leinwand()
    ereignisse = [("heute", "07.12.", True), ("Rechen-\nschluss", "03.01.", True), ("Abgabe\nArbeit", "Januar ?", False),
                  ("Regional-\nwettbewerb", "Februar ?", False), ("Landes-\nwettbewerb", "April ?", False),
                  ("Bundes-\nfinale", "27.–30.05.", True)]
    xs = np.linspace(1.0, 11.0, len(ereignisse))
    y = 3.0
    ax.plot([0.3, 11.7], [y, y], color=DUNKEL, lw=3, zorder=1)
    for x, (name, datum, sicher) in zip(xs, ereignisse):
        ax.plot([x], [y], "o", ms=22, mfc=SCHWARZ if sicher else "white", mec=SCHWARZ, mew=3, zorder=3)
        ax.text(x, y + 0.5, name, ha="center", va="bottom", fontsize=22, fontweight="bold", linespacing=1.1)
        ax.text(x, y - 0.5, datum, ha="center", va="top", fontsize=24, color=SCHWARZ if sicher else DUNKEL)
    ax.text(6.0, 0.9, "ausgefüllt = Datum bekannt · leer, ?  = Datum noch offen", ha="center", va="center",
            fontsize=20, color=DUNKEL)
    speichern(fig, "f15_zeitstrahl")


def f16_kernsatz():
    fig, ax = leinwand()
    s_gross, s_klein = 3.1, 1.45
    xb = 1.7
    yb = 1.95
    ax.add_patch(Rectangle((xb, yb), s_gross, s_gross, fc=BLAU, ec="none", zorder=2))
    ax.text(xb + s_gross / 2, yb + s_gross / 2 + 0.2, "16,8 Mio.", ha="center", va="center", fontsize=36,
            fontweight="bold", color="white")
    ax.text(xb + s_gross / 2, yb + s_gross / 2 - 0.45, "gelernte Zahlen", ha="center", va="center", fontsize=22, color="white")
    ax.text(6.0, yb + s_gross / 2, "=", ha="center", va="center", fontsize=60, fontweight="bold")
    xo = 7.4
    yo = yb + (s_gross - s_klein) / 2
    raster(ax, xo, yo, s_klein, (hadamard(8) > 0).astype(float), ORANGE, gitter=GRAU, lw=0.6)
    ax.text(xo + s_klein + 0.25, yo + s_klein / 2 + 0.2, "0", ha="left", va="center", fontsize=48, fontweight="bold",
            color=ORANGE)
    ax.text(xo + s_klein + 0.25, yo + s_klein / 2 - 0.45, "Mischparameter", ha="left", va="center", fontsize=22)
    ax.text(6.0, 1.05, "gleich gut", ha="center", va="center", fontsize=36, fontweight="bold")
    ax.text(6.0, 0.4, "quanten-inspiriert, klassisch erklärt", ha="center", va="center", fontsize=26, color=DUNKEL)
    speichern(fig, "f16_kernsatz")


# ============================================================== Liste für baue_folien.py
# (Dateiname, Folienüberschrift, Quellenzeile)
BILDER: list[tuple[str, str, str]] = [
    ("f01_titel.png", "QIRE: quanten-inspirierte, sparsame KI", ""),
    ("f02_problem.png", "KI-Modelle sind riesig", ""),
    ("f03_inspiration.png", "Die Inspiration: mischen, dann messen", "nach Pérez-Salinas et al. 2020, arXiv:1907.02085"),
    ("f04_idee.png", "Die Idee: festes Muster statt gelernter Zahlen", ""),
    ("f05_aequivalenz.png", "Gelernt oder fest: kein Unterschied", "Daten: eigene Läufe I-038, 20 Seeds, 90-%-KI"),
    ("f06_struktur.png", "Der Gewinn kommt aus Mischung plus Nichtlinearität", "Daten: eigene Läufe I-038, 20 Seeds, 90-%-KI"),
    ("f07_fashion.png", "16,8 Mio. Parameter ersetzt", "Daten: eigene Läufe I-042 und I-042-r, 15 Seeds, 90-%-KI"),
    ("f08_zeit.png", "Ab N = 4.096 auch schneller", "Daten: eigene Messung I-041 (CPU, 1 Thread)"),
    ("f09_sprache.png", "Sprachmodell: kleiner, aber nicht besser", "Daten: eigene Läufe I-045-v5, 8 Seeds, 90-%-KI"),
    ("f10_kein_quanten.png", "Problem 1: kein Quantenvorteil", ""),
    ("f11_cifar.png", "Problem 2: auf CIFAR versagt es", "Daten: eigene Läufe I-042-r, 15 Seeds, 90-%-KI"),
    ("f12_frueh.png", "Problem 3: früher Vorsprung war Täuschung", "Daten: eigene Läufe I-045-v2 (10 Seeds) und I-045-v5 (8 Seeds)"),
    ("f13_arbeitsweise.png", "Problem 4: wenig Rechenzeit, strenge Regeln", ""),
    ("f14_offen.png", "Stand der Läufe: einer ist noch offen", "Stand: LABORBUCH und Agenda, 07.12.2026"),
    ("f15_zeitstrahl.png", "Ziel bis Januar", ""),
    ("f16_kernsatz.png", "Kernsatz", "Daten: eigene Läufe I-042, 15 Seeds"),
]

ZEICHNER = [f01_titel, f02_problem, f03_inspiration, f04_idee, f05_aequivalenz, f06_struktur, f07_fashion, f08_zeit,
            f09_sprache, f10_kein_quanten, f11_cifar, f12_frueh, f13_arbeitsweise, f14_offen, f15_zeitstrahl,
            f16_kernsatz]


def pruefe():
    """Kernzahlen aus den JSONs; Abweichung von KERNAUSSAGE_2026-11-15.md §2 bricht ab."""
    a, b = _fashion16384()
    d_f = float((b - a).mean())
    print(f"I-042-r Fashion N=16384: dicht {a.mean():.2f} %, Fastfood+z² {b.mean():.2f} %, Diff {d_f:+.2f} pp "
          f"(n={len(a)}, KI {ki(b - a)})")
    assert round(d_f, 2) == 0.23, "Fashion-Differenz weicht von +0,23 pp ab"
    r = lade("I-042-r")["zeilen"]["cifar10"]["16384"]
    ca, cb = np.array([q["A"] for q in r]) * 100, np.array([q["B"] for q in r]) * 100
    d_c = float((cb - ca).mean())
    print(f"I-042-r CIFAR-10 N=16384: dicht {ca.mean():.2f} %, Fastfood+z² {cb.mean():.2f} %, Diff {d_c:+.2f} pp (n={len(ca)})")
    assert round(d_c, 2) == -6.33, "CIFAR-Differenz weicht von −6,33 pp ab"
    print("Parameter dichte Schicht N=16384:", _param_dicht16384())
    v5, z = _sprache_v5(512, 16000)
    par = v5["auswertung"]["parameter"]
    print("I-045-v5 FFN-Parameter d=512:", {k.split("|")[0]: v["ffn"] for k, v in par.items() if k.endswith("|512")})
    print("I-045-v5 FFN-Parameter d=256:", {k.split("|")[0]: v["ffn"] for k, v in par.items() if k.endswith("|256")})
    assert par["Sz|512"]["ffn"] == 43008 and round(par["Df_z2|512"]["ffn"] / 1e6, 2) == 2.38, \
        "43 k / 2,38 Mio. nur bei d = 512 belegt"
    for a_ in ("D_gelu", "Df_z2", "Di_z2", "Dk_z2", "Sz"):
        x = np.array([q["bpc"] for q in z if q["arm"] == a_])
        print(f"  d=512 T=16000 {a_}: {x.mean():.3f} bpc, KI {tuple(round(v, 3) for v in ki(x))}, n={len(x)}")
    zm = lade("I-042")["zeitmessung"]["zusammenfassung"]["fashion32"]
    print("I-042 Zeit dicht÷Fastfood (Fashion):", zm["verhaeltnis_A_durch_B"], "gross:", [round(v, 1) for v in zm["gross"]])
    z41 = lade("I-041")["zeitmessung"]["zusammenfassung"]
    print("I-041 Zeit Batch 1:", z41["batch1"]["verhaeltnis"])
    print("I-041 Zeit Batch 64:", z41["batch64"]["verhaeltnis"])
    d = lade("I-038")
    for a_, b_ in (("qire", "haar_sq"), ("qire", "qire_zufall"), ("fastfood2", "haar_sq")):
        print(a_, "-", b_, {ds: round(float(diff_pp(d["zeilen"][ds], a_, b_).mean()), 2) for ds in ("mnist", "fashion_mnist")})
    print("Alle Kernzahlen stimmen mit KERNAUSSAGE §2 überein.")


if __name__ == "__main__":
    stil()
    if "--pruefe" in sys.argv:
        pruefe()
    else:
        for fkt in ZEICHNER:
            fkt()
