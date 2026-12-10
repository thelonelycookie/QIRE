#!/usr/bin/env python3
"""Schemagrafiken je Idee (12 x 5 Zoll, 200 dpi, Schrift >= 18 pt). Ausgabe bilder/<id>.png.

Aufruf: python3 grafiken.py            (alle)   |   python3 grafiken.py W03 K05   (nur diese)
Neue Idee: Funktion z_<name>(ax) schreiben (Zeichenfläche 0..12 x 0..5) und in ideen.py als "zeichne" eintragen.
Farben (STYLESHEET): Orange = QIRE/Struktur, Blau = dicht/klassisch, Grau = neutral, Rot nur "versagt".
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER.parent.parent / "JUGEND_FORSCHT" / "praesentation"))
import bilder as BI  # noqa: E402  (Stil, Farben, kasten, pfeil, raster, hadamard)

BI.stil()
plt.rcParams["font.size"] = 20
ORANGE, BLAU, GRAU, ROT = BI.ORANGE, BI.BLAU, BI.GRAU, BI.ROT
P_EIN, P_AUS, P_NEU = BI.P_EIN, BI.P_AUS, BI.P_NEU
DUNKEL = BI.DUNKEL
W, H = 12.0, 5.0
FS = 20
SG = "#808080"

KIND = {  # Füllung, Rand
    "ein": (P_EIN, DUNKEL), "aus": (P_AUS, DUNKEL), "neu": (P_NEU, ORANGE), "blau": ("#D5E0EF", BLAU),
    "grau": ("#EEEEEE", DUNKEL), "weiss": ("white", DUNKEL), "rot": ("white", ROT),
}


def box(ax, x, y, w, h, t, kind="weiss", fs=FS, bold=False):
    fc, ec = KIND[kind]
    BI.kasten(ax, x, y, w, h, t, fc=fc, ec=ec, lw=2.5 if kind == "neu" else 1.5, fs=fs, bold=bold)


def pf(ax, x0, y0, x1, y1, **k):
    BI.pfeil(ax, x0, y0, x1, y1, **k)


def txt(ax, x, y, s, fs=FS, ha="center", va="center", color="black", bold=False, rot=0):
    ax.text(x, y, s, fontsize=fs, ha=ha, va=va, color=color, fontweight="bold" if bold else "normal",
            linespacing=1.15, rotation=rot, zorder=6)


def fluss(ax, y, items, x0=0.4, x1=11.6, h=1.2, bw=None, fs=FS):
    """Kästen in einer Reihe mit Pfeilen. items: (Text, Art)."""
    n = len(items)
    gap = 0.55
    bw = bw or (x1 - x0 - gap * (n - 1)) / n
    xs = [x0 + bw / 2 + i * (bw + gap) for i in range(n)]
    for (t, k), x in zip(items, xs):
        box(ax, x, y, bw, h, t, k, fs=fs)
    for a, b in zip(xs[:-1], xs[1:]):
        pf(ax, a + bw / 2 + 0.05, y, b - bw / 2 - 0.05, y)
    return xs, bw


def balken(ax, x0, y0, werte, breite, hmax, farbe, mx=None, bw=0.7):
    """Senkrechte Balken (auch negativ, um y0 als Nulllinie)."""
    werte = np.asarray(werte, float)
    mx = mx or np.abs(werte).max()
    z = breite / len(werte)
    for i, v in enumerate(werte):
        hh = v / mx * hmax
        ax.add_patch(Rectangle((x0 + i * z + z * (1 - bw) / 2, y0 if hh >= 0 else y0 + hh), z * bw, abs(hh),
                               fc=farbe, ec="none", zorder=2))
    ax.plot([x0, x0 + breite], [y0, y0], color=DUNKEL, lw=1.5, zorder=3)


def kreuz(ax, x, y, sx=0.9, sy=0.7, farbe=ROT):
    ax.plot([x - sx, x + sx], [y - sy, y + sy], color=farbe, lw=7, zorder=8)
    ax.plot([x - sx, x + sx], [y + sy, y - sy], color=farbe, lw=7, zorder=8)


RNG = np.random.default_rng(3)


# ===================================================================== Welle 3
def z_strukturkopf(ax):
    xs, bw = fluss(ax, 3.4, [("Bild", "ein"), ("fertiges\nBildnetz", "blau"), ("Mischung\nH·D", "neu"), ("z²", "neu"), ("Klasse", "aus")], h=1.4)
    txt(ax, xs[1], 2.35, "eingefroren", color=SG)
    m = (xs[2] + xs[3]) / 2
    txt(ax, m, 2.35, "fester Strukturkopf", bold=True)
    box(ax, m, 1.0, 3.0, 0.9, "statt: dichter Kopf", "blau", fs=19)


def z_basen(ax):
    box(ax, 1.2, 2.5, 1.7, 1.2, "Bild", "ein")
    box(ax, 5.0, 3.8, 3.2, 1.1, "Pixel-Basis  z²", "neu")
    box(ax, 5.0, 1.2, 3.2, 1.1, "Hadamard-Basis  z²", "neu")
    box(ax, 8.9, 2.5, 1.9, 1.2, "Kopf", "blau")
    box(ax, 11.2, 2.5, 1.2, 1.2, "Klasse", "aus", fs=18)
    pf(ax, 2.1, 2.7, 3.35, 3.7); pf(ax, 2.1, 2.3, 3.35, 1.3)
    pf(ax, 6.65, 3.7, 7.9, 2.8); pf(ax, 6.65, 1.3, 7.9, 2.2); pf(ax, 9.85, 2.5, 10.55, 2.5)


def z_born_softmax(ax):
    z = np.array([0.5, 1.0, 2.0, 3.0, 1.5])
    txt(ax, 1.5, 4.5, "Amplituden z", bold=True)
    balken(ax, 0.3, 1.2, z, 2.4, 2.9, GRAU)
    pf(ax, 3.0, 2.4, 3.8, 2.4)
    for k, (nm, v, col) in enumerate([("exp(z)  (bisher)", np.exp(z), BLAU), ("z²  (Born)", z ** 2, ORANGE)]):
        x0 = 4.3 + k * 4.0
        txt(ax, x0 + 1.4, 4.5, nm, bold=True)
        balken(ax, x0, 1.2, v / v.sum(), 2.8, 2.9, col, mx=0.6)
        txt(ax, x0 + 1.4, 0.6, "Summe = 1", color=SG)


def z_binaer(ax):
    n = 8
    BI.raster(ax, 0.8, 0.8, 3.6, (BI.hadamard(n) > 0).astype(float), ORANGE, gitter=GRAU, lw=0.8)
    txt(ax, 2.6, 4.6, "feste ±1-Matrix", bold=True)
    txt(ax, 4.9, 2.6, "×", fs=40)
    x = np.sign(RNG.standard_normal(n))
    for i, v in enumerate(x):
        ax.add_patch(Rectangle((5.5, 0.8 + 3.6 - (i + 1) * 0.45), 0.45, 0.45, fc=ORANGE if v > 0 else "white", ec=GRAU, lw=0.8))
    txt(ax, 5.75, 4.6, "±1", bold=True)
    pf(ax, 6.4, 2.6, 7.4, 2.6)
    box(ax, 8.6, 2.6, 2.2, 1.4, "nur Plus\nund Minus", "neu")
    pf(ax, 9.7, 2.6, 10.3, 2.6)
    box(ax, 11.2, 2.6, 1.3, 1.4, "0 Mal", "aus", fs=19)


def z_spektrum(ax):
    n = 16
    flach = np.abs(RNG.normal(1, 0.15, n))
    spitz = np.abs(RNG.standard_normal(n)) ** 3; spitz[0] = spitz.max() * 1.3
    mx = max(flach.max(), spitz.max()) * 1.05
    for k, (nm, v, c) in enumerate([("flach", flach, ORANGE), ("spitz", spitz, BLAU)]):
        x0 = 0.4 + k * 4.3
        balken(ax, x0, 1.5, v, 3.8, 2.6, c, mx=(1.3 if k == 0 else mx), bw=0.8)
        txt(ax, x0 + 1.9, 0.9, "Walsh-Spektrum", color=SG)
        txt(ax, x0 + 1.9, 4.6, nm, bold=True)
    box(ax, 10.7, 3.6, 2.4, 1.2, "flach: Struktur\nhilft?", "neu", fs=19)
    box(ax, 10.7, 1.5, 2.4, 1.2, "spitz: dicht\nreicht?", "blau", fs=19)


def z_kaskade(ax):
    xs = [1.2, 3.6, 6.0, 8.4]
    for i, x in enumerate(xs):
        box(ax, x, 3.0, 1.7, 1.3, f"Lage {i + 1}", "neu" if i < 2 else "blau")
        if i: pf(ax, xs[i - 1] + 0.9, 3.0, x - 0.9, 3.0)
    box(ax, 11.0, 3.0, 1.5, 1.3, "Wort", "aus")
    pf(ax, 9.3, 3.0, 10.2, 3.0)
    pf(ax, 3.6, 2.3, 3.6, 1.35, farbe=ORANGE)
    box(ax, 3.6, 0.85, 3.6, 0.9, "sicher? Ausstieg", "neu")
    ax.plot([5.4, 11.0], [0.85, 0.85], color=ORANGE, lw=2.2); pf(ax, 11.0, 0.85, 11.0, 2.3, farbe=ORANGE)
    txt(ax, 7.2, 4.6, "leichte Stellen: Rest überspringen", color=SG)


def z_moe_basen(ax):
    box(ax, 0.9, 2.5, 1.4, 1.2, "Wort", "ein")
    box(ax, 3.0, 2.5, 1.6, 1.2, "Router", "grau")
    pf(ax, 1.6, 2.5, 2.2, 2.5)
    for i in range(4):
        y = 4.25 - i * 1.15
        box(ax, 5.7, y, 2.2, 0.9, f"Drehung {i + 1}", "neu", fs=19)
        pf(ax, 3.8, 2.5, 4.55, y); pf(ax, 6.85, y, 7.8, 2.5)
    box(ax, 9.0, 2.5, 2.0, 1.4, "geteilte\nSchicht", "blau")
    box(ax, 11.4, 2.5, 1.1, 1.2, "aus", "aus", fs=18); pf(ax, 10.05, 2.5, 10.8, 2.5)


def z_walk(ax):
    n = 9
    a = np.zeros((n, n)); a[4, 4] = 1
    BI.raster(ax, 0.6, 0.8, 3.6, a, ORANGE, gitter=GRAU, lw=0.8)
    txt(ax, 2.4, 4.6, "ein Pixel", bold=True)
    pf(ax, 4.6, 2.6, 5.9, 2.6)
    txt(ax, 5.25, 3.1, "Walk", fs=20)
    y, x = np.mgrid[:n, :n]
    g = np.exp(-((x - 4) ** 2 + (y - 4) ** 2) / 4.0); g[g < 0.1] = 0
    BI.raster(ax, 6.2, 0.8, 3.6, g, ORANGE, gitter=GRAU, lw=0.8)
    txt(ax, 8.0, 4.6, "Welle läuft zu Nachbarn", bold=True)
    pf(ax, 10.0, 2.6, 10.4, 2.6)
    box(ax, 11.3, 2.6, 1.4, 1.4, "|ψ|²", "aus", fs=24)


def z_norm(ax):
    ax.add_patch(Circle((2.6, 2.5), 1.6, fc="white", ec=GRAU, lw=2))
    pf(ax, 2.6, 2.5, 5.0, 4.4, farbe=BLAU)
    pf(ax, 2.6, 2.5, 3.7, 3.55, farbe=ORANGE)
    txt(ax, 5.3, 4.5, "x", fs=24, color=BLAU); txt(ax, 2.0, 3.6, "x/|x|", fs=22, color=ORANGE)
    txt(ax, 2.6, 0.5, "Länge 1", color=SG)
    pf(ax, 5.6, 2.5, 6.6, 2.5)
    box(ax, 7.9, 2.5, 2.2, 1.4, "Mischung", "neu")
    pf(ax, 9.05, 2.5, 9.9, 2.5)
    box(ax, 10.8, 2.5, 1.6, 1.4, "z²", "neu")


def z_born_maschine(ax):
    xs = np.linspace(1.2, 10.8, 6)
    for i, x in enumerate(xs):
        box(ax, x, 3.0, 1.0, 1.0, "A", "neu", fs=22)
        pf(ax, x, 2.5, x, 1.65, stil_="-")
        txt(ax, x, 1.35, f"Byte {i + 1}", color=SG, fs=18)
        if i: ax.plot([xs[i - 1] + 0.5, x - 0.5], [3.0, 3.0], color=DUNKEL, lw=3, zorder=1)
    txt(ax, 6.0, 4.5, "Kette kleiner Tensoren: Amplitude einer Bytefolge", bold=True)
    box(ax, 6.0, 0.5, 3.6, 0.7, "P = |Amplitude|²", "aus")


def z_pooling(ax):
    v = np.array([[3, 1], [2, 4]])
    for i in range(2):
        for j in range(2):
            ax.add_patch(Rectangle((0.8 + j * 0.9, 2.0 + (1 - i) * 0.9), 0.9, 0.9, fc=P_EIN, ec=DUNKEL, lw=1.5))
            txt(ax, 1.25 + j * 0.9, 2.45 + (1 - i) * 0.9, str(v[i, j]))
    txt(ax, 1.7, 4.2, "2×2 Pixel", bold=True)
    pf(ax, 3.0, 3.0, 4.4, 3.9, farbe=BLAU); pf(ax, 3.0, 2.5, 4.4, 1.3, farbe=ORANGE)
    box(ax, 6.3, 3.9, 3.6, 1.0, "Maximum: nur 4", "blau")
    box(ax, 6.3, 1.3, 3.6, 1.0, "Summe + Differenzen", "neu", fs=19)
    pf(ax, 8.2, 1.3, 9.2, 1.3)
    box(ax, 10.6, 1.3, 2.4, 1.0, "nichts weg", "aus", fs=19)
    txt(ax, 10.6, 3.9, "Rest geht verloren", color=SG)


def z_rekurrenz(ax):
    xs = [1.5, 4.2, 6.9, 9.6]
    for i, x in enumerate(xs):
        box(ax, x, 3.0, 1.5, 1.3, f"h{i}", "neu", fs=22)
        if i:
            pf(ax, xs[i - 1] + 0.8, 3.0, x - 0.8, 3.0)
            txt(ax, (xs[i - 1] + x) / 2, 3.65, "H·D", color=ORANGE)
            box(ax, x, 1.1, 0.9, 0.7, f"x{i}", "ein", fs=20)
            pf(ax, x, 1.5, x, 2.3)
    txt(ax, 6.0, 4.6, "Länge des Zustands bleibt erhalten", color=SG)
    pf(ax, 10.45, 3.0, 11.4, 3.0)


def z_kronecker(ax):
    box(ax, 1.2, 3.5, 1.0, 1.0, "a", "neu", fs=24); box(ax, 1.2, 1.7, 1.0, 1.0, "b", "neu", fs=24)
    txt(ax, 2.6, 2.6, "×", fs=44)
    pf(ax, 3.2, 2.6, 4.2, 2.6)
    BI.raster(ax, 4.5, 0.6, 3.6, np.outer([1, 0, 1, 1], [1, 1, 0, 1]).astype(float), ORANGE, gitter=GRAU, lw=1)
    txt(ax, 6.3, 4.6, "großer Vektor aus zwei kleinen", bold=True)
    box(ax, 10.3, 3.5, 3.0, 1.0, "wenige Zahlen", "aus")
    box(ax, 10.3, 1.7, 3.0, 1.0, "dicht: viele", "blau", fs=19)


def z_ausduennen(ax):
    zz = np.array([0.1, 2.2, 0.2, 1.8, 0.1, 2.5, 0.3, 1.9])
    txt(ax, 3.0, 4.6, "mittleres z² je Neuron", bold=True)
    z = 5.5 / len(zz)
    for i, v in enumerate(zz):
        ax.add_patch(Rectangle((0.5 + i * z + 0.08, 1.2), z - 0.16, v / 2.5 * 2.8, fc=ORANGE if v > 1 else GRAU, ec="none"))
    ax.plot([0.5, 6.0], [1.2, 1.2], color=DUNKEL, lw=1.5)
    txt(ax, 3.2, 0.6, "grau = wird entfernt", color=SG)
    pf(ax, 6.5, 2.6, 7.6, 2.6)
    box(ax, 9.4, 2.6, 3.4, 1.4, "kleineres Netz,\nkein Nachtraining", "neu", fs=19)


def z_walsh_top(ax):
    spek = np.sort(np.abs(RNG.standard_normal(16)) ** 2)[::-1]
    txt(ax, 2.9, 4.6, "Walsh-Spektrum", bold=True)
    z = 5.0 / 16
    for i, v in enumerate(spek):
        ax.add_patch(Rectangle((0.4 + i * z + 0.04, 1.3), z - 0.08, v / spek.max() * 3, fc=ORANGE if i < 4 else GRAU, ec="none"))
    ax.plot([0.4, 5.4], [1.3, 1.3], color=DUNKEL, lw=1.5)
    txt(ax, 1.5, 0.7, "behalte nur k", color=ORANGE, bold=True)
    pf(ax, 5.9, 2.6, 7.0, 2.6)
    box(ax, 8.2, 2.6, 2.0, 1.4, "kleines\nNetz", "neu")
    pf(ax, 9.25, 2.6, 10.45, 2.6)
    box(ax, 11.2, 2.6, 1.3, 1.4, "schnell", "aus", fs=18)


# ===================================================================== Flaggschiff / gestrichen / Abgleich
def z_kv(ax):
    n = 16
    v = RNG.standard_normal(n) * 0.5; v[3] = 4.0
    vr = BI.hadamard(n) @ v / np.sqrt(n)
    for k, (nm, w, c) in enumerate([("vorher: ein Ausreißer", v, BLAU), ("gedreht: gleichmäßig", vr, ORANGE)]):
        x0 = 0.4 + k * 6.3
        balken(ax, x0, 2.6, w, 3.8, 1.6, c, mx=4.2, bw=0.7)
        for lv in np.linspace(-1.6, 1.6, 4):
            ax.plot([x0, x0 + 3.8], [2.6 + lv, 2.6 + lv], color=GRAU, lw=1, ls=":", zorder=1)
        txt(ax, x0 + 1.9, 4.7, nm, bold=True)
    txt(ax, 2.3, 0.7, "Stufen: grob getroffen", color=SG)
    txt(ax, 8.6, 0.7, "Stufen: gut genutzt", color=SG)
    pf(ax, 4.5, 2.6, 6.3, 2.6)
    txt(ax, 5.4, 3.0, "H", fs=24, bold=True)


def z_replikation(ax):
    for i, nm in enumerate(["CIFAR-10", "CIFAR-100", "SVHN"]):
        y = 4.0 - i * 1.4
        box(ax, 1.8, y, 2.8, 1.0, nm, "ein")
        pf(ax, 3.3, y, 5.0, 2.6 + (y - 2.6) * 0.3)
    box(ax, 6.2, 2.6, 2.4, 1.6, "Struktur-\nkopf", "neu")
    pf(ax, 7.45, 2.6, 8.6, 2.6)
    box(ax, 10.2, 2.6, 3.0, 1.6, "wieder besser\nals dicht?", "aus")


def z_mpo(ax):
    BI.raster(ax, 0.5, 0.8, 3.3, BI.hadamard(8) > 0, BLAU, gitter=GRAU, lw=0.8)
    txt(ax, 2.15, 4.5, "große Matrix", bold=True)
    pf(ax, 4.2, 2.45, 5.4, 2.45)
    xs = np.linspace(6.3, 11.2, 4)
    for i, x in enumerate(xs):
        box(ax, x, 2.45, 0.9, 1.4, "", "neu")
        pf(ax, x, 1.2, x, 1.75, stil_="-"); pf(ax, x, 3.15, x, 3.7, stil_="-")
        if i: ax.plot([xs[i - 1] + 0.45, x - 0.45], [2.45, 2.45], color=DUNKEL, lw=3, zorder=1)
    txt(ax, 8.75, 4.5, "Kette kleiner Tensoren", bold=True)


def z_born_attention(ax):
    n = 5
    s = RNG.standard_normal((n, n))
    box(ax, 1.6, 2.4, 2.4, 1.6, "Frage · Schlüssel\n= Wert s", "ein", fs=19)
    pf(ax, 2.9, 2.4, 3.8, 2.4)
    for k, (nm, m, c) in enumerate([("exp(s)", np.exp(s), BLAU), ("s²", s ** 2, ORANGE)]):
        x0 = 4.2 + k * 4.2
        mm = m / m.sum(1, keepdims=True)
        BI.raster(ax, x0, 0.9, 3.2, mm / mm.max(), c, gitter=GRAU, lw=0.8)
        txt(ax, x0 + 1.6, 4.5, nm, bold=True)
        txt(ax, x0 + 1.6, 0.4, "Zeilensumme 1", color=SG)


def z_phase(ax):
    ax.add_patch(Circle((2.3, 2.6), 1.5, fc="white", ec=GRAU, lw=2))
    pf(ax, 2.3, 2.6, 3.4, 3.7, farbe=ORANGE)
    txt(ax, 2.3, 0.6, "nur der Winkel zählt", color=SG)
    kreuz(ax, 2.3, 2.6, 1.3, 1.1)
    txt(ax, 5.2, 2.6, "verliert gegen", color=SG)
    box(ax, 9.0, 2.6, 3.4, 1.4, "reell + z²", "neu")


def z_lora(ax):
    box(ax, 1.6, 2.6, 2.0, 2.0, "W\nfest", "blau")
    txt(ax, 3.1, 2.6, "+", fs=40)
    box(ax, 4.6, 3.4, 1.6, 0.8, "A", "weiss"); box(ax, 4.6, 1.8, 1.6, 0.8, "B", "weiss")
    txt(ax, 6.7, 2.6, "LoRA", color=SG, ha="left")
    txt(ax, 8.2, 2.6, "+", fs=40)
    box(ax, 10.0, 2.6, 2.6, 1.6, "QIRE\nMischung", "neu")
    kreuz(ax, 6.0, 2.6, 5.0, 1.4)


def z_abkuehlen(ax):
    t = np.linspace(0, 1, 100)
    ax.plot(0.9 + 10 * t, 1.0 + 3.4 * (1 - t), color=GRAU, lw=3, ls="--")
    ax.plot(0.9 + 10 * t, 1.0 + 3.4 * (1 - 1 / (1 + np.exp(-10 * (t - 0.6)))), color=ORANGE, lw=5)
    txt(ax, 1.1, 4.7, "volle Genauigkeit", ha="left")
    txt(ax, 11.0, 0.55, "2 Bit", ha="right")
    txt(ax, 6.0, 0.55, "Zeit →")
    txt(ax, 8.3, 3.8, "weich, mit Lücke", color=ORANGE, bold=True)
    txt(ax, 3.4, 2.3, "linear", color=SG)


# ===================================================================== Welle 2
def z_teilen(ax):
    box(ax, 6.0, 4.1, 3.2, 1.0, "eine Matrix W", "blau")
    for i in range(4):
        x = 1.6 + i * 2.9
        box(ax, x, 1.2, 2.0, 1.0, f"Lage {i + 1}", "weiss")
        txt(ax, x, 2.3, "±1-Schlüssel", color=ORANGE)
        pf(ax, 6.0 + (x - 6.0) * 0.35, 3.55, x, 2.65, farbe=ORANGE)


def z_adapter(ax):
    box(ax, 2.2, 2.5, 3.0, 2.2, "ein\nGewichtssatz", "blau")
    for i, nm in enumerate(["Ziffern", "Kleidung", "Pixel-Mix"]):
        y = 4.1 - i * 1.5
        pf(ax, 3.8, 2.5, 7.0, y, farbe=ORANGE)
        box(ax, 9.3, y, 4.2, 1.0, f"Aufgabe: {nm}", "aus", fs=19)
    txt(ax, 5.4, 4.7, "Schlüssel stellt ein", color=ORANGE)


def z_codebuch(ax):
    pts = RNG.uniform(0, 1, (30, 2))
    ax.add_patch(Rectangle((0.5, 0.7), 5.0, 3.6, fc="white", ec=GRAU, lw=1.5))
    for p in pts:
        ax.plot(0.5 + p[0] * 5, 0.7 + p[1] * 3.6, "o", color=GRAU, ms=9)
    q = np.array([0.45, 0.5]); j = ((pts - q) ** 2).sum(1).argmin()
    ax.plot(0.5 + q[0] * 5, 0.7 + q[1] * 3.6, "o", color=BLAU, ms=14)
    ax.plot([0.5 + q[0] * 5, 0.5 + pts[j, 0] * 5], [0.7 + q[1] * 3.6, 0.7 + pts[j, 1] * 3.6], color=ORANGE, lw=3)
    ax.plot(0.5 + pts[j, 0] * 5, 0.7 + pts[j, 1] * 3.6, "o", color=ORANGE, ms=14)
    txt(ax, 3.0, 4.7, "Codebuch aus einer Zahl", bold=True)
    box(ax, 9.0, 3.6, 5.0, 1.0, "Block → nächstes Wort", "neu", fs=19)
    box(ax, 9.0, 1.6, 5.0, 1.0, "gespeichert: nur Nummer", "aus", fs=19)
    pf(ax, 9.0, 3.05, 9.0, 2.15)


def z_seed_w(ax):
    box(ax, 1.2, 2.6, 1.6, 1.2, "Zahl\n42", "grau")
    pf(ax, 2.1, 2.6, 3.1, 2.6)
    BI.raster(ax, 3.2, 0.8, 3.4, RNG.integers(0, 2, (8, 8)).astype(float), GRAU, gitter=GRAU, lw=0.8)
    txt(ax, 4.9, 4.6, "Zufallsmatrix: 0 Bytes", bold=True)
    pf(ax, 7.0, 2.6, 8.0, 2.6)
    box(ax, 9.3, 2.6, 2.3, 1.3, "Skalen\ngelernt", "neu")
    pf(ax, 10.5, 2.6, 10.85, 2.6)
    box(ax, 11.4, 2.6, 1.0, 1.3, "Netz", "aus", fs=18)


def z_haar_bits(ax):
    w = np.array([2.6, -1.9, 0.8, -0.6, 0.3, 0.25, -0.2, 0.15])
    txt(ax, 3.0, 4.7, "Haar-Koeffizienten", bold=True)
    balken(ax, 0.5, 2.6, w, 5.0, 1.8, ORANGE, bw=0.7)
    txt(ax, 1.7, 0.8, "grob: 4 Bit", color=ORANGE, bold=True)
    txt(ax, 4.6, 0.8, "fein: 1 Bit", color=SG, bold=True)
    pf(ax, 6.1, 2.6, 7.2, 2.6)
    box(ax, 9.6, 3.6, 4.0, 1.0, "gleiche Bytes", "grau")
    box(ax, 9.6, 1.7, 4.0, 1.0, "bessere Genauigkeit?", "neu", fs=19)


def z_adam_bits(ax):
    v = np.abs(RNG.standard_normal(16)); v[5] = 4
    txt(ax, 1.4, 4.7, "m, v", bold=True)
    balken(ax, 0.4, 1.0, v, 2.4, 3.2, BLAU, bw=0.8)
    pf(ax, 3.2, 2.6, 4.1, 2.6)
    box(ax, 5.0, 2.6, 1.5, 1.2, "H", "neu", fs=26, bold=True)
    pf(ax, 5.8, 2.6, 6.7, 2.6)
    box(ax, 7.7, 2.6, 1.9, 1.2, "4 Bit", "neu")
    pf(ax, 8.7, 2.6, 9.8, 2.6)
    box(ax, 10.9, 2.6, 2.0, 1.4, "Speicher\nklein", "aus", fs=19)


def z_adam_dreh(ax):
    xs, bw = fluss(ax, 2.5, [("Gradient", "ein"), ("H", "neu"), ("Adam", "blau"), ("Hᵀ", "neu"), ("Schritt", "aus")], h=1.4)
    txt(ax, (xs[1] + xs[3]) / 2, 4.1, "Adam rechnet in gedrehter Basis", bold=True)


def z_born_norm(ax):
    z = np.array([0.5, 1.0, 2.0, 3.0, 1.5])
    txt(ax, 1.6, 4.6, "z²", bold=True)
    balken(ax, 0.3, 1.0, z ** 2, 2.5, 3.0, ORANGE)
    txt(ax, 4.6, 2.9, "÷ Summe", color=ORANGE, bold=True)
    pf(ax, 3.8, 2.4, 5.5, 2.4)
    txt(ax, 7.0, 4.6, "z² / Σz²", bold=True)
    balken(ax, 5.8, 1.0, z ** 2 / (z ** 2).sum(), 2.5, 3.0, ORANGE, mx=0.55)
    txt(ax, 7.1, 0.5, "Summe = 1", color=SG)
    box(ax, 10.8, 2.5, 2.2, 1.4, "Lernrate\nunkritisch?", "aus", fs=18)


def z_stichprobe(ax):
    a = np.array([0.2, 2.0, 0.4, 1.6, 0.1, 2.4, 0.3, 1.2])
    txt(ax, 3.0, 4.7, "Aktivierung z²", bold=True)
    balken(ax, 0.5, 1.3, a, 5.0, 3.0, ORANGE)
    txt(ax, 3.0, 0.65, "Würfel: Chance ~ z²")
    z = 5.0 / 8
    for i in [1, 3, 5]:
        ax.add_patch(Rectangle((0.5 + i * z, 1.3), z, a[i] / 2.4 * 3.0, fc="none", ec="black", lw=3, zorder=4))
    pf(ax, 6.0, 2.8, 7.2, 2.8)
    box(ax, 9.4, 2.8, 3.8, 1.6, "nur diese Spalten\nwerden gerechnet", "neu", fs=19)


def z_fliege(ax):
    for x in np.linspace(0.6, 1.8, 4):
        ax.add_patch(Rectangle((x - 0.17, 2.2), 0.34, 0.8, fc=P_EIN, ec=DUNKEL))
    txt(ax, 1.2, 3.6, "klein", color=SG)
    pf(ax, 2.3, 2.6, 3.1, 2.6)
    v = np.abs(RNG.standard_normal(40))
    balken(ax, 3.3, 1.3, v, 4.5, 2.6, GRAU, bw=0.8)
    txt(ax, 5.55, 4.5, "breit auffächern (H)", bold=True)
    z = 4.5 / 40
    for i in np.argsort(v)[-4:]:
        ax.add_patch(Rectangle((3.3 + i * z + z * 0.1, 1.3), z * 0.8, v[i] / v.max() * 2.6, fc=ORANGE, ec="none", zorder=3))
    txt(ax, 5.55, 0.7, "nur die stärksten bleiben", color=ORANGE, bold=True)
    pf(ax, 8.2, 2.6, 9.0, 2.6)
    box(ax, 10.6, 2.6, 2.2, 1.4, "gelernter\nAusgang", "aus", fs=19)


def z_bitbaum(ax):
    box(ax, 1.6, 2.5, 2.6, 1.3, "256 Wege\nauf einmal", "blau", fs=19)
    txt(ax, 4.0, 2.5, "oder", color=SG)
    p1 = [(5.9, 3.0), (8.5, 3.0)]
    p2 = [(4.9, 1.7), (6.9, 1.7), (7.5, 1.7), (9.1, 1.7)]
    box(ax, 7.2, 4.3, 0.9, 0.7, "0/1", "neu", fs=18)
    for x, y in p1:
        box(ax, x, y, 0.9, 0.7, "0/1", "neu", fs=18); pf(ax, 7.2, 3.95, x, y + 0.37)
    for k, x in enumerate([5.2, 6.6, 7.8, 9.2]):
        box(ax, x, 1.7, 0.9, 0.7, "0/1", "neu", fs=18); pf(ax, p1[k // 2][0], 2.63, x, 2.07)
    txt(ax, 7.2, 0.6, "8 Ja/Nein-Schritte = 1 Byte", bold=True)
    box(ax, 11.3, 2.5, 1.3, 1.3, "Byte", "aus")
    pf(ax, 9.9, 2.5, 10.6, 2.5)


def z_curriculum(ax):
    ax.plot([1.0, 1.0, 11.0], [4.6, 0.9, 0.9], color=DUNKEL, lw=2)
    txt(ax, 6.0, 0.35, "Training (gleiches Budget)", color=SG)
    txt(ax, 0.5, 2.7, "Kontext", rot=90)
    ax.plot([1, 11], [3.8, 3.8], color=BLAU, lw=4)
    ax.step([1, 4, 7, 11], [1.6, 2.6, 3.8, 3.8], where="post", color=ORANGE, lw=5)
    txt(ax, 9.6, 4.2, "gleich lang", color=BLAU, bold=True)
    txt(ax, 2.5, 2.1, "kurz → lang", color=ORANGE, bold=True)


def z_wachsen(ax):
    box(ax, 2.0, 2.5, 1.6, 1.6, "klein", "neu")
    pf(ax, 3.0, 2.5, 4.4, 2.5)
    txt(ax, 3.7, 3.1, "wächst", color=ORANGE)
    box(ax, 6.2, 2.5, 3.0, 2.4, "breit", "neu")
    pf(ax, 7.8, 2.5, 9.3, 2.5)
    box(ax, 10.7, 2.5, 2.3, 1.4, "gleiche\nFunktion", "aus", fs=19)


def z_dropout(ax):
    xs, bw = fluss(ax, 2.8, [("Merkmale", "ein"), ("H", "neu"), ("Dropout", "grau"), ("Hᵀ", "neu"), ("Netz", "blau")], h=1.4)
    txt(ax, (xs[1] + xs[3]) / 2, 4.4, "Rauschen in gedrehter Basis", bold=True)
    txt(ax, (xs[1] + xs[3]) / 2, 1.3, "trifft alle Merkmale gleich", color=SG)


def z_trotter(ax):
    xs = [1.4, 3.9, 6.4]
    for i, x in enumerate(xs):
        box(ax, x, 2.3, 1.6, 1.3, "H D", "neu")
        if i < 2: pf(ax, x + 0.85, 2.3, xs[i + 1] - 0.85, 2.3)
    pf(ax, xs[2] + 0.85, 2.3, 8.7, 2.3)
    box(ax, 9.8, 2.3, 2.0, 1.3, "Summe", "aus")
    ax.plot([1.4, 1.4, 9.8, 9.8], [2.95, 4.0, 4.0, 2.95], color=ORANGE, lw=2.5, zorder=1)
    pf(ax, 9.8, 4.0, 9.8, 2.98, farbe=ORANGE)
    txt(ax, 5.6, 4.5, "Abkürzung: x + α·Schicht", bold=True)
    txt(ax, 5.6, 1.0, "viele billige Schichten, Tiefe schadet nicht", color=SG)


def z_ridge(ax):
    xs, bw = fluss(ax, 3.2, [("Eingabe", "ein"), ("feste\nMerkmale", "neu"), ("Ridge:\n1 Formel", "aus")], h=1.5, bw=2.8)
    txt(ax, xs[2], 2.0, "einmal ausgerechnet", color=ORANGE, bold=True)
    box(ax, 6.0, 0.8, 5.0, 0.8, "statt: langes Gradiententraining", "blau", fs=19)


def z_entwurf(ax):
    box(ax, 2.3, 3.8, 3.4, 1.2, "kleiner 2-Bit-\nZwilling", "neu", fs=19)
    box(ax, 2.3, 1.2, 3.4, 1.0, "rät 4 Wörter", "grau")
    pf(ax, 2.3, 3.15, 2.3, 1.75)
    pf(ax, 4.1, 1.2, 6.3, 1.2)
    box(ax, 8.3, 1.2, 3.6, 1.2, "großes Modell\nprüft alle", "blau", fs=19)
    pf(ax, 8.3, 1.85, 8.3, 3.2)
    box(ax, 8.3, 3.8, 3.6, 1.0, "ja ja ja nein", "aus", fs=20)


def z_zkurve(ax):
    n = 8
    z = 3.9 / n
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((0.6 + i * z, 0.3 + j * z), z, z, fc="white", ec=GRAU, lw=0.8))
    p = np.array([(sum(((k >> (2 * b)) & 1) << b for b in range(3)), sum(((k >> (2 * b + 1)) & 1) << b for b in range(3))) for k in range(64)])
    ax.plot(0.6 + (p[:, 0] + 0.5) * z, 0.3 + (p[:, 1] + 0.5) * z, color=ORANGE, lw=2.5, zorder=3)
    for q in range(2):
        for r in range(2):
            ax.add_patch(Rectangle((0.6 + q * 1.95, 0.3 + r * 1.95), 1.95, 1.95, fc="none", ec=BLAU, lw=3.5, zorder=4))
    txt(ax, 2.7, 4.7, "Z-Kurve: Nachbarn bleiben Nachbarn", bold=True)
    pf(ax, 5.2, 2.5, 6.2, 2.5)
    box(ax, 9.0, 3.5, 5.0, 1.0, "mischen nur im Block", "neu", fs=19)
    box(ax, 9.0, 1.5, 5.0, 1.0, "viel weniger Zahlen", "aus", fs=19)


def z_hill(ax):
    x = np.linspace(0, 4, 200)
    ax.plot([1.0, 1.0, 6.5], [4.6, 0.8, 0.8], color=DUNKEL, lw=2)
    xs = 1.0 + x * 1.35
    ax.plot(xs, 0.8 + np.minimum(x ** 2, 4.3) * 0.85, color=BLAU, lw=4)
    ax.plot(xs, 0.8 + x ** 2 / (x ** 2 + 1) * 3.5, color=ORANGE, lw=5)
    txt(ax, 1.3, 4.7, "z²: wächst ohne Grenze", color=BLAU, ha="left")
    txt(ax, 3.4, 3.2, "Hill: bleibt unter 1", color=ORANGE, ha="left", bold=True)
    box(ax, 10.4, 2.6, 2.6, 1.4, "wenige Bit\nreichen", "aus", fs=19)
    txt(ax, 3.8, 0.35, "Eingang z", color=SG)


# ===================================================================== Welle 4 (Ideen 08.12.)
def z_fwht(ax):
    box(ax, 1.5, 3.6, 2.4, 1.2, "Zahlen\n(ganz)", "ein")
    for k in range(3):
        box(ax, 4.4 + k * 1.9, 3.6, 1.5, 1.2, "+  −", "neu")
        if k: pf(ax, 4.4 + (k - 1) * 1.9 + 0.8, 3.6, 4.4 + k * 1.9 - 0.8, 3.6)
    pf(ax, 2.75, 3.6, 3.6, 3.6)
    pf(ax, 9.0, 3.6, 9.9, 3.6)
    box(ax, 11.0, 3.6, 1.9, 1.2, "Ausgabe", "aus", fs=18)
    txt(ax, 6.3, 2.5, "nur Additionen, keine Multiplikation", bold=True)
    box(ax, 3.0, 1.0, 4.6, 1.0, "dichte Matrix: n² Mult.", "blau", fs=19)
    box(ax, 9.0, 1.0, 4.6, 1.0, "Zeit + Energie messen", "aus", fs=19)


def z_z2_standard(ax):
    x = np.linspace(-2, 2, 200)
    ax.plot([0.8, 0.8, 5.8], [4.5, 1.0, 1.0], color=DUNKEL, lw=2)
    xs = 0.8 + (x + 2) * 1.2
    gelu = x * 0.5 * (1 + np.tanh(0.79788 * (x + 0.044715 * x ** 3)))
    ax.plot(xs, 1.0 + gelu * 0.85, color=BLAU, lw=4)
    ax.plot(xs, 1.0 + x ** 2 * 0.7, color=ORANGE, lw=5)
    txt(ax, 1.0, 4.7, "z²", color=ORANGE, ha="left", bold=True)
    txt(ax, 2.4, 4.7, "GELU", color=BLAU, ha="left", bold=True)
    box(ax, 9.3, 3.8, 5.0, 1.0, "3× knapp vorn", "neu", fs=19)
    box(ax, 9.3, 2.4, 5.0, 1.0, "gilt es auch bei d ≥ 1024?", "weiss", fs=19)
    box(ax, 9.3, 1.0, 5.0, 1.0, "mehrere Trainingslängen", "blau", fs=19)


def z_jpeg(ax):
    BI.raster(ax, 0.5, 1.0, 3.2, np.ones((4, 4)) * 0.0, "white")
    ax.add_patch(Rectangle((0.5, 2.6), 1.6, 1.6, fc=P_NEU, ec=ORANGE, lw=3, zorder=3))
    txt(ax, 2.1, 0.5, "Bild in 8×8-Blöcken", color=SG)
    pf(ax, 3.9, 2.6, 4.9, 2.6)
    cos = np.cos(np.outer(np.arange(4), np.arange(4)) * 0.0 + np.add.outer(np.arange(4), np.arange(4)) * 0.0)
    m = np.array([[1, .8, .5, .2], [.8, .6, .3, .1], [.5, .3, .15, 0], [.2, .1, 0, 0]])
    BI.raster(ax, 5.1, 1.8, 1.6, m, ORANGE)
    txt(ax, 5.9, 1.3, "DCT je Block", bold=True)
    pf(ax, 6.9, 2.6, 7.7, 2.6)
    box(ax, 8.5, 2.6, 1.3, 1.2, "z²", "neu")
    pf(ax, 9.2, 2.6, 9.9, 2.6)
    box(ax, 11.0, 2.6, 1.9, 1.2, "Kopf", "aus")
    txt(ax, 8.5, 4.4, "lokal statt global", bold=True)


def z_pyramide(ax):
    for lag, (n, z, x0, y0) in enumerate([(8, 0.4, 0.3, 1.3), (4, 0.8, 3.6, 1.3), (2, 1.6, 6.9, 1.3)]):
        for i in range(n):
            for j in range(n):
                ax.add_patch(Rectangle((x0 + i * z, y0 + j * z), z, z, fc="white", ec=GRAU, lw=0.8))
        for i in range(0, n, 2):
            for j in range(0, n, 2):
                ax.add_patch(Rectangle((x0 + i * z, y0 + j * z), 2 * z, 2 * z, fc="none", ec=ORANGE, lw=2.5, zorder=3))
        txt(ax, x0 + n * z / 2, 0.7, f"Lage {lag + 1}", color=SG)
    pf(ax, 3.55, 2.9, 3.85, 2.9); pf(ax, 6.85, 2.9, 7.15, 2.9)
    txt(ax, 6.0, 4.7, "2×2-Hadamard-Blöcke, Lage für Lage gröber", bold=True)
    pf(ax, 10.2, 2.9, 10.6, 2.9)
    box(ax, 11.3, 2.9, 1.2, 1.2, "Kopf", "aus", fs=18)


def z_llm_kopf(ax):
    xs, bw = fluss(ax, 3.4, [("Text", "ein"), ("LLäMmlein", "blau"), ("Mischung\nH·D", "neu"), ("z²", "neu"), ("Klasse", "aus")], h=1.4)
    txt(ax, xs[1], 2.35, "eingefroren", color=SG)
    txt(ax, (xs[2] + xs[3]) / 2, 2.35, "fester Strukturkopf", bold=True)
    box(ax, (xs[2] + xs[3]) / 2, 1.0, 3.6, 0.9, "gegen: dichter Kopf", "blau", fs=19)


def z_destill(ax):
    box(ax, 2.2, 3.7, 3.4, 1.4, "großer dichter\nKopf (Lehrer)", "blau")
    box(ax, 2.2, 1.2, 3.4, 1.2, "kleiner QIRE-Kopf", "neu")
    pf(ax, 3.95, 3.7, 7.0, 3.7)
    txt(ax, 5.5, 4.2, "weiche Ausgaben", color=SG)
    box(ax, 7.9, 3.7, 1.8, 1.2, "Ziel", "grau")
    pf(ax, 7.9, 3.05, 4.0, 1.5)
    box(ax, 10.7, 1.2, 2.6, 1.2, "erbt Wissen", "aus", fs=19)
    pf(ax, 3.95, 1.2, 9.4, 1.2)


def z_sinkhorn(ax):
    pf(ax, 0.3, 3.7, 0.7, 3.7)
    for i in range(4):
        box(ax, 1.2, 4.3 - i * 0.9, 0.9, 0.7, "xyzw"[i], "ein", fs=18)
    m = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]], float)
    BI.raster(ax, 2.6, 1.8, 2.6, m, ORANGE)
    txt(ax, 3.9, 1.3, "lernbare\nPermutation", bold=True)
    pf(ax, 5.5, 2.9, 6.5, 2.9)
    box(ax, 7.6, 2.9, 2.0, 1.4, "feste\nMischung", "neu")
    pf(ax, 8.65, 2.9, 9.7, 2.9)
    box(ax, 10.9, 2.9, 2.0, 1.4, "Kopf", "aus")
    box(ax, 7.6, 0.9, 4.6, 0.8, "gegen feste / zufällige Folge", "blau", fs=18)


def z_lern_vorzeichen(ax):
    n = 12
    v = RNG.choice([-1, 1], n)
    txt(ax, 3.0, 4.5, "Diagonale D: nur ±1", bold=True)
    balken(ax, 0.5, 2.9, v, 5.0, 1.0, ORANGE)
    txt(ax, 3.0, 1.6, "Vorzeichen kippen beim Lernen", color=SG)
    txt(ax, 3.0, 1.0, "(Straight-Through)", color=SG)
    for k in (2, 7):
        ax.add_patch(Circle((0.5 + (k + 0.5) * 5.0 / n, 2.9 + v[k] * 0.5), 0.35, fc="none", ec=ROT, lw=3, zorder=5))
    pf(ax, 6.2, 2.9, 7.2, 2.9)
    box(ax, 9.3, 3.8, 3.8, 1.0, "gelernt, 1 Bit", "neu", fs=19)
    box(ax, 9.3, 2.5, 3.8, 1.0, "keine Multiplikation", "aus", fs=19)
    box(ax, 9.3, 1.2, 3.8, 1.0, "gegen fp-Diagonale", "blau", fs=19)


def z_abkuehlen(ax):
    t = np.linspace(0, 1, 100)
    ax.plot([0.8, 0.8, 7.0], [4.5, 1.0, 1.0], color=DUNKEL, lw=2)
    ax.plot(0.8 + t * 6.0, 1.0 + (1 - t) * 3.2, color=BLAU, lw=5)
    ax.plot(0.8 + t * 6.0, 1.0 + t * 3.2, color=ORANGE, lw=5)
    txt(ax, 1.2, 4.7, "dicht", color=BLAU, ha="left", bold=True)
    txt(ax, 6.3, 4.7, "Struktur", color=ORANGE, ha="right", bold=True)
    txt(ax, 3.8, 0.4, "Training (Zeit)", color=SG)
    pf(ax, 7.5, 2.6, 8.4, 2.6)
    box(ax, 10.3, 2.6, 3.4, 1.4, "feste Struktur\nam Ende", "neu", fs=19)


def z_pi(ax):
    box(ax, 2.0, 3.6, 3.0, 1.4, "Raspberry Pi\nInteger-FWHT", "neu", fs=19)
    box(ax, 6.2, 3.6, 2.6, 1.4, "USB-\nMessgerät", "grau", fs=19)
    pf(ax, 3.55, 3.6, 4.85, 3.6)
    pf(ax, 7.55, 3.6, 8.6, 3.6)
    box(ax, 10.2, 3.6, 3.0, 1.4, "mW und\nJoule je Bild", "aus", fs=19)
    box(ax, 4.0, 1.2, 6.4, 1.0, "gegen dichtes Netz, gleiche Genauigkeit", "blau", fs=19)


def z_ensemble(ax):
    box(ax, 1.2, 2.5, 1.6, 1.2, "Bild", "ein")
    for k in range(3):
        y = 4.0 - k * 1.3
        box(ax, 4.0, y, 2.0, 0.9, f"Mischung {k + 1}", "neu", fs=18)
        pf(ax, 5.05, y, 6.0, y)
        box(ax, 6.9, y, 1.6, 0.9, "kleiner\nKopf", "blau", fs=16)
        pf(ax, 7.75, y, 8.4, 2.8 if k == 0 else (2.5 if k == 1 else 2.2))
        pf(ax, 2.0, 2.5, 2.95, y)
    box(ax, 9.3, 2.5, 1.7, 1.2, "Mittel", "aus")
    pf(ax, 10.2, 2.5, 10.7, 2.5)
    box(ax, 11.3, 2.5, 1.1, 1.0, "Klasse", "ein", fs=16)
    txt(ax, 6.0, 0.4, "Mischungen fest, nur Köpfe gelernt", color=SG)


def z_unitaer(ax):
    xs, bw = fluss(ax, 3.5, [("Hadamard", "neu"), ("±1", "neu"), ("Drehung", "neu"), ("int4", "aus")], x0=0.4, x1=11.6, h=1.4)
    txt(ax, 6.0, 4.7, "Norm bleibt erhalten: Zahlenbereich vorab bekannt", bold=True)
    box(ax, 6.0, 1.6, 9.0, 1.0, "ohne Kalibrierung, keine Ausreißer", "aus", fs=20)
    box(ax, 6.0, 0.45, 9.0, 0.7, "gegen normales Netz mit Kalibrierung, gleiche Bits", "blau", fs=18)


def z_replika(ax):
    for k in range(4):
        x = 1.8 + k * 1.6
        box(ax, x, 3.7, 1.2, 1.2, f"Kopie\n{k + 1}", "blau", fs=18)
        pf(ax, x, 3.05, 7.4, 1.9)
    for a in range(3):
        x = 1.8 + a * 1.6
        ax.annotate("", xy=(x + 1.6 - 0.6, 4.7), xytext=(x + 0.6, 4.7), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=3))
    txt(ax, 4.2, 5.0 - 0.1, "Kopplung wächst", color=ORANGE, bold=True, fs=18)
    box(ax, 9.3, 1.9, 4.0, 1.4, "eine 1-/2-Bit-\nLösung (flach)", "neu", fs=19)
    txt(ax, 4.2, 0.6, "P Kopien = Zeitscheiben des Annealings", color=SG, fs=18)


def z_shift(ax):
    box(ax, 1.6, 2.5, 2.0, 1.4, "Winkel θ", "ein")
    box(ax, 5.3, 3.9, 2.8, 1.0, "Vorwärts θ+s", "neu", fs=19)
    box(ax, 5.3, 1.1, 2.8, 1.0, "Vorwärts θ−s", "neu", fs=19)
    pf(ax, 2.6, 2.9, 3.9, 3.9); pf(ax, 2.6, 2.1, 3.9, 1.1)
    pf(ax, 6.7, 3.9, 8.2, 2.9); pf(ax, 6.7, 1.1, 8.2, 2.1)
    box(ax, 9.8, 2.5, 3.0, 1.4, "Gradient\n= Differenz", "aus", fs=19)
    kreuz(ax, 5.3, 2.5, 0.5, 0.4)
    txt(ax, 5.3 + 1.6, 2.5, "kein Rückwärts", color=ROT, bold=True, fs=16)


def z_tang(ax):
    for i in range(8):
        sel = i in (1, 4, 6)
        ax.add_patch(Rectangle((0.6 + i * 0.75, 1.6), 0.55, 2.6, fc=P_NEU if sel else "#EEEEEE",
                               ec=ORANGE if sel else DUNKEL, lw=2.5 if sel else 1.2, zorder=2))
    txt(ax, 3.6, 4.65, "Spalten von W: gezogen ~ x_i²·‖W_i‖²", bold=True, fs=19)
    txt(ax, 3.6, 0.9, "nur 10–20 % gelesen", color=SG)
    pf(ax, 6.9, 2.9, 8.0, 2.9)
    box(ax, 9.8, 2.9, 3.4, 1.4, "Matrix·Vektor,\nerwartungstreu", "aus", fs=19)
    box(ax, 9.8, 1.1, 3.4, 1.0, "gegen Top-k, gleichverteilt", "blau", fs=17)


def z_walk(ax):
    pts = [(1.5, 3.9), (3.5, 4.2), (2.5, 2.5), (4.8, 2.6), (3.6, 0.9), (1.4, 1.1)]
    for a, b in [(0, 1), (0, 2), (1, 3), (2, 3), (2, 5), (3, 4), (4, 5), (1, 2)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=DUNKEL, lw=2, zorder=1)
    for k, (x, y) in enumerate(pts):
        ax.add_patch(Circle((x, y), 0.3 + 0.07 * (k % 3), fc=P_NEU, ec=ORANGE, lw=2.5, zorder=3))
    pf(ax, 5.6, 2.5, 6.6, 2.5)
    box(ax, 8.0, 3.6, 2.8, 1.2, "feste Walk-\nMischung", "neu", fs=19)
    box(ax, 8.0, 1.8, 2.8, 1.0, "|ψ|²", "aus")
    pf(ax, 8.0, 3.0, 8.0, 2.35)
    box(ax, 11.0, 2.7, 2.0, 1.4, "0 Misch-\nparameter", "ein", fs=16)
    txt(ax, 8.0, 0.6, "gegen GCN/SGC, gleiche Parameter", color=SG, fs=18)


def z_senden(ax):
    box(ax, 1.7, 2.5, 2.8, 1.6, "Pi\nerste Schichten", "neu", fs=19)
    for k in range(5):
        ax.add_patch(Circle((5.3 + k * 0.45, 2.5 + (k % 2) * 0.25 - 0.1), 0.14, fc=ORANGE, ec="none", zorder=4))
    pf(ax, 3.2, 2.5, 4.9, 2.5); pf(ax, 7.6, 2.5, 8.6, 2.5)
    txt(ax, 6.2, 3.5, "wenige Born-\nStichproben", fs=18, bold=True)
    box(ax, 10.2, 2.5, 3.0, 1.6, "Server\nrest. Schichten", "aus", fs=18)
    box(ax, 6.0, 0.8, 9.0, 0.8, "Genauigkeit gegen gesendete Bytes", "blau", fs=18)


def z_umkehr(ax):
    xs = [1.4, 4.0, 6.6, 9.2]
    for x in xs:
        box(ax, x, 3.5, 1.8, 1.2, "Schicht", "neu", fs=19)
    for a, b in zip(xs[:-1], xs[1:]):
        pf(ax, a + 0.95, 3.8, b - 0.95, 3.8)
        pf(ax, b - 0.95, 3.2, a + 0.95, 3.2)
    txt(ax, 5.3, 4.7, "vorwärts", bold=True, fs=18)
    txt(ax, 5.3, 2.5, "rückwärts neu berechnet, nicht gespeichert", color=BLAU, bold=True, fs=18)
    box(ax, 5.3, 1.0, 8.0, 0.9, "fast konstanter Speicher, auch auf dem Pi", "aus", fs=19)


def z_clifford(ax):
    fluss(ax, 3.3, [("Eingang\n(Bits)", "ein"), ("XOR /\nParität", "neu"), ("XOR /\nParität", "neu"), ("Ausgang", "aus")], x0=0.4, x1=11.6, h=1.5)
    txt(ax, 6.0, 4.7, "Clifford-Kern = nur Bitoperationen", bold=True)
    box(ax, 6.0, 1.3, 9.0, 0.9, "gegen gleiches Netz in Gleitkomma", "blau", fs=19)


def z_magie(ax):
    ax.plot([1.0, 1.0, 7.5], [4.6, 1.0, 1.0], color=DUNKEL, lw=2)
    xs = np.linspace(1.3, 7.2, 40)
    ax.plot(xs, 1.4 + 2.8 * (1 - np.exp(-(xs - 1.3) * 0.9)), color=ORANGE, lw=5)
    ax.plot(xs, 1.4 + 1.6 * (1 - np.exp(-(xs - 1.3) * 0.35)), color=BLAU, lw=5)
    txt(ax, 4.2, 0.4, "Zahl der Multiplikationen k", color=SG)
    txt(ax, 6.6, 4.5, "QIRE: Magiewinkel", color=ORANGE, bold=True, fs=18)
    txt(ax, 6.0, 1.9, "kleines dichtes Netz", color=BLAU, bold=True, fs=18)
    box(ax, 10.2, 2.8, 3.2, 1.6, "Rest:\nBitoperationen", "aus", fs=19)


def z_pythagoras(ax):
    t = np.linspace(0, np.pi / 2, 50)
    ax.plot(2.5 + 2.0 * np.cos(t), 0.9 + 2.0 * np.sin(t), color=DUNKEL, lw=2)
    ax.plot([2.5, 2.5 + 1.6], [0.9, 0.9 + 1.2], color=ORANGE, lw=6)
    ax.plot([2.5 + 1.6, 2.5 + 1.6], [0.9, 0.9 + 1.2], color=SG, lw=2)
    ax.plot([2.5, 2.5 + 1.6], [0.9, 0.9], color=SG, lw=2)
    txt(ax, 3.3, 0.45, "cos = 4/5", fs=18); txt(ax, 5.6, 1.5, "sin\n= 3/5", fs=18)
    pf(ax, 6.6, 2.5, 7.6, 2.5)
    box(ax, 9.4, 3.4, 3.6, 1.2, "exakt in Integer", "neu", fs=19)
    box(ax, 9.4, 1.9, 3.6, 1.0, "keine Rundungsdrift", "aus", fs=19)
    txt(ax, 9.4, 0.7, "gegen gerundete Gleitkomma-Drehung", color=SG, fs=17)


def z_bitstrom(ax):
    rng = np.random.default_rng(3)
    for k, (y, p) in enumerate([(4.0, 0.7), (2.7, 0.5)]):
        for i in range(16):
            if rng.random() < p:
                ax.add_patch(Rectangle((0.6 + i * 0.3, y - 0.3), 0.2, 0.6, fc=ORANGE, ec="none", zorder=3))
            else:
                ax.add_patch(Rectangle((0.6 + i * 0.3, y - 0.05), 0.2, 0.1, fc=SG, ec="none", zorder=3))
    txt(ax, 2.9, 4.7, "Bitstrom: Anteil der 1 = p", fs=18, bold=True)
    pf(ax, 5.7, 3.3, 6.9, 3.3)
    box(ax, 8.1, 3.3, 2.0, 1.2, "UND", "neu", fs=22, bold=True)
    pf(ax, 9.2, 3.3, 10.0, 3.3)
    box(ax, 11.0, 3.3, 1.8, 1.2, "p·q", "aus", fs=20)
    box(ax, 6.0, 1.0, 9.0, 0.9, "gegen int8: Genauigkeit und Energie", "blau", fs=19)


def z_naturgrad(ax):
    t = np.linspace(0, 1, 60)
    for k, (x0, c) in enumerate([(1.0, BLAU), (4.4, ORANGE)]):
        ax.add_patch(matplotlib.patches.Ellipse((x0 + 1.6, 2.6), 3.0, 1.2 if k == 0 else 3.0, angle=30 if k == 0 else 0, fc="none", ec=c, lw=3))
    ax.plot([1.2, 1.9, 2.3, 2.5, 2.6], [4.2, 3.0, 2.8, 2.45, 2.6], color=BLAU, lw=3, marker="o")
    ax.plot([4.6, 5.9], [4.0, 2.6], color=ORANGE, lw=3, marker="o")
    txt(ax, 2.6, 4.75, "Adam: viele Schritte", color=BLAU, bold=True, fs=17)
    txt(ax, 6.0, 4.75, "natürlich: wenige", color=ORANGE, bold=True, fs=17)
    pf(ax, 7.8, 2.6, 8.6, 2.6)
    box(ax, 9.9, 3.2, 3.4, 1.2, "Fubini-Study-\nMetrik", "neu", fs=19)
    box(ax, 9.9, 1.6, 3.4, 1.0, "weniger Schritte", "aus", fs=19)


def z_popcount(ax):
    fluss(ax, 3.4, [("Eingang\n(Bits)", "ein"), ("XOR", "neu"), ("Popcount", "neu"), ("Ausgang", "aus")], x0=0.4, x1=11.6, h=1.4)
    txt(ax, 6.0, 4.7, "statt Multiplikation: Bitzählung", bold=True)
    box(ax, 6.0, 1.3, 9.0, 0.9, "Zeit und Energie auf dem Pi gegen int8", "blau", fs=19)


def z_fruehausstieg(ax):
    fluss(ax, 3.4, [("Schicht 1", "ein"), ("Schicht 2", "ein"), ("Schicht 3", "ein"), ("Schicht 4", "ein")], x0=0.4, x1=8.4, h=1.1, fs=17)
    ax.plot([4.6, 4.6], [2.4, 4.4], color=ORANGE, lw=4, zorder=7)
    txt(ax, 4.6, 4.75, "scharf genug: Stopp", color=ORANGE, bold=True, fs=18)
    box(ax, 10.3, 3.4, 2.8, 1.2, "Ausgabe", "aus")
    pf(ax, 4.8, 4.4, 9.3, 4.0)
    box(ax, 6.0, 1.3, 9.0, 0.9, "leichte Eingabe: wenig Energie", "neu", fs=19)


def z_born_bits(ax):
    rng = np.random.default_rng(5)
    for y, p in [(4.0, 0.8), (2.9, 0.4)]:
        for i in range(14):
            if rng.random() < p:
                ax.add_patch(Rectangle((0.6 + i * 0.3, y - 0.3), 0.2, 0.6, fc=ORANGE, ec="none", zorder=3))
            else:
                ax.add_patch(Rectangle((0.6 + i * 0.3, y - 0.05), 0.2, 0.1, fc=SG, ec="none", zorder=3))
    txt(ax, 2.7, 4.75, "Werte als Bitströme", bold=True, fs=18)
    pf(ax, 5.1, 3.45, 6.3, 3.45)
    box(ax, 7.4, 3.45, 2.0, 1.2, "UND", "neu", fs=22, bold=True)
    pf(ax, 8.5, 3.45, 9.4, 3.45)
    box(ax, 10.5, 3.45, 2.0, 1.2, "Netz", "aus")
    box(ax, 6.0, 1.2, 9.0, 0.9, "ganzes Netz ohne Multiplizierer", "blau", fs=19)


def z_delta(ax):
    for i in range(10):
        ch = i in (3, 7)
        ax.add_patch(Rectangle((0.6 + i * 0.5, 3.1), 0.4, 0.8, fc=ORANGE if ch else "#EEEEEE", ec=DUNKEL, lw=1.2, zorder=3))
    txt(ax, 3.1, 4.5, "nur 2 von 10 Werten ändern sich", bold=True, fs=18)
    pf(ax, 5.9, 3.5, 6.9, 3.5)
    box(ax, 8.2, 3.5, 2.4, 1.2, "Δ mischen", "neu")
    pf(ax, 9.45, 3.5, 10.2, 3.5)
    box(ax, 11.0, 3.5, 1.4, 1.2, "+ alt", "aus", fs=18)
    box(ax, 6.0, 1.3, 9.0, 0.9, "Linearität: H(x+Δ) = Hx + HΔ", "blau", fs=19)


def z_viele_koepfe(ax):
    box(ax, 2.0, 2.5, 3.0, 1.4, "fester\nHadamard-Kern", "neu")
    for k, y in enumerate([4.0, 2.5, 1.0]):
        box(ax, 8.0, y, 2.4, 0.9, f"Kopf {k + 1}", "blau", fs=19)
        pf(ax, 3.6, 2.5, 6.7, y)
        box(ax, 10.9, y, 1.7, 0.9, f"Aufgabe {k + 1}", "aus", fs=16)
        pf(ax, 9.2, y, 10.05, y)
    txt(ax, 2.0, 0.7, "einmal gespeichert", color=SG, fs=18)


def z_nur_k(ax):
    z = np.array([0.4, 1.0, 0.5, 2.6, 0.3, 1.8, 0.6, 0.2])
    balken(ax, 0.5, 1.2, z, 4.8, 2.8, GRAU)
    for i in (3, 5):
        ax.add_patch(Rectangle((0.5 + i * 0.6 + 0.04, 1.2), 0.6 * 0.7, z[i] / 2.6 * 2.8, fc=ORANGE, ec="none", zorder=3))
    txt(ax, 2.9, 4.6, "viele mögliche Ausgaben", bold=True, fs=18)
    pf(ax, 5.6, 2.5, 6.6, 2.5)
    box(ax, 8.4, 3.4, 3.2, 1.2, "k Kandidaten\nper Stichprobe", "neu", fs=19)
    box(ax, 8.4, 1.6, 3.2, 1.0, "weniger Operationen", "aus", fs=19)


def z_energie_verlust(ax):
    box(ax, 2.2, 3.4, 3.4, 1.1, "Verlust Aufgabe", "blau")
    txt(ax, 4.5, 3.4, "+", bold=True, fs=28)
    box(ax, 7.0, 3.4, 4.0, 1.1, "λ · (Mult. + Bitwechsel)", "neu", fs=18)
    pf(ax, 9.1, 3.4, 10.0, 3.4)
    box(ax, 11.0, 3.4, 1.8, 1.1, "billiges\nNetz", "aus", fs=17)
    box(ax, 6.0, 1.3, 9.0, 0.9, "Pareto: Genauigkeit gegen Energie", "grau", fs=19)


def z_lehrer(ax):
    box(ax, 2.0, 3.5, 3.2, 1.3, "Lehrer\n(Cloud)", "blau")
    pf(ax, 3.7, 3.5, 5.7, 3.5)
    box(ax, 7.2, 3.5, 3.0, 1.3, "fester Kern\n(Bit)", "ein")
    pf(ax, 8.8, 3.5, 9.7, 3.5)
    box(ax, 10.8, 3.5, 2.0, 1.3, "Skalen\n(Pi)", "neu")
    txt(ax, 10.8, 2.5, "nur das wird gelernt", color=ORANGE, bold=True, fs=17)
    box(ax, 6.0, 1.0, 9.0, 0.9, "Magie-Teil klein: wenige Zahlen (D9)", "aus", fs=19)


def z_born_tabelle(ax):
    box(ax, 1.6, 3.5, 2.4, 1.2, "z\n(8 Bit)", "ein")
    pf(ax, 2.85, 3.5, 4.2, 3.5)
    for i in range(5):
        ax.add_patch(Rectangle((4.4, 4.2 - i * 0.35), 2.2, 0.3, fc="#FDE9D9" if i != 2 else ORANGE, ec=DUNKEL, lw=1.2, zorder=3))
    txt(ax, 5.5, 2.25, "Tabelle: 256 Einträge", bold=True, fs=18)
    pf(ax, 6.8, 3.5, 8.2, 3.5)
    box(ax, 9.3, 3.5, 2.0, 1.2, "z²\n(16 Bit)", "aus")
    box(ax, 6.0, 1.0, 9.0, 0.9, "kein Multiplizierer, auch beim Auslesen", "blau", fs=19)


def z_ein_seed(ax):
    box(ax, 1.8, 3.5, 2.6, 1.2, "Seed\n(32 Bit)", "neu")
    pf(ax, 3.2, 3.5, 4.5, 3.5)
    box(ax, 6.0, 3.5, 3.0, 1.2, "Vorzeichen,\nPermutationen", "ein", fs=19)
    txt(ax, 6.0, 4.55, "wird bei Bedarf erzeugt", color=SG, fs=17)
    txt(ax, 8.1, 3.5, "+", bold=True, fs=28)
    box(ax, 10.2, 3.5, 3.4, 1.2, "lernbare Teile\n(gespeichert)", "aus", fs=19)
    box(ax, 6.0, 1.3, 9.0, 0.9, "gespeichert: Seed plus wenige Zahlen", "blau", fs=19)


def z_im_cache(ax):
    ax.plot([1.2, 1.2, 11.2], [4.4, 0.9, 0.9], color=DUNKEL, lw=1.5, zorder=2)
    xs = np.linspace(1.4, 11.0, 50)
    ys = np.where(xs < 6.0, 1.3 + 0.12 * (xs - 1.4), 2.6 + 0.3 * (xs - 6.0))
    ax.plot(xs, ys, color=BLAU, lw=3, zorder=3)
    ax.plot([6.0, 6.0], [0.9, 4.4], color=ORANGE, lw=3, ls="--", zorder=3)
    txt(ax, 6.0, 4.75, "L2-Cache (etwa 1 MB)", color=ORANGE, bold=True, fs=18)
    txt(ax, 3.6, 3.3, "alles im Cache", fs=18)
    txt(ax, 9.0, 1.6, "Zugriffe auf RAM", fs=18)
    txt(ax, 6.2, 0.4, "Modellgröße", fs=18)
    txt(ax, 0.55, 2.7, "Energie", fs=18, rot=90)


def z_bitebenen(ax):
    for i, (t, k) in enumerate([("Bit 7", "neu"), ("Bit 6", "neu"), ("Bit 5", "ein"), ("…", "grau")]):
        box(ax, 1.5, 4.4 - i * 0.85, 2.4, 0.7, t, k, fs=18)
    pf(ax, 2.9, 3.1, 4.3, 3.1)
    box(ax, 5.6, 3.1, 2.2, 1.4, "Bit-\nHadamard", "neu", fs=19)
    pf(ax, 6.7, 3.1, 7.7, 3.1)
    box(ax, 9.0, 3.1, 2.4, 1.4, "Born sicher?\nja: Stopp", "aus", fs=18)
    box(ax, 6.0, 0.5, 9.0, 0.7, "wichtigste Bits zuerst, progressive Genauigkeit", "blau", fs=18)


def z_waechter(ax):
    box(ax, 1.7, 3.5, 2.6, 1.2, "winziges\nQIRE-Netz", "neu", fs=19)
    txt(ax, 1.7, 2.6, "wacht ständig", color=SG, fs=17)
    pf(ax, 3.1, 3.5, 4.4, 3.5)
    box(ax, 5.6, 3.5, 2.2, 1.2, "Born\nunsicher?", "weiss", fs=19)
    pf(ax, 6.7, 3.5, 7.8, 3.5)
    txt(ax, 7.25, 3.9, "ja", fs=17)
    box(ax, 9.3, 3.5, 3.0, 1.2, "großes Modell\nwecken", "blau", fs=19)
    box(ax, 6.0, 1.3, 9.0, 0.9, "sicher: Antwort sofort, große Rechnung gespart", "aus", fs=19)


def z_schwarm(ax):
    pos = [(1.6, 3.9), (1.6, 1.4), (6.6, 2.65)]
    for k, (x, y) in enumerate(pos):
        box(ax, x, y, 2.4, 1.0, f"Pi {k + 1}", "ein", fs=19)
    pf(ax, 2.9, 3.6, 5.3, 2.9)
    pf(ax, 2.9, 1.7, 5.3, 2.4)
    box(ax, 10.2, 3.9, 3.2, 1.0, "Born-Stichproben", "neu", fs=19)
    box(ax, 10.2, 1.4, 3.2, 1.0, "Bitströme (D11)", "neu", fs=19)
    pf(ax, 7.8, 3.0, 8.6, 3.7)
    pf(ax, 7.8, 2.3, 8.6, 1.6)
    txt(ax, 6.0, 0.4, "statt ganzer Gewichte", bold=True, fs=18)


def z_mikrocontroller(ax):
    box(ax, 2.4, 3.6, 4.0, 1.4, "RP2040 / Pico\n264 KB RAM", "ein", fs=19)
    box(ax, 2.4, 1.7, 4.0, 1.0, "keine Gleitkommaeinheit", "grau", fs=18)
    pf(ax, 4.6, 3.6, 6.6, 3.6)
    box(ax, 8.6, 3.6, 3.6, 1.4, "Hadamard:\n+ und − genügt", "neu", fs=19)
    box(ax, 8.6, 1.7, 3.6, 1.0, "Netz passt in RAM", "aus", fs=18)


def z_pareto(ax):
    ax.plot([1.2, 1.2, 11.4], [4.5, 0.9, 0.9], color=DUNKEL, lw=1.5, zorder=2)
    xd = np.array([6.5, 8.0, 9.5, 11.0]); yd = np.array([2.3, 3.1, 3.6, 3.9])
    xq = np.array([2.5, 4.0, 5.5, 7.0]); yq = np.array([1.9, 3.0, 3.6, 3.9])
    xb = np.array([2.0, 3.2, 4.4]); yb = np.array([1.4, 1.9, 2.3])
    ax.plot(xd, yd, "-o", color=BLAU, lw=2.5, ms=8, zorder=4)
    ax.plot(xb, yb, "-o", color=SG, lw=2.5, ms=8, zorder=4)
    ax.plot(xq, yq, "-o", color=ORANGE, lw=3.5, ms=9, zorder=5)
    txt(ax, 3.4, 4.1, "QIRE", color=ORANGE, bold=True, fs=19)
    txt(ax, 10.0, 2.7, "dicht", color=BLAU, bold=True, fs=19)
    txt(ax, 3.4, 1.1 + 0.0, "", fs=1)
    txt(ax, 5.9, 1.45, "1 Bit", color=SG, bold=True, fs=19)
    txt(ax, 6.3, 0.4, "Energie (Joule)", fs=18)
    txt(ax, 0.55, 2.7, "Genauigkeit", fs=18, rot=90)


def z_born_sampling(ax):
    box(ax, 1.5, 3.5, 2.4, 1.2, "Zeilen\nmit Norm", "ein", fs=19)
    pf(ax, 2.8, 3.5, 4.0, 3.5)
    for i, hh in enumerate([0.2, 1.1, 0.35, 0.8, 0.15, 0.5]):
        ax.add_patch(Rectangle((4.3 + i * 0.5, 2.9), 0.38, hh, fc=ORANGE if hh > 0.6 else "#FDE9D9", ec=DUNKEL, lw=1.2, zorder=3))
    txt(ax, 5.55, 4.4, "p ~ ‖Zeile‖²", color=ORANGE, bold=True, fs=19)
    pf(ax, 7.6, 3.5, 8.6, 3.5)
    box(ax, 10.2, 3.5, 3.0, 1.2, "nur k Zeilen\nrechnen", "neu", fs=19)
    box(ax, 6.0, 1.3, 11.0, 0.9, "gegen uniform und Top-k bei gleichem k", "blau", fs=19)


def z_schatten_attention(ax):
    box(ax, 1.5, 3.5, 2.2, 1.2, "Q, K", "ein")
    pf(ax, 2.7, 3.5, 3.9, 3.5)
    box(ax, 5.3, 3.5, 2.6, 1.2, "Hadamard-\nSkizze", "neu", fs=19)
    pf(ax, 6.7, 3.5, 7.9, 3.5)
    box(ax, 9.6, 3.5, 3.2, 1.2, "viele Scores\ngeschätzt", "aus", fs=19)
    box(ax, 6.0, 1.3, 11.0, 0.9, "gegen Performer / Linformer, gleiches Budget", "blau", fs=19)


def z_verschraenkungsbudget(ax):
    box(ax, 1.7, 3.5, 2.6, 1.2, "Entropie\nmessen", "neu", fs=19)
    pf(ax, 3.0, 3.5, 4.3, 3.5)
    box(ax, 5.6, 3.5, 2.4, 1.2, "Budget\nvergeben", "ein", fs=19)
    pf(ax, 6.8, 3.5, 8.1, 3.5)
    for i, hh in enumerate([0.4, 1.3, 0.8, 1.6, 0.6]):
        ax.add_patch(Rectangle((8.6 + i * 0.6, 2.8), 0.45, hh, fc=ORANGE, ec=DUNKEL, lw=1.2, zorder=3))
    txt(ax, 10.2, 2.35, "Rang je Schicht", fs=17, color=SG)
    box(ax, 6.0, 1.0, 11.0, 0.8, "gegen festen Rang, gleiche Gesamt-FLOPs", "blau", fs=19)


def z_mera(ax):
    for x in (1.5, 3.2, 4.9, 6.6):
        box(ax, x, 4.2, 1.2, 0.6, "Dis.", "neu", fs=15)
    for x in (2.35, 5.75):
        box(ax, x, 3.1, 1.6, 0.6, "Iso", "ein", fs=16)
    box(ax, 4.05, 2.0, 1.6, 0.6, "Iso", "ein", fs=16)
    for a, b in [(1.5, 2.35), (3.2, 2.35), (4.9, 5.75), (6.6, 5.75)]:
        pf(ax, a, 3.85, b, 3.45)
    pf(ax, 2.35, 2.75, 3.8, 2.35)
    pf(ax, 5.75, 2.75, 4.3, 2.35)
    txt(ax, 10.0, 3.6, "Tiefe ~ log(Kontext)", bold=True, fs=18, color=ORANGE)
    txt(ax, 10.0, 3.0, "Dis. = Disentangler\nIso = Isometrie", fs=17, color=SG)
    box(ax, 10.0, 1.5, 3.8, 0.9, "gegen Pooling ohne\nDisentangler", "blau", fs=17)


def z_dmrg(ax):
    for i in range(4):
        box(ax, 1.4 + i * 1.7, 3.6, 1.1, 1.0, f"L{i + 1}", "ein" if i != 1 else "neu", fs=19)
    for i in range(3):
        pf(ax, 1.95 + i * 1.7 + 0.05, 3.6, 1.4 + (i + 1) * 1.7 - 0.6, 3.6)
    txt(ax, 3.1, 2.75, "diese Lage lokal lösen (kleinste Quadrate)", fs=17, color=ORANGE, bold=True)
    pf(ax, 7.9, 3.6, 9.0, 3.6)
    txt(ax, 10.4, 3.6, "hin und her\nsweepen", fs=19, bold=True)
    box(ax, 6.0, 1.3, 11.0, 0.9, "keine globale Rückpropagation; gegen Adam", "blau", fs=19)


def z_interferenz(ax):
    xs = np.linspace(0.7, 4.7, 200)
    ax.plot(xs, 3.9 + 0.5 * np.sin(5 * xs), color=BLAU, lw=2.5, zorder=3)
    ax.plot(xs, 3.9 - 0.5 * np.sin(5 * xs), color=ORANGE, lw=2.5, zorder=3)
    ax.plot([0.7, 4.7], [3.9, 3.9], color=DUNKEL, lw=1.5, ls="--", zorder=2)
    txt(ax, 2.7, 2.95, "Summe: löscht aus", fs=18)
    pf(ax, 5.1, 3.9, 6.2, 3.9)
    box(ax, 7.4, 3.9, 2.2, 1.2, "Betrag²\n(Born)", "neu", fs=19)
    box(ax, 10.5, 3.9, 2.8, 1.2, "p", "aus", fs=19)
    pf(ax, 8.5, 3.9, 9.1, 3.9)
    box(ax, 6.0, 1.3, 11.0, 0.9, "gegen reelle Vorzeichen-Variante, gleiche Parameter", "blau", fs=19)


def z_lindblad(ax):
    box(ax, 1.9, 3.6, 2.8, 1.2, "Unitär\n(Drehung)", "ein", fs=19)
    txt(ax, 3.9, 3.6, "+", bold=True, fs=28)
    box(ax, 5.9, 3.6, 3.0, 1.2, "Dissipation\n(Dämpfung)", "neu", fs=19)
    pf(ax, 7.5, 3.6, 8.6, 3.6)
    box(ax, 10.2, 3.6, 3.0, 1.2, "kontraktive\nRekurrenz", "aus", fs=19)
    box(ax, 6.0, 1.3, 11.0, 0.9, "W12 rein unitär; Kontrolle: LRU / Diagonal-Rekurrenz", "blau", fs=19)


def z_dequantisierung(ax):
    fluss(ax, 3.4, [("Quanten-\nalgorithmus", "ein"), ("Dequanti-\nsierung", "grau"), ("klassischer\nAlgorithmus", "blau"), ("QIRE-\nBaustein", "neu")], h=1.6, fs=19)
    txt(ax, 6.0, 1.7, "Idee aus der Quantenphysik, Ausführung klassisch", bold=True, fs=19)
    txt(ax, 6.0, 0.9, "quanten-inspirierter Vorteil, kein Quantenvorteil", fs=18, color=SG)


FUNKTIONEN = {k: v for k, v in globals().items() if k.startswith("z_")}
# Zusatzserien: serien/g_<name>.py definiert z_-Funktionen; Hilfsfunktionen dieses Moduls stehen dort als globale Namen bereit
import importlib.util as _ilu
for _f in sorted((HIER / "serien").glob("g_*.py")):
    _spec = _ilu.spec_from_file_location(_f.stem, _f); _m = _ilu.module_from_spec(_spec)
    _m.__dict__.update({k: v for k, v in globals().items() if not k.startswith("__")})
    _spec.loader.exec_module(_m)
    FUNKTIONEN.update({k: v for k, v in vars(_m).items() if k.startswith("z_")})


def zeichne_alle(nur=None):
    sys.path.insert(0, str(HIER))
    from ideen import IDEEN
    (HIER / "bilder").mkdir(exist_ok=True)
    for i in IDEEN:
        if nur and i["id"] not in nur:
            continue
        fig = plt.figure(figsize=(W, H))
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
        FUNKTIONEN[i["zeichne"]](ax)
        fig.savefig(HIER / "bilder" / f"{i['id']}.png", dpi=200)
        plt.close(fig)
    print("Bilder:", len(IDEEN) if not nur else len(nur))


def zeichne_details(nur=None):
    """Bilder der ausführlichen Folien: bilder/<id>_<n>.png (n ab 1)."""
    sys.path.insert(0, str(HIER))
    from ideen import IDEEN
    k = 0
    for i in IDEEN:
        if nur and i["id"] not in nur:
            continue
        for n, fo in enumerate(i.get("ausfuehrlich", []), 1):
            if not fo.get("bild"):
                continue
            fig = plt.figure(figsize=(W, H))
            ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
            FUNKTIONEN[fo["bild"]](ax)
            fig.savefig(HIER / "bilder" / f"{i['id']}_{n}.png", dpi=200)
            plt.close(fig); k += 1
    print("Detailbilder:", k)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--details":
        zeichne_details(set(a[1:]) or None)
    else:
        zeichne_alle(set(a) or None)
