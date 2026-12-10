"""Grafiken der Erklärfolien, Gruppe 1 (W01-W23). Hilfsfunktionen aus grafiken.py stehen global bereit."""
from scipy.linalg import expm as _expm
from scipy.optimize import linear_sum_assignment as _lsa
from scipy.special import erf as _erf
from matplotlib.colors import LinearSegmentedColormap as _LSC


def _zeile(ax, x0, y, werte, kind="weiss", dx=1.25, w=1.1, h=0.85, fs=22):
    for i, v in enumerate(werte):
        box(ax, x0 + i * dx, y, w, h, str(v), kind, fs=fs)


def _reihen(ax, zeilen, x0=4.4, dx=1.25, y0=4.1, dy=1.5, fs=22):
    """zeilen: (Beschriftung, Werte, Art, Pfeiltext davor)."""
    n = len(zeilen[0][1])
    xm = x0 + (n - 1) * dx / 2
    for k, (lab, werte, kind, schritt) in enumerate(zeilen):
        y = y0 - k * dy
        txt(ax, 0.3, y, lab, fs=18, ha="left")
        _zeile(ax, x0, y, werte, kind, dx=dx, fs=fs)
        if k > 0:
            pf(ax, xm, y + dy - 0.5, xm, y + 0.5)
            txt(ax, xm + 0.3, y + dy / 2, schritt, fs=17, ha="left", color=SG)


# ------------------------------------------------------------------ W01
def z_a1_mischbeispiel(ax):
    _reihen(ax, [("Eingabe", [3, 1, 2, 0], "ein", ""),
                 ("nach Mischen", [3, 2, 1, 0], "neu", "H ÷ 2 (nur + und −)"),
                 ("nach z²", [9, 4, 1, 0], "aus", "quadrieren")], x0=4.0, dy=1.6, y0=4.1)
    txt(ax, 11.0, 4.1, "Summe der\nQuadrate: 14", fs=17, color=SG)
    txt(ax, 11.0, 0.9, "Summe: 14", fs=17, color=SG)


def z_a1_kopf_vgl(ax):
    BI.raster(ax, 0.6, 1.0, 3.0, np.ones((8, 8)), BLAU, gitter="white", lw=0.8)
    txt(ax, 2.1, 4.4, "dichter Kopf", bold=True, color=BLAU)
    txt(ax, 2.1, 0.5, "jede Zahl frei", fs=18, color=SG)
    txt(ax, 4.6, 2.5, "gegen", fs=20, color=SG)
    BI.raster(ax, 5.6, 1.0, 3.0, (BI.hadamard(8) > 0).astype(float), GRAU, gitter=GRAU, lw=0.6)
    txt(ax, 7.1, 4.4, "H fest", bold=True)
    BI.raster(ax, 9.0, 1.0, 2.6, np.eye(8), ORANGE, gitter=GRAU, lw=0.6)
    txt(ax, 10.3, 4.4, "D lernbar", bold=True, color=ORANGE)
    txt(ax, 8.9, 0.5, "nur die Diagonale kostet Zahlen", fs=18, color=SG)


# ------------------------------------------------------------------ W02
def z_a1_zwei_basen(ax):
    txt(ax, 6.0, 4.6, "Eingabe x = (3, 1, 2, 0)", bold=True)
    _zeile(ax, 1.4, 2.5, [9, 1, 4, 0], "blau", dx=1.3, fs=22)
    _zeile(ax, 6.6, 2.5, [9, 4, 1, 0], "neu", dx=1.3, fs=22)
    txt(ax, 3.3, 3.55, "Pixel: x²", color=BLAU, bold=True)
    txt(ax, 8.5, 3.55, "Hadamard: (Hx)²", color=ORANGE, bold=True)
    ax.plot([1.0, 5.9], [1.65, 1.65], color=BLAU, lw=3)
    ax.plot([6.2, 11.1], [1.65, 1.65], color=ORANGE, lw=3)
    txt(ax, 6.0, 0.9, "zusammen: 8 Merkmale statt 4", bold=True, fs=20)
    txt(ax, 6.0, 0.3, "zwei Sichten auf dasselbe Bild", fs=17, color=SG)


# ------------------------------------------------------------------ W03
def z_a1_born_vs_soft(ax):
    soft = [0.67, 0.245, 0.090]
    born = [0.643, 0.286, 0.071]
    y0, hm = 1.1, 3.0
    for i in range(3):
        xg = 1.4 + i * 3.6
        for j, (v, f) in enumerate([(soft[i], BLAU), (born[i], ORANGE)]):
            x = xg + j * 1.25
            hh = v / 0.7 * hm
            ax.add_patch(Rectangle((x, y0), 1.1, hh, fc=f, ec="none", zorder=2))
            txt(ax, x + 0.55, y0 + hh + 0.25, f"{v*100:.0f} %", fs=16)
        txt(ax, xg + 1.15, 0.6, f"z = {3 - i}", fs=19)
    ax.plot([1.0, 11.4], [y0, y0], color=DUNKEL, lw=1.5)
    txt(ax, 3.0, 4.75, "Softmax (e^z)", color=BLAU, bold=True, fs=18)
    txt(ax, 8.4, 4.75, "Born (z²)", color=ORANGE, bold=True, fs=18)


# ------------------------------------------------------------------ W04
def z_a1_signkette(ax):
    _reihen(ax, [("Eingang: Vorzeichen", ["+", "−", "+", "+"], "ein", ""),
                 ("nach D (±1)", ["+", "−", "−", "+"], "neu", "D = (+, +, −, +)"),
                 ("nach H", [0, 0, 0, 4], "neu", "nur addieren/subtrahieren"),
                 ("nach |z|", [0, 0, 0, 4], "aus", "Betrag")], x0=4.2, dy=1.2, y0=4.3, fs=22)


# ------------------------------------------------------------------ W05
def z_a1_spektrum_flach(ax):
    balken(ax, 0.8, 1.3, [0.25, 0.25, 0.25, 0.25], 4.2, 2.6, GRAU, mx=1.0, bw=0.7)
    balken(ax, 6.6, 1.3, [0.9, 0.05, 0.03, 0.02], 4.2, 2.6, ORANGE, mx=1.0, bw=0.7)
    txt(ax, 2.9, 4.5, "flaches Spektrum", bold=True)
    txt(ax, 8.7, 4.5, "spitzes Spektrum", bold=True, color=ORANGE)
    txt(ax, 2.9, 0.7, "Flachheit = 1", fs=20)
    txt(ax, 8.7, 0.7, "Flachheit ≈ 0,31", fs=20, color=ORANGE)
    txt(ax, 5.8, 2.6, "|", fs=1, color="white")


# ------------------------------------------------------------------ W06
def z_a1_kaskade(ax):
    ps = ["0,40", "0,70", "0,95", "—"]
    for i in range(4):
        x = 1.5 + i * 3.0
        box(ax, x, 3.6, 2.0, 1.1, f"Lage {i + 1}", "neu" if i < 3 else "grau", fs=20)
        if i < 3:
            pf(ax, x + 1.05, 3.6, x + 1.95, 3.6) if i < 2 else None
        txt(ax, x, 2.75, "max p = " + ps[i] if i < 3 else "übersprungen", fs=18,
            color=SG if i == 3 else "black")
    pf(ax, 7.5, 2.35, 7.5, 1.5, farbe=ORANGE)
    box(ax, 7.5, 0.95, 3.4, 0.8, "fertig: 0,95 ≥ τ = 0,9", "aus", fs=17)
    txt(ax, 1.5, 1.9, "weiter", fs=17, color=SG)
    txt(ax, 4.5, 1.9, "weiter", fs=17, color=SG)


# ------------------------------------------------------------------ W07
def z_a1_router(ax):
    box(ax, 0.9, 2.6, 1.4, 1.0, "Token", "ein", fs=18)
    pf(ax, 1.65, 2.6, 2.4, 2.6)
    box(ax, 3.2, 2.6, 1.5, 1.0, "Router", "blau", fs=18)
    ys = [4.2, 3.4, 1.8, 1.0]
    for k, y in enumerate(ys):
        pf(ax, 3.95, 2.6, 5.5, y)
        box(ax, 6.4, y, 1.7, 0.7, f"Drehung {k + 1}" if k < 4 else "", "neu" if k == 1 else "grau", fs=15)
        pf(ax, 7.3, y, 8.7, 2.6, farbe=ORANGE if k == 1 else SG)
    box(ax, 9.8, 2.6, 2.2, 1.4, "FFN\n(geteilt)", "aus", fs=18)
    txt(ax, 6.4, 0.3, "Router wählt hier: Drehung 2", fs=17, color=SG)


# ------------------------------------------------------------------ W08
def z_a1_walk(ax):
    n = 7
    A = np.zeros((n * n, n * n))
    for r in range(n):
        for c in range(n):
            for dr, dc in ((1, 0), (0, 1)):
                if r + dr < n and c + dc < n:
                    A[r * n + c, (r + dr) * n + c + dc] = A[(r + dr) * n + c + dc, r * n + c] = 1
    psi0 = np.zeros(n * n, complex); psi0[(n // 2) * n + n // 2] = 1
    cm = _LSC.from_list("o", ["white", ORANGE])
    for k, t in enumerate([0, 1, 2]):
        p = np.abs(_expm(-1j * A * t) @ psi0) ** 2
        x0 = 0.5 + k * 4.0
        ax.imshow((p / p.max()).reshape(n, n) ** 0.4, extent=(x0, x0 + 3.2, 0.9, 4.1), cmap=cm, aspect="auto", zorder=2,
                  vmin=0, vmax=1)
        ax.add_patch(Rectangle((x0, 0.9), 3.2, 3.2, fc="none", ec=DUNKEL, lw=1.5, zorder=3))
        txt(ax, x0 + 1.6, 4.55, f"t = {t}", bold=True)
        if k < 2:
            pf(ax, x0 + 3.35, 2.5, x0 + 3.85, 2.5)
    txt(ax, 6.0, 0.4, "ein Pixel breitet sich zu den Nachbarn aus", fs=18, color=SG)
    ax.set_xlim(0, 12); ax.set_ylim(0, 5)


# ------------------------------------------------------------------ W09
def z_a1_norm(ax):
    for y, lab, a, b, d in [(3.7, "dunkles Bild", 3, 4, 5), (1.9, "helles Bild", 6, 8, 10)]:
        txt(ax, 0.3, y + 0.75, lab, fs=17, ha="left")
        _zeile(ax, 1.6, y, [a, b], "ein", dx=1.3)
        pf(ax, 3.2, y, 5.4, y)
        txt(ax, 4.3, y + 0.35, f"÷ {d}", fs=18)
        _zeile(ax, 6.4, y, ["0,6", "0,8"], "neu", dx=1.3)
    txt(ax, 10.0, 3.7, "gleiches\nErgebnis", fs=18, bold=True)
    txt(ax, 10.0, 1.9, "gleiches\nErgebnis", fs=18, bold=True)
    txt(ax, 6.0, 0.7, "Länge 5 bzw. 10;  danach 0,6² + 0,8² = 1", fs=19)


# ------------------------------------------------------------------ W10
def z_a1_mps(ax):
    for i in range(8):
        x = 0.9 + i * 1.4
        box(ax, x, 4.1, 1.0, 0.8, f"A{i + 1}", "neu", fs=17)
        txt(ax, x, 4.75, f"c{i + 1}", fs=15, color=SG)
        if i < 7:
            pf(ax, x + 0.52, 4.1, x + 0.88, 4.1)
    txt(ax, 6.0, 3.5, "Vektor läuft durch die Kette, Byte c wählt die Matrix A", fs=17, color=SG)
    psi = np.array([0.2, -0.6, 0.1, 0.8, -0.3, 0.0, 0.4, -0.1, 0.5])
    p = psi ** 2 / (psi ** 2).sum()
    txt(ax, 2.9, 2.85, "Amplitude ψ(y)", fs=18)
    balken(ax, 0.8, 1.2, psi, 4.2, 0.9, BLAU, mx=0.8, bw=0.7)
    pf(ax, 5.3, 1.3, 6.4, 1.3)
    txt(ax, 8.9, 2.85, "p = ψ² / Summe", fs=18, color=ORANGE)
    balken(ax, 6.7, 0.5, p, 4.4, 1.7, ORANGE, mx=p.max(), bw=0.7)


# ------------------------------------------------------------------ W11
def z_a1_haar(ax):
    for (r, c, v) in [(0, 0, 4), (0, 1, 2), (1, 0, 1), (1, 1, 3)]:
        box(ax, 1.0 + c * 1.1, 3.7 - r * 1.0, 1.0, 0.9, str(v), "ein", fs=22)
    txt(ax, 1.55, 4.55, "2×2-Fenster", fs=17)
    pf(ax, 3.1, 3.2, 5.3, 3.2)
    txt(ax, 4.2, 3.65, "÷ 2", fs=18)
    for k, (lab, v) in enumerate([("Summe", 5), ("links − rechts", 0), ("oben − unten", 1), ("diagonal", 2)]):
        y = 4.4 - k * 0.95
        box(ax, 6.0, y, 1.0, 0.8, str(v), "neu", fs=22)
        txt(ax, 6.7, y, lab, fs=18, ha="left")
    txt(ax, 2.0, 1.3, "Max-Pooling behielte nur 4", fs=18, color=SG)
    txt(ax, 6.0, 0.4, "Quadrate: 16+4+1+9 = 30 = 25+0+1+4", fs=18, color=SG)


# ------------------------------------------------------------------ W12
def z_a1_unitaer(ax):
    ang = np.deg2rad([20, 80, 140, 200, 260])
    cx, cy = 3.0, 2.6
    th = np.linspace(0, 2 * np.pi, 100)
    ax.plot(cx + 1.6 * np.cos(th), cy + 1.6 * np.sin(th), color=GRAU, lw=1.5, ls="--")
    for a in ang:
        ax.plot(cx + 1.6 * np.cos(a), cy + 1.6 * np.sin(a), "o", color=ORANGE, ms=13, zorder=5)
    pf(ax, cx, cy, cx + 1.6 * np.cos(ang[0]), cy + 1.6 * np.sin(ang[0]), farbe=ORANGE)
    txt(ax, cx, 0.5, "H·D: nur drehen, Länge bleibt", fs=18, color=ORANGE, bold=True)
    cx2 = 9.0
    r = np.linspace(0.5, 1.9, 200)
    a2 = np.deg2rad(np.linspace(20, 330, 200))
    ax.plot(cx2 + r * np.cos(a2), cy + r * np.sin(a2), color=BLAU, lw=2, zorder=4)
    ax.plot(cx2 + r[::40] * np.cos(a2[::40]), cy + r[::40] * np.sin(a2[::40]), "o", color=BLAU, ms=12, zorder=5)
    txt(ax, cx2, 0.5, "dichtes W: Länge wächst", fs=18, color=BLAU, bold=True)
    txt(ax, 6.0, 4.7, "Zustand h Schritt für Schritt", fs=17, color=SG)


# ------------------------------------------------------------------ W13
def z_a1_kronecker(ax):
    for j, v in enumerate([3, 4, 5]):
        box(ax, 3.4 + j * 1.2, 4.2, 1.05, 0.8, str(v), "blau", fs=22)
    for i, v in enumerate([1, 2]):
        box(ax, 1.8, 3.0 - i * 1.1, 1.05, 0.8, str(v), "blau", fs=22)
    for i, a in enumerate([1, 2]):
        for j, b in enumerate([3, 4, 5]):
            box(ax, 3.4 + j * 1.2, 3.0 - i * 1.1, 1.05, 0.8, str(a * b), "neu", fs=22)
    txt(ax, 1.8, 4.2, "b →", fs=20, bold=True)
    txt(ax, 1.8, 0.95, "a", fs=20, bold=True)
    txt(ax, 0.7, 2.4, "a × b", fs=19, bold=True, color=ORANGE)
    txt(ax, 8.9, 3.9, "gespeichert: 2 + 3 = 5 Zahlen", fs=17, ha="left")
    txt(ax, 8.9, 3.2, "erzeugt: 2 · 3 = 6 Zahlen", fs=17, ha="left", color=ORANGE)
    txt(ax, 8.9, 2.1, "4096 Token, d = 128:", fs=17, ha="left")
    txt(ax, 8.9, 1.5, "524 288 Zahlen dicht", fs=17, ha="left", color=BLAU)
    txt(ax, 8.9, 0.9, "6 144 mit Rang 4", fs=17, ha="left", color=ORANGE)
    ax.set_xlim(0, 12.8) if False else None


# ------------------------------------------------------------------ W14
def z_a1_born_wichtig(ax):
    v = [9.67, 0.13, 1.0, 4.33]
    weg = [False, True, True, False]
    y0, hm = 1.2, 2.8
    for i, (val, w) in enumerate(zip(v, weg)):
        x = 1.0 + i * 2.5
        hh = val / 9.67 * hm
        ax.add_patch(Rectangle((x, y0), 1.6, max(hh, 0.04), fc=GRAU if w else ORANGE, ec="none", zorder=2))
        txt(ax, x + 0.8, y0 + hh + 0.3, f"{val:.2f}".replace(".", ","), fs=17)
        txt(ax, x + 0.8, 0.75, f"Neuron {i + 1}", fs=17)
        if w:
            txt(ax, x + 0.8, y0 + hh + 0.85, "weg", fs=18, color=ROT, bold=True)
    ax.plot([0.8, 10.8], [y0, y0], color=DUNKEL, lw=1.5)
    txt(ax, 5.8, 4.7, "mittleres z² je Neuron (50 % entfernen)", fs=18, bold=True)


# ------------------------------------------------------------------ W15
def z_a1_walsh_top(ax):
    balken(ax, 0.5, 1.3, [3, 1, 2, 0], 3.0, 2.5, BLAU, mx=3)
    txt(ax, 2.0, 4.5, "Bild x", bold=True, fs=18)
    pf(ax, 3.7, 2.5, 4.4, 2.5)
    c = [3, 2, 1, 0]
    z = 3.0 / 4
    for i, v in enumerate(c):
        x = 4.7 + i * z
        ax.add_patch(Rectangle((x + 0.08, 1.3), z * 0.7, v / 3 * 2.5, fc=ORANGE if i < 2 else GRAU, ec="none", zorder=2))
    ax.plot([4.7, 7.7], [1.3, 1.3], color=DUNKEL, lw=1.5)
    txt(ax, 6.2, 4.5, "Walsh-Werte", bold=True, fs=18)
    txt(ax, 6.2, 0.8, "k = 2 behalten", fs=16, color=ORANGE)
    pf(ax, 7.9, 2.5, 8.6, 2.5)
    balken(ax, 8.8, 1.3, [2.5, 0.5, 2.5, 0.5], 3.0, 2.5, BLAU, mx=3)
    txt(ax, 10.3, 4.5, "zurück", bold=True, fs=18)
    txt(ax, 10.3, 0.8, "grob, doch ähnlich", fs=16, color=SG)
    txt(ax, 6.0, 0.25, "13 von 14 Energie stecken in den 2 stärksten", fs=16, color=SG)


# ------------------------------------------------------------------ W16
def z_a1_butterfly(ax):
    cols = [1.8, 5.5, 9.2]
    stufen = [[3, 1, 2, 0], [4, 2, 2, 2], [6, 4, 2, 0]]
    ys = [4.0, 3.0, 2.0, 1.0]
    paare = [[(0, 1), (2, 3)], [(0, 2), (1, 3)]]
    for s, pr in enumerate(paare):
        for a, b in pr:
            for i in (a, b):
                for j in (a, b):
                    ax.plot([cols[s] + 0.55, cols[s + 1] - 0.55], [ys[i], ys[j]], color=GRAU, lw=1.6, zorder=1)
    for s in range(3):
        for i in range(4):
            box(ax, cols[s], ys[i], 1.0, 0.7, str(stufen[s][i]), ["ein", "neu", "aus"][s], fs=21)
    for s, t in enumerate(["Eingabe", "Stufe 1", "Stufe 2"]):
        txt(ax, cols[s], 4.7, t, fs=17, bold=True)
    txt(ax, 6.0, 0.3, "8 Additionen/Subtraktionen statt 16 Multiplikationen", fs=17, color=SG)


# ------------------------------------------------------------------ W17
def z_a1_aktivierung(ax):
    z = np.linspace(-2, 2, 120)
    gelu = z * 0.5 * (1 + _erf(z / np.sqrt(2)))
    X = lambda t: 1.0 + (t + 2) * 1.5
    Y = lambda v: 1.2 + (v + 0.5) * 0.7
    ax.plot([1.0, 7.0], [Y(0), Y(0)], color=DUNKEL, lw=1.2)
    ax.plot([X(0), X(0)], [Y(-0.5), Y(4)], color=DUNKEL, lw=1.2)
    ax.plot(X(z), Y(np.maximum(z, 0)), color=BLAU, lw=4)
    ax.plot(X(z), Y(gelu), color=GRAU, lw=4)
    ax.plot(X(z), Y(z ** 2), color=ORANGE, lw=4)
    txt(ax, 6.2, 4.4, "z²", color=ORANGE, bold=True)
    txt(ax, 2.2, 2.0, "ReLU", color=BLAU, bold=True, fs=17)
    txt(ax, 2.0, 1.0, "GELU", color=SG, bold=True, fs=17)
    txt(ax, 9.7, 4.0, "bei z = −2:", fs=18, bold=True)
    txt(ax, 9.7, 3.3, "ReLU: 0", fs=18, color=BLAU)
    txt(ax, 9.7, 2.7, "GELU: −0,05", fs=18, color=SG)
    txt(ax, 9.7, 2.1, "z²: 4", fs=18, color=ORANGE)


# ------------------------------------------------------------------ W18
def z_a1_dct(ax):
    for i in range(4):
        for j in range(4):
            hi = (i, j) == (1, 2)
            ax.add_patch(Rectangle((0.6 + j * 0.8, 1.0 + (3 - i) * 0.8), 0.8, 0.8, fc="#FBD9B8" if hi else "white",
                                   ec=ORANGE if hi else GRAU, lw=2.5 if hi else 1, zorder=2))
    txt(ax, 2.2, 4.5, "Bild in 8×8-Blöcken", fs=18, bold=True)
    pf(ax, 4.0, 2.6, 5.2, 2.6)
    txt(ax, 8.2, 4.5, "feste Muster (DCT)", fs=18, bold=True, color=ORANGE)
    xs = np.arange(8)
    for u in range(4):
        for v in range(4):
            p = np.outer(np.cos((2 * xs + 1) * v * np.pi / 16), np.cos((2 * xs + 1) * u * np.pi / 16))
            x0, y0 = 6.4 + v * 0.95, 1.0 + (3 - u) * 0.8
            ax.imshow(p, extent=(x0, x0 + 0.9, y0, y0 + 0.75), cmap="Greys", aspect="auto", zorder=2, vmin=-1.2, vmax=1.2)
            ax.add_patch(Rectangle((x0, y0), 0.9, 0.75, fc="none", ec=GRAU, lw=1, zorder=3))
    txt(ax, 6.0, 0.4, "Block = Mischung dieser Muster; 16 von 64 gezeigt", fs=17, color=SG)
    ax.set_xlim(0, 12); ax.set_ylim(0, 5)


# ------------------------------------------------------------------ W19
def _gitter(ax, x0, y0, s, n, fc="white"):
    ax.add_patch(Rectangle((x0, y0), s, s, fc=fc, ec=DUNKEL, lw=1.5, zorder=2))
    for k in range(1, n):
        ax.plot([x0 + s * k / n] * 2, [y0, y0 + s], color=DUNKEL, lw=0.8, zorder=3)
        ax.plot([x0, x0 + s], [y0 + s * k / n] * 2, color=DUNKEL, lw=0.8, zorder=3)


def z_a1_pyramide(ax):
    spec = [(0.4, 3.2, 8, "64 Werte", ""), (4.5, 1.6, 4, "16 Summen", "+ 48 Differenzen"),
            (7.4, 0.8, 2, "4 Summen", "+ 12 Differenzen"), (9.5, 0.4, 1, "1 Summe", "+ 3 Differenzen")]
    for k, (x0, s, n, a, b) in enumerate(spec):
        _gitter(ax, x0, 1.3, s, n, "#FBD9B8" if k else "#D5E0EF")
        txt(ax, x0 + max(s, 1.5) / 2, 0.85, a, fs=15)
        if b:
            txt(ax, x0 + max(s, 1.5) / 2, 0.4, b, fs=13, color=SG)
        if k < 3:
            pf(ax, x0 + s + 0.15, 2.1, spec[k + 1][0] - 0.15, 2.1)
    txt(ax, 6.0, 4.5, "jede Stufe: 2×2-Mischen, dann gröber", fs=18, bold=True)


# ------------------------------------------------------------------ W20
def z_a1_textkopf(ax):
    fluss(ax, 3.1, [("Text", "ein"), ("Sprachmodell\n(eingefroren)", "blau"), ("Textvektor", "grau"),
                    ("Fastfood\n+ z²", "neu"), ("Klasse", "aus")], h=1.5, fs=16)
    txt(ax, 6.0, 1.3, "nur der Kopf wird trainiert", bold=True, fs=19)
    txt(ax, 6.0, 0.6, "Rumpf ist fertig und bleibt unverändert", fs=17, color=SG)


# ------------------------------------------------------------------ W21
def z_a1_weich(ax):
    namen = ["Katze", "Luchs", "Hund"]
    balken(ax, 0.8, 1.3, [1, 0, 0], 3.6, 2.6, GRAU, mx=1)
    balken(ax, 6.6, 1.3, [0.7, 0.25, 0.05], 3.6, 2.6, ORANGE, mx=1)
    for k in range(3):
        txt(ax, 1.4 + k * 1.2, 0.85, namen[k], fs=14)
        txt(ax, 7.2 + k * 1.2, 0.85, namen[k], fs=14)
    txt(ax, 2.6, 4.5, "hartes Etikett", bold=True, fs=18)
    txt(ax, 8.4, 4.5, "weiche Ausgabe des Lehrers", bold=True, fs=18, color=ORANGE)
    txt(ax, 5.5, 2.6, "→", fs=34, color=SG)
    txt(ax, 8.4, 0.3, "Katze ähnelt dem Luchs: mehr Wissen je Bild", fs=15, color=SG)


# ------------------------------------------------------------------ W22
def z_a1_sinkhorn(ax):
    M = np.array([[4, 1, 2, 1], [1, 3, 2, 2], [2, 2, 4, 1], [1, 3, 1, 3]], float)
    S = M.copy()
    for _ in range(30):
        S /= S.sum(1, keepdims=True); S /= S.sum(0, keepdims=True)
    r, c = _lsa(-S)
    P = np.zeros((4, 4)); P[r, c] = 1
    for k, (mat, tit, mx) in enumerate([(M, "Start", 4), (S, "Zeilen, Spalten\nsumme 1", S.max()), (P, "hart:\nPermutation", 1)]):
        x0 = 0.6 + k * 4.0
        for i in range(4):
            for j in range(4):
                v = mat[i, j] / mx
                ax.add_patch(Rectangle((x0 + j * 0.8, 0.9 + (3 - i) * 0.8), 0.8, 0.8, fc=ORANGE, alpha=0.08 + 0.92 * v,
                                       ec=GRAU, lw=0.8, zorder=2))
        txt(ax, x0 + 1.6, 4.6, tit, fs=17, bold=True)
        if k < 2:
            pf(ax, x0 + 3.45, 2.5, x0 + 3.95, 2.5)
    txt(ax, 6.0, 0.4, "dunkel = Eintrag stark; am Ende genau eine Eins je Zeile und Spalte", fs=15, color=SG)


# ------------------------------------------------------------------ W23
def z_a1_ste(ax):
    X = lambda a: 3.9 + a * 1.4
    ax.plot([1.0, 6.8], [2.6, 2.6], color=DUNKEL, lw=1.2)
    ax.plot([X(0), X(0)], [1.0, 4.2], color=DUNKEL, lw=1.2)
    ax.plot([X(-2), X(0)], [1.5, 1.5], color=ORANGE, lw=5)
    ax.plot([X(0), X(2)], [3.7, 3.7], color=ORANGE, lw=5)
    ax.plot(X(0.3), 3.7, "o", color=BLAU, ms=14, zorder=6)
    ax.plot(X(-0.2), 1.5, "o", color=ROT, ms=14, zorder=6)
    pf(ax, X(0.3) - 0.2, 3.5, X(-0.2) + 0.1, 1.8, farbe=SG)
    txt(ax, 6.4, 4.0, "+1", fs=20, color=ORANGE, bold=True)
    txt(ax, 1.3, 1.1, "−1", fs=20, color=ORANGE, bold=True)
    txt(ax, 3.9, 0.45, "Latentwert a", fs=17)
    txt(ax, 9.3, 4.0, "a = 0,3  →  +1", fs=18, ha="center", color=BLAU)
    txt(ax, 9.3, 3.2, "Schritt −0,5", fs=18, color=SG)
    txt(ax, 9.3, 2.4, "a = −0,2  →  −1", fs=18, color=ROT)
    txt(ax, 9.3, 1.3, "Vorzeichen kippt", fs=18, bold=True)
