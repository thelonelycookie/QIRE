"""Erklär-Grafiken Gruppe 5 (F04-F18, L01-L08). Hilfsfunktionen aus grafiken.py sind global verfügbar."""


def _had(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _bars(ax, x0, y0, vals, w, hmax, farbe, mx=None, bw=0.7, ref=None):
    balken(ax, x0, y0, vals, w, hmax, farbe, mx=mx, bw=bw)


def _gitter(ax, x0, y0, m, z, fs=14, hl=None, farbe=ORANGE):
    """Matrix aus +/- Feldern; hl = hervorgehobene Zeile."""
    n = m.shape[0]
    for i in range(n):
        for j in range(n):
            y = y0 - i * z
            fc = "#333333" if m[i, j] < 0 else "white"
            ax.add_patch(Rectangle((x0 + j * z, y - z), z, z, fc=fc, ec=SG, lw=0.8, zorder=2))
    if hl is not None:
        ax.add_patch(Rectangle((x0, y0 - (hl + 1) * z), n * z, z, fc="none", ec=farbe, lw=4, zorder=5))


# ------------------------------------------------------------ F04
def z_a5_bits_schritt(ax):
    txt(ax, 6.0, 4.55, "Zahl 0,37 auf dem Raster von −1 bis +1", fs=19, bold=True)
    for k, (bits, y) in enumerate([(1, 3.2), (2, 1.9), (3, 0.6)]):
        n = 2 ** bits
        pts = -1 + (np.arange(n) + 0.5) * 2 / n
        ax.plot([1.5, 10.5], [y, y], color=DUNKEL, lw=1.5, zorder=2)
        for p in pts:
            xx = 6.0 + p * 4.5
            ax.plot([xx, xx], [y - 0.18, y + 0.18], color=BLAU, lw=3, zorder=3)
        x37 = 6.0 + 0.37 * 4.5
        ax.plot([x37], [y], "o", color=ORANGE, ms=11, zorder=5)
        txt(ax, 0.8, y, f"{bits} Bit", fs=18, bold=True)
        fehler = ["÷ 1", "÷ 4", "÷ 16"][k]
        txt(ax, 11.3, y, fehler, fs=18, color=ORANGE, bold=True)
    txt(ax, 11.3, 4.0, "Fehler", fs=15, color=SG)


# ------------------------------------------------------------ F05
def z_a5_potenz(ax):
    ax.plot([1.2, 1.2, 8.2], [4.4, 0.9, 0.9], color=DUNKEL, lw=1.8)
    txt(ax, 4.7, 0.35, "Parameter (log)", fs=17)
    txt(ax, 0.55, 2.7, "Verlust (log)", fs=17, rot=90)
    xs = np.array([2.0, 3.6, 5.2, 6.8])
    ax.plot(xs, 4.0 - 0.45 * (xs - 2.0), "o-", color=BLAU, lw=3, ms=10, zorder=4)
    ax.plot(xs, 3.4 - 0.45 * (xs - 2.0), "o-", color=ORANGE, lw=3, ms=10, zorder=4)
    txt(ax, 6.9, 3.35, "dicht", fs=17, color=BLAU, bold=True)
    txt(ax, 6.9, 1.7, "Struktur", fs=17, color=ORANGE, bold=True)
    txt(ax, 4.2, 4.65, "4 Größen, je ×2", fs=16, color=SG)
    box(ax, 10.1, 3.6, 3.4, 1.1, "Steigung =\nExponent", "aus", fs=17)
    box(ax, 10.1, 2.1, 3.4, 1.1, "Höhe =\nVorfaktor", "aus", fs=17)
    txt(ax, 10.1, 0.85, "schematisch, keine Messung", fs=14, color=SG)


# ------------------------------------------------------------ F06
def z_a5_lotto_kreis(ax):
    box(ax, 1.9, 3.7, 3.0, 1.2, "1 Trainieren", "blau", fs=19)
    box(ax, 6.0, 3.7, 3.0, 1.2, "2 Kleinste\nweg", "neu", fs=19)
    box(ax, 10.1, 3.7, 3.0, 1.2, "3 Rückspulen", "aus", fs=19)
    pf(ax, 3.45, 3.7, 4.45, 3.7); pf(ax, 7.55, 3.7, 8.55, 3.7)
    pf(ax, 10.1, 3.05, 10.1, 2.3); ax.plot([10.1, 1.9], [2.3, 2.3], color=DUNKEL, lw=2)
    pf(ax, 1.9, 2.3, 1.9, 3.05)
    txt(ax, 6.0, 1.75, "mehrfach wiederholen: Rest wird immer kleiner", fs=18, bold=True)
    box(ax, 3.3, 0.7, 5.6, 0.9, "Standard-Basis (Kontrolle)", "blau", fs=16)
    box(ax, 9.0, 0.7, 5.0, 0.9, "Hadamard-Basis", "neu", fs=16)


# ------------------------------------------------------------ F07
def z_a5_butterfly(ax):
    ys = [4.0, 3.0, 2.0, 1.0]
    xa, xb, xc = 1.2, 4.6, 8.0
    for y in ys:
        ax.plot([xa, xc + 0.9], [y, y], color=SG, lw=1.5, zorder=1)
    for (i, j) in [(0, 1), (2, 3)]:
        ax.add_patch(Rectangle((xa + 0.9, ys[j] - 0.3), 1.0, ys[i] - ys[j] + 0.6, fc=P_NEU, ec=ORANGE, lw=2.5, zorder=3))
    for (i, j) in [(0, 2), (1, 3)]:
        ax.add_patch(Rectangle((xb + 0.9, ys[j] - 0.3), 1.0, ys[i] - ys[j] + 0.6, fc=P_NEU, ec=ORANGE, lw=2.5, zorder=3))
    for x in (xa + 1.4, xb + 1.4):
        txt(ax, x, 4.75, "Paar-\nDrehung", fs=15)
    txt(ax, 6.0, 0.35, "Hadamard: jedes Paar fest 45°  |  Butterfly: Winkel lernbar", fs=16, bold=True)
    box(ax, 11.3, 3.1, 1.2, 1.2, "θ = 45°\nfest", "neu", fs=15)
    box(ax, 11.3, 1.5, 1.2, 1.2, "θ = ?\nlernbar", "blau", fs=15)


# ------------------------------------------------------------ F08
def z_a5_luecke(ax):
    ax.plot([1.0, 1.0, 11.0], [4.4, 0.8, 0.8], color=DUNKEL, lw=1.8)
    for x0, farbe, name, tr, te in [(2.0, BLAU, "dicht", 0.95, 2.9), (6.8, ORANGE, "Struktur", 1.15, 2.2)]:
        ax.add_patch(Rectangle((x0, 0.8), 1.3, tr - 0.8 + 0.8, fc=farbe, ec="none", alpha=0.45, zorder=2))
        ax.add_patch(Rectangle((x0 + 1.5, 0.8), 1.3, te - 0.8 + 0.8, fc=farbe, ec="none", zorder=2))
        txt(ax, x0 + 1.4, 4.45, name, fs=19, bold=True, color=farbe)
        txt(ax, x0 + 0.65, 0.4, "Train", fs=15); txt(ax, x0 + 2.15, 0.4, "Test", fs=15)
        yl = 0.8 + te - 0.8 + 0.8
    txt(ax, 3.3, 3.85, "große\nLücke", fs=16, color=ROT)
    txt(ax, 8.1, 3.1, "kleine\nLücke?", fs=16, color=ORANGE, bold=True)
    txt(ax, 6.0, 4.95, "Fehler", fs=15, color=SG)
    txt(ax, 11.4, 2.3, "Hoffnung,\nnicht\ngemessen", fs=14, color=SG)


# ------------------------------------------------------------ F09
def z_a5_grad(ax):
    xs = [1.4, 4.2, 7.0, 9.8]
    gr = ["x", "x²", "x⁴", "x⁸"]
    for k, x in enumerate(xs):
        box(ax, x, 3.3, 2.0, 1.2, gr[k], "neu" if k else "ein", fs=24, bold=True)
        txt(ax, x, 2.35, f"nach {k}× z²", fs=16)
        ax.add_patch(Rectangle((x - 0.45, 0.4), 0.9, 0.18 * 2 ** k + 0.15, fc=ORANGE, ec="none", zorder=2))
    for a, b in zip(xs[:-1], xs[1:]):
        pf(ax, a + 1.05, 3.3, b - 1.05, 3.3)
    txt(ax, 11.6, 1.2, "Grad\nverdoppelt\nsich", fs=15, color=SG)


# ------------------------------------------------------------ F10
def z_a5_anomalie(ax):
    n = 16
    t = np.arange(n)
    norm = np.sign(np.sin(2 * np.pi * t / 8 + 0.01))
    anom = norm.copy(); anom[5] = 3.0
    H = _had(n)
    for off, sig, name, farbe in [(0.4, norm, "normal", BLAU), (6.4, anom, "Anomalie", ROT)]:
        txt(ax, off + 2.5, 4.7, name, fs=19, bold=True, color=farbe)
        _bars(ax, off, 3.0, sig, 5.0, 0.75, farbe, mx=3.0, bw=0.6)
        sp = (H @ sig) ** 2
        _bars(ax, off, 0.5, sp, 5.0, 1.7, farbe, mx=(H @ norm).__pow__(2).max(), bw=0.6)
    txt(ax, 3.0, 2.85, "Fenster", fs=14, color=SG, ha="center")
    txt(ax, 3.0, 0.2, "Energie je Basis (z²)", fs=14, color=SG)
    txt(ax, 9.0, 0.2, "Energie verteilt sich", fs=14, color=ROT)


# ------------------------------------------------------------ F11
def z_a5_audio(ax):
    fluss(ax, 3.7, [("Ton", "ein"), ("FFT", "blau"), ("Mel +\nlog", "blau"), ("Kopf", "aus")], x0=0.6, x1=11.4, h=1.2, fs=18)
    fluss(ax, 1.5, [("Ton", "ein"), ("Hadamard", "neu"), ("z²", "neu"), ("Kopf", "aus")], x0=0.6, x1=11.4, h=1.2, fs=18)
    txt(ax, 6.0, 4.75, "Üblich: Frequenzen", fs=17, color=BLAU, bold=True)
    txt(ax, 6.0, 0.4, "Hier: nur Plus, Minus, Quadrat", fs=17, color=ORANGE, bold=True)


# ------------------------------------------------------------ F12
def z_a5_kompression(ax):
    x = np.array([8, 6, 2, 0.0]); H = _had(4)
    c = H @ x
    ck = c.copy(); ck[np.abs(c) < 5] = 0
    r = H.T @ ck / 4
    txt(ax, 1.6, 4.6, "Original", fs=17, bold=True)
    txt(ax, 6.0, 4.6, "Koeffizienten", fs=17, bold=True)
    txt(ax, 10.4, 4.6, "zurück", fs=17, bold=True)
    _bars(ax, 0.4, 0.8, x, 2.6, 3.4, BLAU, mx=16, bw=0.6)
    _bars(ax, 4.7, 0.8, c, 2.6, 3.4, ORANGE, mx=16, bw=0.6)
    _bars(ax, 9.1, 0.8, r, 2.6, 3.4, BLAU, mx=16, bw=0.6)
    for xx, v in zip(np.arange(4) * 0.65 + 4.7 + 0.325, ck):
        if v == 0:
            ax.plot([xx - 0.25, xx + 0.25], [0.95, 1.45], color=ROT, lw=4, zorder=6)
            ax.plot([xx - 0.25, xx + 0.25], [1.45, 0.95], color=ROT, lw=4, zorder=6)
    pf(ax, 3.1, 2.5, 4.4, 2.5); pf(ax, 7.5, 2.5, 8.8, 2.5)
    txt(ax, 6.0, 0.35, "kleine Koeffizienten weglassen", fs=15, color=SG)


# ------------------------------------------------------------ F13
def z_a5_front(ax):
    t = np.linspace(0, 1, 400)
    step = (t > 0.5).astype(float)
    fo = 0.5 + sum(np.sin(2 * np.pi * (2 * k + 1) * t * 0.5) * 0 for k in range(1))
    # Fourier-Näherung eines Sprungs (Gibbs), Walsh-Näherung (treppenförmig, exakt bei Sprung auf Raster)
    fo = 0.5 - sum(np.cos(np.pi * (2 * k + 1) * (t - 0.0)) / (np.pi * (2 * k + 1)) * 2 * (-1) ** k * 0 for k in range(1))
    fo = 0.5 + (2 / np.pi) * sum(np.sin(2 * np.pi * (2 * k + 1) * (t - 0.5) / 1.0 * 0.5) / (2 * k + 1) * 0 for k in range(1))
    fo = 0.5 + (2 / np.pi) * sum(np.sin((2 * k + 1) * 2 * np.pi * (t - 0.5)) / (2 * k + 1) for k in range(4))
    for y0, f, farbe, name in [(2.9, fo, BLAU, "Fourier: wellig"), (0.6, step, ORANGE, "Walsh: Treppe")]:
        ax.plot([0.6, 0.6, 7.2], [y0 + 1.7, y0, y0], color=DUNKEL, lw=1.5)
        ax.plot(0.6 + t * 6.6, y0 + 0.2 + np.clip(f, -0.3, 1.3) * 1.3, color=farbe, lw=3.5, zorder=4)
        ax.plot(0.6 + t * 6.6, y0 + 0.2 + step * 1.3, color=SG, lw=1.5, ls="--", zorder=3)
        txt(ax, 9.7, y0 + 0.8, name, fs=18, bold=True, color=farbe)
    txt(ax, 3.9, 4.85, "scharfe Front (Stoß)", fs=15, color=SG)


# ------------------------------------------------------------ F14
def z_a5_id_zeile(ax):
    box(ax, 1.2, 3.6, 1.8, 1.3, "ID\n5", "ein", fs=20)
    box(ax, 4.2, 3.6, 2.3, 1.3, "Zeile 5\nvon H", "neu", fs=19)
    box(ax, 7.3, 3.6, 2.3, 1.3, "× Vorzeichen\n(gelernt)", "aus", fs=17)
    box(ax, 10.7, 3.6, 2.0, 1.3, "Vektor\nfür ID 5", "grau", fs=17)
    pf(ax, 2.15, 3.6, 3.0, 3.6); pf(ax, 5.4, 3.6, 6.1, 3.6); pf(ax, 8.5, 3.6, 9.6, 3.6)
    box(ax, 3.2, 1.2, 5.0, 1.2, "Tabelle: ID-Zahl × Breite gespeichert", "blau", fs=17)
    box(ax, 9.4, 1.2, 4.6, 1.2, "Hier: nur Vorzeichen", "neu", fs=17)
    txt(ax, 6.2, 2.4, "Speicher-Vergleich", fs=15, color=SG)


# ------------------------------------------------------------ F15
def z_a5_wuerfel(ax):
    P = {"00": (1.8, 1.2), "01": (1.8, 3.9), "10": (5.2, 1.2), "11": (5.2, 3.9)}
    for a, b in [("00", "01"), ("00", "10"), ("01", "11"), ("10", "11")]:
        ax.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]], color=SG, lw=3, zorder=1)
    for k, (x, y) in P.items():
        ax.add_patch(Circle((x, y), 0.5, fc=P_EIN, ec=DUNKEL, lw=2, zorder=3))
        txt(ax, x, y, k, fs=18)
    txt(ax, 3.5, 0.45, "Graph = Hyperwürfel", fs=16, color=SG)
    pf(ax, 6.2, 2.55, 7.2, 2.55)
    box(ax, 9.4, 3.9, 4.0, 1.0, "Walsh-Transformation", "neu", fs=18)
    box(ax, 9.4, 2.55, 4.0, 1.0, "Tiefe Töne behalten", "aus", fs=17)
    box(ax, 9.4, 1.2, 4.0, 1.0, "zurückdrehen", "neu", fs=18)
    pf(ax, 9.4, 2.05, 9.4, 1.7)


# ------------------------------------------------------------ F16
def z_a5_decoder(ax):
    n = 8
    rng = np.random.RandomState(3)
    v = np.abs(rng.randn(n)) * 0.45
    v[5] = 3.6
    _bars(ax, 0.8, 0.9, v, 6.2, 3.0, ORANGE, mx=3.6, bw=0.65)
    txt(ax, 3.9, 4.65, "|Hadamard-Koeffizient| je Codewort", fs=16)
    txt(ax, 3.9, 0.4, "Codewort Nr.", fs=15, color=SG)
    pf(ax, 5.6, 4.0, 5.65, 3.55, farbe=ROT)
    box(ax, 10.0, 3.6, 3.6, 1.3, "größter Wert =\nCodewort 5", "neu", fs=18)
    box(ax, 10.0, 1.9, 3.6, 1.3, "hart: nur Rang 1\nweich: z² als Chance", "aus", fs=15)
    txt(ax, 10.0, 0.6, "schematisch", fs=14, color=SG)


def z_a5_decoder_weich(ax):
    vals = np.array([0.9, 0.5, 0.4, 0.3, 0.3, 3.0, 0.5, 0.2]) ** 2
    p = vals / vals.sum()
    _bars(ax, 0.8, 0.9, p, 5.4, 3.3, ORANGE, mx=p.max(), bw=0.65)
    txt(ax, 3.5, 4.65, "p ~ z²  (Summe = 1)", fs=18, bold=True)
    box(ax, 9.6, 3.8, 4.4, 1.1, "Zuversicht ablesbar", "neu", fs=18)
    box(ax, 9.6, 2.4, 4.4, 1.1, "weiter an nächste Stufe", "aus", fs=17)
    box(ax, 9.6, 1.0, 4.4, 0.9, "Beispielwerte", "grau", fs=15)


# ------------------------------------------------------------ F17
def z_a5_ausreisser_dp(ax):
    n = 8
    v = np.array([0.3, 0.2, 0.4, 0.2, 5.0, 0.3, 0.2, 0.3])
    r = _had(n) @ v / np.sqrt(n)
    for x0, y, farbe, name in [(0.5, 2.7, ROT, "vorher"), (6.5, 2.7, ORANGE, "nach Drehung")]:
        w = v if x0 < 3 else r
        txt(ax, x0 + 2.4, 4.8, name, fs=18, bold=True, color=farbe)
        _bars(ax, x0, y, w, 4.8, 1.8, farbe, mx=5.0, bw=0.6)
        ax.plot([x0, x0 + 4.8], [y + 1.8 * np.abs(w).max() / 5.0] * 2, color=SG, ls="--", lw=1.5)
    txt(ax, 2.9, 1.9, "Spitze → viel\nRauschen nötig", fs=16, color=ROT)
    txt(ax, 8.9, 1.9, "flach → weniger\nRauschen reicht", fs=16, color=ORANGE, bold=True)
    txt(ax, 6.0, 0.5, "Rauschen richtet sich nach dem größten Wert (gestrichelt)", fs=15, color=SG)


# ------------------------------------------------------------ F18
def z_a5_popcount(ax):
    a = "10110010"; b = "10010110"
    for y, s, name in [(4.0, a, "A"), (2.9, b, "B")]:
        txt(ax, 1.0, y, name, fs=20, bold=True)
        for i, c in enumerate(s):
            box(ax, 2.3 + i * 0.85, y, 0.75, 0.8, c, "blau" if c == "1" else "weiss", fs=20)
    for i, (p, q) in enumerate(zip(a, b)):
        xx = 2.3 + i * 0.85
        d = p != q
        box(ax, xx, 1.6, 0.75, 0.8, "1" if d else "0", "neu" if d else "grau", fs=20)
    txt(ax, 1.0, 1.6, "≠", fs=22, bold=True)
    txt(ax, 6.0, 0.6, "Anzahl 1  =  2   →  sehr ähnlich", fs=20, bold=True, color=ORANGE)
    txt(ax, 11.2, 3.4, "8 Bit\nstatt 8\nZahlen", fs=15, color=SG)


# ------------------------------------------------------------ L01
def z_a5_ausreisser_akt(ax):
    n = 8
    v = np.array([0.4, 0.3, 0.5, 0.3, 6.0, 0.4, 0.3, 0.4])
    r = _had(n) @ v / np.sqrt(n)
    for x0, w, farbe, name in [(0.5, v, ROT, "ohne Drehung"), (6.5, r, ORANGE, "mit Drehung")]:
        txt(ax, x0 + 2.4, 4.7, name, fs=18, bold=True, color=farbe)
        _bars(ax, x0, 1.5, w, 4.8, 2.8, farbe, mx=6.0, bw=0.6)
        top = 1.5 + 2.8 * np.abs(w).max() / 6.0
        for k in range(1, 5):
            yy = 1.5 + (top - 1.5) * k / 4 * (1 if True else 0)
            ax.plot([x0, x0 + 4.8], [yy, yy], color=SG, lw=0.9, ls=":", zorder=1)
    txt(ax, 2.9, 0.7, "4 Bit = 16 Stufen\nzu grob für Kleine", fs=15, color=ROT)
    txt(ax, 8.9, 0.7, "gleiche 16 Stufen\nfür alle genutzt", fs=15, color=ORANGE, bold=True)


# ------------------------------------------------------------ L02
def z_a5_born_ziehung(ax):
    a = np.array([3.0, 2.0, 1.0, 0.5])
    ps = np.exp(a) / np.exp(a).sum()
    pb = a ** 2 / (a ** 2).sum()
    wort = ["Hund", "Katze", "Haus", "Auto"]
    x0 = 1.0
    for k in range(4):
        xx = x0 + k * 1.3
        ax.add_patch(Rectangle((xx, 1.4), 0.5, ps[k] * 3.0 / 0.7, fc=BLAU, ec="none", zorder=2))
        ax.add_patch(Rectangle((xx + 0.55, 1.4), 0.5, pb[k] * 3.0 / 0.7, fc=ORANGE, ec="none", zorder=2))
        txt(ax, xx + 0.52, 1.0, wort[k], fs=14)
    ax.plot([0.8, 6.5], [1.4, 1.4], color=DUNKEL, lw=1.5)
    txt(ax, 3.7, 4.7, "Chance je Wort", fs=17, bold=True)
    box(ax, 9.6, 3.9, 4.4, 0.9, "Blau: exp(Logit)", "blau", fs=17)
    box(ax, 9.6, 2.7, 4.4, 0.9, "Orange: Amplitude²", "neu", fs=17)
    txt(ax, 9.6, 1.4, "Beispiel: Werte 3, 2, 1, ½", fs=15, color=SG)
    txt(ax, 9.6, 0.75, "Rand fällt anders ab", fs=16, color=ORANGE)


# ------------------------------------------------------------ L03
def z_a5_medusa(ax):
    box(ax, 1.5, 3.6, 2.2, 1.3, "Satz bis\n„Der Hund“", "ein", fs=17)
    box(ax, 4.6, 3.6, 1.9, 1.3, "Modell", "aus", fs=19)
    pf(ax, 2.6, 3.6, 3.65, 3.6)
    for k, (y, w, f) in enumerate([(4.4, "läuft", "aus"), (3.6, "schnell", "neu"), (2.8, "durch", "neu"), (2.0, "den", "neu")]):
        box(ax, 8.6, y, 2.0, 0.65, w, f, fs=16)
        pf(ax, 5.6, 3.6, 7.5, y, lw=1.5)
        txt(ax, 10.6, y, ["Kopf 0", "Kopf 1", "Kopf 2", "Kopf 3"][k], fs=14, color=SG, ha="left")
    txt(ax, 4.6, 1.3, "Ein Schritt, 4 Vorschläge", fs=17, bold=True)
    txt(ax, 4.6, 0.6, "Modell prüft alle zusammen", fs=16, color=SG)


# ------------------------------------------------------------ L04
def z_a5_ausgabe_flaeche(ax):
    ax.add_patch(Rectangle((0.8, 1.2), 3.8, 2.6, fc="#D5E0EF", ec=BLAU, lw=2.5, zorder=2))
    txt(ax, 2.7, 2.5, "dicht\nd × V", fs=21, color=BLAU, bold=True)
    txt(ax, 2.7, 4.35, "V = alle Wörter (breit)", fs=15, color=SG)
    for k in range(3):
        ax.add_patch(Rectangle((6.2, 1.2 + k * 0.95), 3.8, 0.25, fc=P_NEU, ec=ORANGE, lw=2, zorder=2))
    txt(ax, 8.1, 4.35, "wenige Diagonalen", fs=17, color=ORANGE, bold=True)
    txt(ax, 8.1, 0.7, "+ feste Mischung (kostenlos)", fs=15)
    txt(ax, 5.4, 2.5, "→", fs=34, color=DUNKEL)
    txt(ax, 11.3, 2.5, "oft ¼\nder Gewichte", fs=14, color=SG)


# ------------------------------------------------------------ L05
def z_a5_walsh_wort(ax):
    n = 8
    H = _had(n)
    _gitter(ax, 0.6, 4.6, H, 0.5, hl=5)
    txt(ax, 2.6, 0.2, "8 feste Zeilen", fs=14, color=SG)
    zeile = H[5]
    txt(ax, 5.8, 3.3, "Wort Nr. 5", fs=18, bold=True)
    pf(ax, 5.0, 2.8, 5.0, 2.3, lw=1)
    _bars(ax, 5.1, 1.6, zeile, 3.0, 0.8, ORANGE, mx=1.0, bw=0.7)
    txt(ax, 6.6, 0.6, "× kleine Diagonale\n(gelernt)", fs=15)
    box(ax, 10.7, 3.2, 2.3, 1.3, "kein\nTabellen-\nSpeicher", "neu", fs=16)


# ------------------------------------------------------------ L06
def z_a5_koepfe_mix(ax):
    for k in range(4):
        box(ax, 1.0, 4.2 - k * 1.0, 1.4, 0.7, f"Kopf {k + 1}", "ein", fs=16)
    H = _had(4)
    _gitter(ax, 3.6, 4.2, H, 0.9, hl=None)
    txt(ax, 5.4, 4.65, "feste ±-Mischung", fs=16, color=ORANGE, bold=True)
    for k in range(4):
        pf(ax, 1.8, 3.9 - k * 1.0 + 0.3, 3.5, 3.9 - k * 1.0 + 0.3, lw=1.5)
    txt(ax, 7.3, 2.4, "×", fs=24)
    box(ax, 8.6, 2.4, 1.8, 1.0, "Diagonale\n(gelernt)", "neu", fs=15)
    box(ax, 11.3, 2.4, 1.3, 1.0, "weiter", "aus", fs=16)
    pf(ax, 9.5, 2.4, 10.6, 2.4)
    txt(ax, 8.4, 0.9, "statt dichter 4×4-Blöcke", fs=15, color=SG)


# ------------------------------------------------------------ L07
def z_a5_teilen_schluessel(ax):
    box(ax, 6.0, 2.5, 2.8, 1.3, "eine\nTabelle", "blau", fs=20)
    box(ax, 1.5, 3.7, 2.2, 1.0, "Eingabe", "ein", fs=18)
    pf(ax, 2.6, 3.4, 4.5, 2.8)
    box(ax, 10.4, 3.7, 2.3, 1.0, "Ausgabe", "aus", fs=18)
    box(ax, 10.4, 1.3, 2.3, 1.0, "H · D\n(Schlüssel)", "neu", fs=16)
    pf(ax, 7.5, 2.7, 9.2, 3.5, lw=1.5)
    pf(ax, 7.5, 2.3, 9.3, 1.5, lw=1.5, farbe=ORANGE)
    pf(ax, 10.4, 1.85, 10.4, 3.15, farbe=ORANGE)
    txt(ax, 3.0, 1.1, "liest direkt", fs=16)
    txt(ax, 6.0, 0.5, "gleiche Zahlen, andere Sicht", fs=17, bold=True)


# ------------------------------------------------------------ L08
def z_a5_patch_schnitt(ax):
    s = list("DONAUDAMPFSCHIFF")
    ent = np.array([5, 1.5, 1.2, 1, 2.8, 5, 1.8, 1, 1, 3.2, 5, 2, 1, 1, 1, 1.0]) * 0.55 + 0.3
    for i, c in enumerate(s):
        txt(ax, 0.8 + i * 0.68, 4.4, c, fs=18, bold=True)
    xs = 0.8 + np.arange(16) * 0.68
    ax.plot(xs, 0.9 + ent * 0.95, "o-", color=BLAU, lw=3, ms=8, zorder=4)
    ax.plot([0.4, 11.6], [0.9 + 2.2 * 0.95 + 0.25] * 2, color=ROT, ls="--", lw=2, zorder=2)
    for i, e in enumerate(ent):
        if e > 2.8:
            ax.plot([xs[i] - 0.34] * 2, [0.7, 4.8], color=ORANGE, lw=4, zorder=3)
    txt(ax, 6.0, 0.35, "hohe Unsicherheit → neuer Patch (schematisch)", fs=16, color=ORANGE, bold=True)
