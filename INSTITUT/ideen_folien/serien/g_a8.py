"""Erklär-Grafiken Gruppe 8 (TR17, TR18, V01-V20). Hilfsfunktionen aus grafiken.py stehen global bereit."""


def _achse(ax, x0, y0, x1, y1, xl="", yl="", fs=18):
    ax.plot([x0, x1], [y0, y0], color=DUNKEL, lw=2, zorder=3)
    ax.plot([x0, x0], [y0, y1], color=DUNKEL, lw=2, zorder=3)
    if xl:
        txt(ax, (x0 + x1) / 2, y0 - 0.45, xl, fs=fs, color=SG)
    if yl:
        txt(ax, x0 - 0.4, (y0 + y1) / 2, yl, fs=fs, color=SG, rot=90)


def z_a8_tr17_zug(ax):
    n = np.array([0.4, 3.0, 0.7, 2.2, 0.3, 1.4, 0.5, 2.6])
    txt(ax, 3.0, 4.6, "Spalten j, Länge ‖δ_j‖·‖W_j‖", fs=18, bold=True)
    balken(ax, 0.4, 1.3, n, 5.2, 2.7, GRAU, mx=3.0, bw=0.75)
    z = 5.2 / 8
    for i in (1, 3, 7):
        ax.add_patch(Rectangle((0.4 + i * z + z * 0.125, 1.3), z * 0.75, n[i] / 3.0 * 2.7, fc=ORANGE, ec="none", zorder=3))
    txt(ax, 3.0, 0.6, "gezogen: lange Spalten", fs=18, color=ORANGE, bold=True)
    pf(ax, 6.0, 2.6, 6.9, 2.6)
    box(ax, 9.3, 3.5, 4.6, 1.3, "Produkt nur über\n3 von 8 Spalten", "neu", fs=19)
    box(ax, 9.3, 1.5, 4.6, 1.2, "Gewicht 1/(s·p_j)\n= im Mittel exakt", "aus", fs=18)


def z_a8_tr18_hang(ax):
    x = np.linspace(0, 12, 200)
    ax.plot(x[:100] * 0 + 1.2 + x[:100] * 0.5, 4.0 - 0 * x[:100], alpha=0)
    xs = np.linspace(-1, 1, 100)
    for cx, k, nm, c in [(3.0, 3.2, "scharf", BLAU), (9.0, 0.9, "flach", ORANGE)]:
        ax.plot(cx + xs * 2.2, 1.3 + k * xs ** 2 * 1.1, color=c, lw=4, zorder=3)
        txt(ax, cx, 4.65, nm, bold=True, color=c)
        ax.plot([cx], [1.3], "o", color=DUNKEL, ms=11, zorder=5)
        e = 0.5
        ax.plot([cx + e * 2.2], [1.3 + k * e ** 2 * 1.1], "o", color=ROT, ms=11, zorder=5)
        pf(ax, cx + 0.1, 1.05, cx + e * 2.2 - 0.1, 1.05)
        ax.plot([cx + e * 2.2, cx + e * 2.2], [1.3, 1.3 + k * e ** 2 * 1.1], color=ROT, lw=2.5, ls="--", zorder=4)
    txt(ax, 3.0, 0.45, "großer Anstieg", fs=18, color=ROT)
    txt(ax, 9.0, 0.45, "kleiner Anstieg", fs=18, color=SG)
    txt(ax, 6.0, 2.7, "Schritt\nin Richtung H", fs=18, color=SG)


def z_a8_v01_balken(ax):
    namen = ["Kklein", "Ks", "Kklein-F"]
    para = [0.12, 0.12, 0.8]
    flop = [0.12, 1.0, 1.0]
    for k, (nm, p, f) in enumerate(zip(namen, para, flop)):
        x0 = 0.6 + k * 3.8
        for j, (v, c, t) in enumerate([(p, BLAU, "Parameter"), (f, ORANGE, "Rechenarbeit")]):
            ax.add_patch(Rectangle((x0 + j * 1.3, 1.2), 1.1, v * 2.6, fc=c, ec="none", zorder=3))
        txt(ax, x0 + 1.2, 0.7, nm, fs=18, bold=True)
    ax.plot([0.4, 12], [1.2, 1.2], color=DUNKEL, lw=1.5)
    txt(ax, 3.2, 4.6, "blau: Parameter   orange: FLOPs", fs=18, color=SG)
    txt(ax, 9.3, 4.2, "Skizze", fs=18, color=SG)


def z_a8_v02_gitter(ax):
    ep = [6, 12, 24, 48, 96, 192]
    h = [1.0, 1.7, 2.3, 2.8, None, None]
    for i, e in enumerate(ep):
        x = 1.2 + i * 1.9
        c = "grau" if i < 4 else "neu"
        box(ax, x, 1.0, 1.5, 0.8, str(e), c, fs=19)
        if h[i]:
            ax.add_patch(Rectangle((x - 0.35, 1.7), 0.7, h[i], fc=BLAU, ec="none", zorder=3))
        else:
            txt(ax, x, 2.7 if i == 4 else 3.0, "?", fs=40, color=ORANGE, bold=True)
    ax.plot([1.2 + 3 * 1.9 + 0.95] * 2, [0.5, 4.3], color=ROT, lw=3, ls="--")
    txt(ax, 1.2 + 3 * 1.9 + 0.95, 4.65, "bisheriges Gitterende", fs=18, color=ROT)
    txt(ax, 3.0, 0.2, "Epochen (Skizze, keine Messwerte)", fs=16, color=SG)


def z_a8_v03_orth(ax):
    BI.raster(ax, 0.7, 1.0, 3.2, (BI.hadamard(8) > 0).astype(float), ORANGE, gitter=GRAU, lw=0.6)
    txt(ax, 2.3, 4.6, "Hadamard", bold=True)
    q, _ = np.linalg.qr(RNG.standard_normal((8, 8)))
    BI.raster(ax, 5.4, 1.0, 3.2, np.abs(q) / np.abs(q).max() * 0.9, ORANGE, gitter=GRAU, lw=0.6)
    txt(ax, 7.0, 4.6, "Zufalls-Orthogonale", bold=True)
    txt(ax, 4.65, 2.6, "oder", fs=22)
    box(ax, 10.6, 3.2, 2.6, 1.4, "beide drehen,\nändern Länge nicht", "neu", fs=17)
    box(ax, 10.6, 1.4, 2.6, 1.0, "gleiche Größe", "aus", fs=18)


def z_a8_v04_kurven(ax):
    x = np.linspace(-2.2, 2.2, 200)
    gelu = x * 0.5 * (1 + np.tanh(0.79788 * (x + 0.044715 * x ** 3)))
    X0, Y0, SX, SY = 3.0, 1.2, 1.2, 0.85
    ax.plot([0.4, 5.6], [Y0, Y0], color=DUNKEL, lw=1.5)
    ax.plot([X0, X0], [0.8, 4.8], color=DUNKEL, lw=1.5)
    ax.plot(X0 + x * SX, Y0 + x ** 2 * SY * 0.75, color=ORANGE, lw=4, zorder=3)
    ax.plot(X0 + x * SX, Y0 + gelu * SY * 1.3 + 0.15, color=BLAU, lw=4, zorder=3)
    txt(ax, 0.9, 3.9, "z²", bold=True, color=ORANGE, fs=22)
    txt(ax, 4.9, 4.55, "GELU", bold=True, color=BLAU, fs=20)
    box(ax, 9.0, 3.5, 5.0, 1.2, "nur dieser Tausch", "neu", fs=19)
    box(ax, 9.0, 1.7, 5.0, 1.4, "Rest gleich: Gewichte,\nRate je Zelle gesucht", "aus", fs=17)


def z_a8_v05_muenzen(ax):
    txt(ax, 3.0, 4.5, "5 Seeds", bold=True, color=BLAU)
    txt(ax, 9.0, 4.5, "10 Seeds", bold=True, color=ORANGE)
    for k, (n, x0, c) in enumerate([(5, 1.0, BLAU), (10, 6.2, ORANGE)]):
        w = 4.6 / n if n == 10 else 0.9
        for i in range(n):
            ax.add_patch(Circle((x0 + 0.3 + i * (0.5 if n == 10 else 0.9), 3.5), 0.22 if n == 10 else 0.35, fc=c, ec=DUNKEL, zorder=3))
    txt(ax, 3.0, 2.5, "alle Plus: Chance\n(1/2)⁵ = 1/32", fs=19)
    txt(ax, 9.0, 2.5, "alle Plus: Chance\n(1/2)¹⁰ = 1/1024", fs=19)
    box(ax, 3.0, 0.9, 4.6, 0.9, "kleinster p-Wert 0,031", "blau", fs=18)
    box(ax, 9.0, 0.9, 4.6, 0.9, "kleinster p-Wert 0,001", "neu", fs=18)


def z_a8_v06_ptq_qat(ax):
    txt(ax, 0.5, 4.5, "PTQ", bold=True, ha="left", fs=22, color=BLAU)
    fluss(ax, 3.7, [("Training\nfp32", "blau"), ("danach\nrunden", "grau")], x0=1.8, x1=6.0, h=1.0, fs=17)
    pf(ax, 6.2, 3.7, 7.0, 3.7)
    box(ax, 8.2, 3.7, 2.2, 1.0, "Fehler fest", "weiss", fs=17)
    txt(ax, 0.5, 1.9, "QAT", bold=True, ha="left", fs=22, color=ORANGE)
    fluss(ax, 1.1, [("drehen", "neu"), ("runden\n(4 Stufen)", "neu"), ("lernen\nmit Runden", "neu")], x0=1.8, x1=8.0, h=1.1, fs=17)
    pf(ax, 8.2, 1.1, 9.0, 1.1)
    box(ax, 10.4, 1.1, 2.4, 1.0, "Netz passt\nsich an", "aus", fs=17)


def z_a8_v07_flops(ax):
    namen = ["gleiche\nSchritte", "gleiche\nTrainings-FLOPs"]
    for k, nm in enumerate(namen):
        x0 = 0.8 + k * 6.0
        ax.add_patch(Rectangle((x0, 1.6), 1.6, 2.6, fc="#D5E0EF", ec=BLAU, lw=2, zorder=3))
        txt(ax, x0 + 0.8, 4.45, "groß", fs=18, color=BLAU)
        h = 1.3 if k == 0 else 2.6
        ax.add_patch(Rectangle((x0 + 2.0, 1.6), 1.6, h, fc=P_NEU, ec=ORANGE, lw=2, zorder=3))
        txt(ax, x0 + 2.8, 1.6 + h + 0.25, "klein", fs=18, color=ORANGE)
        txt(ax, x0 + 1.8, 0.9, nm, fs=18, bold=True)
    txt(ax, 5.4, 2.6, "→", fs=34)
    txt(ax, 11.2, 3.3, "kleines\nModell:\nmehr Schritte", fs=16, color=SG)


def z_a8_v08_stufen(ax):
    txt(ax, 1.0, 3.9, "bisher (ternär)", fs=18, ha="left", bold=True, color=ROT)
    ax.plot([2.5, 10.5], [3.1, 3.1], color=DUNKEL, lw=2)
    for x in (3.5, 6.5, 9.5):
        ax.plot([x], [3.1], "o", color=ROT, ms=16, zorder=4)
    txt(ax, 6.5, 2.5, "3 Stufen: −1, 0, +1", fs=18)
    txt(ax, 1.0, 1.6, "echt (2 Bit)", fs=18, ha="left", bold=True, color=ORANGE)
    ax.plot([2.5, 10.5], [0.8, 0.8], color=DUNKEL, lw=2)
    for x in (3.0, 5.0, 7.0, 9.0):
        ax.plot([x], [0.8], "o", color=ORANGE, ms=16, zorder=4)
    txt(ax, 11.4, 0.8, "4", fs=24, bold=True, color=ORANGE)
    txt(ax, 11.4, 3.1, "3", fs=24, bold=True, color=ROT)


def z_a8_v09_toest(ax):
    ax.add_patch(Rectangle((3.0, 1.6), 6.0, 1.6, fc="#EEEEEE", ec="none", zorder=1))
    ax.plot([6.0, 6.0], [1.2, 3.6], color=DUNKEL, lw=2)
    txt(ax, 6.0, 0.8, "0", fs=18)
    txt(ax, 3.0, 0.8, "−0,02", fs=18)
    txt(ax, 9.0, 0.8, "+0,02", fs=18)
    txt(ax, 6.0, 3.9, "Gleichwertigkeits-Band (TOST)", fs=18, bold=True)
    ax.plot([6.0 - 0.0195 * 150 + 0.5], [2.4], "D", color=ORANGE, ms=18, zorder=4)
    txt(ax, 4.3, 1.95, "I-050: −0,0195", fs=17, color=ORANGE)
    txt(ax, 10.6, 2.4, "mehr Seeds:\nschmalere\nUnschärfe", fs=16, color=SG)


def z_a8_v10_leiter(ax):
    namen = ["Di_z2", "Df_z2", "D_gelu"]
    werte = [2.254, 2.070, 2.070]
    txt(ax, 3.0, 4.7, "Test-bpc, d = 256 (kleiner = besser)", fs=17, bold=True)
    for i, (nm, v) in enumerate(zip(namen[:2] + ["D_gelu"], [2.254, 2.070, 2.070])):
        pass
    # Balkenhöhe ab 1,9
    vals = [("Di_z2", 2.254, BLAU), ("D_gelu", 2.070, GRAU)]
    for i, (nm, v, c) in enumerate(vals):
        h = (v - 1.9) / 0.4 * 3.0
        ax.add_patch(Rectangle((0.8 + i * 2.1, 0.9), 1.6, h, fc=c, ec="none", zorder=3))
        txt(ax, 1.6 + i * 2.1, 0.9 + h + 0.25, f"{v:.3f}".replace(".", ","), fs=17)
        txt(ax, 1.6 + i * 2.1, 0.45, nm, fs=16)
    box(ax, 8.4, 3.5, 4.4, 1.0, "Sz schlägt Di_z2", "weiss", fs=18)
    box(ax, 8.4, 1.9, 4.4, 1.5, "Lk_z2-ideal:\nstärkerer Gegner", "neu", fs=18)


def z_a8_v11_zeit(ax):
    txt(ax, 3.0, 4.6, "Operationen", bold=True)
    txt(ax, 9.0, 4.6, "Zeit je Token", bold=True)
    for k, (v, c, nm) in enumerate([(2.4, BLAU, "dicht"), (0.5, ORANGE, "Sz")]):
        ax.add_patch(Rectangle((1.0 + k * 2.2, 1.0), 1.5, v, fc=c, ec="none", zorder=3))
        txt(ax, 1.75 + k * 2.2, 0.55, nm, fs=18)
    for k, (v, c, nm) in enumerate([(0.9, BLAU, "dicht"), (2.9, ORANGE, "Sz\n(Torch)")]):
        ax.add_patch(Rectangle((7.0 + k * 2.2, 1.0), 1.5, v, fc=c, ec="none", zorder=3))
        txt(ax, 7.75 + k * 2.2, 0.45, nm, fs=16)
    txt(ax, 6.0, 2.6, "≠", fs=40, color=ROT)
    txt(ax, 6.0, 4.6, "Skizze", fs=16, color=SG)


def z_a8_v12_daten(ax):
    _achse(ax, 1.0, 1.0, 11.5, 4.4, "Datenmenge (1/8 … 1/1)")
    x = np.linspace(1.3, 11.2, 50)
    t = (x - 1.3) / 9.9
    ax.plot(x, 4.0 - 1.6 * t, color=BLAU, lw=4)
    ax.plot(x, 3.5 - 0.8 * t - 0.2 * np.sin(t * 3), color=ORANGE, lw=4)
    ax.plot(x, 3.8 - 1.8 * t, color=ORANGE, lw=0)
    txt(ax, 2.5, 4.2, "dichte FFN", fs=17, color=BLAU)
    txt(ax, 9.5, 2.1, "Sz", fs=20, color=ORANGE, bold=True)
    txt(ax, 3.2, 2.3, "wenig Text:\nSz vorn?", fs=17, color=SG)
    txt(ax, 6.0, 4.75, "Skizze, keine Messwerte", fs=18, bold=True, color=ROT)


def z_a8_v13_rate(ax):
    _achse(ax, 1.0, 1.0, 11.5, 4.5, "", "Verlust")
    xs = np.linspace(-1, 1, 80)
    ax.plot(4.2 + xs * 2.6, 1.8 + 1.6 * xs ** 2 * 0.9 + 0.9, color=BLAU, lw=4)
    ax.plot(7.4 + xs * 2.6, 1.6 + 1.6 * xs ** 2 * 0.9 + 0.6, color=ORANGE, lw=4)
    ax.plot([4.2], [2.7], "o", color=BLAU, ms=12, zorder=5)
    ax.plot([7.4], [2.2], "o", color=ORANGE, ms=12, zorder=5)
    txt(ax, 3.0, 4.0, "kurz (T klein)", fs=17, color=BLAU)
    txt(ax, 9.3, 4.0, "lang (T groß)", fs=17, color=ORANGE)
    txt(ax, 6.0, 0.4, "Bestwert wandert (Lernrate, log →)", fs=18, bold=True)
    txt(ax, 6.0, 4.75, "Skizze, keine Messwerte", fs=18, bold=True, color=ROT)


def z_a8_v14_budget(ax):
    _achse(ax, 1.0, 1.0, 11.5, 4.5, "Schritte (200 … 2000)", "Vorteil")
    ax.plot([1.0, 11.5], [2.5, 2.5], color=SG, lw=1.5, ls="--")
    x = np.linspace(1.3, 11.0, 60)
    t = (x - 1.3) / 9.7
    ax.plot(x, 4.0 - 2.4 * t ** 0.6, color=ORANGE, lw=4)
    ax.plot([5.7], [2.5], "o", color=ROT, ms=12, zorder=5)
    txt(ax, 3.4, 4.2, "Vorteil früh", fs=18, color=ORANGE)
    txt(ax, 6.0, 4.75, "Skizze, keine Messwerte", fs=18, bold=True, color=ROT)
    txt(ax, 8.9, 3.0, "Vorteil endet", fs=18, color=ROT)
    txt(ax, 11.0, 2.8, "0", fs=16, color=SG)


def z_a8_v15_lagen(ax):
    _achse(ax, 1.0, 1.0, 11.5, 4.5, "", "Verlust-Abstand")
    xs = [3.0, 5.2, 7.4, 9.6]
    ys = [4.0, 3.2, 2.6, 2.2]
    x = np.linspace(3.4, 10.3, 50)
    ax.plot(x, 1.7 + 6.5 * (x - 1.0) ** -0.9 * 1.0, color=GRAU, lw=3, ls="--")
    for i, (a, b) in enumerate(zip(xs, ys)):
        ax.plot([a], [b], "o", color=ORANGE if i < 3 else ROT, ms=15, zorder=5)
        txt(ax, a, 0.5 + 0.0, ["L10", "L20", "L40", "L80"][i], fs=18)
    txt(ax, 9.6, 3.2, "neu", fs=18, color=ROT, bold=True)
    txt(ax, 5.5, 4.65, "3 Punkte → 4 Punkte", fs=18, bold=True)


def z_a8_v16_budget(ax):
    _achse(ax, 1.0, 1.0, 11.5, 4.4, "Trainingsbudget", "Verlust")
    ax.plot([1.0, 11.5], [2.0, 2.0], color=BLAU, lw=3, ls="--")
    txt(ax, 9.8, 1.65, "lora_r1", fs=18, color=BLAU)
    ax.plot([3.4, 8.2], [3.7, 2.7], "o-", color=ORANGE, lw=3, ms=14, zorder=5)
    ax.plot([8.2, 10.6], [2.7, 2.1], color=ORANGE, lw=3, ls=":")
    ax.plot([10.6], [2.1], "o", color=ORANGE, mfc="white", ms=14, mew=3, zorder=5)
    txt(ax, 3.4, 4.1, "qire_L40", fs=17, color=ORANGE)
    txt(ax, 6.0, 4.75, "Skizze, keine Messwerte", fs=18, bold=True, color=ROT)
    txt(ax, 8.2, 3.15, "×2 Budget", fs=17, color=ORANGE)
    txt(ax, 10.6, 2.7, "?", fs=26, color=ORANGE, bold=True)


def z_a8_v17_flops(ax):
    txt(ax, 3.0, 4.75, "Mischung, Breite D = 1024", fs=18, bold=True)
    ax.add_patch(Rectangle((0.8, 1.0), 1.8, 2.9, fc=BLAU, ec="none", zorder=3))
    ax.add_patch(Rectangle((3.4, 1.0), 1.8, 0.1, fc=ORANGE, ec="none", zorder=3))
    txt(ax, 1.7, 0.6, "Matmul D²", fs=17)
    txt(ax, 4.3, 0.6, "Walsh D·log₂D", fs=17)
    txt(ax, 1.7, 4.15, "≈ 1,05 Mio", fs=17)
    txt(ax, 4.3, 1.6, "≈ 10 240", fs=17, color=ORANGE)
    box(ax, 9.2, 3.5, 5.0, 1.2, "etwa 100-fach\nweniger Zählung", "neu", fs=18)
    box(ax, 9.2, 1.6, 5.0, 1.3, "fairer Gegner:\nLoRA mit gleichen FLOPs", "aus", fs=17)


def z_a8_v18_strecke(ax):
    ax.plot([1.0, 11.0], [2.4, 2.4], color=DUNKEL, lw=3)
    ax.plot([1.0], [2.4], "o", color=ROT, ms=22, zorder=4)
    ax.plot([11.0], [2.4], "o", color=ORANGE, ms=22, zorder=4)
    for x in (3.5, 5.5, 7.5, 9.2):
        ax.plot([x], [2.4], "o", color="white", mec=DUNKEL, mew=3, ms=20, zorder=4)
        txt(ax, x, 2.4, "?", fs=18, bold=True)
    txt(ax, 1.0, 3.5, "384\nscheitert", fs=18, color=ROT)
    txt(ax, 11.0, 3.5, "32.640\ngelingt", fs=18, color=ORANGE)
    txt(ax, 6.0, 1.2, "mindestens 4 neue Punkte dazwischen", fs=18, bold=True)
    txt(ax, 6.0, 0.5, "Parameterzahl (Skizze)", fs=16, color=SG)


def z_a8_v19_dosis(ax):
    _achse(ax, 1.0, 1.0, 11.5, 4.5, "Merkmale aus Netz nach … Epochen", "Ks − Kklein-F")
    ax.plot([1.0, 11.5], [2.0, 2.0], color=SG, lw=1.5, ls="--")
    txt(ax, 11.2, 1.65, "0", fs=16, color=SG)
    ax.plot([1.8], [1.35], "o", color=ROT, ms=15, zorder=5)
    txt(ax, 3.6, 1.55, "Rohpixel −6,33 pp", fs=16, color=ROT)
    ax.plot([10.4], [3.0], "o", color=ORANGE, ms=15, zorder=5)
    txt(ax, 9.3, 3.55, "48 Ep.: +0,96 pp", fs=16, color=ORANGE)
    ax.plot([1.8, 3.8, 6.0, 8.0, 10.4], [1.35, 2.2, 2.5, 2.7, 3.0], color=GRAU, lw=3, ls=":")
    txt(ax, 6.0, 4.55, "Kurve dazwischen fehlt", fs=17, color=SG)


def z_a8_v20_codes(ax):
    p = [0.5, 0.25, 0.125, 0.125]
    code = ["0", "10", "110", "111"]
    txt(ax, 2.6, 4.6, "4 Werte, ungleich häufig", fs=18, bold=True)
    for i, (q, c) in enumerate(zip(p, code)):
        ax.add_patch(Rectangle((0.6 + i * 1.2, 1.3), 0.9, q * 5.0, fc=BLAU, ec="none", zorder=3))
        txt(ax, 1.05 + i * 1.2, 0.9, c, fs=18, color=ORANGE, bold=True)
    txt(ax, 2.6, 0.35, "kurzer Code für Häufiges", fs=16, color=SG)
    box(ax, 8.6, 3.7, 6.2, 1.0, "fest: immer 2 Bit", "blau", fs=18)
    box(ax, 8.6, 2.4, 6.2, 1.0, "variabel: 1,75 Bit im Schnitt", "neu", fs=18)
    txt(ax, 8.6, 1.3, "½·1 + ¼·2 + ⅛·3 + ⅛·3", fs=17, color=SG)
