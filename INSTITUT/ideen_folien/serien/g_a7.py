"""Grafiken der ausführlichen Folien, Gruppe 7 (P22-P28, TR01-TR16). Hilfsfunktionen aus grafiken.py stehen global bereit."""


def _achse(ax, x0, y0, x1, y1):
    ax.plot([x0, x1], [y0, y0], color=DUNKEL, lw=1.8, zorder=3)
    ax.plot([x0, x0], [y0, y1], color=DUNKEL, lw=1.8, zorder=3)


def _stab(ax, x, y0, v, farbe, mx, hmax, w=0.5):
    ax.add_patch(Rectangle((x - w / 2, y0 if v >= 0 else y0 + v / mx * hmax), w, abs(v) / mx * hmax, fc=farbe, ec="none", zorder=2))


# ---------------------------------------------------------------- P22
def z_a7_pgm(ax):
    o = (1.2, 1.1)
    pf(ax, o[0], o[1], o[0] + 3.6, o[1], lw=3, farbe=BLAU)
    pf(ax, o[0], o[1], o[0] + 2.16, o[1] + 2.88, lw=3, farbe=ORANGE)
    txt(ax, o[0] + 3.9, o[1], "A", bold=True, color=BLAU)
    txt(ax, o[0] + 2.2, o[1] + 3.25, "B", bold=True, color=ORANGE)
    txt(ax, 2.6, 0.35, "vorher: Überlapp 0,6", fs=18)
    pf(ax, 5.2, 2.9, 6.4, 2.9, lw=3)
    txt(ax, 5.8, 3.5, "G^(-1/2)", fs=18)
    o2 = (7.4, 1.1)
    pf(ax, o2[0], o2[1], o2[0] + 3.6, o2[1], lw=3, farbe=BLAU)
    pf(ax, o2[0], o2[1], o2[0], o2[1] + 3.6, lw=3, farbe=ORANGE)
    txt(ax, o2[0] + 3.9, o2[1], "A'", bold=True, color=BLAU)
    txt(ax, o2[0], o2[1] + 3.95, "B'", bold=True, color=ORANGE)
    txt(ax, 9.0, 0.35, "nachher: Überlapp 0", fs=18)


# ---------------------------------------------------------------- P23
def z_a7_eth(ax):
    th = np.linspace(0, 2 * np.pi, 100)
    ry = [0.35, 0.55, 0.75, 0.9, 1.0]
    for i, r in enumerate(ry):
        x0 = 1.3 + i * 2.35
        px, py = 1.0 * np.cos(th), r * np.sin(th)
        a = 0.6 * (1 - i / 4)
        ax.plot(x0 + px * np.cos(a) - py * np.sin(a), 3.0 + px * np.sin(a) + py * np.cos(a),
                color=ORANGE if i < 4 else GRAU, lw=3)
        txt(ax, x0, 1.5, f"Lage {i * 2 + 1}", fs=18, color=SG)
    ax.plot([9.45, 9.45], [1.0, 4.4], color=DUNKEL, lw=2.5, ls="--")
    txt(ax, 10.6, 4.5, "Abbruch", fs=18, bold=True)
    txt(ax, 1.3, 4.3, "schief", fs=18)
    txt(ax, 10.6, 4.0, "rund", fs=18, color=SG)
    txt(ax, 6.0, 0.5, "Form der Aktivierungs-Streuung", fs=18, color=SG)


# ---------------------------------------------------------------- P24
def z_a7_fermion(ax):
    o = (0.8, 1.2)
    ax.add_patch(plt.Polygon([o, (o[0] + 2.5, o[1]), (o[0] + 4.5, o[1] + 1.5), (o[0] + 2.0, o[1] + 1.5)],
                             fc="#D5E0EF", ec=BLAU, lw=2.5, zorder=2))
    txt(ax, 3.0, 2.0, "A, B", bold=True)
    txt(ax, 3.0, 0.6, "ähnlich\nDet. 0,36", fs=18)
    o = (7.0, 1.2)
    ax.add_patch(Rectangle(o, 2.5, 2.5, fc=P_NEU, ec=ORANGE, lw=2.5, zorder=2))
    txt(ax, 8.25, 2.45, "A, C", bold=True)
    txt(ax, 8.25, 0.6, "verschieden\nDet. 1,0", fs=18)
    txt(ax, 5.8, 3.0, "<", fs=34, color=SG)
    txt(ax, 6.0, 4.6, "Fläche = Auswahlchance", fs=18, bold=True)


# ---------------------------------------------------------------- P25
def z_a7_perm(ax):
    for (x, y, t, k) in [(1.4, 3.6, "1", "neu"), (2.8, 3.6, "2", "blau"), (1.4, 2.2, "3", "blau"), (2.8, 2.2, "4", "neu")]:
        box(ax, x, y, 1.2, 1.1, t, k)
    txt(ax, 2.1, 1.1, "Matrix A", fs=18, color=SG)
    txt(ax, 7.6, 4.3, "Paarung 1: 1·4 = 4", fs=20, ha="center", color=ORANGE, bold=True)
    txt(ax, 7.6, 3.4, "Paarung 2: 2·3 = 6", fs=20, ha="center", color=BLAU, bold=True)
    txt(ax, 7.6, 2.3, "Permanente: 4 + 6 = 10", fs=20, bold=True)
    txt(ax, 7.6, 1.3, "Determinante: 4 − 6 = −2", fs=20, color=SG)


# ---------------------------------------------------------------- P26
def z_a7_unschaerfe(ax):
    n = 8
    s = 1 / np.sqrt(n)
    txt(ax, 4.0, 4.75, "Ort", bold=True)
    txt(ax, 9.2, 4.75, "Walsh-Raum", bold=True)
    for y0, ort, wal, lab in [(3.0, [1] + [0] * 7, [s] * 8, "Spitze"), (0.8, [s] * 8, [1] + [0] * 7, "Dauer-\nsignal")]:
        txt(ax, 0.9, y0 + 0.6, lab, fs=18)
        balken(ax, 2.0, y0, ort, 4.0, 1.3, ORANGE, mx=1.0, bw=0.7)
        balken(ax, 7.2, y0, wal, 4.0, 1.3, BLAU, mx=1.0, bw=0.7)


# ---------------------------------------------------------------- P27
def z_a7_floquet(ax):
    box(ax, 6.0, 4.0, 3.6, 1.0, "Gewichtssatz W", "neu")
    for i, x in enumerate([1.7, 4.6, 7.4, 10.3]):
        box(ax, x, 2.0, 2.4, 1.2, f"Takt {i + 1}\nD{'₁₂₃₄'[i]}", "blau")
        pf(ax, 6.0 + (x - 6.0) * 0.25, 3.45, x, 2.65, lw=2)
    txt(ax, 6.0, 0.7, "Taktdiagonalen: nur ±1 je Eintrag", fs=18, color=SG)


# ---------------------------------------------------------------- P28
def z_a7_qdrift(ax):
    p = [0.4, 0.3, 0.2, 0.1]
    for i, v in enumerate(p):
        x = 0.9 + i * 1.7
        balken(ax, x, 1.5, [v], 1.6, 2.7, ORANGE if i < 2 else BLAU, mx=0.4, bw=0.7)
        txt(ax, x + 0.8, 1.05, f"Kopf {i + 1}", fs=17, color=SG)
        txt(ax, x + 0.8, 1.5 + v / 0.4 * 2.7 + 0.3, f"{int(v * 10)}/10", fs=18)
    txt(ax, 9.9, 3.8, "Ziehchance\n= Norm / 10", fs=18)
    txt(ax, 9.9, 2.2, "Ausgabe des\ngezogenen Kopfs\n÷ Chance", fs=18, color=SG)


# ---------------------------------------------------------------- TR01
def z_a7_tr_dreh(ax):
    txt(ax, 2.6, 4.6, "vorher", bold=True)
    balken(ax, 0.8, 1.5, [1, 0, 0, 0], 3.6, 2.6, BLAU, mx=1, bw=0.7)
    pf(ax, 4.9, 2.8, 6.7, 2.8, lw=3)
    txt(ax, 5.8, 3.4, "H·D", fs=19)
    txt(ax, 9.2, 4.6, "nachher", bold=True)
    balken(ax, 7.4, 1.5, [.5, .5, .5, .5], 3.6, 2.6, ORANGE, mx=1, bw=0.7)
    txt(ax, 6.0, 0.6, "Länge bleibt 1: 4·(½)² = 1", fs=18, color=SG)


# ---------------------------------------------------------------- TR02
def z_a7_tr_gewicht(ax):
    p = np.array([1, 1, 1, 9]) / 12
    balken(ax, 1.6, 1.8, p, 6.4, 2.6, ORANGE, mx=0.75, bw=0.7)
    for i, (a, b) in enumerate([("1/12", "×3"), ("1/12", "×3"), ("1/12", "×3"), ("9/12", "×⅓")]):
        x = 1.6 + 0.8 + i * 1.6
        txt(ax, x, 1.4, a, fs=18)
        txt(ax, x, 0.7, b, fs=18, color=BLAU, bold=True)
    txt(ax, 0.7, 1.4, "p", fs=18, bold=True)
    txt(ax, 0.7, 0.7, "Gew.", fs=16, color=BLAU)
    txt(ax, 10.0, 3.2, "Gewicht\n=1/(N·p)\nN = 4", fs=18)


# ---------------------------------------------------------------- TR03
def z_a7_tr_skizze2(ax):
    for off, m, z, tit in [(0.0, [1, 1, 1, 1], [2, 0, 0, 0], "Glatt: genügt"), (6.4, [2, 0, 0, 0], [1, 1, 1, 1], "Spitze: zu wenig")]:
        txt(ax, off + 2.8, 4.6, tit, fs=19, bold=True, color=BLAU if off == 0 else ROT)
        balken(ax, off + 0.3, 1.8, m, 2.2, 2.2, GRAU, mx=2, bw=0.7)
        pf(ax, off + 2.7, 2.9, off + 3.2, 2.9, lw=2.5)
        for i, v in enumerate(z):
            _stab(ax, off + 3.6 + i * 0.55 + 0.27, 1.8, v, ORANGE if i == 0 else BLAU, 2, 2.2, w=0.4)
        ax.plot([off + 3.6, off + 5.8], [1.8, 1.8], color=DUNKEL, lw=1.5)
        txt(ax, off + 1.4, 1.35, "m", fs=18, color=SG)
        txt(ax, off + 4.7, 1.35, "H·m/2", fs=18, color=SG)
    txt(ax, 6.0, 0.5, "orange = der eine behaltene Wert", fs=18, color=SG)


# ---------------------------------------------------------------- TR04
def z_a7_tr_diag(ax):
    BI.raster(ax, 0.5, 1.3, 3.0, np.ones((4, 4)), BLAU, gitter=GRAU, lw=1.0)
    txt(ax, 2.0, 0.7, "dicht: 16 Zahlen", fs=18)
    BI.raster(ax, 4.9, 1.3, 3.0, np.eye(4), ORANGE, gitter=GRAU, lw=1.0)
    txt(ax, 6.4, 0.7, "Diagonale: 4", fs=18)
    txt(ax, 4.2, 2.8, "→", fs=34)
    box(ax, 10.2, 3.2, 3.0, 1.4, "H fest:\n0 Zahlen", "grau", fs=19)
    txt(ax, 10.2, 1.7, "D wird gelernt", fs=18, color=ORANGE, bold=True)


# ---------------------------------------------------------------- TR05
def z_a7_tr_epsilon(ax):
    _achse(ax, 1.2, 1.0, 11.4, 4.4)
    t = np.linspace(0, 1, 60)
    x = np.concatenate([[1.2, 4.0], 4.0 + 6.5 * t])
    e = np.concatenate([[0, 0], t * t * (3 - 2 * t)])
    ax.plot(x, 1.0 + 3.0 * e, color=ORANGE, lw=4, zorder=4)
    ax.plot([4.0, 4.0], [1.0, 4.2], color=SG, lw=2, ls="--")
    txt(ax, 4.0, 4.65, "neue Lage eingefügt", fs=18, color=SG)
    txt(ax, 2.6, 1.55, "ε = 0: y = x", fs=18)
    txt(ax, 9.4, 3.2, "ε = 1: volle Lage", fs=18, ha="center")
    txt(ax, 0.55, 4.3, "ε", fs=20, bold=True)
    txt(ax, 11.0, 0.55, "Schritte", fs=18, color=SG)


# ---------------------------------------------------------------- TR06
def z_a7_tr_band(ax):
    txt(ax, 6.2, 4.7, "niedrige  →  hohe Walsh-Frequenz", fs=18, color=SG)
    for r, (y, k) in enumerate([(3.7, 4), (2.4, 8), (1.1, 16)]):
        txt(ax, 1.0, y, f"Stufe {r + 1}", fs=17)
        for i in range(16):
            ax.add_patch(Rectangle((2.0 + i * 0.6, y - 0.4), 0.52, 0.8, fc=ORANGE if i < k else "#EEEEEE", ec=DUNKEL, lw=1.0, zorder=2))
    txt(ax, 6.2, 0.35, "Beispiel: 4 → 8 → 16 Anteile", fs=17, color=SG)


# ---------------------------------------------------------------- TR07
def z_a7_tr_richtung(ax):
    o = (2.2, 1.0)
    s = 0.8
    pf(ax, o[0], o[1], o[0] + 2 * s, o[1] + 4 * s, lw=3.5, farbe=BLAU)
    pf(ax, o[0], o[1], o[0] + 3 * s, o[1] + 3 * s, lw=2.5, farbe=ORANGE)
    pf(ax, o[0], o[1], o[0] - 1 * s, o[1] + 1 * s, lw=2.5, farbe=ORANGE)
    gt = (o[0] + 1.6, o[1] + 3.2)
    ax.plot([o[0] + 2.4, gt[0]], [o[1] + 2.4, gt[1]], color=SG, lw=1.8, ls=":")
    ax.plot([o[0] - 0.8, gt[0]], [o[1] + 0.8, gt[1]], color=SG, lw=1.8, ls=":")
    txt(ax, gt[0] - 0.35, gt[1] + 0.35, "g", bold=True, color=BLAU)
    txt(ax, 5.5, 2.2, "(3, 3)", fs=17, color=ORANGE)
    txt(ax, 0.8, 2.3, "(−1, 1)", fs=17, color=ORANGE)
    txt(ax, 8.8, 3.9, "g = (2, 4)", fs=19, color=BLAU, bold=True)
    txt(ax, 8.8, 2.9, "Richtung 1 → (3, 3)", fs=18)
    txt(ax, 8.8, 2.1, "Richtung 2 → (−1, 1)", fs=18)
    txt(ax, 8.8, 1.1, "Summe = (2, 4)", fs=19, bold=True)


# ---------------------------------------------------------------- TR08
def z_a7_tr_gute(ax):
    balken(ax, 1.4, 0.9, [9], 1.8, 3.3, ORANGE, mx=9, bw=0.8)
    balken(ax, 4.0, 0.9, [2], 1.8, 3.3, BLAU, mx=9, bw=0.8)
    ax.plot([0.8, 6.6], [0.9 + 5 / 9 * 3.3] * 2, color=DUNKEL, lw=2, ls="--", zorder=5)
    txt(ax, 7.4, 0.9 + 5 / 9 * 3.3, "Schwelle 5", fs=18, ha="left")
    txt(ax, 2.3, 4.5, "G = 9", fs=19, bold=True)
    txt(ax, 4.9, 2.25, "G = 2", fs=19, bold=True)
    txt(ax, 2.3, 0.45, "echt", fs=18)
    txt(ax, 4.9, 0.45, "falsch", fs=18)
    txt(ax, 9.6, 4.0, "G = Σ z²", fs=19, bold=True)


# ---------------------------------------------------------------- TR09
def z_a7_tr_proj(ax):
    ax.add_patch(Rectangle((0.5, 1.2), 3.0, 3.0, fc="#D5E0EF", ec=BLAU, lw=2.5, zorder=2))
    txt(ax, 2.0, 2.7, "G", fs=26, bold=True)
    txt(ax, 2.0, 0.7, "n × n", fs=18)
    txt(ax, 4.2, 2.7, "·", fs=34)
    ax.add_patch(Rectangle((4.8, 1.2), 0.9, 3.0, fc=P_NEU, ec=ORANGE, lw=2.5, zorder=2))
    txt(ax, 5.25, 2.7, "P", fs=24, bold=True)
    txt(ax, 5.25, 0.7, "n × k, fest", fs=17)
    txt(ax, 6.35, 2.7, "=", fs=30)
    ax.add_patch(Rectangle((7.0, 1.2), 0.9, 3.0, fc=P_AUS, ec=DUNKEL, lw=2.0, zorder=2))
    txt(ax, 7.45, 0.7, "n × k", fs=18)
    txt(ax, 10.1, 3.4, "Zustand:", fs=19)
    txt(ax, 10.1, 2.6, "n·k statt n²", fs=19, bold=True)


# ---------------------------------------------------------------- TR10
def z_a7_tr_praez(ax):
    v1 = [.1, .2, -.1, .1, 0, .2, .1, 8]
    v2 = [2.8] * 8
    txt(ax, 2.6, 4.7, "vorher", bold=True)
    balken(ax, 0.6, 1.2, v1, 4.0, 2.7, BLAU, mx=8, bw=0.7)
    txt(ax, 2.6, 0.6, "Maximum 8", fs=18)
    pf(ax, 5.1, 2.5, 6.6, 2.5, lw=3)
    txt(ax, 5.85, 3.1, "H·D", fs=19)
    txt(ax, 9.4, 4.7, "nachher", bold=True)
    balken(ax, 7.4, 1.2, v2, 4.0, 2.7, ORANGE, mx=8, bw=0.7)
    txt(ax, 9.4, 0.6, "Maximum ≈ 2,8", fs=18)


# ---------------------------------------------------------------- TR11
def z_a7_tr_vzbit(ax):
    zs = [-3, 2, -1, 4]
    zeilen = [(4.1, "z", [str(v) for v in zs], "blau"), (2.9, "y = z²", [str(v * v) for v in zs], "neu"),
              (1.7, "Bit", ["−", "+", "−", "+"], "grau"), (0.6, "z zurück", [str(v) for v in zs], "blau")]
    for y, lab, vals, k in zeilen:
        txt(ax, 0.25, y, lab, fs=18, ha="left")
        for i, v in enumerate(vals):
            box(ax, 3.9 + i * 1.5, y, 1.2, 0.8, v, k, fs=19)
    txt(ax, 10.4, 3.5, "Vorzeichen\nweg", fs=18, color=SG)
    txt(ax, 10.4, 1.15, "√y · Bit", fs=18, bold=True)


# ---------------------------------------------------------------- TR12
def z_a7_tr_stopp(ax):
    _achse(ax, 1.2, 0.9, 11.4, 4.5)
    x = np.linspace(1.2, 11.0, 80)
    ax.plot(x, 0.9 + 3.4 * np.exp(-(x - 1.2) / 2.5), color=BLAU, lw=4, zorder=4)
    ax.plot([1.2, 11.2], [1.5, 1.5], color=SG, lw=2, ls="--")
    xs = 1.2 + 2.5 * np.log(3.4 / 0.6)
    ax.plot([xs, xs], [0.9, 3.4], color=ORANGE, lw=3.5)
    txt(ax, xs, 3.75, "Stopp", fs=20, color=ORANGE, bold=True)
    txt(ax, 10.2, 1.9, "Schwelle", fs=18, color=SG)
    txt(ax, 3.9, 4.65, "Änderung des Spektrums", fs=18)
    txt(ax, 11.0, 0.45, "Schritte", fs=18, color=SG)


# ---------------------------------------------------------------- TR13
def z_a7_tr_kern(ax):
    vals = [2, 2, 2, -1, -1, -1]
    z = 0.8
    txt(ax, 2.7, 4.6, "6 Skizzen: Summe 3", fs=19, bold=True)
    for i, v in enumerate(vals):
        balken(ax, 0.4 + i * z, 2.7, [v], z, 1.2, ORANGE if i in (0, 3) else GRAU, mx=2, bw=0.7)
    pf(ax, 5.6, 2.9, 6.8, 2.9, lw=3)
    txt(ax, 9.3, 4.6, "Kernmenge", fs=19, bold=True)
    balken(ax, 7.6, 2.7, [2], 1.4, 1.2, ORANGE, mx=2, bw=0.7)
    balken(ax, 9.4, 2.7, [-1], 1.4, 1.2, ORANGE, mx=2, bw=0.7)
    txt(ax, 8.3, 1.5, "×2", fs=20, bold=True)
    txt(ax, 10.1, 1.5, "×1", fs=20, bold=True)
    txt(ax, 9.2, 0.6, "2·2 + 1·(−1) = 3", fs=19)


# ---------------------------------------------------------------- TR14
def z_a7_tr_tokenwahl(ax):
    titel = [(2.0, "außen: alle"), (6.0, "Mitte: gezogen"), (10.0, "außen: alle")]
    for sp, (x, t) in enumerate(titel):
        txt(ax, x, 4.65, t, fs=18, bold=True)
        for i in range(6):
            y = 3.9 - i * 0.6
            gez = sp != 1 or i in (1, 4)
            ax.add_patch(Rectangle((x - 0.4, y - 0.23), 0.8, 0.46, fc=ORANGE if gez else "#EEEEEE",
                                   ec=DUNKEL if gez else SG, lw=1.5 if gez else 1.0, ls="-" if gez else "--", zorder=2))
    for xa, xb in [(2.6, 5.4), (6.6, 9.4)]:
        pf(ax, xa, 2.4, xb, 2.4, lw=2.5)
    txt(ax, 6.0, 0.5, "4 von 6 Token überspringen die Mitte", fs=18, color=SG)


# ---------------------------------------------------------------- TR15
def z_a7_tr_laenge(ax):
    _achse(ax, 1.2, 0.9, 11.3, 4.6)
    L = np.arange(0, 7)
    xx = 1.2 + L * 1.5
    ax.plot(xx, 0.9 + 0.8 * 1.25 ** L, color=BLAU, lw=3.5, zorder=4)
    ax.plot(xx, 0.9 + 0.8 * 0.75 ** L, color=SG, lw=3.5, zorder=4)
    ax.plot(xx, [1.7] * 7, color=ORANGE, lw=4.5, zorder=5)
    txt(ax, 10.2, 4.15, "wächst", fs=18, color=BLAU)
    txt(ax, 10.2, 2.1, "bleibt 1", fs=18, color=ORANGE, bold=True)
    txt(ax, 10.2, 1.2, "schrumpft", fs=18, color=SG)
    txt(ax, 1.9, 4.65, "Länge", fs=18)
    txt(ax, 11.0, 0.45, "Lagen", fs=18, color=SG)


# ---------------------------------------------------------------- TR16
def z_a7_tr_frost(ax):
    for i in range(6):
        x = 1.5 + i * 1.8
        box(ax, x, 3.2, 1.55, 1.2, f"Lage\n{i + 1}", "blau" if i < 3 else "neu", fs=18)
    txt(ax, 3.6, 4.35, "eingefroren", fs=18, color=BLAU)
    txt(ax, 9.0, 4.35, "lernt", fs=18, color=ORANGE, bold=True)
    pf(ax, 10.4, 1.7, 6.3, 1.7, lw=3.5)
    ax.plot([6.15, 6.15], [1.3, 2.1], color=DUNKEL, lw=5)
    txt(ax, 8.4, 1.05, "Rückwärtslauf endet hier", fs=18)
    txt(ax, 3.2, 1.7, "keine\nRückwärts-\nrechnung", fs=17, color=SG)
