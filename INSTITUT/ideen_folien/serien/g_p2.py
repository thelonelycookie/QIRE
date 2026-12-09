# Grafiken Physik-Durchbruch, zweite Serie (P9-P28). Hilfsfunktionen aus grafiken.py stehen global bereit.
def _unten(ax, t):
    box(ax, 6.0, 0.75, 11.2, 0.8, t, "blau", fs=18)


def z_p_skizze_regression(ax):
    BI.raster(ax, 0.6, 1.5, 2.6, (RNG.random((10, 10)) > 0.5).astype(float), GRAU, gitter=GRAU, lw=0.5)
    txt(ax, 1.9, 4.5, "alle Zeilen", fs=18)
    pf(ax, 3.4, 2.8, 4.4, 2.8)
    BI.raster(ax, 4.6, 1.5, 2.6, (RNG.random((10, 10)) > 0.5).astype(float), GRAU, gitter=GRAU, lw=0.5)
    for r in (2, 5, 8):
        ax.add_patch(Rectangle((4.6, 1.5 + r * 0.26), 2.6, 0.26, fc=ORANGE, ec=DUNKEL, lw=1.5, zorder=4))
    txt(ax, 5.9, 4.5, "Zeilen ziehen", fs=18)
    pf(ax, 7.5, 2.8, 8.4, 2.8)
    box(ax, 9.9, 2.8, 3.0, 1.3, "Ridge auf\nSkizze lösen", "neu", fs=18)
    txt(ax, 9.9, 1.7, "klein statt n×n", fs=18, color=SG)


def z_p_qsvt(ax):
    xs = np.linspace(0, 1, 100)
    ax.plot(0.7 + 3.0 * xs, 2.8 + 1.1 * np.polynomial.chebyshev.chebval(2 * xs - 1, [0, 0, 0, 1]), color=ORANGE, lw=3)
    ax.plot([0.7, 3.7], [2.8, 2.8], color=DUNKEL, lw=1, ls="--")
    txt(ax, 2.2, 4.6, "Polynom p(σ)", bold=True, fs=19)
    txt(ax, 2.2, 0.9, "Singulärwert σ", fs=18, color=SG)
    pf(ax, 4.1, 3.0, 5.0, 3.0)
    box(ax, 6.7, 3.0, 3.2, 1.3, "T_k(H·D)·x\nRekursion", "neu", fs=18)
    pf(ax, 8.4, 3.0, 9.3, 3.0)
    box(ax, 10.5, 3.0, 2.1, 1.3, "z²", "aus", fs=19)
    txt(ax, 6.7, 1.7, "nur schnelle Matrix-Vektor-Schritte", fs=18, color=SG)


def z_p_qpca(ax):
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(2.3 + 1.6 * np.cos(th), 2.9 + 0.5 * np.sin(th), color=BLAU, lw=2)
    p = RNG.standard_normal((40, 2)) * [0.9, 0.3]
    ax.scatter(2.3 + p[:, 0], 2.9 + p[:, 1], s=22, color=GRAU, zorder=4)
    ax.plot([0.7, 3.9], [2.9, 2.9], color=ORANGE, lw=2.5, zorder=5)
    txt(ax, 2.3, 4.4, "wenige Zeilen ziehen", fs=18)
    txt(ax, 2.3, 1.5, "dominante Richtung", fs=18, color=SG)
    pf(ax, 4.3, 2.9, 5.5, 2.9)
    box(ax, 7.2, 2.9, 3.0, 1.3, "Projektion\nauf Rang r", "neu", fs=18)
    pf(ax, 8.8, 2.9, 9.7, 2.9)
    box(ax, 10.8, 2.9, 2.0, 1.3, "Block\nklein", "aus", fs=18)


def z_p_stabilisator(ax):
    box(ax, 1.7, 3.0, 2.8, 1.3, "Gewichte\n(Bits)", "ein", fs=18)
    pf(ax, 3.2, 3.0, 4.1, 3.0)
    box(ax, 5.7, 3.0, 3.0, 1.3, "Codewörter\n(Reed-Muller)", "neu", fs=18)
    pf(ax, 7.3, 3.0, 8.2, 3.0)
    box(ax, 9.6, 3.0, 2.8, 1.3, "SRAM bei\nniedriger V", "blau", fs=18)
    ax.plot([9.6, 9.6], [2.3, 1.6], color=ROT, lw=3)
    txt(ax, 9.6, 1.3, "Bit kippt, Code korrigiert", fs=18, color=ROT)
    txt(ax, 5.7, 1.7, "Redundanz gegen Energie", fs=18, color=SG)


def z_p_adiabatisch(ax):
    xs = np.linspace(0, 1, 100)
    ax.plot(0.7 + 4.6 * xs, 1.2 + 2.9 * (1 - np.exp(-3 * xs)) / (1 - np.exp(-3)), color=ORANGE, lw=3)
    ax.plot([0.7, 5.3], [1.2, 4.1], color=BLAU, lw=2, ls="--")
    txt(ax, 3.0, 4.6, "Überblendung s(t)", bold=True, fs=19)
    txt(ax, 3.0, 0.7, "Zeit", fs=18, color=SG)
    txt(ax, 3.6, 2.0, "langsam bei kleiner Lücke", fs=17, color=ORANGE)
    xg = np.linspace(0, 1, 100)
    ax.plot(6.9 + 4.6 * xg, 3.1 + 1.0 * (xg - 0.5) ** 2 * 4, color=DUNKEL, lw=3)
    ax.plot(6.9 + 4.6 * xg, 2.3 - 1.0 * (xg - 0.5) ** 2 * 4, color=GRAU, lw=3)
    ax.plot([9.2, 9.2], [2.3, 3.1], color=ROT, lw=2.5)
    txt(ax, 9.2, 1.5, "kleinste Lücke: Schritt klein", fs=17, color=ROT)
    txt(ax, 9.2, 4.6, "Lücke der Hesse", bold=True, fs=19)
    txt(ax, 9.2, 0.7, "Position im Plan", fs=18, color=SG)


def z_p_pfad(ax):
    ys = [4.0, 3.0, 2.0, 1.0]
    px = [1.2, 3.4, 5.6, 7.8]
    for a in range(3):
        for i, y0 in enumerate(ys):
            for j, y1 in enumerate(ys):
                ax.plot([px[a], px[a + 1]], [y0, y1], color="#DDDDDD", lw=1, zorder=1)
    pad = [3, 1, 2, 1]
    wege = [[1, 1, 0, 1], [1, 2, 2, 2]]
    for a in range(3):
        ax.plot([px[a], px[a + 1]], [ys[pad[a]], ys[pad[a + 1]]], color=ORANGE, lw=4, zorder=3)
    for x in px:
        for y in ys:
            ax.add_patch(Circle((x, y), 0.14, fc="white", ec=DUNKEL, lw=1.5, zorder=4))
    txt(ax, 10.1, 3.6, "gezogener Pfad", bold=True, fs=18, color=ORANGE)
    txt(ax, 10.1, 2.7, "Wahrsch.\n~ Amplitude²", fs=18)
    txt(ax, 10.1, 1.4, "Rest entfällt", fs=18, color=SG)


def z_p_tunnel(ax):
    xs = np.linspace(0, 1, 300)
    y = 3.4 - 1.2 * np.cos(2 * np.pi * 1.5 * xs) * (1 - 0.3 * xs) + 1.6 * np.exp(-((xs - 0.45) / 0.04) ** 2)
    ax.plot(0.6 + 7.0 * xs, y * 0.8 + 0.6, color=DUNKEL, lw=2.5)
    ax.annotate("", xy=(5.3, 2.35), xytext=(1.9, 2.35), arrowprops=dict(arrowstyle="->", color=ORANGE, lw=3.5, connectionstyle="arc3,rad=0"), zorder=5)
    txt(ax, 3.7, 1.9, "Tunnel: mehrere Bits auf einmal", fs=18, color=ORANGE, bold=True)
    txt(ax, 3.7, 0.8, "Weg", fs=18, color=SG)
    box(ax, 10.0, 3.2, 3.4, 1.4, "Barriere schmal\n= Sprung billig", "neu", fs=18)


def z_p_zeno(ax):
    t = np.linspace(0, 1, 200)
    ax.plot(0.7 + 4.4 * t, 2.9 + 1.4 * t ** 1.3, color=BLAU, lw=3)
    st = np.linspace(0, 1, 11)
    ax.plot(0.7 + 4.4 * t, 2.9 + 0.12 * np.sin(2 * np.pi * 10 * t) * 0.5, color=ORANGE, lw=3)
    ax.plot([0.7, 5.1], [2.9, 2.9], color=DUNKEL, lw=1.2, ls="--")
    for s in st[1:]:
        ax.plot([0.7 + 4.4 * s] * 2, [2.55, 3.25], color=GRAU, lw=1.5)
    txt(ax, 3.0, 4.6, "blau: driftet,  orange: gemessen", fs=18)
    txt(ax, 3.0, 1.7, "Messung = Rundung aufs Gitter", fs=18, color=SG)
    pf(ax, 5.6, 2.9, 6.5, 2.9)
    box(ax, 8.0, 2.9, 2.8, 1.3, "2-Bit-\nGewichte", "neu", fs=18)
    pf(ax, 9.4, 2.9, 10.2, 2.9)
    box(ax, 11.1, 2.9, 1.6, 1.3, "klein", "aus", fs=18)


def z_p_wigner(ax):
    xs = np.linspace(-3, 3, 300)
    w = (2 * xs ** 2 - 1) * np.exp(-xs ** 2)
    ax.plot(0.7 + (xs + 3) / 6 * 4.6, 3.2 + 1.2 * w, color=DUNKEL, lw=2.5)
    ax.fill_between(0.7 + (xs + 3) / 6 * 4.6, 3.2, 3.2 + 1.2 * np.minimum(w, 0), color=ROT, alpha=0.5)
    ax.plot([0.7, 5.3], [3.2, 3.2], color=GRAU, lw=1)
    txt(ax, 3.0, 4.7, "Wigner-Funktion", bold=True, fs=19)
    txt(ax, 3.0, 1.6, "rot: negativer Teil", fs=18, color=ROT)
    pf(ax, 5.7, 3.2, 6.6, 3.2)
    box(ax, 8.4, 3.2, 3.4, 1.4, "Samples ~\n(‖w‖₁/‖w‖₂)²", "neu", fs=18)
    txt(ax, 8.4, 1.8, "weniger Negativität =\nweniger Aufwand", fs=18, color=SG)


def z_p_symmetrie(ax):
    n = 8
    M = np.zeros((n, n))
    for b in range(2):
        M[b * 4:(b + 1) * 4, b * 4:(b + 1) * 4] = 1
    BI.raster(ax, 0.8, 0.9, 3.2, np.ones((n, n)) * 0.0 + 0.0, GRAU, gitter=GRAU, lw=0.5)
    BI.raster(ax, 5.2, 0.9, 3.2, M, ORANGE, gitter=GRAU, lw=0.5)
    txt(ax, 2.4, 4.6, "dicht: n²", fs=19, bold=True)
    txt(ax, 6.8, 4.6, "Blöcke: n²/G", fs=19, bold=True)
    pf(ax, 4.3, 2.5, 4.9, 2.5)
    box(ax, 10.5, 2.5, 2.6, 1.6, "Gruppe G\nSektoren", "neu", fs=18)
    pf(ax, 8.8, 2.5, 9.2, 2.5)


def z_p_teleport(ax):
    box(ax, 1.5, 3.4, 2.0, 1.2, "Sender", "ein", fs=18)
    box(ax, 10.5, 3.4, 2.0, 1.2, "Empfänger", "aus", fs=17)
    box(ax, 6.0, 4.4, 4.0, 0.7, "gleicher Seed", "grau", fs=17)
    pf(ax, 2.6, 3.8, 4.2, 4.3, farbe=GRAU); pf(ax, 9.4, 3.8, 7.8, 4.3, farbe=GRAU)
    pf(ax, 2.6, 3.0, 9.4, 3.0)
    txt(ax, 6.0, 2.4, "Update = Richtung (Seed) + 1 Skalar", fs=18, bold=True)
    box(ax, 6.0, 1.1, 8.0, 0.9, "wenige Bits statt voller Gradient", "neu", fs=18)


def z_p_grover(ax):
    v = np.array([0.5, 0.8, 1.0, 0.6, 0.9, 0.4])
    for k in range(3):
        p = v ** (2 ** k)
        p = p / p.sum()
        balken(ax, 0.5 + k * 3.0, 1.3, p, 2.6, 2.8, [GRAU, BLAU, ORANGE][k], mx=1.0)
        txt(ax, 1.8 + k * 3.0, 4.6, ["Start", "1× z²", "2× z²"][k], fs=18, bold=True)
        if k < 2:
            pf(ax, 3.2 + k * 3.0, 2.8, 3.5 + k * 3.0, 2.8)
    box(ax, 10.7, 3.0, 2.3, 1.5, "wenige\nEinträge\nbleiben", "neu", fs=17)
    txt(ax, 6.0, 0.55, "Temperatur, kein Grover-Speedup", fs=18, color=SG)


def z_p_schumacher(ax):
    ev = np.array([4.0, 2.4, 1.3, 0.7, 0.35, 0.18])
    balken(ax, 0.6, 1.3, ev, 4.2, 3.0, GRAU)
    txt(ax, 2.7, 4.6, "Eigenwerte der Kovarianz", fs=18, bold=True)
    pf(ax, 5.2, 2.8, 6.2, 2.8)
    bits = [8, 6, 4, 3, 2, 1]
    balken(ax, 6.7, 1.3, bits, 4.2, 3.0, ORANGE)
    txt(ax, 8.8, 4.6, "Bits je Richtung", fs=18, bold=True)
    txt(ax, 6.0, 0.6, "viel Varianz = viel Bits, Rest fast nichts", fs=18, color=SG)


def z_p_pgm(ax):
    pts = {"A": (1.4, 3.8), "B": (3.4, 1.8), "C": (0.9, 1.6)}
    for k, (x, y) in pts.items():
        ax.add_patch(Circle((x, y), 0.4, fc=P_NEU if k == "A" else "#D5E0EF", ec=DUNKEL, lw=1.5, zorder=4))
        txt(ax, x, y, k, fs=18)
    txt(ax, 2.3, 4.7, "Klassenmittel", fs=18, bold=True)
    pf(ax, 4.5, 2.8, 5.5, 2.8)
    box(ax, 7.2, 2.8, 3.0, 1.4, "G^(-1/2)\nGram-Whitening", "neu", fs=17)
    pf(ax, 8.8, 2.8, 9.6, 2.8)
    box(ax, 10.8, 2.8, 2.0, 1.4, "z²\nKlasse", "aus", fs=18)
    txt(ax, 7.2, 1.4, "geschlossen, ohne Gradienten", fs=18, color=SG)


def z_p_eth(ax):
    for i in range(6):
        th = np.linspace(0, 2 * np.pi, 80)
        a = max(0.25, 1.3 - 0.22 * i)
        b = 0.25 + 0.25 * i
        b = min(b, a) if i > 3 else b
        ax.plot(0.9 + i * 1.5 + 0.55 * np.cos(th) * (0.4 + 0.12 * i), 3.2 + 0.55 * np.sin(th) * (1.4 - 0.15 * i), color=ORANGE if i < 4 else GRAU, lw=2.5)
        txt(ax, 0.9 + i * 1.5, 1.8, f"Lage {i + 1}", fs=16, color=SG)
    ax.plot([6.9, 6.9], [1.4, 4.8], color=ROT, lw=3, ls="--")
    txt(ax, 6.9, 4.9, "thermisch: Abbruch", fs=18, color=ROT)
    txt(ax, 6.0, 0.7, "Kovarianz wird kugelrund, nichts Neues", fs=18, color=SG)


def z_p_fermion(ax):
    rng = np.random.default_rng(5)
    p = rng.random((40, 2)) * [5.2, 3.0] + [0.6, 1.2]
    ax.scatter(p[:, 0], p[:, 1], s=30, color=GRAU, zorder=3)
    sel = [0]
    for _ in range(5):
        d = np.min(np.linalg.norm(p[:, None] - p[sel][None], axis=2), axis=1)
        sel.append(int(np.argmax(d)))
    ax.scatter(p[sel, 0], p[sel, 1], s=170, color=ORANGE, ec=DUNKEL, zorder=4)
    txt(ax, 3.2, 4.6, "vielfältige Auswahl", fs=18, bold=True)
    pf(ax, 6.4, 2.7, 7.3, 2.7)
    box(ax, 9.3, 2.7, 3.6, 1.6, "DPP: Teilmenge\nmit großer\nDeterminante", "neu", fs=17)


def z_p_permanente(ax):
    BI.raster(ax, 0.8, 1.2, 2.4, np.ones((3, 3)) * 0.0, GRAU, gitter=DUNKEL, lw=1.2)
    for i in range(3):
        for j in range(3):
            txt(ax, 0.8 + 0.4 + j * 0.8, 1.2 + 2.4 - 0.4 - i * 0.8, "a", fs=16, color=SG)
    txt(ax, 2.0, 4.5, "k×k-Block", fs=18, bold=True)
    pf(ax, 3.6, 2.4, 4.6, 2.4)
    box(ax, 6.2, 2.4, 2.8, 1.4, "perm(A)\nGurvits-\nSchätzer", "neu", fs=16)
    pf(ax, 7.7, 2.4, 8.6, 2.4)
    box(ax, 10.2, 2.4, 3.0, 1.4, "Merkmal\nGrad k", "aus", fs=18)
    txt(ax, 6.2, 0.8, "Polynommerkmale", fs=18, color=SG)


def z_p_unschaerfe(ax):
    xs = np.linspace(0, 1, 64)
    sp = np.zeros(64); sp[[5, 30]] = 1
    dense = np.abs(np.sin(2 * np.pi * 3 * xs)) * 0.6 + 0.2
    balken(ax, 0.5, 2.9, sp, 2.6, 1.5, ORANGE, mx=1.0)
    balken(ax, 0.5, 0.9, dense, 2.6, 1.3, GRAU, mx=1.0)
    txt(ax, 1.8, 4.7, "Ort: dünn", fs=17, bold=True); txt(ax, 1.8, 0.4, "Walsh: dicht", fs=17, color=SG)
    balken(ax, 4.6, 2.9, dense, 2.6, 1.5, GRAU, mx=1.0)
    balken(ax, 4.6, 0.9, sp, 2.6, 1.3, ORANGE, mx=1.0)
    txt(ax, 5.9, 4.7, "Ort: dicht", fs=17, color=SG); txt(ax, 5.9, 0.4, "Walsh: dünn", fs=17, bold=True)
    box(ax, 10.2, 2.7, 3.2, 1.6, "nie beides:\nBasis je Schicht\nwählen", "neu", fs=17)
    pf(ax, 7.9, 2.7, 8.5, 2.7)


def z_p_floquet(ax):
    box(ax, 1.9, 3.3, 2.4, 1.3, "Gewichte W\n(einmal)", "blau", fs=17)
    for k in range(4):
        x = 5.0 + k * 1.9
        box(ax, x, 3.3, 1.5, 1.3, f"D{k + 1}\n±1", "neu", fs=17)
        if k == 0:
            pf(ax, 3.1, 3.3, x - 0.8, 3.3)
        else:
            pf(ax, x - 1.15, 3.3, x - 0.8, 3.3)
    txt(ax, 8.2, 4.5, "Takt: wechselnde feste Diagonalen", fs=18, bold=True)
    box(ax, 6.0, 1.4, 11.0, 0.9, "T Lagen aus Bytes für eine Lage", "grau", fs=18)


def z_p_qdrift(ax):
    w = np.array([0.5, 2.2, 0.9, 3.0, 0.4, 1.6, 0.8])
    balken(ax, 0.5, 1.3, w, 5.0, 2.9, BLAU)
    txt(ax, 3.0, 4.7, "Normen der Köpfe", fs=18, bold=True)
    for i in (1, 3, 5):
        ax.add_patch(Circle((0.5 + (i + 0.5) * 5.0 / 7, 4.0), 0.0, fc=ORANGE))
    pf(ax, 6.7, 2.7, 7.5, 2.7)
    box(ax, 9.3, 2.7, 3.4, 1.6, "ziehen ~ Norm,\nStück rechnen,\nFaktor korrigiert", "neu", fs=16)
    txt(ax, 6.0, 0.6, "Fehler hängt von der Gesamtnorm ab, nicht von der Kopfzahl", fs=17, color=SG)
