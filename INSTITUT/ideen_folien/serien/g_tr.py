"""Grafiken Serie TR (Training, 10.12.). Hilfsfunktionen aus grafiken.py stehen global bereit."""


def z_tr_gradkomp(ax):
    fluss(ax, 3.4, [("Gradient g", "blau"), ("H·D\ndrehen", "neu"), ("ziehen\np ~ g²", "neu"), ("wenige\nWerte", "aus")], h=1.4)
    txt(ax, 6.0, 1.5, "Gewicht 1/p macht es erwartungstreu", bold=True)
    txt(ax, 6.0, 0.7, "Drehen glättet Ausreißer, Varianz sinkt", color=SG)
    balken(ax, 0.6, 4.5, [0.1, 0.1, 3, 0.1, 0.1, 0.1, 0.1, 0.1], 2.4, 0.01, GRAU)


def z_tr_beispiele(ax):
    n = 12
    w = np.abs(RNG.standard_normal(n)) ** 2.2 + 0.1
    txt(ax, 3.0, 4.6, "Beispiele i, Länge ‖g_i‖", bold=True)
    balken(ax, 0.5, 1.5, w, 5.0, 2.6, BLAU, bw=0.8)
    p = w ** 2 / (w ** 2).sum()
    txt(ax, 9.3, 4.6, "Ziehchance p_i ~ ‖g_i‖²", bold=True)
    balken(ax, 7.0, 1.5, p, 4.6, 2.6, ORANGE, bw=0.8)
    pf(ax, 6.6, 2.8, 6.95, 2.8)
    txt(ax, 6.0, 0.8, "Gewicht 1/(N·p_i): im Mittel unverändert", color=SG, fs=18)


def z_tr_skizze(ax):
    box(ax, 1.5, 3.2, 2.2, 1.6, "Moment m\n(n Zahlen)", "blau")
    pf(ax, 2.7, 3.2, 4.0, 3.2)
    box(ax, 5.4, 3.2, 2.3, 1.6, "H·D, dann\nk Zeilen", "neu")
    pf(ax, 6.65, 3.2, 7.9, 3.2)
    box(ax, 9.3, 3.2, 2.6, 1.6, "Skizze\n(k << n)", "aus")
    txt(ax, 6.0, 1.3, "feste Größe, keine Bit-Rundung", bold=True)
    txt(ax, 6.0, 0.55, "Rückgewinnung: Hᵀ, Rest ist Rauschen", color=SG, fs=18)


def z_tr_diagonale(ax):
    BI.raster(ax, 0.6, 0.9, 3.0, (BI.hadamard(8) > 0).astype(float), GRAU, gitter=GRAU, lw=0.6)
    txt(ax, 2.1, 4.4, "H fest", bold=True)
    txt(ax, 4.2, 2.4, "·", fs=40)
    d = np.eye(8)
    BI.raster(ax, 4.8, 0.9, 3.0, d, ORANGE, gitter=GRAU, lw=0.6)
    txt(ax, 6.3, 4.4, "D lernbar", bold=True, color=ORANGE)
    box(ax, 10.2, 3.2, 3.2, 1.3, "n statt n²\nZahlen", "neu")
    box(ax, 10.2, 1.4, 3.2, 1.0, "Zustand klein", "aus", fs=19)


def z_tr_tiefe(ax):
    for i in range(3):
        box(ax, 1.4 + i * 1.5, 3.2, 1.2, 1.2, "L", "neu", fs=22)
    box(ax, 6.0, 3.2, 1.4, 1.4, "neu\nε=0", "grau", fs=19)
    box(ax, 7.6, 3.2, 1.2, 1.2, "L", "neu", fs=22)
    pf(ax, 6.0, 2.3, 6.0, 1.6, farbe=ORANGE)
    txt(ax, 6.0, 1.2, "Identität exp(εH) mit ε=0", bold=True)
    box(ax, 10.6, 3.2, 2.4, 1.4, "gleiche\nFunktion", "aus", fs=19)
    pf(ax, 8.3, 3.2, 9.4, 3.2)
    txt(ax, 3.2, 4.5, "flach beginnen", color=SG)
    txt(ax, 3.2, 1.2, "danach in die Mitte einfügen", color=SG, fs=18)


def z_tr_spektrum_curr(ax):
    ax.plot([1.0, 1.0, 11.0], [4.6, 0.9, 0.9], color=DUNKEL, lw=2)
    txt(ax, 6.0, 0.35, "Training", color=SG)
    txt(ax, 0.45, 2.7, "Bandbreite", rot=90, fs=18)
    ax.step([1, 3.5, 6.5, 9, 11], [1.3, 2.0, 2.9, 3.8, 3.8], where="post", color=ORANGE, lw=5)
    txt(ax, 3.0, 3.9, "erst niedrige Sequenzen,", color=ORANGE, bold=True, fs=19)
    txt(ax, 3.0, 3.4, "dann höhere Walsh-Anteile", color=ORANGE, bold=True, fs=19)
    txt(ax, 9.0, 1.5, "wie das Netz von selbst lernt", color=SG, fs=18)


def z_tr_vorwaerts(ax):
    box(ax, 1.6, 3.2, 2.3, 1.4, "Richtung v\n(Hadamard-Zeile)", "neu", fs=17)
    pf(ax, 2.8, 3.2, 3.9, 3.2)
    box(ax, 5.5, 3.2, 2.8, 1.4, "1 Durchlauf\nmit Tangente", "blau", fs=19)
    pf(ax, 6.9, 3.2, 8.0, 3.2)
    box(ax, 9.6, 3.2, 3.0, 1.4, "∇L·v\n(eine Zahl)", "aus")
    txt(ax, 6.0, 1.5, "Update: (∇L·v)·v, kein Rückwärtslauf", bold=True)
    txt(ax, 6.0, 0.7, "orthogonale Richtungen: weniger Streuung", color=SG, fs=18)


def z_tr_forward_forward(ax):
    xs = [1.5, 4.5, 7.5]
    for i, x in enumerate(xs):
        box(ax, x, 3.3, 2.0, 1.2, f"Lage {i + 1}", "neu")
        box(ax, x, 1.5, 2.2, 0.9, "Güte Σz²", "aus", fs=18)
        pf(ax, x, 2.7, x, 1.95, farbe=ORANGE)
        if i: pf(ax, xs[i - 1] + 1.0, 3.3, x - 1.0, 3.3)
    box(ax, 10.6, 3.3, 2.3, 1.2, "kein Rück-\nwärtslauf", "grau", fs=18)
    txt(ax, 6.0, 0.5, "echt hoch, falsch niedrig; je Lage lokal", color=SG, fs=18)


def z_tr_projektion(ax):
    box(ax, 1.5, 3.2, 2.0, 1.6, "Gradient\nG (m×n)", "blau")
    pf(ax, 2.5, 3.2, 3.5, 3.2)
    box(ax, 5.0, 3.2, 2.4, 1.6, "feste Hadamard-\nZeilen", "neu", fs=18)
    pf(ax, 6.2, 3.2, 7.2, 3.2)
    box(ax, 8.6, 3.2, 2.2, 1.6, "klein\nr×n", "aus")
    box(ax, 11.4, 3.2, 1.2, 1.2, "Adam", "grau", fs=17)
    pf(ax, 9.7, 3.2, 10.8, 3.2)
    txt(ax, 6.0, 1.4, "kein SVD, Projektor passt in einen Seed", bold=True)
    txt(ax, 6.0, 0.65, "Zustand r×n statt m×n", color=SG, fs=18)


def z_tr_praezision(ax):
    z = np.concatenate([RNG.standard_normal(11) * 0.4, [4.0]])
    txt(ax, 2.2, 4.6, "mit Ausreißer", bold=True)
    balken(ax, 0.4, 2.4, z, 3.6, 1.8, BLAU, mx=4.0)
    pf(ax, 4.3, 2.4, 5.4, 2.4)
    box(ax, 6.2, 2.4, 1.4, 1.2, "H·D", "neu")
    pf(ax, 6.9, 2.4, 7.5, 2.4)
    z2 = BI.hadamard(12)[:, :12] if False else RNG.standard_normal(12) * 0.8
    txt(ax, 9.7, 4.6, "flach", bold=True)
    balken(ax, 7.9, 2.4, z2, 3.6, 1.8, ORANGE, mx=4.0)
    txt(ax, 6.0, 0.6, "danach 4-8 Bit auch im Training", bold=True)


def z_tr_umkehr_bit(ax):
    fluss(ax, 3.5, [("x", "ein"), ("H·D", "neu"), ("z²", "neu"), ("y", "aus")], h=1.3)
    box(ax, 7.5, 1.5, 3.4, 0.9, "nur Vorzeichen", "neu", fs=19)
    pf(ax, 6.75, 2.85, 7.1, 1.95, farbe=ORANGE)
    txt(ax, 2.7, 1.5, "1 Bit pro Wert", bold=True)
    txt(ax, 2.7, 0.8, "statt 16 Bit Aktivierung", color=SG, fs=18)
    txt(ax, 10.2, 0.8, "z = ±√y, H rückwärts", color=SG, fs=18)


def z_tr_stoppen(ax):
    t = np.linspace(0, 1, 40)
    ax.plot([1.0, 1.0, 11.0], [4.6, 0.9, 0.9], color=DUNKEL, lw=2)
    kurve = 1.0 + 3.0 * np.exp(-4 * t)
    ax.plot(1.0 + 10 * t, 0.9 + (kurve - 1.0) * 0.6, color=BLAU, lw=3)
    ax.plot([7.3, 7.3], [0.9, 4.5], color=ORANGE, lw=3)
    txt(ax, 7.3, 4.75, "Spektrum stabil → Stopp", color=ORANGE, bold=True, fs=19, ha="center")
    txt(ax, 3.6, 3.9, "Verlust flach,\nSpektrum ruhig", color=SG, fs=18)
    txt(ax, 6.0, 0.35, "Training", color=SG)


def z_tr_kernmenge(ax):
    pts = RNG.random((40, 2)) * [4.6, 3.4] + [0.6, 0.9]
    ax.scatter(pts[:, 0], pts[:, 1], s=60, color=GRAU, zorder=3)
    sel = pts[::7]
    ax.scatter(sel[:, 0], sel[:, 1], s=140, color=ORANGE, zorder=4)
    txt(ax, 2.9, 4.6, "alle Beispiele", bold=True)
    pf(ax, 5.6, 2.6, 6.8, 2.6)
    box(ax, 8.9, 3.4, 4.0, 1.2, "Skizze der Gradienten", "neu", fs=18)
    box(ax, 8.9, 1.6, 4.0, 1.2, "Teilmenge, die\nSumme trifft", "aus", fs=18)
    pf(ax, 8.9, 2.8, 8.9, 2.2)


def z_tr_token(ax):
    for i in range(10):
        a = [0.1, 0.9, 0.2, 0.15, 0.8, 0.1, 0.7, 0.1, 0.12, 0.6][i]
        ax.add_patch(Rectangle((0.6 + i * 0.55, 3.2), 0.5, 0.9, fc=ORANGE if a > 0.5 else "white", ec=DUNKEL, lw=1.5, zorder=2))
    txt(ax, 3.4, 4.6, "Token nach Länge z²", bold=True)
    pf(ax, 6.5, 3.65, 7.5, 3.65)
    box(ax, 9.4, 3.65, 3.4, 1.2, "nur gezogene\ndurch mittlere Lagen", "neu", fs=17)
    txt(ax, 6.0, 1.9, "mittlere Lagen rechnen mit ~40 % der Token", bold=True, fs=19)
    txt(ax, 6.0, 1.1, "Rest läuft über die Abkürzung", color=SG, fs=18)


def z_tr_isometrie(ax):
    ax.add_patch(Circle((2.5, 2.5), 1.5, fc="white", ec=GRAU, lw=2))
    pf(ax, 2.5, 2.5, 4.0, 2.5, farbe=ORANGE)
    pf(ax, 2.5, 2.5, 2.5, 4.0, farbe=BLAU)
    pf(ax, 5.0, 2.5, 6.2, 2.5)
    box(ax, 7.3, 2.5, 1.8, 1.3, "H·D", "neu")
    pf(ax, 8.2, 2.5, 9.2, 2.5)
    box(ax, 10.6, 2.5, 2.6, 1.6, "Länge bleibt:\nkein Warmup?", "aus", fs=18)
    txt(ax, 2.5, 0.5, "‖Hx‖ = ‖x‖", color=SG)


def z_tr_einfrieren(ax):
    for i in range(4):
        box(ax, 1.4 + i * 2.5, 3.2, 2.0, 1.2, f"Lage {i + 1}", "grau" if i < 2 else "neu")
        if i: pf(ax, 1.4 + (i - 1) * 2.5 + 1.0, 3.2, 1.4 + i * 2.5 - 1.0, 3.2)
    txt(ax, 2.65, 2.2, "eingefroren", color=SG, bold=True)
    txt(ax, 7.65, 2.2, "lernt noch", color=ORANGE, bold=True)
    txt(ax, 6.0, 1.0, "Rückwärtslauf endet an der ersten aktiven Lage", fs=19)


def z_tr_rueck_sampling(ax):
    box(ax, 1.6, 3.3, 2.4, 1.4, "Fehler δ\n(m×k)", "blau")
    txt(ax, 3.5, 3.3, "×", fs=34)
    box(ax, 5.4, 3.3, 2.4, 1.4, "Wᵀ\n(k×n)", "blau")
    pf(ax, 6.8, 3.3, 7.8, 3.3)
    box(ax, 9.7, 3.3, 3.6, 1.4, "nur s Spalten,\np ~ ‖δ_j‖·‖W_j‖", "neu", fs=17)
    txt(ax, 6.0, 1.4, "Rückwärts-Matmul gezogen, erwartungstreu", bold=True)
    txt(ax, 6.0, 0.65, "Vorwärts bleibt exakt", color=SG, fs=18)


def z_tr_sam(ax):
    x = np.linspace(0.8, 11.2, 100)
    y = 1.2 + 2.6 * np.exp(-((x - 4) ** 2) / 1.2) * -1 + 3.0
    ax.plot(x, y - 1.8 + 0.6 * np.sin(x * 2) * 0, color=BLAU, lw=3)
    ax.plot([6.3, 6.3], [0.9, 1.8], color=DUNKEL, lw=1)
    txt(ax, 6.0, 4.6, "Flaches Minimum bevorzugen", bold=True)
    box(ax, 2.2, 1.4, 3.6, 1.0, "1 Zufallsschritt", "neu", fs=18)
    box(ax, 9.6, 1.4, 3.6, 1.0, "statt 2. Backprop", "blau", fs=18)
    pf(ax, 4.1, 1.4, 7.8, 1.4)
