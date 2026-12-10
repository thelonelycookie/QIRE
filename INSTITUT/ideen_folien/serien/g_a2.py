"""Grafiken Gruppe 2 (Erklärfolien): W24-W26, I-052/053/054/058, X01/X02, E3, K01-K13.
Hilfsfunktionen und Farben aus grafiken.py sind global verfügbar (box, pf, txt, kreuz, balken, fluss, ORANGE, BLAU, GRAU, ROT, SG ...)."""


def _s(ax, x, y, w, h, fc, ec=None, lw=1.5, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec or "none", lw=lw, zorder=z))


def _kurve(ax, xs, ys, farbe, lw=4, ls="-"):
    ax.plot(xs, ys, color=farbe, lw=lw, ls=ls, zorder=4)


def _mat(ax, x0, y0, vals, cs=0.95, fs=20, farbe="white", ec=None):
    """Kleine Zahlenmatrix, Ecke links unten (x0,y0)."""
    n, m = len(vals), len(vals[0])
    for i, zeile in enumerate(vals):
        for j, v in enumerate(zeile):
            _s(ax, x0 + j * cs, y0 + (n - 1 - i) * cs, cs, cs, farbe, ec or DUNKEL, lw=1.5)
            txt(ax, x0 + j * cs + cs / 2, y0 + (n - 1 - i) * cs + cs / 2, str(v), fs=fs)


def _stab(ax, x0, y0, werte, farben, breite, hmax, mx, bw=0.7, y_null=None):
    """Senkrechte Balken mit eigener Farbe je Balken (auch negativ)."""
    z = breite / len(werte)
    for i, (v, f) in enumerate(zip(werte, farben)):
        hh = v / mx * hmax
        _s(ax, x0 + i * z + z * (1 - bw) / 2, y0 if hh >= 0 else y0 + hh, z * bw, abs(hh), f)
    ax.plot([x0, x0 + breite], [y0, y0], color=DUNKEL, lw=1.5, zorder=3)
    return [x0 + i * z + z / 2 for i in range(len(werte))]


# ============================================================ W24
def z_a2_w24_regler(ax):
    anteile = [1.0, 0.67, 0.33, 0.0]
    namen = ["0", "0,33", "0,67", "1"]
    for k, a in enumerate(anteile):
        x = 0.7 + k * 2.9
        _s(ax, x, 1.5, 2.2, 2.4 * a, BLAU)
        _s(ax, x, 1.5 + 2.4 * a, 2.2, 2.4 * (1 - a), ORANGE)
        _s(ax, x, 1.5, 2.2, 2.4, "none", DUNKEL, lw=1.8, z=5)
        txt(ax, x + 1.1, 1.0, "λ = " + namen[k], fs=18)
    txt(ax, 6.0, 4.5, "dicht (blau) wird durch Struktur (orange) ersetzt", fs=18)
    txt(ax, 6.0, 0.35, "Training →", fs=18, color=SG)


def z_a2_w24_formel(ax):
    box(ax, 6.0, 4.0, 11.0, 1.1, "W = (1 − λ) · dicht + λ · Struktur", "grau", fs=21)
    zeit = np.linspace(0, 1, 100)
    _kurve(ax, 1.2 + 4.5 * zeit, 0.8 + 1.9 * np.clip((zeit - 0.15) / 0.6, 0, 1), ORANGE)
    ax.plot([1.2, 1.2, 5.7], [2.8, 0.8, 0.8], color=DUNKEL, lw=1.8)
    txt(ax, 3.4, 0.35, "Zeit", fs=18)
    txt(ax, 0.7, 1.8, "λ", fs=20, rot=90)
    txt(ax, 8.9, 2.5, "λ = 0: ganz dicht\nλ = 1: nur Struktur", fs=19, ha="center")
    txt(ax, 8.9, 1.2, "der Regler wird\nlangsam gedreht", fs=19, color=SG)


# ============================================================ W25
def z_a2_w25_leistung(ax):
    t = np.linspace(0, 1, 200)
    p = 1.2 + 1.7 * np.exp(-((t - 0.55) / 0.2) ** 8)
    ax.fill_between(0.9 + 10.2 * t, 1.2 + 0.6, 0.6 + p, color="#FFE0B5", zorder=1)
    _kurve(ax, 0.9 + 10.2 * t, 0.6 + p, ORANGE, lw=5)
    ax.plot([0.9, 11.1], [1.8, 1.8], color=SG, lw=2.5, ls="--", zorder=3)
    ax.plot([0.9, 0.9, 11.1], [4.6, 0.6, 0.6], color=DUNKEL, lw=1.8)
    txt(ax, 2.0, 1.25, "Leerlauf", fs=19, color=SG)
    txt(ax, 6.5, 3.0, "Fläche =\nJoule", fs=22, bold=True)
    txt(ax, 6.0, 0.2, "Zeit", fs=18)
    txt(ax, 0.5, 2.6, "mW", fs=18, rot=90)


def z_a2_w25_zugriff(ax):
    _stab(ax, 1.2, 0.9, [0.3, 1.4, 3.7], [BLAU, BLAU, ORANGE], 9.0, 3.6, 3.7, bw=0.55)
    for x, s in [(2.7, "Addition"), (6.0, "Multiplikation"), (9.3, "Speicher\nlesen")]:
        txt(ax, x, 0.4, s, fs=18)
    txt(ax, 6.0, 4.6, "Energie je Schritt (nicht maßstäblich)", fs=18, color=SG)


def z_a2_w25_ablauf(ax):
    fluss(ax, 3.2, [("Pi läuft\nleer", "grau"), ("Netz\nrechnet", "neu"), ("Messgerät\nliest mW", "ein"), ("Joule je\nBild", "aus")], h=1.6, fs=18)
    txt(ax, 6.0, 1.3, "(Leistung − Leerlauf) × Zeit ÷ Bilder", fs=19, bold=True)


# ============================================================ W26
def z_a2_w26_ens(ax):
    box(ax, 0.9, 2.5, 1.5, 1.2, "Bild", "ein", fs=19)
    for k, y in enumerate([4.0, 2.5, 1.0]):
        box(ax, 3.6, y, 2.0, 0.95, f"Mischung {k + 1}", "neu", fs=17)
        box(ax, 6.3, y, 1.7, 0.95, f"Kopf {k + 1}", "aus", fs=17)
        pf(ax, 1.65, 2.5, 2.6, y, lw=1.8)
        pf(ax, 4.6, y, 5.45, y, lw=1.8)
        pf(ax, 7.2, y, 8.5, 2.5, lw=1.8)
    box(ax, 9.3, 2.5, 1.5, 1.2, "Mittel", "grau", fs=19)
    pf(ax, 10.1, 2.5, 10.9, 2.5)
    txt(ax, 11.4, 2.5, "Ant-\nwort", fs=17)


def z_a2_w26_vergleich(ax):
    box(ax, 3.0, 3.8, 5.0, 1.3, "4 Köpfe zu\nje 1000 Parametern", "neu", fs=19)
    box(ax, 9.0, 3.8, 5.0 - 1.4, 1.3, "1 Kopf mit\n4000 Parametern", "blau", fs=19)
    txt(ax, 6.0, 2.5, "gleiche Gesamtzahl gelernter Parameter", fs=19, bold=True)
    txt(ax, 6.0, 1.3, "Beispielzahlen zum Rechnen, keine Messung", fs=17, color=SG)


# ============================================================ I-052
def z_a2_i052_ablauf(ax):
    fluss(ax, 3.3, [("Matrix\nW", "ein"), ("drehen\nH·D", "neu"), ("runden\n2 Bit", "aus"), ("ablegen", "grau")], h=1.6, fs=18)
    txt(ax, 6.0, 1.5, "beim Rechnen: zurückdrehen", fs=19, bold=True)
    txt(ax, 6.0, 0.7, "(schnell, nur Plus und Minus)", fs=17, color=SG)


def z_a2_i052_ausreisser(ax):
    for x0, w, c, nm in [(0.5, [0, 0, 0, 8], BLAU, "vorher"), (6.5, [4, -4, -4, 4], ORANGE, "gedreht")]:
        xs = _stab(ax, x0, 2.4, w, [c] * 4, 5.0, 1.7, 8, bw=0.6)
        for x, v in zip(xs, w):
            txt(ax, x, 2.4 + (0.3 if v >= 0 else -0.3) + (np.sign(v) * 1.7 * abs(v) / 8 if v else 0), str(v), fs=17)
        txt(ax, x0 + 2.5, 4.5, nm, fs=20, bold=True, color=c)
    txt(ax, 3.0, 0.5, "ein großer Wert\nfrisst die Stufen", fs=18, color=SG)
    txt(ax, 9.0, 0.5, "alle gleich groß:\nStufen passen", fs=18, color=SG)
    pf(ax, 5.7, 2.4, 6.3, 2.4)


def z_a2_i052_bits(ax):
    _stab(ax, 1.5, 0.9, [16, 4, 2], [BLAU, BLAU, ORANGE], 9.0, 3.4, 16, bw=0.5)
    for x, s in [(3.0, "fp16"), (6.0, "4 Bit"), (9.0, "2 Bit")]:
        txt(ax, x, 0.4, s, fs=19)
    txt(ax, 6.0, 4.7, "Bit je Gewicht", fs=19, color=SG)


# ============================================================ I-053
def z_a2_i053_plan(ax):
    for k, (nm, st, kd) in enumerate([("CIFAR-10", "gezeigt\n(I-044-v4)", "aus"), ("CIFAR-100", "offen", "grau"), ("SVHN", "offen", "grau")]):
        x = 2.0 + k * 4.0
        box(ax, x, 3.7, 3.2, 1.0, nm, "weiss", fs=20, bold=True)
        box(ax, x, 2.2, 3.2, 1.3, st, kd, fs=19)
    box(ax, 6.0, 0.8, 10.0, 0.9, "dazu: 96 statt 48 Epochen", "neu", fs=20)


def z_a2_i053_v4(ax):
    w = [-2.25, 0.98, 0.81, 0.96]
    xs = _stab(ax, 1.0, 2.9, w, [ROT if v < 0 else ORANGE for v in w], 8.6, 1.6, 2.5, bw=0.55)
    for x, v, e in zip(xs, w, [4, 12, 24, 48]):
        txt(ax, x, 0.95 if True else 0, f"{e}", fs=19)
        txt(ax, x, 2.9 + (v / 2.5 * 1.6) + (0.35 if v > 0 else -0.35), f"{v:+.2f}".replace(".", ","), fs=17)
    txt(ax, 5.3, 0.4, "Epochen", fs=18, color=SG)
    txt(ax, 6.0, 4.7, "Ks − Klin in pp (I-044-v4)", fs=19, bold=True)


# ============================================================ I-054
def z_a2_i054_kette(ax):
    box(ax, 1.8, 3.4, 2.4, 2.0, "große\nMatrix", "blau", fs=19)
    pf(ax, 3.2, 3.4, 4.2, 3.4)
    for k in range(4):
        box(ax, 5.2 + k * 1.7, 3.4, 1.1, 1.1, "", "neu")
        if k < 3:
            ax.plot([5.75 + k * 1.7 + 0.55, 5.2 + (k + 1) * 1.7 - 0.55], [3.4, 3.4], color=DUNKEL, lw=2.5, zorder=3)
    txt(ax, 8.0, 2.4, "Kette kleiner Tensoren", fs=19, bold=True)
    txt(ax, 6.0, 1.3, "Verbindungsdicke χ bestimmt die Qualität", fs=19, color=SG)


def z_a2_i054_zahl(ax):
    _s(ax, 1.5, 1.1, 3.0, 3.4, BLAU)
    _s(ax, 7.0, 1.1, 3.0, 0.1, ORANGE)
    txt(ax, 3.0, 0.5, "dicht", fs=19)
    txt(ax, 8.5, 0.5, "MPO", fs=19)
    txt(ax, 3.0, 2.8, "1 048 576", fs=19, color="white", bold=True)
    txt(ax, 8.5, 1.8, "16 384", fs=20, bold=True, color=ORANGE)
    txt(ax, 6.0, 4.7, "Beispiel 1024×1024, χ = 8", fs=18, color=SG)


# ============================================================ I-058
def z_a2_i058_vergleich(ax):
    sc = [2, 1, 0]
    soft = [0.665, 0.245, 0.090]
    born = [0.8, 0.2, 0.0]
    for x0, w, c, nm in [(0.4, soft, BLAU, "Softmax (exp)"), (6.4, born, ORANGE, "Born (Quadrat)")]:
        xs = _stab(ax, x0, 1.0, w, [c] * 3, 5.2, 3.0, 1.0, bw=0.6)
        for x, v, s in zip(xs, w, sc):
            txt(ax, x, 0.5, f"s = {s}", fs=17)
            txt(ax, x, 1.0 + 3.0 * v + 0.3, f"{v:.2f}".replace(".", ","), fs=17)
        txt(ax, x0 + 2.6, 4.75, nm, fs=19, bold=True, color=c)


def z_a2_i058_ablauf(ax):
    fluss(ax, 3.4, [("Frage ·\nSchlüssel", "ein"), ("Quadrat", "neu"), ("durch\nSumme", "grau"), ("Werte\nmischen", "aus")], h=1.6, fs=18)
    txt(ax, 6.0, 1.5, "statt exp: Wert²  (Wahrscheinlichkeit ~ |Amplitude|²)", fs=18, bold=True)


# ============================================================ X01
def z_a2_x01_zeiger(ax):
    cx, cy = 3.0, 2.6
    th = np.linspace(0, 2 * np.pi, 100)
    ax.plot(cx + 1.9 * np.cos(th), cy + 1.9 * np.sin(th), color=GRAU, lw=1.8)
    pf(ax, cx, cy, cx + 1.2, cy + 1.2, lw=3.5, farbe=ORANGE)
    pf(ax, cx, cy, cx + 1.9 * np.cos(0.8), cy + 1.9 * np.sin(0.8), lw=2.2, farbe=BLAU)
    txt(ax, cx, 0.5, "nur Winkel zählt", fs=19, color=BLAU)
    box(ax, 8.7, 3.8, 5.0 - 1.0, 1.0, "reell: Länge + Vorzeichen", "neu", fs=17)
    box(ax, 8.7, 2.3, 5.0 - 1.0, 1.0, "Phase: nur Winkel", "blau", fs=17)
    txt(ax, 8.7, 0.9, "Quadrieren (z²) fehlt dann", fs=18, color=ROT)


def z_a2_x01_vergleich(ax):
    _stab(ax, 1.5, 0.9, [95.83, 95.44], [ORANGE, BLAU], 7.0, 3.4, 96.0, bw=0.5)
    ax.plot([1.5, 1.5], [0.9, 4.4], color=DUNKEL, lw=1.8)
    txt(ax, 3.25, 4.55, "95,83 %", fs=19, bold=True)
    txt(ax, 6.75, 4.55, "95,44 %", fs=19, bold=True)
    txt(ax, 3.25, 0.4, "reell + z²", fs=19)
    txt(ax, 6.75, 0.4, "nur Phase", fs=19)
    txt(ax, 10.2, 2.7, "Achse\nab 0\n(Erkundung r3)", fs=16, color=SG)


# ============================================================ X02
def z_a2_x02_zwei(ax):
    box(ax, 1.5, 2.5, 2.0, 1.4, "Gewicht\nW", "blau", fs=19)
    txt(ax, 3.1, 2.5, "+", fs=28, bold=True)
    box(ax, 5.1, 3.8, 2.8, 1.0, "LoRA  B·A", "aus", fs=19)
    box(ax, 5.1, 1.2, 2.8, 1.0, "QIRE-Mischung", "neu", fs=19)
    pf(ax, 6.6, 3.3, 8.6, 2.7)
    pf(ax, 6.6, 1.7, 8.6, 2.3)
    box(ax, 10.0, 2.5, 3.0 - 1.0, 1.4, "gleiche Lücke\nzweimal\ngefüllt?", "weiss", fs=17)


def z_a2_x02_lora(ax):
    box(ax, 2.0, 2.5, 2.5, 2.5, "d × d\nW", "blau", fs=21)
    txt(ax, 4.2, 2.5, "≈", fs=26)
    box(ax, 5.2, 2.5, 0.9, 2.5, "B", "aus", fs=20)
    txt(ax, 6.25, 2.5, "·", fs=26)
    box(ax, 7.9, 2.5, 2.5, 0.9, "A", "aus", fs=20)
    txt(ax, 6.5, 0.9, "Rang r klein: nur 2·d·r Zahlen", fs=19, bold=True)


# ============================================================ E3
def z_a2_e3_stufen(ax):
    for y in [1.2, 2.4, 3.6, 4.8 - 0.0]:
        ax.plot([0.8, 11.2], [y, y], color=GRAU, lw=1.5, ls=":", zorder=1)
    t = np.linspace(0, 1, 100)
    _kurve(ax, 0.8 + 10 * t, 4.6 - 3.0 * t + 0.35 * np.sin(14 * t) * (1 - t), ORANGE, lw=4)
    txt(ax, 6.0, 0.4, "Zeit →", fs=18, color=SG)
    txt(ax, 1.6, 4.65, "frei", fs=18, ha="left")
    txt(ax, 10.6, 1.6, "rastet\nein", fs=18, ha="right")


def z_a2_e3_zeitplan(ax):
    t = np.linspace(0, 1, 100)
    ax.plot([0.9, 0.9, 11.1], [4.6, 0.9, 0.9], color=DUNKEL, lw=1.8)
    _kurve(ax, 0.9 + 10 * t, 0.9 + 3.4 * (1 / (1 + np.exp(-9 * (t - 0.6)))), ORANGE, lw=5)
    _kurve(ax, 0.9 + 10 * t, 0.9 + 3.4 * t, BLAU, lw=3, ls="--")
    _kurve(ax, 0.9 + 10 * np.array([0, 1, 1]), [0.9, 0.9, 4.3], GRAU, lw=3, ls=":")
    txt(ax, 3.5, 3.2, "weich, spät", fs=18, color=ORANGE, bold=True)
    txt(ax, 7.3, 1.7, "linear", fs=18, color=BLAU)
    txt(ax, 6.0, 0.4, "Zeit", fs=18)
    txt(ax, 0.45, 2.7, "Härte", fs=18, rot=90)


def z_a2_e3_beispiel(ax):
    txt(ax, 6.0, 4.6, "Gewicht w = 0,4  ·  Stufen −1, 0, 1", fs=19, bold=True)
    for k, (h, nm) in enumerate([(0.0, "weich"), (0.5, "halb"), (1.0, "hart")]):
        x = 2.0 + k * 4.0
        w = (1 - h) * 0.4 + h * 0.0
        box(ax, x, 3.0, 3.0, 1.0, f"{w:.2f}".replace(".", ","), "neu" if k == 1 else "weiss", fs=22)
        txt(ax, x, 2.1, nm, fs=19)
        if k < 2:
            pf(ax, x + 1.6, 3.0, x + 2.4, 3.0)
    txt(ax, 6.0, 0.9, "Mischung aus echtem Wert und Stufe", fs=19, color=SG)


# ============================================================ K01
def z_a2_k01_teilen(ax):
    box(ax, 2.0, 2.5, 2.6, 2.6, "eine\nMatrix W", "blau", fs=20)
    for k, y in enumerate([4.0, 2.5, 1.0]):
        box(ax, 7.0, y, 2.6, 0.95, f"Lage {k + 1}: Schlüssel {k + 1}", "neu", fs=15)
        pf(ax, 3.4, 2.5, 5.6, y, lw=2)
    txt(ax, 10.9, 2.5, "Vorzeichen\n± 1", fs=18, color=SG)


def z_a2_k01_zahlen(ax):
    _mat(ax, 0.5, 2.0, [[1, 2], [3, 4]], cs=1.1, fs=24, farbe="#D5E0EF")
    txt(ax, 3.1, 3.1, "mit", fs=19)
    box(ax, 4.6, 3.1, 1.6, 0.9, "± ± (Eingang)", "grau", fs=15)
    box(ax, 4.6, 1.9, 1.6, 0.9, "− + (Ausgang)", "grau", fs=15)
    pf(ax, 6.2, 2.5, 7.2, 2.5)
    _mat(ax, 7.4, 1.4, [[-1, 2], [3, -4]], cs=1.1, fs=24, farbe="#FFE0B5")
    txt(ax, 2.0, 0.9, "Wij · s_aus,i · s_ein,j", fs=18, color=SG)
    txt(ax, 9.6, 0.8, "gleiche Zahlen,\nanderes Vorzeichen", fs=17, color=SG)


# ============================================================ K02
def z_a2_k02_aufgaben(ax):
    box(ax, 6.0, 3.9, 4.0, 1.0, "ein Gewichtssatz", "blau", fs=20)
    for k, (nm, x) in enumerate([("Ziffern", 2.0), ("Kleidung", 6.0), ("Ziffern\nvertauscht", 10.0)]):
        pf(ax, 6.0, 3.4, x, 2.5, lw=2)
        box(ax, x, 1.9, 2.6, 1.0, f"Schlüssel {k + 1}", "neu", fs=17)
        txt(ax, x, 0.8, nm, fs=18)


def z_a2_k02_bytes(ax):
    for k in range(3):
        box(ax, 1.5 + k * 1.9, 3.6, 1.5, 1.2, "Modell", "blau", fs=15)
    txt(ax, 3.4, 2.5, "getrennt: 3 Teile", fs=18)
    box(ax, 9.0, 3.6, 1.5, 1.2, "Modell", "blau", fs=15)
    box(ax, 9.0, 1.7, 3.2, 0.8, "+ 3 Schlüssel: 0 Byte", "neu", fs=16)
    txt(ax, 9.0, 0.8, "geteilt: 1 Teil", fs=18)
    txt(ax, 6.2, 3.6, "→", fs=30)


# ============================================================ K03
def z_a2_k03_block(ax):
    box(ax, 1.8, 3.6, 2.6, 1.0, "8 Gewichte", "ein", fs=19)
    pf(ax, 3.1, 3.6, 4.5, 3.6)
    box(ax, 6.0, 3.6, 2.6, 1.0, "nächstes\nWort", "neu", fs=18)
    pf(ax, 7.3, 3.6, 8.7, 3.6)
    box(ax, 10.3, 3.6, 3.0 - 0.8, 1.0, "16 Bit", "aus", fs=19)
    txt(ax, 6.0, 2.0, "65 536 Wörter = 2^16", fs=20, bold=True)
    txt(ax, 6.0, 1.0, "16 Bit ÷ 8 Gewichte = 2 Bit je Gewicht", fs=19)


def z_a2_k03_gitter(ax):
    rng = np.random.default_rng(4)
    gx, gy = np.meshgrid(np.arange(1.2, 11.0, 1.7), np.arange(1.0, 4.6, 1.2))
    ax.scatter(gx + 0.85 * (np.arange(gx.shape[0])[:, None] % 2), gy, s=110, color=BLAU, zorder=3)
    px, py = 6.0, 2.6
    ax.scatter([px], [py], s=260, color=ORANGE, zorder=5)
    d = (gx + 0.85 * (np.arange(gx.shape[0])[:, None] % 2) - px) ** 2 + (gy - py) ** 2
    i = np.unravel_index(d.argmin(), d.shape)
    qx, qy = gx[i] + 0.85 * (i[0] % 2), gy[i]
    pf(ax, px, py, qx, qy, lw=3, farbe=ORANGE)
    txt(ax, 1.0, 4.75, "Gitterpunkte aus einer Formel", fs=17, ha="left", color=SG)


# ============================================================ K04
def z_a2_k04_seed(ax):
    box(ax, 1.4, 3.5, 1.8, 1.0, "Seed", "ein", fs=20)
    pf(ax, 2.35, 3.5, 3.5, 3.5)
    box(ax, 5.2, 3.5, 3.0, 1.3, "Matrix R\n(gewürfelt)", "grau", fs=18)
    pf(ax, 6.75, 3.5, 7.9, 3.5)
    box(ax, 10.0, 3.5, 3.0 - 0.6, 1.3, "nur Skalen s\nlernen", "neu", fs=17)
    txt(ax, 6.0, 1.6, "R kostet 0 Bytes", fs=22, bold=True)
    txt(ax, 6.0, 0.7, "es reicht, die Zahl zu speichern", fs=18, color=SG)


def z_a2_k04_breit(ax):
    box(ax, 3.0, 3.4, 3.8, 1.5, "dicht gelernt\nBreite 512", "blau", fs=19)
    box(ax, 9.0, 3.4, 4.0 - 0.8, 1.5, "Seed-Matrix\nBreite 1024", "neu", fs=19)
    txt(ax, 6.0, 3.4, "=", fs=30, bold=True)
    txt(ax, 6.0, 1.7, "gleiche Bytes, aber doppelte Breite", fs=20, bold=True)
    txt(ax, 6.0, 0.8, "Preis: doppelt so viele Rechenschritte", fs=19, color=ROT)


# ============================================================ K05
def z_a2_k05_wachstum(ax):
    t = np.linspace(0, 1, 50)
    ax.plot([0.9, 0.9, 11.2], [4.6, 0.9, 0.9], color=DUNKEL, lw=1.8)
    _kurve(ax, 0.9 + 10 * t, 0.9 + 3.6 * t, BLAU, lw=5)
    _kurve(ax, 0.9 + 10 * t, 0.9 + 3.6 * t / 8, ORANGE, lw=5)
    txt(ax, 6.0, 0.35, "gelesene Wörter (Text wird länger)", fs=18)
    txt(ax, 4.4, 3.6, "16 Bit je Wert", fs=19, color=BLAU, bold=True)
    txt(ax, 8.2, 1.55, "2 Bit je Wert", fs=19, color=ORANGE, bold=True)
    txt(ax, 0.45, 2.7, "Cache", fs=18, rot=90)


def z_a2_k05_vorzeichen(ax):
    w = [0.9, -0.3, 1.5, -1.1]
    xs = _stab(ax, 0.5, 3.0, w, [BLAU] * 4, 4.4, 1.4, 1.5, bw=0.55)
    pf(ax, 5.1, 3.0, 6.3, 3.0)
    mb = np.mean(np.abs(w))
    _stab(ax, 6.7, 3.0, [mb * np.sign(v) for v in w], [ORANGE] * 4, 4.4, 1.4, 1.5, bw=0.55)
    txt(ax, 2.7, 4.7, "Original", fs=19, bold=True)
    txt(ax, 8.9, 4.7, "1 Bit + 1 Betrag", fs=19, bold=True, color=ORANGE)
    txt(ax, 6.0, 0.8, "nur Vorzeichen · mittlerer Betrag", fs=19)
    txt(ax, 6.0, 0.25, "gespeichert: 1 Bit je Wert", fs=17, color=SG)


# ============================================================ K06
def z_a2_k06_haar(ax):
    box(ax, 6.0, 4.2, 3.6, 0.8, "8   6   2   4", "ein", fs=22)
    box(ax, 3.2, 2.7, 3.4, 0.8, "Mittel 7  3", "neu", fs=19)
    box(ax, 8.8, 2.7, 3.4, 0.8, "Diff. 1  −1", "grau", fs=19)
    pf(ax, 5.4, 3.8, 3.9, 3.15, lw=1.8); pf(ax, 6.6, 3.8, 8.1, 3.15, lw=1.8)
    box(ax, 2.0, 1.2, 2.4, 0.8, "Mittel 5", "neu", fs=19)
    box(ax, 4.9, 1.2, 2.4, 0.8, "Diff. 2", "grau", fs=19)
    pf(ax, 3.2, 2.3, 2.6, 1.65, lw=1.8); pf(ax, 3.7, 2.3, 4.4, 1.65, lw=1.8)
    txt(ax, 9.6, 1.2, "grob → fein", fs=19, color=SG)


def z_a2_k06_bits(ax):
    xs = _stab(ax, 1.0, 0.9, [4, 3, 2, 1], [ORANGE, ORANGE, BLAU, BLAU], 8.0, 3.4, 4, bw=0.55)
    for x, s in zip(xs, ["grob", "", "", "fein"]):
        txt(ax, x, 0.4, s, fs=18)
    txt(ax, 10.2, 2.7, "Bits je\nStufe", fs=19, color=SG)
    txt(ax, 5.0, 4.7, "Gesamtsumme der Bits bleibt gleich", fs=18, bold=True)


# ============================================================ K07
def z_a2_k07_speicher(ax):
    teile = [("Gewichte", BLAU), ("Gradient", BLAU), ("m", ORANGE), ("v", ORANGE)]
    for k, (nm, c) in enumerate(teile):
        _s(ax, 1.0 + k * 2.6, 1.2, 2.0, 2.8, c)
        txt(ax, 2.0 + k * 2.6, 2.6, nm, fs=20, color="white", bold=True)
    txt(ax, 6.0, 4.5, "Speicher beim Training mit Adam", fs=19, bold=True)
    txt(ax, 8.4, 0.6, "diese beiden werden klein gespeichert", fs=17, color=ORANGE)


def z_a2_k07_runden(ax):
    box(ax, 1.4, 3.6, 2.2, 1.0, "m, v\n(Block)", "ein", fs=17)
    box(ax, 4.4, 3.6, 2.2, 1.0, "drehen", "neu", fs=19)
    box(ax, 7.4, 3.6, 2.2, 1.0, "4 Bit", "aus", fs=19)
    box(ax, 10.2, 3.6, 2.0, 1.0, "+ Skala", "grau", fs=18)
    for a, b in [(2.55, 3.3), (5.55, 6.3), (8.55, 9.2)]:
        pf(ax, a, 3.6, b, 3.6)
    txt(ax, 6.0, 1.8, "Block aus 64 Zahlen = 1 Skala + 64 mal 4 Bit", fs=19, bold=True)
    txt(ax, 6.0, 0.9, "statt 64 mal 32 Bit", fs=19, color=SG)


# ============================================================ K08
def z_a2_k08_ablauf(ax):
    fluss(ax, 3.4, [("Gradient\nG", "ein"), ("drehen\nL·G·R", "neu"), ("Adam\nrechnet", "aus"), ("zurück-\ndrehen", "grau")], h=1.6, fs=18)
    txt(ax, 6.0, 1.4, "Gewichte selbst bleiben unverdreht", fs=19, bold=True)


def z_a2_k08_ellipse(ax):
    th = np.linspace(0, 2 * np.pi, 100)
    for cx, wi, nm in [(3.0, 0.7, "Achsen passen schlecht"), (9.0, 0.0, "nach Drehen passend")]:
        a, b = 2.0, 0.7
        x, y = a * np.cos(th), b * np.sin(th)
        ang = 0.8 if wi else 0.0
        xr = x * np.cos(ang) - y * np.sin(ang); yr = x * np.sin(ang) + y * np.cos(ang)
        _kurve(ax, cx + xr, 2.8 + yr, ORANGE if not wi else BLAU, lw=4)
        ax.plot([cx - 2.4, cx + 2.4], [2.8, 2.8], color=DUNKEL, lw=1.5)
        ax.plot([cx, cx], [1.0, 4.6], color=DUNKEL, lw=1.5)
        txt(ax, cx, 0.5, nm, fs=17)
    txt(ax, 6.0, 4.7, "", fs=10)


# ============================================================ K09
def z_a2_k09_norm(ax):
    a = np.array([9.0, 1.0, 1.0, 1.0])
    b = a / a.sum()
    for x0, w, c, nm, mx in [(0.5, a, BLAU, "z²", 9.0), (6.5, b, ORANGE, "z² ÷ Summe", 0.75)]:
        xs = _stab(ax, x0, 1.0, w, [c] * 4, 5.0, 3.0, mx, bw=0.6)
        txt(ax, x0 + 2.5, 4.7, nm, fs=20, bold=True, color=c)
        for x, v in zip(xs, w):
            txt(ax, x, 1.0 + 3.0 * v / mx + 0.3, f"{v:.2f}".replace(".", ",") if v < 1 else str(int(v)), fs=17)
    pf(ax, 5.7, 2.5, 6.3, 2.5)
    txt(ax, 8.9, 0.45, "Summe = 1", fs=18, color=SG)


def z_a2_k09_ablauf(ax):
    fluss(ax, 3.4, [("Zwischen-\nwerte z", "ein"), ("quadrieren", "neu"), ("durch\nSumme", "aus"), ("weiter", "grau")], h=1.6, fs=17)
    txt(ax, 6.0, 1.5, "wie Wahrscheinlichkeiten: p = z² / Σ z²", fs=19, bold=True)


# ============================================================ K10
def z_a2_k10_wuerfeln(ax):
    a = np.array([5.0, 3.0, 1.0, 1.0, 0.5, 0.5])
    xs = _stab(ax, 0.8, 1.2, a, [ORANGE if v >= 3 else BLAU for v in a], 6.0, 2.8, 5, bw=0.6)
    for k, x in enumerate(xs):
        txt(ax, x, 0.7, str(k + 1), fs=17)
    txt(ax, 3.8, 4.7, "Spalten-Stärke", fs=19, bold=True)
    box(ax, 9.4, 3.7, 3.0, 1.2, "würfeln:\nstark = oft", "neu", fs=18)
    box(ax, 9.4, 1.8, 3.0, 1.2, "nur 3 von 6\nSpalten rechnen", "aus", fs=17)
    pf(ax, 9.4, 3.05, 9.4, 2.45, lw=2)


def z_a2_k10_gewicht(ax):
    box(ax, 3.0, 3.6, 4.4, 1.2, "oft gezogen\nGewicht klein", "blau", fs=18)
    box(ax, 9.0, 3.6, 4.0 - 0.5, 1.2, "selten gezogen\nGewicht groß", "neu", fs=17)
    txt(ax, 6.0, 1.9, "Gewicht = 1 ÷ (S · p)", fs=22, bold=True)
    txt(ax, 6.0, 0.9, "damit stimmt der Mittelwert (erwartungstreu)", fs=18, color=SG)


# ============================================================ K11
def z_a2_k11_fliege(ax):
    for x, w, h, nm, kd in [(1.5, 1.3, 1.4, "wenige\nSignale", "ein"), (6.0, 3.6, 3.0, "sehr viele\nMerkmale", "grau"), (10.4, 1.7, 1.3, "wenige\nstärkste", "neu")]:
        box(ax, x, 2.8, w, h, nm, kd, fs=16)
    pf(ax, 2.3, 2.8, 4.1, 2.8, lw=2.5); pf(ax, 7.9, 2.8, 9.5, 2.8, lw=2.5)
    txt(ax, 3.2, 3.55, "auffächern", fs=16, color=SG)
    txt(ax, 8.7, 3.55, "stärkste", fs=16, color=SG)
    txt(ax, 6.0, 0.9, "256 → 8192 → 64", fs=22, bold=True)


def z_a2_k11_wta(ax):
    rng = np.random.default_rng(3)
    v = np.abs(rng.standard_normal(14)); v[[2, 6, 10]] += 1.8
    top = v >= np.sort(v)[-3]
    _stab(ax, 0.7, 1.0, v, [ORANGE if t else GRAU for t in top], 10.6, 3.3, v.max(), bw=0.6)
    txt(ax, 6.0, 4.75, "nur die stärksten (orange) werden weitergegeben", fs=18, bold=True)
    txt(ax, 6.0, 0.4, "Rest = 0", fs=18, color=SG)


# ============================================================ K12
def z_a2_k12_baum(ax):
    ax.scatter([6.0], [4.4], s=200, color=DUNKEL, zorder=5)
    xs2 = [3.5, 8.5]
    for x in xs2:
        ax.plot([6.0, x], [4.4, 3.2], color=DUNKEL, lw=2.5); ax.scatter([x], [3.2], s=200, color=ORANGE, zorder=5)
    xs3 = [2.2, 4.8, 7.2, 9.8]
    for i, x in enumerate(xs3):
        p = xs2[i // 2]
        ax.plot([p, x], [3.2, 2.0], color=DUNKEL, lw=2.5); ax.scatter([x], [2.0], s=200, color=BLAU, zorder=5)
    txt(ax, 6.0, 0.9, "Ja/Nein, Ja/Nein, … (8 Fragen)", fs=20, bold=True)
    txt(ax, 6.0, 0.3, "statt 1 aus 256 auf einmal", fs=18, color=SG)
    txt(ax, 2.0, 4.4, "0 / 1", fs=18, ha="left")


def z_a2_k12_code(ax):
    H = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    _mat(ax, 0.8, 1.6, [[("+" if v > 0 else "−") for v in z] for z in H], cs=0.95, fs=24, farbe="#D5E0EF")
    txt(ax, 2.7, 0.9, "4 Codewörter", fs=18)
    box(ax, 8.2, 3.6, 5.0 - 0.8, 1.2, "je zwei Wörter:\nhalb verschieden", "neu", fs=17)
    box(ax, 8.2, 1.9, 5.0 - 0.8, 1.2, "Fehler in einem\nBit schadet kaum", "aus", fs=17)


# ============================================================ K13
def z_a2_k13_treppe(ax):
    ax.plot([0.9, 0.9, 11.2], [4.6, 0.9, 0.9], color=DUNKEL, lw=1.8)
    _kurve(ax, [0.9, 4.2, 4.2, 7.6, 7.6, 11.1], [1.5, 1.5, 2.6, 2.6, 4.0, 4.0], ORANGE, lw=5)
    ax.plot([0.9, 11.1], [2.6, 2.6], color=BLAU, lw=3, ls="--")
    txt(ax, 2.5, 1.2, "kurz", fs=18); txt(ax, 5.9, 2.2, "mittel", fs=18); txt(ax, 9.3, 3.6, "lang", fs=18)
    txt(ax, 10.6, 2.2, "fest", fs=18, color=BLAU)
    txt(ax, 6.0, 0.35, "Training →", fs=18, color=SG)
    txt(ax, 0.45, 2.7, "Textlänge", fs=17, rot=90)


def z_a2_k13_kosten(ax):
    t = np.linspace(0.05, 1, 60)
    ax.plot([0.9, 0.9, 11.2], [4.6, 0.9, 0.9], color=DUNKEL, lw=1.8)
    _kurve(ax, 0.9 + 10 * t, 0.9 + 0.5 + 3.0 * t ** 1.6, ORANGE, lw=5)
    txt(ax, 6.0, 0.35, "Textlänge", fs=18)
    txt(ax, 0.45, 2.7, "Kosten je Schritt", fs=16, rot=90)
    txt(ax, 4.2, 3.6, "kurz = billig", fs=19, color=ORANGE, bold=True)
    txt(ax, 8.6, 2.2, "Rechnung ~ Länge ...", fs=17, color=SG)
