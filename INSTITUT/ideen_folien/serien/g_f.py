"""Grafiken Serie F (Framework & Theorie, 10.12.). Hilfsfunktionen aus grafiken.py sind global verfügbar."""


def _achsen(ax, x0, y0, w, h, xl="", yl="", fs=16):
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color=DUNKEL, lw=1.8, zorder=3)
    if xl: txt(ax, x0 + w / 2, y0 - 0.45, xl, fs=fs)
    if yl: txt(ax, x0 - 0.35, y0 + h / 2, yl, fs=fs, rot=90)


def _kv(ax, x0, y0, w, h, f, farbe, lw=3.5, n=50, ls="-"):
    """Kurve f(t), t in 0..1 -> Werte 0..1 im Rahmen."""
    t = np.linspace(0, 1, n)
    ax.plot(x0 + t * w, y0 + np.clip(f(t), 0, 1) * h, color=farbe, lw=lw, ls=ls, zorder=4)


# ---------------------------------------------------------------- Theorie
def z_f_lagen(ax):
    _achsen(ax, 1.3, 1.2, 5.0, 3.0, "Zahl der Lagen k", "Fehler")
    _kv(ax, 1.3, 1.2, 5.0, 3.0, lambda t: 0.95 * np.exp(-4.5 * t) + 0.04, ORANGE)
    _kv(ax, 1.3, 1.2, 5.0, 3.0, lambda t: 0 * t + 0.04, BLAU, ls="--")
    txt(ax, 5.2, 3.2, "QIRE-Stapel", color=ORANGE, bold=True, fs=17)
    txt(ax, 5.2, 1.75, "dicht (n² Zahlen)", color=BLAU, fs=17)
    box(ax, 9.3, 3.7, 4.4 - 0.6, 1.1, "je Lage nur\nn Zahlen", "neu", fs=17)
    box(ax, 9.3, 2.3, 3.8, 1.1, "gesucht: k(Fehler, n)", "aus", fs=18)
    box(ax, 9.3, 0.9, 3.8, 0.9, "Fastfood, ACDC bekannt", "blau", fs=15)


def z_f_kern(ax):
    box(ax, 1.5, 3.5, 2.2, 1.2, "Eingabe\nx, y", "ein", fs=18)
    box(ax, 4.6, 3.5, 2.2, 1.2, "Mischen\n+ z²", "neu", fs=18)
    box(ax, 7.7, 3.5, 2.4, 1.2, "Merkmale\nφ(x)", "aus", fs=18)
    pf(ax, 2.7, 3.5, 3.5, 3.5); pf(ax, 5.7, 3.5, 6.5, 3.5)
    box(ax, 10.9, 3.5, 2.0, 1.2, "φ(x)·φ(y)", "grau", fs=18)
    pf(ax, 8.95, 3.5, 9.9, 3.5)
    txt(ax, 6.0, 2.1, "k(x,y) = (x·y)²  (Grad-2-Kern)", bold=True, fs=21)
    box(ax, 6.0, 0.8, 10.0, 0.9, "Kernel-Ridge-Theorie gilt dann sofort (Rahimi–Recht 2007)", "blau", fs=16)


def z_f_varianz(ax):
    _achsen(ax, 1.3, 1.2, 5.2, 3.0, "Stichproben s", "Fehler")
    _kv(ax, 1.3, 1.2, 5.2, 3.0, lambda t: 0.9 / np.sqrt(1 + 9 * t), ORANGE)
    _kv(ax, 1.3, 1.2, 5.2, 3.0, lambda t: 1.0 / np.sqrt(1 + 9 * t), SG, ls="--", lw=2.5)
    txt(ax, 5.2, 3.9, "Schranke ~ 1/√s", color=SG, fs=17)
    txt(ax, 5.6, 2.1, "gemessen", color=ORANGE, fs=17, bold=True)
    box(ax, 9.6, 3.6, 4.0 - 0.8, 1.2, "p ~ z²\nziehen", "neu", fs=19)
    box(ax, 9.6, 2.0, 3.2, 1.1, "Vormischung:\nflaches Spektrum", "aus", fs=16)
    box(ax, 9.6, 0.7, 3.2, 0.8, "Kontrolle: gleichverteilt", "blau", fs=14)


def z_f_bits(ax):
    _achsen(ax, 1.3, 1.2, 5.2, 3.0, "Bits R je Zahl", "Fehler D")
    _kv(ax, 1.3, 1.2, 5.2, 3.0, lambda t: np.exp(-3.2 * t) * 0.95, SG, ls="--", lw=2.5)
    _kv(ax, 1.3, 1.2, 5.2, 3.0, lambda t: np.exp(-3.0 * t) * 1.0 + 0.0, ORANGE)
    _kv(ax, 1.3, 1.2, 5.2, 3.0, lambda t: np.exp(-1.6 * t) * 1.0, BLAU)
    txt(ax, 5.3, 3.8, "Grenze D~2^(−2R)", color=SG, fs=16)
    txt(ax, 5.4, 2.55, "gedreht", color=ORANGE, bold=True, fs=16)
    txt(ax, 5.4, 1.75, "ohne Drehung", color=BLAU, fs=16)
    box(ax, 9.7, 3.6, 3.4, 1.2, "Gewichte nach\nDrehung: Gauß", "ein", fs=17)
    box(ax, 9.7, 2.0, 3.4, 1.1, "Shannon-Grenze", "aus", fs=18)
    box(ax, 9.7, 0.7, 3.4, 0.8, "Abstand je Bitzahl", "blau", fs=15)


def z_f_skalierung(ax):
    _achsen(ax, 1.3, 1.2, 6.0, 3.2, "Parameter (log)", "Verlust (log)")
    _kv(ax, 1.3, 1.2, 6.0, 3.2, lambda t: 0.9 - 0.65 * t, BLAU)
    ax.plot([1.3 + 6.0 * x for x in (0.1, 0.3, 0.55, 0.85)], [1.2 + 3.2 * y for y in (0.78, 0.66, 0.58, 0.40)], "o", color=ORANGE, ms=11, zorder=5)
    _kv(ax, 1.3, 1.2, 6.0, 3.2, lambda t: 0.84 - 0.55 * t + 0.0, ORANGE, lw=2.5, ls="--")
    txt(ax, 6.0, 3.6, "dicht", color=BLAU, bold=True, fs=17)
    txt(ax, 5.0, 1.9, "Struktur", color=ORANGE, bold=True, fs=17)
    box(ax, 10.3, 3.6, 3.0 - 0.5, 1.1, "L = a·N^(−α)", "aus", fs=19)
    box(ax, 10.3, 2.2, 3.0 - 0.5, 1.1, "Exponent α\nVorfaktor a", "neu", fs=16)
    box(ax, 10.3, 0.8, 3.0 - 0.5, 0.9, "4 Größen", "blau", fs=16)


def z_f_lotterie(ax):
    rng = np.random.default_rng(5)
    for k, (x0, titel, ec) in enumerate([(0.8, "Standardbasis", BLAU), (6.4, "Hadamard-Basis", ORANGE)]):
        txt(ax, x0 + 2.2, 4.6, titel, bold=True, fs=18, color=ec)
        m = rng.random((8, 8)); keep = m > (0.75 if k == 0 else 0.9)
        for i in range(8):
            for j in range(8):
                ax.add_patch(Rectangle((x0 + 0.5 + j * 0.45, 0.9 + (7 - i) * 0.45), 0.4, 0.4,
                                       fc=ec if keep[i, j] else "#EEEEEE", ec="none", zorder=3))
    pf(ax, 5.0, 2.7, 6.1, 2.7)
    txt(ax, 5.55, 3.1, "drehen", fs=15)
    txt(ax, 6.0, 0.35, "Beschneiden nach Größe, zurückspulen, neu trainieren", fs=16, color=SG)
    txt(ax, 3.0, 4.2, "", fs=1)


def z_f_butterfly(ax):
    for l in range(3):
        x = 1.5 + l * 2.2
        for i in range(4):
            y = 0.9 + i * 0.9
            ax.add_patch(Circle((x, y + 0.2), 0.15, fc=DUNKEL, ec="none", zorder=4))
            ax.add_patch(Circle((x + 1.6, y + 0.2), 0.15, fc=DUNKEL, ec="none", zorder=4))
            ax.plot([x, x + 1.6], [y + 0.2, y + 0.2], color=SG, lw=1.5, zorder=2)
            j = i ^ (1 << l) if (1 << l) < 4 else i
            ax.plot([x, x + 1.6], [y + 0.2, 0.9 + j * 0.9 + 0.2], color=ORANGE, lw=2.2, zorder=3)
    txt(ax, 4.8, 4.6, "Butterfly: log n Lagen, 2 Zahlen je Knoten", fs=17, bold=True)
    box(ax, 10.2, 3.3, 3.2 - 0.6, 1.3, "Dao 2019/22\nWinkel gelernt", "blau", fs=15)
    box(ax, 10.2, 1.9, 3.2 - 0.6, 1.1, "QIRE\nWinkel fest", "neu", fs=17)
    box(ax, 10.2, 0.7, 3.2 - 0.6, 0.8, "wie viele frei?", "aus", fs=15)


def z_f_kapazitaet(ax):
    _achsen(ax, 1.3, 1.2, 5.6, 3.0, "Parameter (log)", "Lücke Train–Test")
    _kv(ax, 1.3, 1.2, 5.6, 3.0, lambda t: 0.15 + 0.65 * t, BLAU)
    _kv(ax, 1.3, 1.2, 5.6, 3.0, lambda t: 0.1 + 0.4 * t, ORANGE)
    txt(ax, 6.0, 3.9, "dicht", color=BLAU, bold=True, fs=17)
    txt(ax, 6.0, 2.3, "Struktur", color=ORANGE, bold=True, fs=17)
    box(ax, 10.2, 3.6, 3.0 - 0.3, 1.2, "Klasse klein\n→ Schranke eng", "neu", fs=15)
    box(ax, 10.2, 2.1, 3.0 - 0.3, 1.1, "Rademacher\n(Bartlett 2002)", "blau", fs=15)
    box(ax, 10.2, 0.8, 3.0 - 0.3, 0.9, "~ √Parameter?", "aus", fs=16)


def z_f_grad(ax):
    fluss(ax, 3.7, [("x", "ein"), ("z²\nGrad 2", "neu"), ("z²\nGrad 4", "neu"), ("z²\nGrad 8", "neu"), ("Grad 2^L", "aus")], x0=0.4, x1=11.6, h=1.3, fs=17)
    txt(ax, 6.0, 2.2, "L Lagen z² erzeugen höchstens Grad 2^L", bold=True, fs=19)
    box(ax, 3.5, 0.8, 5.4, 0.9, "hoher Grad: mehr Tiefe", "blau", fs=16)
    box(ax, 9.4, 0.8, 4.2 - 0.4, 0.9, "|x|, tanh: Nicht-Polynom", "rot", fs=14)


# ---------------------------------------------------------------- Anwendungen
def z_f_anomalie(ax):
    t = np.linspace(0, 1, 200)
    y = 0.5 + 0.25 * np.sin(2 * np.pi * 8 * t)
    y[120:135] += 0.5 * np.sin(2 * np.pi * 40 * t[120:135])
    ax.plot(0.6 + t * 6.5, 3.2 + y * 1.3, color=BLAU, lw=2.2, zorder=3)
    ax.add_patch(Rectangle((0.6 + 6.5 * 0.55, 3.0), 6.5 * 0.14, 2.0, fc="none", ec=ROT, lw=2.5, zorder=4))
    txt(ax, 0.6 + 6.5 * 0.62, 5.3 - 0.45, "", fs=1)
    txt(ax, 4.0, 2.55, "Fenster → Hadamard → z² → Energie je Basis", fs=17)
    balken(ax, 8.3, 3.1, [0.9, 0.5, 0.3, 0.2, 0.15, 0.1, 0.08, 0.05], 2.2, 1.6, ORANGE, mx=1)
    balken(ax, 11.0, 3.1, [0.9, 0.5, 0.3, 0.2, 0.15, 0.1, 0.08, 0.05][::-1], 0.0001, 0.0, ORANGE, mx=1) if False else None
    txt(ax, 9.4, 2.7, "Normalspektrum", fs=16)
    box(ax, 3.4, 1.2, 5.4, 0.9, "Abstand zum Normalspektrum > Schwelle", "neu", fs=15)
    box(ax, 9.6, 1.2, 4.2 - 0.6, 0.9, "gegen Autoencoder", "blau", fs=15)


def z_f_audio(ax):
    t = np.linspace(0, 1, 300)
    ax.plot(0.5 + t * 3.0, 4.0 + 0.6 * np.sin(2 * np.pi * 12 * t) * np.exp(-((t - 0.5) ** 2) * 12), color=BLAU, lw=1.8, zorder=3)
    pf(ax, 3.7, 4.0, 4.5, 4.0)
    box(ax, 5.6, 4.0, 2.2, 1.1, "Walsh-\nBlöcke", "neu", fs=17)
    pf(ax, 6.7, 4.0, 7.5, 4.0)
    box(ax, 8.6, 4.0, 2.0, 1.1, "z²", "neu", fs=19)
    pf(ax, 9.6, 4.0, 10.4, 4.0)
    box(ax, 11.4, 4.0, 1.9, 1.1, "Wort", "aus", fs=17)
    box(ax, 3.6, 2.2, 6.2, 0.9, "Kontrolle: MFCC / gelernte Faltung", "blau", fs=16)
    box(ax, 9.9, 2.2, 4.0 - 0.6, 0.9, "ohne Multiplikation", "grau", fs=15)
    txt(ax, 6.0, 0.9, "Messgröße: Genauigkeit gegen Operationen je Sekunde Audio", fs=16, color=SG)


def z_f_kompression(ax):
    rng = np.random.default_rng(2)
    for k, (x0, c, t) in enumerate([(0.8, BLAU, "Pixel"), (4.0, ORANGE, "Koeffizienten")]):
        txt(ax, x0 + 1.2, 4.6, t, fs=17, bold=True)
        v = np.sort(np.abs(rng.normal(size=10)))[::-1] if k else np.abs(rng.normal(size=10)) * 0.6 + 0.3
        balken(ax, x0, 2.9, v, 2.4, 1.3, c, mx=2.4)
    pf(ax, 3.3, 3.5, 3.9, 3.5)
    txt(ax, 4.0 + 1.2, 2.5, "kleine weg", fs=15, color=SG)
    _achsen(ax, 8.4, 1.2, 4.2, 2.8, "Bit je Wert", "PSNR")
    _kv(ax, 8.4, 1.2, 4.2, 2.8, lambda t: 0.15 + 0.7 * np.sqrt(t), ORANGE)
    _kv(ax, 8.4, 1.2, 4.2, 2.8, lambda t: 0.1 + 0.7 * np.sqrt(t), BLAU)
    txt(ax, 11.4, 3.55, "DCT", fs=15, color=BLAU)
    txt(ax, 10.2, 3.1, "", fs=1)
    box(ax, 3.2, 1.0, 5.8, 0.9, "Hadamard: nur Additionen", "neu", fs=16)


def z_f_operator(ax):
    box(ax, 1.5, 3.7, 2.3, 1.2, "u(x, t₀)", "ein", fs=18)
    pf(ax, 2.7, 3.7, 3.7, 3.7)
    box(ax, 5.7, 3.7, 3.6, 1.2, "Hadamard-Mischung\n+ z² (reell)", "neu", fs=16)
    pf(ax, 7.5, 3.7, 8.5, 3.7)
    box(ax, 9.7, 3.7, 2.3, 1.2, "u(x, t₁)", "aus", fs=18)
    box(ax, 4.5, 1.9, 8.0 - 0.5, 0.9, "statt FFT (Li 2021): kein cos/sin", "blau", fs=16)
    box(ax, 11.0, 1.9, 3.2 - 0.4, 0.9, "scharfe Fronten", "grau", fs=14)
    txt(ax, 6.0, 0.7, "Messgröße: relativer L2-Fehler (Burgers, Darcy)", fs=16, color=SG)


def z_f_empfehler(ax):
    box(ax, 1.4, 3.8, 2.0, 1.1, "ID 4711", "ein", fs=18)
    pf(ax, 2.4, 3.8, 3.4, 3.8)
    box(ax, 5.0, 3.8, 3.0, 1.1, "Hadamard-Zeile\n× ±1-Muster", "neu", fs=15)
    pf(ax, 6.5, 3.8, 7.5, 3.8)
    box(ax, 8.9, 3.8, 2.6, 1.1, "Vektor\n(berechnet)", "aus", fs=16)
    pf(ax, 10.2, 3.8, 11.0, 3.8)
    box(ax, 12.0 - 0.1, 3.8, 1.5, 1.1, "Klick", "grau", fs=16)
    box(ax, 3.3, 1.8, 5.2, 0.9, "volle Tabelle: n·d Zahlen", "blau", fs=16)
    box(ax, 9.6, 1.8, 4.2 - 0.4, 0.9, "hier: nur ±1-Muster", "neu", fs=15)
    txt(ax, 6.0, 0.6, "Messgröße: AUC gegen Tabellenbytes", fs=16, color=SG)


def z_f_graph(ax):
    pts = [(1.5, 3.9), (3.0, 4.4), (4.4, 3.6), (2.2, 2.4), (3.8, 2.1)]
    for a, b in [(0, 1), (1, 2), (0, 3), (3, 4), (2, 4), (1, 4)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=SG, lw=2, zorder=2)
    for p in pts:
        ax.add_patch(Circle(p, 0.25, fc=P_AUS, ec=DUNKEL, lw=1.5, zorder=4))
    pf(ax, 5.2, 3.2, 6.2, 3.2)
    box(ax, 7.6, 3.2, 2.6, 1.3, "Walsh-Filter\n+ z²", "neu", fs=17)
    pf(ax, 8.9, 3.2, 9.8, 3.2)
    box(ax, 11.0, 3.2, 2.0, 1.3, "Klasse", "aus", fs=18)
    box(ax, 4.0, 0.8, 5.4, 0.9, "Kontrolle: GCN (Kipf–Welling)", "blau", fs=16)
    box(ax, 9.9, 0.8, 4.2 - 0.6, 0.9, "Hyperwürfel-Einbettung", "grau", fs=14)


def z_f_decoder(ax):
    box(ax, 1.6, 3.7, 2.4, 1.2, "Rauschwort\ny (n Bit)", "ein", fs=17)
    pf(ax, 2.8, 3.7, 3.6, 3.7)
    box(ax, 5.2, 3.7, 3.0, 1.2, "schnelle\nHadamard", "neu", fs=17)
    pf(ax, 6.7, 3.7, 7.5, 3.7)
    box(ax, 8.7, 3.7, 2.0, 1.2, "z²", "neu", fs=19)
    pf(ax, 9.7, 3.7, 10.4, 3.7)
    box(ax, 11.5, 3.7, 1.9, 1.2, "Wort\np", "aus", fs=17)
    box(ax, 3.7, 1.7, 6.8 - 0.6, 0.9, "größter Koeffizient = Codewort", "grau", fs=16)
    box(ax, 10.3, 1.7, 3.6 - 0.4, 0.9, "p ~ z²: weich", "neu", fs=16)
    txt(ax, 6.0, 0.6, "Messgröße: Fehlerrate gegen Rauschen; Kontrolle: harte Entscheidung, ML", fs=15, color=SG)


def z_f_privat(ax):
    box(ax, 1.6, 3.7, 2.4, 1.2, "Vektor mit\nAusreißer", "ein", fs=16)
    pf(ax, 2.8, 3.7, 3.6, 3.7)
    box(ax, 5.1, 3.7, 2.6, 1.2, "Hadamard\n+ Vorzeichen", "neu", fs=16)
    pf(ax, 6.4, 3.7, 7.2, 3.7)
    box(ax, 8.3, 3.7, 2.0, 1.2, "Rauschen", "rot", fs=17)
    pf(ax, 9.3, 3.7, 10.0, 3.7)
    box(ax, 11.2, 3.7, 2.4, 1.2, "zurück-\ndrehen", "aus", fs=16)
    box(ax, 3.4, 1.7, 5.6, 0.9, "gleichmäßig verteilt: weniger Rauschen", "neu", fs=15)
    box(ax, 10.1, 1.7, 3.9 - 0.4, 0.9, "ε-DP (Dwork 2006)", "blau", fs=15)
    txt(ax, 6.0, 0.6, "Messgröße: Mittelwertfehler gegen ε und Bits", fs=16, color=SG)


def z_f_suche(ax):
    rng = np.random.default_rng(4)
    box(ax, 1.4, 3.7, 2.0, 1.1, "Vektor", "ein", fs=18)
    pf(ax, 2.4, 3.7, 3.4, 3.7)
    box(ax, 4.9, 3.7, 2.8, 1.1, "Fastfood\n+ Vorzeichen", "neu", fs=16)
    pf(ax, 6.3, 3.7, 7.3, 3.7)
    for i in range(16):
        b = rng.random() < 0.5
        ax.add_patch(Rectangle((7.6 + i * 0.3, 3.45), 0.24, 0.5 if b else 0.12, fc=ORANGE if b else SG, ec="none", zorder=3))
    txt(ax, 10.0, 4.55, "Bits", fs=15)
    box(ax, 3.4, 1.8, 5.0 - 0.4, 0.9, "Abstand = Popcount", "aus", fs=17)
    box(ax, 9.8, 1.8, 4.2 - 0.4, 0.9, "gegen SimHash dicht", "blau", fs=15)
    txt(ax, 6.0, 0.6, "Messgröße: Recall@10 gegen Bytes je Vektor", fs=16, color=SG)


def _breit(f, b=13.6):
    def g(ax):
        ax.set_xlim(0, b)
        f(ax)
    g.__name__ = f.__name__
    return g


for _n in ["z_f_kern", "z_f_audio", "z_f_kompression", "z_f_operator", "z_f_empfehler", "z_f_graph",
           "z_f_decoder", "z_f_privat", "z_f_suche"]:
    globals()[_n] = _breit(globals()[_n])
