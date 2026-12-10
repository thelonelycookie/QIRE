"""Grafiken der Erklärfolien, Gruppe 3 (K14-K20, D1-D16). Hilfsfunktionen aus grafiken.py sind global verfügbar.
Alle Zahlen in den Bildern sind Rechenbeispiele zum Mitrechnen, keine Messwerte."""


def _zl(ax, x, y, werte, w=0.9, h=0.8, kind="weiss", fs=20, farben=None):
    """Zahlenreihe als Kästchen, (x, y) = Mitte der Reihe."""
    n = len(werte)
    x0 = x - n * w / 2 + w / 2
    for i, v in enumerate(werte):
        k = farben[i] if farben else kind
        box(ax, x0 + i * w, y, w * 0.92, h, str(v), k, fs=fs)


def _bal(ax, x0, y0, werte, breite, hmax, farbe, mx, beschr=None, fs=17):
    balken(ax, x0, y0, werte, breite, hmax, farbe, mx=mx)
    if beschr:
        z = breite / len(werte)
        for i, b in enumerate(beschr):
            txt(ax, x0 + z * (i + 0.5), y0 - 0.3, b, fs=fs)


# ------------------------------------------------------------------ K14
def z_a3_wachsen(ax):
    txt(ax, 6, 4.65, "gleiche Ausgabe vor und nach dem Verbreitern", fs=19, bold=True)
    txt(ax, 0.3, 3.5, "klein", fs=19, ha="left", bold=True)
    txt(ax, 0.3, 1.9, "breit", fs=19, ha="left", bold=True)
    txt(ax, 2.6, 3.5, "x =", fs=19); _zl(ax, 4.0, 3.5, [3, 1], kind="blau")
    txt(ax, 5.3, 3.5, "w =", fs=19); _zl(ax, 6.6, 3.5, [2, 4], kind="ein")
    txt(ax, 8.9, 3.5, "3·2 + 1·4 = 10", fs=21, bold=True)
    txt(ax, 2.6, 1.9, "x' =", fs=19); _zl(ax, 4.6, 1.9, [3, 3, 1, 1], kind="blau", w=0.8)
    txt(ax, 6.7, 1.9, "w' =", fs=19); _zl(ax, 8.5, 1.9, [1, 1, 2, 2], kind="neu", w=0.8)
    txt(ax, 6.0, 0.7, "3+3+2+2 = 10  (Gewichte halbiert)", fs=21, bold=True, color=ORANGE)
    pf(ax, 4.0, 3.0, 4.4, 2.4)


def z_a3_wachsen_kosten(ax):
    _achsen(ax, 1.2, 1.0, 5.2, 3.2, "Trainingsschritte", "Kosten je Schritt") if "_achsen" in globals() else None
    ax.plot([1.2, 1.2, 6.4], [4.2, 1.0, 1.0], color=DUNKEL, lw=1.8)
    txt(ax, 3.8, 0.45, "Trainingsschritte", fs=18)
    txt(ax, 0.6, 2.6, "Kosten je Schritt", fs=18, rot=90)
    ax.plot([1.2, 6.4], [3.6, 3.6], color=BLAU, lw=4)
    ax.plot([1.2, 3.8, 3.8, 6.4], [2.2, 2.2, 3.6, 3.6], color=ORANGE, lw=4)
    ax.plot([3.8, 3.8], [1.0, 4.0], color=SG, lw=1.5, ls="--")
    txt(ax, 2.5, 1.65, "klein", fs=18, color=ORANGE, bold=True)
    txt(ax, 5.1, 4.0, "breit", fs=18, color=ORANGE, bold=True)
    txt(ax, 5.1, 3.15, "durchgehend breit", fs=17, color=BLAU)
    box(ax, 9.6, 3.4, 4.0, 1.5, "Fläche unter der\nKurve = Rechenarbeit", "grau", fs=19)
    box(ax, 9.6, 1.4, 4.0, 1.2, "Verbreitern wird\nzum Schnitt-Punkt", "neu", fs=19)


# ------------------------------------------------------------------ K15
def z_a3_dropout(ax):
    txt(ax, 1.9, 4.65, "Signal (4, 0, 0, 0)", fs=19, bold=True)
    _bal(ax, 0.5, 2.0, [4, 0, 0, 0], 2.8, 2.0, BLAU, 4, ["", "", "", ""])
    txt(ax, 6.6, 4.65, "normal: Kanal 1 fällt aus", fs=19, bold=True)
    _bal(ax, 5.1, 2.0, [0, 0, 0, 0], 3.0, 2.0, BLAU, 4)
    txt(ax, 6.6, 2.7, "alles weg", fs=22, color=ROT, bold=True)
    txt(ax, 10.6, 4.65, "gedreht: ein Kanal fällt aus", fs=17, bold=True)
    _bal(ax, 9.0, 2.0, [3, 1, 1, -1], 3.0, 2.0, ORANGE, 4)
    txt(ax, 10.5, 0.85, "(3, 1, 1, −1)", fs=20, color=ORANGE, bold=True)
    txt(ax, 1.9, 0.85, "(4, 0, 0, 0)", fs=20)
    txt(ax, 6.6, 0.85, "(0, 0, 0, 0)", fs=20, color=ROT)
    txt(ax, 6.0, 0.25, "Fehler verteilt sich auf alle Merkmale", fs=17, color=SG)


def z_a3_dropout_ablauf(ax):
    fluss(ax, 3.3, [("Drehen\nH·D·x", "ein"), ("Maske\nzufällig", "neu"), ("Zurück-\ndrehen", "aus"), ("weiter im\nNetz", "grau")], h=1.5, fs=20)
    txt(ax, 6.0, 1.7, "nur im Training aktiv", fs=22, bold=True)
    txt(ax, 6.0, 0.9, "beim Test: kein Rauschen, keine Drehung", fs=19, color=SG)


# ------------------------------------------------------------------ K16
def z_a3_trotter(ax):
    ys = 4.2
    box(ax, 0.9, 2.6, 1.3, 1.0, "x", "blau", fs=22)
    xs = [3.4, 6.2, 9.0]
    for k, x in enumerate(xs):
        box(ax, x, 3.3, 1.7, 1.0, "Misch-\nLage", "neu", fs=19)
        txt(ax, x + 1.15, 3.3, "+", fs=28, bold=True)
        ax.plot([x - 1.1, x - 1.1, x + 1.15, x + 1.15], [2.6, 1.5, 1.5, 3.0], color=BLAU, lw=3, zorder=2)
        txt(ax, x, 1.05, "Abkürzung", fs=17, color=BLAU)
        pf(ax, x - 1.05, 3.3, x - 0.9, 3.3) if k else None
    pf(ax, 1.55, 2.6, 2.3, 3.2)
    pf(ax, 4.6, 3.3, 5.1, 3.3)
    pf(ax, 7.4, 3.3, 7.9, 3.3)
    txt(ax, 6.0, 4.6, "x + α · Lage(x),  α startet bei 0", fs=21, bold=True)
    txt(ax, 11.2, 3.3, "Start:\nidentisch", fs=19, color=SG)


def z_a3_trotter_vergleich(ax):
    box(ax, 3.0, 3.8, 5.0, 1.0, "ohne Skip: S3 schadet", "rot", fs=20)
    box(ax, 3.0, 2.4, 5.0, 1.0, "mit Skip: S3skip", "neu", fs=20)
    box(ax, 3.0, 1.0, 5.0, 1.0, "dicht, gleiche Operationen", "blau", fs=20)
    txt(ax, 9.3, 3.8, "Frage 1", fs=20, color=SG)
    txt(ax, 9.3, 2.4, "Frage 2", fs=20, color=SG)
    txt(ax, 9.3, 1.0, "Frage 3", fs=20, color=SG)
    txt(ax, 9.3, 3.15, "Hilft Skip\nder Tiefe?", fs=18, ha="center")


# ------------------------------------------------------------------ K17
def z_a3_ridge(ax):
    txt(ax, 3.0, 4.6, "Gradientenverfahren", fs=20, bold=True, color=BLAU)
    for i in range(20):
        ax.add_patch(Rectangle((0.5 + i * 0.25, 2.8), 0.2, 1.4, fc=BLAU, ec="none"))
    txt(ax, 3.0, 2.3, "20 Durchläufe (Epochen)", fs=19)
    txt(ax, 9.0, 4.6, "Ridge-Kopf", fs=20, bold=True, color=ORANGE)
    ax.add_patch(Rectangle((8.3, 2.8), 0.2, 1.4, fc=ORANGE, ec="none"))
    txt(ax, 9.0, 2.3, "1 Durchgang", fs=19)
    txt(ax, 9.0, 3.5, "löst\neinmal", fs=19, ha="center")
    ax.plot([9.0, 9.0], [3.0, 3.0])
    txt(ax, 6.0, 0.9, "Zahl der Durchläufe: Beispiel aus dem Testaufbau", fs=17, color=SG)


def z_a3_ridge_ablauf(ax):
    fluss(ax, 3.4, [("Eingabe\nx", "ein"), ("fest mischen\nFastfood + z²", "neu"), ("viele\nMerkmale", "aus"), ("Kopf:\neinmal lösen", "blau")], h=1.7, fs=19)
    txt(ax, 6.0, 1.4, "gelernt wird nur der letzte Kasten", fs=21, bold=True)


# ------------------------------------------------------------------ K18
def z_a3_entwurf(ax):
    txt(ax, 6.0, 4.65, "Entwurf rät 4 Zeichen, Ziel prüft", fs=20, bold=True)
    wort = ["d", "a", "s", " ", ]
    ent = ["a", "b", "c", "d"]
    ok = [True, True, True, False]
    for i, (e, o) in enumerate(zip(ent, ok)):
        box(ax, 1.3 + i * 1.5, 3.4, 1.2, 1.0, e, "aus" if o else "rot", fs=24)
    txt(ax, 0.3, 4.2, "Entwurf", fs=17, ha="left", color=SG)
    for i, o in enumerate(ok):
        txt(ax, 1.3 + i * 1.5, 2.55, "ok" if o else "falsch", fs=18, color=DUNKEL if o else ROT, bold=not o)
    box(ax, 9.5, 3.4, 3.8, 1.2, "Ziel prüft alle\nin einem Durchgang", "ein", fs=19)
    pf(ax, 6.6, 3.4, 7.55, 3.4)
    box(ax, 6.0, 1.3, 11.0, 1.0, "3 Zeichen gratis + 1 eigenes vom Ziel = 4 pro Durchgang", "neu", fs=19)


def z_a3_entwurf_kosten(ax):
    txt(ax, 3.2, 4.6, "ohne Entwurf", fs=20, bold=True, color=BLAU)
    for i in range(4):
        box(ax, 0.9 + i * 1.3, 3.5, 1.1, 0.9, "Ziel", "blau", fs=18)
    txt(ax, 3.2, 2.7, "4 große Durchgänge", fs=18)
    txt(ax, 9.0, 4.6, "mit Entwurf", fs=20, bold=True, color=ORANGE)
    for i in range(4):
        box(ax, 7.3 + i * 1.0, 3.7, 0.8, 0.5, "e", "neu", fs=15)
    box(ax, 9.0, 2.9, 3.8, 0.9, "Ziel", "blau", fs=18)
    txt(ax, 9.0, 2.1, "1 großer Durchgang", fs=18)
    txt(ax, 6.0, 0.9, "Gewinn nur, wenn Bytes lesen die Zeit bestimmt", fs=19, bold=True)


# ------------------------------------------------------------------ K19
def z_a3_zkurve(ax):
    def morton(r, c):
        z = 0
        for b in range(2):
            z |= ((c >> b) & 1) << (2 * b)
            z |= ((r >> b) & 1) << (2 * b + 1)
        return z
    s = 0.95
    x0, y0 = 0.8, 0.5
    for r in range(4):
        for c in range(4):
            q = (r // 2) * 2 + (c // 2)
            f = [P_EIN, P_AUS, P_NEU, "#EEEEEE"][q]
            ax.add_patch(Rectangle((x0 + c * s, y0 + (3 - r) * s), s, s, fc=f, ec=DUNKEL, lw=1.5))
            txt(ax, x0 + c * s + s / 2, y0 + (3 - r) * s + s / 2, str(morton(r, c)), fs=19)
    ax.plot([x0 + 2 * s, x0 + 2 * s], [y0, y0 + 4 * s], color=DUNKEL, lw=3)
    ax.plot([x0, x0 + 4 * s], [y0 + 2 * s, y0 + 2 * s], color=DUNKEL, lw=3)
    txt(ax, 2.7, 4.65, "Z-Reihenfolge (4×4 Bild)", fs=18, bold=True)
    box(ax, 9.0, 3.5, 5.0, 1.5, "Zahlen 0-3, 4-7, …\nbilden je einen Block", "neu", fs=19)
    box(ax, 9.0, 1.5, 5.0, 1.2, "Nachbarn stehen\nnahe beieinander", "aus", fs=19)


def z_a3_zkurve_gewicht(ax):
    txt(ax, 3.0, 4.65, "dicht", fs=21, bold=True, color=BLAU)
    ax.add_patch(Rectangle((1.2, 0.8), 3.6, 3.6, fc="#D5E0EF", ec=BLAU, lw=2))
    txt(ax, 3.0, 2.6, "jedes Pixel\nzu jedem\nNeuron", fs=19)
    txt(ax, 9.0, 4.65, "Z-Blöcke", fs=21, bold=True, color=ORANGE)
    for i in range(4):
        ax.add_patch(Rectangle((7.2 + i * 0.9, 3.5 - i * 0.9), 0.9, 0.9, fc=P_NEU, ec=ORANGE, lw=2))
    txt(ax, 9.0, 0.5, "viele Gewichte entfallen (leer)", fs=18)
    txt(ax, 6.0, 2.6, "gegen", fs=20, color=SG)


# ------------------------------------------------------------------ K20
def z_a3_hill(ax):
    ax.plot([1.0, 1.0, 11.0], [4.5, 0.9, 0.9], color=DUNKEL, lw=1.8)
    t = np.linspace(0, 1, 120)
    z = t * 4
    ax.plot(1.0 + t * 10, 0.9 + np.clip(z ** 2 / 16, 0, 1) * 3.4, color=BLAU, lw=3.5)
    ax.plot(1.0 + t * 10, 0.9 + (z ** 2 / (z ** 2 + 1)) * 3.4, color=ORANGE, lw=4)
    for k in range(9):
        ax.plot([11.0, 11.15], [0.9 + k * 3.4 / 8] * 2, color=DUNKEL, lw=1.5)
    txt(ax, 6.0, 0.35, "Eingang |z|", fs=18)
    txt(ax, 3.9, 4.3, "Hill: z² / (z² + θ²)", fs=19, color=ORANGE, bold=True, ha="left")
    txt(ax, 6.0, 2.0, "z²: wächst ohne Grenze", fs=19, color=BLAU, ha="left")
    txt(ax, 11.8, 2.6, "feste\nStufen", fs=16, color=SG, ha="right")


def z_a3_hill_bit(ax):
    txt(ax, 3.0, 4.6, "3 Bit = 8 Stufen", fs=20, bold=True)
    for k in range(8):
        ax.add_patch(Rectangle((0.8 + k * 0.5, 2.6), 0.45, 1.5, fc=P_NEU, ec=ORANGE, lw=1.5))
    txt(ax, 3.0, 2.15, "Raster fest 0 bis 1", fs=18)
    txt(ax, 9.0, 4.6, "4 Bit = 16 Stufen", fs=20, bold=True)
    for k in range(16):
        ax.add_patch(Rectangle((6.5 + k * 0.32, 2.6), 0.28, 1.5, fc=P_NEU, ec=ORANGE, lw=1.2))
    txt(ax, 9.0, 2.15, "Raster fest 0 bis 1", fs=18)
    box(ax, 6.0, 0.9, 11.0, 0.9, "Keine Skala und kein Nullpunkt je Token nötig", "neu", fs=19)


# ------------------------------------------------------------------ D1
def z_a3_unitaer(ax):
    cx, cy, r = 3.2, 2.5, 2.0
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color=DUNKEL, lw=2.5)
    a = np.arctan2(4, 3)
    b = np.arctan2(-1, 7)
    ax.plot(cx + r * np.cos(a), cy + r * np.sin(a), "o", color=BLAU, ms=16, zorder=5)
    ax.plot(cx + r * np.cos(b), cy + r * np.sin(b), "o", color=ORANGE, ms=16, zorder=5)
    pf(ax, cx, cy, cx + r * np.cos(a) * 0.93, cy + r * np.sin(a) * 0.93, farbe=BLAU)
    pf(ax, cx, cy, cx + r * np.cos(b) * 0.93, cy + r * np.sin(b) * 0.93, farbe=ORANGE)
    txt(ax, cx + 0.6, cy + 1.9, "(3, 4)", fs=19, color=BLAU, bold=True)
    txt(ax, cx + 1.6, cy - 1.0, "(7, −1)/√2", fs=18, color=ORANGE, bold=True)
    box(ax, 9.0, 3.7, 5.2, 1.5, "Länge vorher: √(9+16) = 5", "blau", fs=19)
    box(ax, 9.0, 2.1, 5.2, 1.5, "Länge nachher: √(49+1)/√2 = 5", "neu", fs=19)
    txt(ax, 9.0, 0.7, "Drehung ändert die Länge nie", fs=19, bold=True)


def z_a3_unitaer_bereich(ax):
    txt(ax, 3.0, 4.65, "normales Netz", fs=20, bold=True, color=BLAU)
    _bal(ax, 0.8, 0.9, [0.3, 0.2, 0.4, 0.25, 0.3, 3.2, 0.2, 0.35], 4.4, 3.2, BLAU, 3.2)
    txt(ax, 3.0, 0.4, "ein Ausreißer dehnt den Bereich", fs=16)
    txt(ax, 9.0, 4.65, "unitäres Netz", fs=20, bold=True, color=ORANGE)
    _bal(ax, 6.8, 0.9, [1.2, 1.1, 1.3, 1.0, 1.2, 1.3, 1.1, 1.2], 4.4, 3.2, ORANGE, 3.2)
    txt(ax, 9.0, 0.4, "Länge fest, Bereich bekannt", fs=16)
    ax.plot([6.8, 11.2], [4.1, 4.1], color=SG, ls="--", lw=1.5)


# ------------------------------------------------------------------ D2
def z_a3_replika(ax):
    txt(ax, 3.0, 4.65, "Anfang: lose gekoppelt", fs=19, bold=True)
    for (x, y) in [(1.2, 3.6), (4.8, 3.9), (2.0, 1.6), (4.4, 1.9)]:
        ax.plot(x, y, "o", color=BLAU, ms=20, zorder=5)
    for a, b in [((1.2, 3.6), (4.8, 3.9)), ((1.2, 3.6), (2.0, 1.6)), ((4.8, 3.9), (4.4, 1.9)), ((2.0, 1.6), (4.4, 1.9))]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=SG, lw=1.5, ls="--")
    txt(ax, 9.0, 4.65, "Ende: stark gekoppelt", fs=19, bold=True)
    for (x, y) in [(8.6, 3.0), (9.4, 3.2), (8.9, 2.4), (9.5, 2.7)]:
        ax.plot(x, y, "o", color=ORANGE, ms=20, zorder=5)
    for a, b in [((8.6, 3.0), (9.4, 3.2)), ((8.6, 3.0), (8.9, 2.4)), ((9.4, 3.2), (9.5, 2.7)), ((8.9, 2.4), (9.5, 2.7))]:
        ax.plot([a[0], b[0]], [a[1], b[1]], color=DUNKEL, lw=3)
    pf(ax, 5.5, 2.8, 7.5, 2.8)
    txt(ax, 6.5, 3.2, "Kopplung ↑", fs=18)
    txt(ax, 6.0, 0.6, "Kopien = Zeitscheiben, sie einigen sich", fs=19, bold=True)


def z_a3_replika_ablauf(ax):
    fluss(ax, 3.4, [("P Kopien\ntrainieren", "ein"), ("Kopplung\nerhöhen", "neu"), ("Kopien\nstimmen überein", "aus"), ("1-/2-Bit-\nGewichte", "blau")], h=1.7, fs=19)
    txt(ax, 6.0, 1.4, "Zahl P der Kopien: Rechenaufwand × P", fs=20, bold=True)


# ------------------------------------------------------------------ D3
def z_a3_shift(ax):
    ax.plot([1.0, 1.0, 7.4], [4.6, 0.8, 0.8], color=DUNKEL, lw=1.8)
    t = np.linspace(0, 2 * np.pi, 200)
    X = 1.0 + t / (2 * np.pi) * 6.4
    ax.plot(X, 2.7 + 1.6 * np.cos(t), color=BLAU, lw=3.5)
    th = 1.0
    xs = lambda a: 1.0 + a / (2 * np.pi) * 6.4
    for a, c in [(th - np.pi / 2, ORANGE), (th + np.pi / 2, ORANGE), (th, DUNKEL)]:
        aa = a % (2 * np.pi)
        ax.plot(xs(aa), 2.7 + 1.6 * np.cos(aa), "o", color=c, ms=15, zorder=6)
    txt(ax, 4.2, 4.5, "f(θ)", fs=21, color=BLAU, bold=True)
    box(ax, 10.0, 3.7, 3.6, 1.2, "zwei Läufe:\nθ + π/2 und θ − π/2", "neu", fs=17)
    box(ax, 10.0, 1.9, 3.6, 1.3, "Steigung =\n(f₊ − f₋) / 2", "aus", fs=19)
    pf(ax, 10.0, 3.05, 10.0, 2.55)


def z_a3_shift_speicher(ax):
    txt(ax, 3.0, 4.65, "Backpropagation", fs=20, bold=True, color=BLAU)
    for i in range(5):
        box(ax, 3.0, 3.9 - i * 0.65, 3.4, 0.55, f"Zwischenwert {i + 1}", "blau", fs=15)
    txt(ax, 3.0, 0.5, "alle Zwischenwerte gemerkt", fs=17)
    txt(ax, 9.0, 4.65, "Shift-Regel", fs=20, bold=True, color=ORANGE)
    box(ax, 9.0, 3.9, 3.4, 0.55, "nur aktueller Wert", "neu", fs=15)
    txt(ax, 9.0, 2.7, "dafür: 2 Läufe\nje Richtung", fs=19, color=DUNKEL)
    txt(ax, 9.0, 0.5, "weniger Speicher, mehr Läufe", fs=17)


# ------------------------------------------------------------------ D4
def z_a3_tang(ax):
    txt(ax, 6.0, 4.65, "Beispiel: 3 Spalten, x = (3, 1, 2)", fs=19, bold=True)
    txt(ax, 1.3, 3.7, "‖W_i‖² =", fs=18, ha="left")
    _zl(ax, 5.2, 3.7, [1, 4, 1], kind="ein")
    txt(ax, 7.6, 3.7, "x_i² =", fs=18, ha="left")
    _zl(ax, 10.6, 3.7, [9, 1, 4], kind="blau")
    txt(ax, 0.6, 2.6, "Produkt =", fs=18, ha="left")
    _zl(ax, 4.0, 2.6, [9, 4, 4], kind="neu")
    txt(ax, 6.4, 2.6, "Summe 17", fs=18, ha="left")
    _bal(ax, 0.9, 0.8, [9 / 17, 4 / 17, 4 / 17], 3.6, 1.2, ORANGE, 1.0, ["0,53", "0,24", "0,24"], fs=16)
    txt(ax, 8.0, 1.3, "Ziehwahrscheinlichkeit\n= Produkt / 17", fs=19)


def z_a3_tang_kosten(ax):
    txt(ax, 3.0, 4.6, "alle Spalten", fs=20, bold=True, color=BLAU)
    for i in range(10):
        ax.add_patch(Rectangle((0.8 + i * 0.44, 2.6), 0.4, 1.4, fc=BLAU, ec="none"))
    txt(ax, 3.0, 2.0, "alle gelesen", fs=18)
    txt(ax, 9.0, 4.6, "nur gezogene Spalten", fs=20, bold=True, color=ORANGE)
    for i in range(10):
        ax.add_patch(Rectangle((6.8 + i * 0.44, 2.6), 0.4, 1.4, fc=ORANGE if i in (1, 5) else "#EEEEEE", ec="none"))
    txt(ax, 9.0, 2.0, "wenige gelesen", fs=18)
    txt(ax, 6.0, 0.9, "Der Schätzwert schwankt, bleibt aber im Mittel richtig", fs=18, bold=True)


# ------------------------------------------------------------------ D5
def z_a3_walk(ax):
    pts = {0: (2.0, 3.8), 1: (4.5, 3.8), 2: (4.5, 1.6), 3: (2.0, 1.6)}
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0)]:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=DUNKEL, lw=3, zorder=1)
    for k, (x, y) in pts.items():
        ax.plot(x, y, "o", color=ORANGE if k == 0 else BLAU, ms=34, zorder=5)
        txt(ax, x, y, str(k), fs=20, color="white", bold=True)
    txt(ax, 3.25, 4.7, "Graph mit 4 Knoten", fs=18, bold=True)
    box(ax, 9.0, 3.9, 5.0, 1.1, "ψ → M·ψ  (feste Matrix)", "neu", fs=20)
    box(ax, 9.0, 2.3, 5.0, 1.1, "Messwert |ψ|²", "aus", fs=20)
    pf(ax, 9.0, 3.3, 9.0, 2.9)
    txt(ax, 9.0, 0.8, "keine Mischparameter zu lernen", fs=18)


def z_a3_walk_vergleich(ax):
    txt(ax, 3.0, 4.6, "klassisch (Zufallsweg)", fs=18, bold=True, color=BLAU)
    _bal(ax, 0.8, 0.9, [0.4, 0.8, 1.0, 0.8, 0.4], 4.4, 2.8, BLAU, 1.0)
    txt(ax, 3.0, 0.4, "Welle: breitet sich glatt aus", fs=16)
    txt(ax, 9.0, 4.6, "Quantenspaziergang", fs=18, bold=True, color=ORANGE)
    _bal(ax, 6.8, 0.9, [0.9, 0.2, 0.5, 0.2, 0.9], 4.4, 2.8, ORANGE, 1.0)
    txt(ax, 9.0, 0.4, "Wellen überlagern sich", fs=16)
    txt(ax, 6.0, 4.1, "Skizze", fs=16, color=SG)


# ------------------------------------------------------------------ D6
def z_a3_senden(ax):
    txt(ax, 3.0, 4.65, "ganzer Vektor", fs=20, bold=True, color=BLAU)
    _zl(ax, 3.0, 3.6, [0.4, 0.1, 0.7, 0.2], w=1.0, kind="blau", fs=16)
    _zl(ax, 3.0, 2.7, [0.5, 0.1, 0.3, 0.3], w=1.0, kind="blau", fs=16)
    txt(ax, 3.0, 1.6, "8 Zahlen × 4 Byte\n= 32 Byte", fs=19)
    txt(ax, 9.0, 4.65, "nur Stichproben", fs=20, bold=True, color=ORANGE)
    _zl(ax, 9.0, 3.6, [3, 3, 7], w=1.1, kind="neu", fs=20)
    txt(ax, 9.0, 2.7, "3 Indizes gezogen", fs=18)
    txt(ax, 9.0, 1.6, "3 × 1 Byte = 3 Byte", fs=19)
    txt(ax, 6.0, 0.5, "Zahlenbeispiel, Index = 1 Byte", fs=16, color=SG)
    pf(ax, 5.2, 3.3, 7.3, 3.3)


def z_a3_senden_kette(ax):
    fluss(ax, 3.4, [("Pi:\nerste Lagen", "ein"), ("Born-Ziehung\nz² als Chance", "neu"), ("wenige\nBytes", "aus"), ("Server:\nRest", "blau")], h=1.7, fs=19)
    txt(ax, 6.0, 1.4, "Weg kostet Strom: weniger Bytes, weniger Energie", fs=19, bold=True)


# ------------------------------------------------------------------ D7
def z_a3_umkehr(ax):
    txt(ax, 6.0, 4.65, "F(t) = t,   G(t) = 2t", fs=19, bold=True)
    txt(ax, 0.3, 3.5, "vor:", fs=19, ha="left", bold=True)
    txt(ax, 1.5, 3.5, "x₁ = 2,  x₂ = 3", fs=20, ha="left")
    txt(ax, 6.2, 3.5, "y₁ = x₁ + F(x₂) = 5", fs=20, ha="left", color=ORANGE)
    txt(ax, 6.2, 2.8, "y₂ = x₂ + G(y₁) = 13", fs=20, ha="left", color=ORANGE)
    txt(ax, 0.3, 1.6, "zurück:", fs=19, ha="left", bold=True)
    txt(ax, 1.9, 1.6, "x₂ = y₂ − G(y₁) = 13 − 10 = 3", fs=19, ha="left", color=BLAU)
    txt(ax, 1.9, 0.8, "x₁ = y₁ − F(x₂) = 5 − 3 = 2", fs=19, ha="left", color=BLAU)
    pf(ax, 2.0, 3.1, 2.0, 2.2)


def z_a3_umkehr_speicher(ax):
    txt(ax, 3.0, 4.65, "normal", fs=20, bold=True, color=BLAU)
    for i in range(5):
        box(ax, 3.0, 3.9 - i * 0.65, 3.0, 0.55, f"Lage {i + 1}", "blau", fs=15)
    txt(ax, 3.0, 0.5, "Speicher wächst mit Tiefe", fs=17)
    txt(ax, 9.0, 4.65, "umkehrbar", fs=20, bold=True, color=ORANGE)
    box(ax, 9.0, 3.9, 3.0, 0.55, "nur letzte Lage", "neu", fs=15)
    txt(ax, 9.0, 2.7, "Rest wird beim\nRückwärtslauf\nneu berechnet", fs=18)
    txt(ax, 9.0, 0.5, "Speicher fast konstant", fs=17)


# ------------------------------------------------------------------ D8
def z_a3_clifford(ax):
    txt(ax, 3.2, 4.65, "CNOT als Bitregel", fs=19, bold=True)
    txt(ax, 3.2, 4.0, "(a, b) → (a, a XOR b)", fs=18)
    zeilen = [("0 0", "0 0"), ("0 1", "0 1"), ("1 0", "1 1"), ("1 1", "1 0")]
    txt(ax, 1.6, 3.4, "vorher", fs=17, bold=True)
    txt(ax, 4.8, 3.4, "nachher", fs=17, bold=True)
    for i, (a, b) in enumerate(zeilen):
        txt(ax, 1.6, 2.7 - i * 0.65, a, fs=20)
        txt(ax, 3.2, 2.7 - i * 0.65, "→", fs=20)
        txt(ax, 4.8, 2.7 - i * 0.65, b, fs=20, color=ORANGE)
    box(ax, 9.5, 3.5, 4.4, 1.3, "nur Bits:\nXOR, Tausch, Parität", "neu", fs=19)
    box(ax, 9.5, 1.7, 4.4, 1.3, "keine Gleitkomma-\nMultiplikation", "aus", fs=19)


def z_a3_clifford_grenze(ax):
    box(ax, 3.0, 3.6, 4.6, 1.3, "Clifford-Gatter:\nH, S, CNOT", "aus", fs=20)
    box(ax, 9.0, 3.6, 4.6, 1.3, "T-Gatter:\nnicht mehr als Bits", "rot", fs=20)
    pf(ax, 5.35, 3.6, 6.65, 3.6)
    txt(ax, 6.0, 3.95, "plus", fs=17, color=SG)
    txt(ax, 6.0, 1.6, "Gottesman–Knill: Clifford allein ist\nklassisch leicht simulierbar", fs=19)
    txt(ax, 6.0, 0.5, "Das ist die Stärke und zugleich die Grenze", fs=17, color=SG)


# ------------------------------------------------------------------ D9
def z_a3_magie(ax):
    ax.plot([1.2, 1.2, 8.0], [4.4, 0.9, 0.9], color=DUNKEL, lw=1.8)
    txt(ax, 4.6, 0.35, "Zahl der Multiplikationen (Magie-Winkel)", fs=17)
    txt(ax, 0.55, 2.7, "Genauigkeit", fs=18, rot=90)
    xs = [1.2, 2.2, 3.4, 5.0, 7.5]
    ys = [1.5, 2.9, 3.5, 3.85, 4.0]
    ax.plot(xs, ys, "-o", color=ORANGE, lw=3.5, ms=11)
    ax.plot([1.2, 7.5], [2.3, 3.1], "--o", color=BLAU, lw=3, ms=9)
    txt(ax, 2.6, 4.25, "Clifford + wenig Magie", fs=17, color=ORANGE, bold=True, ha="left")
    txt(ax, 4.0, 1.6, "klein dicht", fs=17, color=BLAU, ha="left")
    box(ax, 10.2, 3.0, 3.2, 2.2, "Skizze der\nPareto-Idee,\nkeine Messung", "grau", fs=17)


def z_a3_magie_fakten(ax):
    box(ax, 3.0, 3.7, 4.8, 1.3, "Clifford-Anteil:\nBitregeln", "aus", fs=20)
    box(ax, 9.0, 3.7, 4.8, 1.3, "wenige Magie-\nWinkel: Multiplikation", "neu", fs=19)
    txt(ax, 6.0, 3.7, "+", fs=32, bold=True)
    txt(ax, 6.0, 1.7, "I-005-v3: 4 Magie-Winkel schließen\ndie halbe Fashion-Lücke", fs=19, bold=True)


# ------------------------------------------------------------------ D10
def z_a3_pythagoras(ax):
    cx, cy, r = 3.2, 2.4, 2.1
    th = np.linspace(0, np.pi / 2 + 0.3, 100)
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), color=DUNKEL, lw=2.5)
    ax.plot([cx, cx + 0.6 * r, cx + 0.6 * r], [cy, cy, cy + 0.8 * r], color=BLAU, lw=3)
    ax.plot([cx, cx + 0.6 * r], [cy, cy + 0.8 * r], color=ORANGE, lw=3.5)
    ax.plot(cx + 0.6 * r, cy + 0.8 * r, "o", color=ORANGE, ms=14, zorder=5)
    txt(ax, cx + 0.6 * r / 2, cy - 0.35, "3", fs=22, color=BLAU, bold=True)
    txt(ax, cx + 0.6 * r + 0.3, cy + 0.4 * r, "4", fs=22, color=BLAU, bold=True)
    txt(ax, cx + 0.2, cy + 0.55 * r + 0.15, "5", fs=22, color=ORANGE, bold=True)
    box(ax, 9.0, 3.8, 5.2, 1.2, "cos = 3/5,  sin = 4/5", "neu", fs=21)
    box(ax, 9.0, 2.3, 5.2, 1.2, "3² + 4² = 5²  (exakt)", "aus", fs=21)
    txt(ax, 9.0, 0.9, "auch 5-12-13, 8-15-17 …", fs=18, color=SG)


def z_a3_pythagoras_drift(ax):
    txt(ax, 3.0, 4.65, "Gleitkomma-Rundung", fs=19, bold=True, color=BLAU)
    xs = np.linspace(0, 1, 6)
    ax.plot(0.8 + xs * 4.4, 1.2 + 0.7 * xs ** 1.2 * 3, "-o", color=BLAU, lw=3, ms=9)
    txt(ax, 3.0, 0.5, "Fehler summiert sich", fs=17)
    txt(ax, 9.0, 4.65, "Pythagoras-Drehung", fs=19, bold=True, color=ORANGE)
    ax.plot(6.8 + xs * 4.4, [1.2] * 6, "-o", color=ORANGE, lw=3, ms=9)
    txt(ax, 9.0, 0.5, "Fehler bleibt null", fs=17)
    txt(ax, 6.0, 2.9, "über viele Lagen", fs=17, color=SG)
    txt(ax, 6.0, 4.1, "Skizze", fs=16, color=SG)


# ------------------------------------------------------------------ D11
def z_a3_bitstrom(ax):
    A = [1, 1, 0, 1, 1, 1, 0, 1]
    B = [0, 1, 1, 0, 1, 1, 0, 0]
    C = [a & b for a, b in zip(A, B)]
    for y, lab, v, k in [(4.0, "A = 0,75", A, "blau"), (2.9, "B = 0,5", B, "ein"), (1.4, "A UND B", C, "neu")]:
        txt(ax, 0.3, y, lab, fs=18, ha="left")
        for i, b in enumerate(v):
            box(ax, 4.3 + i * 0.85, y, 0.75, 0.75, str(b), k, fs=20)
    txt(ax, 6.0, 0.55, "3 von 8 Bits = 0,375 = 0,75 · 0,5", fs=20, bold=True, color=ORANGE)
    txt(ax, 3.0, 2.15, "UND-Gatter", fs=17, color=SG)


def z_a3_bitstrom_fehler(ax):
    ax.plot([1.2, 1.2, 8.0], [4.4, 0.9, 0.9], color=DUNKEL, lw=1.8)
    L = np.linspace(0.05, 1, 80)
    ax.plot(1.2 + L * 6.8, 0.9 + 3.2 * 0.5 / np.sqrt(L * 20 + 0.2) * 0.9, color=ORANGE, lw=4)
    txt(ax, 4.6, 0.35, "Bitstromlänge", fs=18)
    txt(ax, 0.55, 2.6, "Zufallsfehler", fs=18, rot=90)
    box(ax, 10.2, 3.6, 3.2, 1.7, "Fehler ∼ 1/√Länge\n(Skizze)", "grau", fs=17)
    box(ax, 10.2, 1.6, 3.2, 1.4, "lang = genau,\nlang = langsam", "neu", fs=17)


# ------------------------------------------------------------------ D12
def z_a3_naturgrad(ax):
    cx, cy = 4.8, 2.5
    th = np.linspace(0, 2 * np.pi, 200)
    for s in [0.55, 1.1, 1.65, 2.2]:
        ax.plot(cx + s * 2.0 * np.cos(th), cy + s * 0.55 * np.sin(th), color=GRAU, lw=2)
    ax.plot(cx, cy, "*", color=ORANGE, ms=22, zorder=6)
    zx = [cx + 3.6, cx + 2.6, cx + 2.2, cx + 1.3, cx + 1.0, cx + 0.4]
    zy = [cy + 0.85, cy - 0.45, cy + 0.4, cy - 0.2, cy + 0.2, cy]
    ax.plot(zx, zy, "-o", color=BLAU, lw=2.5, ms=7)
    ax.plot([cx + 3.6, cx], [cy + 0.85, cy], "-o", color=ORANGE, lw=3.5, ms=7)
    txt(ax, 3.2, 4.5, "Höhenlinien der Fehlerlandschaft", fs=17)
    txt(ax, 2.2, 0.8, "Standard: Zickzack", fs=18, color=BLAU, bold=True)
    txt(ax, 9.7, 1.3, "natürlich:\ndirekter", fs=18, color=ORANGE, bold=True)
    txt(ax, 6.0, 0.2, "Skizze", fs=15, color=SG)


def z_a3_naturgrad_kosten(ax):
    box(ax, 3.0, 3.7, 4.8, 1.3, "weniger Schritte", "aus", fs=21)
    box(ax, 9.0, 3.7, 4.8, 1.3, "Metrik je Schritt\nteuer", "rot", fs=20)
    txt(ax, 6.0, 3.7, "aber", fs=20, color=SG)
    txt(ax, 6.0, 1.6, "zählt nur die Summe aller Trainings-FLOPs", fs=20, bold=True)
    txt(ax, 6.0, 0.7, "Schritte × Kosten je Schritt", fs=18)


# ------------------------------------------------------------------ D13
def z_a3_popcount(ax):
    a = [1, 0, 1, 1, 0, 1, 1, 0]
    b = [1, 1, 0, 1, 0, 0, 1, 1]
    c = [x ^ y for x, y in zip(a, b)]
    for y, lab, v, k in [(4.1, "a", a, "blau"), (3.1, "b", b, "ein"), (1.9, "XOR", c, "neu")]:
        txt(ax, 0.5, y, lab, fs=20, ha="left", bold=True)
        for i, bit in enumerate(v):
            box(ax, 3.3 + i * 0.85, y, 0.75, 0.75, str(bit), k, fs=20)
    txt(ax, 6.0, 0.95, "Einsen zählen = 4", fs=21, bold=True, color=ORANGE)
    txt(ax, 6.0, 0.3, "Skalarprodukt (±1) = 8 − 2·4 = 0", fs=18)


def z_a3_popcount_kosten(ax):
    txt(ax, 3.0, 4.6, "int8-Matmul", fs=20, bold=True, color=BLAU)
    for i in range(8):
        box(ax, 0.9 + i * 0.6, 3.5, 0.55, 0.8, "×", "blau", fs=17)
    txt(ax, 3.0, 2.6, "8 Multiplikationen", fs=18)
    txt(ax, 9.0, 4.6, "Bit-Kern", fs=20, bold=True, color=ORANGE)
    box(ax, 9.0, 3.5, 3.0, 0.8, "1 XOR + Zählen", "neu", fs=18)
    txt(ax, 9.0, 2.6, "8 Werte in einem Wort", fs=18)
    txt(ax, 6.0, 1.0, "Zeit und Energie: erst auf dem Pi messbar", fs=19, bold=True)


# ------------------------------------------------------------------ D14
def z_a3_frueh(ax):
    labs = ["Lage 1", "Lage 2", "Lage 3"]
    daten = [[0.3, 0.35, 0.35], [0.5, 0.3, 0.2], [0.92, 0.05, 0.03]]
    for k, (l, d) in enumerate(zip(labs, daten)):
        x0 = 0.8 + k * 3.6
        _bal(ax, x0, 1.2, d, 2.7, 2.8, ORANGE if k == 2 else BLAU, 1.0, ["A", "B", "C"], fs=17)
        txt(ax, x0 + 1.35, 4.5, l, fs=19, bold=True)
    ax.plot([0.5, 11.9], [1.2 + 0.8 * 2.8] * 2, color=ROT, lw=2, ls="--")
    txt(ax, 11.8, 4.2, "Schwelle", fs=16, color=ROT, ha="right")
    txt(ax, 10.2, 0.25, "stopp", fs=19, color=ORANGE, bold=True)
    txt(ax, 0.7, 0.2, "Beispiel", fs=15, color=SG, ha="left")


def z_a3_frueh_energie(ax):
    box(ax, 3.0, 3.7, 4.6, 1.3, "leichte Eingabe:\nwenige Lagen", "aus", fs=20)
    box(ax, 9.0, 3.7, 4.6, 1.3, "schwere Eingabe:\nalle Lagen", "blau", fs=20)
    txt(ax, 6.0, 3.7, "→", fs=28)
    txt(ax, 6.0, 1.7, "Energie folgt der Schwierigkeit", fs=21, bold=True)
    txt(ax, 6.0, 0.8, "Schwelle bestimmt das Verhältnis", fs=18, color=SG)


# ------------------------------------------------------------------ D15
def z_a3_born_bits(ax):
    fluss(ax, 3.5, [("Eingabe\nals Bitstrom", "ein"), ("Lage 1\nUND", "neu"), ("Lage 2\nUND", "neu"), ("Zähler\nAusgabe", "aus")], h=1.7, fs=19)
    txt(ax, 6.0, 1.5, "ganzes Netz bleibt im Bitstrom", fs=21, bold=True)
    txt(ax, 6.0, 0.7, "gezählt wird erst am Ende", fs=18, color=SG)


def z_a3_born_bits_fehler(ax):
    box(ax, 3.0, 3.7, 4.8, 1.3, "+ keine Multiplizierer", "aus", fs=20)
    box(ax, 9.0, 3.7, 4.8, 1.3, "− Rauschen je Lage", "rot", fs=20)
    txt(ax, 6.0, 1.9, "Fehler summiert sich über Lagen", fs=20, bold=True)
    txt(ax, 6.0, 1.0, "längere Bitströme gleichen es aus", fs=18)


# ------------------------------------------------------------------ D16
def z_a3_delta(ax):
    txt(ax, 3.0, 4.65, "Eingabe x (8 Werte)", fs=18, bold=True)
    _zl(ax, 3.0, 3.8, [0, 0, 0, 5, 0, 0, 0, 0], w=0.7, kind="blau", fs=17, farben=["blau"] * 3 + ["neu"] + ["blau"] * 4)
    txt(ax, 3.0, 3.1, "nur Platz 4 hat sich geändert", fs=16)
    txt(ax, 9.0, 4.65, "Mischung der Änderung", fs=18, bold=True)
    _zl(ax, 9.0, 3.8, ["+", "−", "+", "−", "+", "−", "+", "−"], w=0.7, kind="neu", fs=19)
    txt(ax, 9.0, 3.1, "eine Spalte, je ± 5", fs=16)
    txt(ax, 6.0, 1.9, "neu = alt + Änderung", fs=21, bold=True)
    txt(ax, 6.0, 1.0, "wegen Linearität exakt gleich", fs=18)


def z_a3_delta_kosten(ax):
    txt(ax, 3.0, 4.6, "volle Neuberechnung", fs=19, bold=True, color=BLAU)
    for i in range(8):
        ax.add_patch(Rectangle((0.8 + i * 0.5, 2.7), 0.45, 1.4, fc=BLAU, ec="none"))
    txt(ax, 3.0, 2.2, "n · log n Schritte", fs=18)
    txt(ax, 9.0, 4.6, "nur Änderung", fs=19, bold=True, color=ORANGE)
    for i in range(8):
        ax.add_patch(Rectangle((6.8 + i * 0.5, 2.7), 0.45, 0.4 if i != 3 else 1.4, fc=ORANGE, ec="none"))
    txt(ax, 9.0, 2.2, "n Additionen je Änderung", fs=18)
    txt(ax, 6.0, 0.9, "bei vielen Änderungen lohnt es nicht", fs=19, bold=True)
