"""Grafiken der ausführlichen Folien, Gruppe 4 (D17-D28, P1-P8, F01-F03). Hilfsfunktionen aus grafiken.py sind global."""


def _ax4(ax, x0, y0, w, h, xl="", yl="", fs=17):
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color=DUNKEL, lw=1.8, zorder=3)
    if xl: txt(ax, x0 + w / 2, y0 - 0.5, xl, fs=fs)
    if yl: txt(ax, x0 - 0.4, y0 + h / 2, yl, fs=fs, rot=90)


# ------------------------------------------------------------------ D17
def z_a4_kern_koepfe(ax):
    txt(ax, 3.0, 4.6, "3 eigene Netze", bold=True, fs=19)
    for i in range(3):
        box(ax, 3.0, 3.6 - i * 1.15, 4.6, 0.95, "ganzes Netz %d" % (i + 1), "blau", fs=17)
    txt(ax, 9.0, 4.6, "1 Kern + 3 Köpfe", bold=True, fs=19)
    box(ax, 9.0, 3.1, 4.6, 1.9, "fester Kern\n(1 Mal)", "neu", fs=18)
    for i, x in enumerate([7.5, 9.0, 10.5]):
        box(ax, x, 1.55, 1.2, 0.8, "K%d" % (i + 1), "aus", fs=17)
        pf(ax, x, 2.1, x, 1.97)
    txt(ax, 3.0, 0.2, "viel Speicher", fs=18, color=SG)
    txt(ax, 9.0, 0.2, "wenig Speicher", fs=18, color=ORANGE, bold=True)


# ------------------------------------------------------------------ D18
def z_a4_nur_k(ax):
    w = np.array([0.02, 0.03, 0.30, 0.05, 0.25, 0.02, 0.20, 0.03, 0.05, 0.05])
    x0, y0, bw = 1.0, 1.2, 1.0
    for i, v in enumerate(w):
        gew = i in (2, 4, 6)
        ax.add_patch(Rectangle((x0 + i * bw + 0.1, y0), bw - 0.2, v / 0.30 * 2.6, fc=ORANGE if gew else "#D5E0EF",
                               ec=DUNKEL, lw=1.2, zorder=2))
        txt(ax, x0 + i * bw + bw / 2, y0 - 0.35, str(i + 1), fs=16)
    ax.plot([x0, x0 + 10 * bw], [y0, y0], color=DUNKEL, lw=1.5)
    txt(ax, 6.0, 4.65, "10 Klassen, Wahrscheinlichkeit z²", bold=True, fs=19)
    txt(ax, 6.0, 0.35, "nur Klassen 3, 5, 7 ausrechnen (orange)", fs=18, color=ORANGE, bold=True)
    txt(ax, 11.3, 3.2, "Rest:\nübersprungen", fs=16, color=SG)


# ------------------------------------------------------------------ D19
def z_a4_energieterm(ax):
    box(ax, 6.0, 4.1, 11.0, 1.0, "Verlust  =  Fehler  +  λ · Kosten", "neu", fs=22, bold=True)
    box(ax, 2.2, 2.2, 3.8, 1.2, "Multiplikation\nteuer, Strafe hoch", "rot", fs=17)
    box(ax, 6.0, 2.2, 3.4, 1.2, "Bitwechsel\nteuer", "weiss", fs=17)
    box(ax, 9.8, 2.2, 3.8, 1.2, "Addition\nbillig, Strafe klein", "aus", fs=17)
    for x in (2.2, 6.0, 9.8):
        pf(ax, x, 3.6, x, 2.85)
    txt(ax, 6.0, 0.8, "Das Netz lernt, billige Operationen zu bevorzugen", fs=19, bold=True)


# ------------------------------------------------------------------ D20
def z_a4_lehrer(ax):
    box(ax, 2.0, 2.5, 3.2, 1.6, "Cloud:\nLehrer trainiert\nden Kern", "blau", fs=17)
    box(ax, 6.0, 2.5, 3.0, 1.6, "fester Kern\n(eingefroren)", "neu", fs=18)
    box(ax, 10.0, 2.5, 3.2, 1.6, "Pi: lernt nur\ndie Skalen", "aus", fs=17)
    pf(ax, 3.7, 2.5, 4.4, 2.5); pf(ax, 7.6, 2.5, 8.3, 2.5)
    txt(ax, 6.0, 0.9, "Rechenlast auf dem Gerät: winziger Teil", fs=19, bold=True, color=ORANGE)
    txt(ax, 2.0, 4.4, "einmal, schwer", fs=17, color=SG)
    txt(ax, 10.0, 4.4, "oft, leicht", fs=17, color=SG)


# ------------------------------------------------------------------ D21
def z_a4_tabelle(ax):
    txt(ax, 3.0, 4.6, "Tabelle (Ausschnitt)", bold=True, fs=19)
    zs = [0, 1, 2, 3, 4, 5]
    for i, z in enumerate(zs):
        y = 3.8 - i * 0.6
        hell = z == 3
        box(ax, 1.6, y, 1.4, 0.52, "z = %d" % z, "neu" if hell else "weiss", fs=17)
        box(ax, 3.6, y, 1.4, 0.52, str(z * z), "neu" if hell else "aus", fs=17)
    box(ax, 8.0, 3.2, 3.2, 1.0, "Eingabe z = 3", "ein", fs=19)
    box(ax, 8.0, 1.5, 3.2, 1.0, "Ausgabe 9", "aus", fs=19)
    pf(ax, 8.0, 2.65, 8.0, 2.05)
    txt(ax, 10.4, 2.35, "nachschlagen,\nnicht rechnen", fs=16, ha="left", color=ORANGE, bold=True)
    pf(ax, 6.3, 3.2, 4.4, 3.2 - 0.0, color=ORANGE) if False else None
    txt(ax, 6.0, 0.35, "Beim Netz: 256 Einträge für 8-Bit-Werte", fs=18, color=SG)


# ------------------------------------------------------------------ D22
def z_a4_seed(ax):
    box(ax, 1.7, 3.6, 2.6, 1.0, "Seed\n(32 Bit)", "neu", fs=18)
    box(ax, 5.2, 3.6, 2.8, 1.0, "Zufallsgenerator", "grau", fs=17)
    box(ax, 9.3, 3.6, 4.0, 1.0, "Vorzeichen +\nPermutation", "blau", fs=17)
    pf(ax, 3.05, 3.6, 3.75, 3.6); pf(ax, 6.65, 3.6, 7.25, 3.6)
    txt(ax, 6.0, 2.4, "auf jedem Gerät identisch neu erzeugt", fs=18, bold=True, color=ORANGE)
    box(ax, 3.2, 1.0, 5.4, 0.9, "gespeichert: Seed + kleine Köpfe", "aus", fs=17)
    box(ax, 9.6, 1.0, 4.4, 0.9, "sonst: ganze Mischung", "rot", fs=17)


# ------------------------------------------------------------------ D23
def z_a4_cache(ax):
    _ax4(ax, 1.3, 1.0, 9.6, 3.3, "Modellgröße", "Energie je Vorhersage")
    t = np.linspace(0, 1, 60)
    y = 0.15 + 0.25 * t + np.where(t > 0.5, 0.35, 0.0) + np.where(t > 0.5, 0.25 * (t - 0.5), 0)
    ax.plot(1.3 + t * 9.6, 1.0 + y / 1.0 * 3.0 * 0.95, color=ORANGE, lw=4, zorder=4)
    ax.plot([6.1, 6.1], [1.0, 4.3], color=SG, lw=2.5, ls="--", zorder=2)
    txt(ax, 3.7, 4.55, "passt in den Cache", fs=17, color=ORANGE, bold=True)
    txt(ax, 8.6, 4.55, "RAM-Zugriffe", fs=17, color=SG)
    txt(ax, 6.1, 0.2, "Cache-Grenze (etwa 1 MB)", fs=17, color=SG)


# ------------------------------------------------------------------ D24
def z_a4_bitebenen(ax):
    bits = [1, 0, 1, 0, 1, 1, 0, 1]
    wts = [128, 64, 32, 16, 8, 4, 2, 1]
    teil = [128, 128, 160, 160, 168, 172, 172, 173]
    txt(ax, 6.0, 4.7, "Zahl 173 in Bitebenen", bold=True, fs=19)
    for i in range(8):
        x = 1.0 + i * 1.3 + 0.6
        box(ax, x, 3.9, 1.0, 0.7, str(bits[i]), "neu" if i < 3 else "weiss", fs=19)
        txt(ax, x, 3.35, str(wts[i]), fs=14, color=SG)
        ax.add_patch(Rectangle((x - 0.4, 0.9), 0.8, teil[i] / 173 * 1.9, fc="#D5E0EF" if i != 2 else ORANGE, ec=DUNKEL, lw=1.2, zorder=2))
    ax.plot([1.0, 11.4], [0.9, 0.9], color=DUNKEL, lw=1.5)
    txt(ax, 6.0, 0.4, "Näherung nach 1, 2, … 8 Ebenen", fs=17, color=SG)
    txt(ax, 3.6, 3.0, "", fs=14)
    txt(ax, 9.4, 3.2, "schon grob richtig:\nggf. Stopp", fs=16, color=ORANGE, bold=True)


# ------------------------------------------------------------------ D25
def z_a4_waechter(ax):
    box(ax, 1.4, 3.0, 2.0, 1.2, "Eingabe", "ein", fs=18)
    box(ax, 4.4, 3.0, 2.6, 1.2, "Mini-Netz\n(wacht)", "neu", fs=18)
    pf(ax, 2.5, 3.0, 3.05, 3.0)
    box(ax, 9.3, 4.1, 3.4, 0.9, "sicher: fertig", "aus", fs=18)
    box(ax, 9.3, 1.9, 3.4, 0.9, "unsicher: groß", "blau", fs=18)
    pf(ax, 5.8, 3.4, 7.5, 4.0); pf(ax, 5.8, 2.6, 7.5, 2.0)
    txt(ax, 6.2, 4.45, "p groß", fs=17, color=ORANGE, bold=True)
    txt(ax, 6.2, 1.5, "p klein", fs=17, color=SG)
    txt(ax, 6.0, 0.4, "Das große Modell schläft meistens", fs=19, bold=True)


# ------------------------------------------------------------------ D26
def z_a4_schwarm(ax):
    pos = [(1.5, 3.6), (4.5, 3.6), (1.5, 1.4), (4.5, 1.4)]
    for i, (x, y) in enumerate(pos):
        box(ax, x, y, 1.4, 0.9, "Pi %d" % (i + 1), "ein", fs=17)
    for a, b in [(0, 1), (0, 2), (1, 3), (2, 3), (0, 3), (1, 2)]:
        ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=SG, lw=1.5, zorder=1)
    txt(ax, 3.0, 0.4, "tauschen nur Stichproben", fs=17, color=ORANGE, bold=True)
    txt(ax, 9.5, 4.7, "Übertragung", bold=True, fs=19)
    ax.add_patch(Rectangle((7.7, 1.0), 1.4, 3.0, fc="#D5E0EF", ec=DUNKEL, zorder=2))
    ax.add_patch(Rectangle((10.1, 1.0), 1.4, 0.5, fc=ORANGE, ec=DUNKEL, zorder=2))
    ax.plot([7.4, 11.8], [1.0, 1.0], color=DUNKEL, lw=1.5)
    txt(ax, 8.4, 0.55, "Gewichte", fs=16); txt(ax, 10.8, 0.55, "Stichproben", fs=16)
    txt(ax, 9.5, 4.2, "Skizze, nicht gemessen", fs=14, color=SG)


# ------------------------------------------------------------------ D27
def z_a4_pico(ax):
    txt(ax, 6.0, 4.7, "Ein Hadamard-Schritt: nur + und −", bold=True, fs=19)
    box(ax, 1.6, 3.2, 1.0, 0.8, "3", "ein", fs=20); box(ax, 1.6, 1.8, 1.0, 0.8, "1", "ein", fs=20)
    box(ax, 6.0, 3.2, 1.6, 0.8, "3 + 1 = 4", "aus", fs=18); box(ax, 6.0, 1.8, 1.6, 0.8, "3 − 1 = 2", "aus", fs=18)
    for ya in (3.2, 1.8):
        for yb in (3.2, 1.8):
            ax.plot([2.2, 5.2], [ya, yb], color=SG if ya != yb else ORANGE, lw=2.2 if ya == yb else 1.5, zorder=1)
    box(ax, 10.2, 2.5, 3.0, 1.9, "Pico:\n264 KB RAM\nkeine FPU", "neu", fs=17)
    txt(ax, 6.0, 0.6, "keine Multiplikation nötig", fs=19, bold=True, color=ORANGE)


# ------------------------------------------------------------------ D28
def z_a4_pareto(ax):
    for x0, kopf, ist in [(0.9, "Ein Punkt", False), (6.9, "Ganze Front", True)]:
        _ax4(ax, x0, 1.0, 4.6, 3.1, "Energie (Joule)", "Genauigkeit", fs=16)
        txt(ax, x0 + 2.3, 4.6, kopf, bold=True, fs=19)
    ax.plot([2.8], [3.0], "o", color=ORANGE, ms=18, zorder=5)
    t = np.linspace(0, 1, 40)
    ax.plot(6.9 + t * 4.6, 1.0 + (0.3 + 0.65 * np.sqrt(t)) * 3.1 * 0.9, color=ORANGE, lw=4, zorder=4)
    ax.plot(6.9 + t * 4.6, 1.0 + (0.1 + 0.8 * np.sqrt(np.clip(t - 0.25, 0, 1) / 0.75)) * 3.1 * 0.9 * (t > 0.2), color=BLAU, lw=4, zorder=4)
    txt(ax, 10.6, 3.55, "QIRE", fs=16, color=ORANGE, bold=True)
    txt(ax, 10.7, 1.9, "dicht", fs=16, color=BLAU, bold=True)
    txt(ax, 9.2, 0.2, "Skizze: Form noch offen", fs=14, color=SG)


# ------------------------------------------------------------------ P1
def z_a4_born_zeilen(ax):
    txt(ax, 4.0, 4.7, "Länge² je Spalte", bold=True, fs=19)
    w = [8, 1, 1]
    for i, v in enumerate(w):
        ax.add_patch(Rectangle((1.0 + i * 2.0, 1.2), 1.4, v / 8 * 2.8, fc=ORANGE if i == 0 else "#D5E0EF", ec=DUNKEL, lw=1.2, zorder=2))
        txt(ax, 1.7 + i * 2.0, 0.8, "Spalte %d" % (i + 1), fs=14)
        txt(ax, 1.7 + i * 2.0, 1.2 + v / 8 * 2.8 + 0.3, str(v), fs=17, bold=True)
    ax.plot([0.8, 7.0], [1.2, 1.2], color=DUNKEL, lw=1.5)
    box(ax, 9.6, 3.6, 4.0, 1.4, "Ziehung mit\nWahrscheinlichkeit\n8/10, 1/10, 1/10", "neu", fs=16)
    box(ax, 9.6, 1.6, 4.0, 1.2, "Summe = 10\n(zum Normieren)", "grau", fs=16)
    pf(ax, 9.6, 2.9, 9.6, 2.3)


def z_a4_rotation_flach(ax):
    txt(ax, 3.0, 4.7, "vor der Rotation", bold=True, fs=18)
    txt(ax, 9.0, 4.7, "nach der Rotation", bold=True, fs=18)
    vor = [0.05, 0.9, 0.05, 0.05, 0.05, 0.1, 0.05, 0.05]
    nach = [0.4, 0.5, 0.45, 0.5, 0.4, 0.55, 0.45, 0.5]
    for x0, v, c in [(0.8, vor, "#D5E0EF"), (6.8, nach, ORANGE)]:
        for i, a in enumerate(v):
            ax.add_patch(Rectangle((x0 + i * 0.65, 1.2), 0.5, a * 3.2, fc=c, ec=DUNKEL, lw=1.0, zorder=2))
        ax.plot([x0 - 0.1, x0 + 5.3], [1.2, 1.2], color=DUNKEL, lw=1.5)
    pf(ax, 5.6, 2.6, 6.4, 2.6)
    txt(ax, 3.0, 0.5, "wenige große Einträge", fs=16, color=SG)
    txt(ax, 9.0, 0.5, "gleichmäßig, Stichprobe stabiler", fs=16, color=ORANGE, bold=True)


# ------------------------------------------------------------------ P2
def z_a4_schatten(ax):
    txt(ax, 2.0, 4.7, "wenige\nZufallsmessungen", fs=17, bold=True)
    for i, b in enumerate(["X", "Z", "Y", "Z", "X"]):
        box(ax, 0.8 + (i % 2) * 2.4 + 0.0, 3.4 - (i // 2) * 0.85, 0.9, 0.65, b, "ein", fs=16)
    box(ax, 5.2, 2.5, 2.0, 1.5, "gemeinsame\nSkizze", "neu", fs=17)
    pf(ax, 3.6, 2.5, 4.1, 2.5)
    for k, y in enumerate([4.2, 3.4, 2.6, 1.8, 1.0]):
        box(ax, 10.2, y, 3.0, 0.62, "Score %d" % (k + 1), "aus", fs=15)
        pf(ax, 6.3, 2.5, 8.6, y)
    txt(ax, 6.0, 0.25, "viele Werte aus einer kleinen Skizze", fs=17, bold=True, color=ORANGE)


# ------------------------------------------------------------------ P3
def z_a4_budget(ax):
    txt(ax, 6.0, 4.75, "Rang nach Verschränkung", fs=19, bold=True)
    ent = [0.3, 1.0, 0.6]
    ran = [0.7, 2.0, 1.3]
    for i, (e, r) in enumerate(zip(ent, ran)):
        x = 2.0 + i * 4.0
        txt(ax, x, 4.1, "Position %d" % (i + 1), fs=16)
        ax.add_patch(Rectangle((x - 0.9, 2.9), 1.8 * e, 0.4, fc=BLAU, ec="none", zorder=2))
        txt(ax, x, 3.5, "Entropie", fs=14, color=SG)
        box(ax, x, 1.6, r, r * 0.75, "", "neu", fs=14)
    txt(ax, 6.0, 0.25, "Summe der Boxen = festes Gesamtbudget", fs=17, color=SG)


# ------------------------------------------------------------------ P4
def z_a4_mera_baum(ax):
    yl = [0.6, 1.8, 3.0, 4.2]
    n = [8, 4, 2, 1]
    for lv in range(4):
        xs = np.linspace(1.5, 10.5, n[lv]) if n[lv] > 1 else [6.0]
        step = 9.0 / (n[lv]) if n[lv] > 1 else 0
        xs = [1.5 + (i + 0.5) * 9.0 / n[lv] for i in range(n[lv])]
        for x in xs:
            ax.add_patch(Circle((x, yl[lv]), 0.22, fc=ORANGE if lv else "#D5E0EF", ec=DUNKEL, zorder=4))
        if lv < 3:
            nxt = [1.5 + (i + 0.5) * 9.0 / n[lv + 1] for i in range(n[lv + 1])]
            for j, xn in enumerate(nxt):
                for k in (2 * j, 2 * j + 1):
                    ax.plot([xs[k], xn], [yl[lv] + 0.22, yl[lv + 1] - 0.22], color=SG, lw=1.8, zorder=2)
    txt(ax, 11.4, 0.6, "8 Wörter", fs=15, ha="center"); txt(ax, 11.4, 1.8, "4", fs=15)
    txt(ax, 11.4, 3.0, "2", fs=15); txt(ax, 11.4, 4.2, "1", fs=15)
    txt(ax, 6.0, 4.75, "", fs=1)
    txt(ax, 0.9, 2.4, "3 Stufen\nfür 8", fs=15, color=ORANGE, bold=True)


# ------------------------------------------------------------------ P5
def z_a4_sweep(ax):
    for i in range(4):
        box(ax, 1.5 + i * 3.0, 3.2, 2.0, 1.0, "Lage %d" % (i + 1), "neu" if i == 1 else "weiss", fs=18)
    ax.annotate("", xy=(10.6, 2.2), xytext=(1.5, 2.2), arrowprops=dict(arrowstyle="->", lw=3, color=ORANGE))
    ax.annotate("", xy=(1.5, 1.4), xytext=(10.6, 1.4), arrowprops=dict(arrowstyle="->", lw=3, color=BLAU))
    txt(ax, 6.0, 2.2 + 0.4, "hin: Lage für Lage lösen", fs=16, color=ORANGE, bold=True)
    txt(ax, 6.0, 1.4 - 0.4, "zurück: noch einmal", fs=16, color=BLAU, bold=True)
    txt(ax, 6.0, 0.15, "je Lage: kleinste Quadrate, kein Rückwärtslauf", fs=16, color=SG)


# ------------------------------------------------------------------ P6
def z_a4_interferenz(ax):
    txt(ax, 3.2, 4.7, "Summe der Quadrate", bold=True, fs=18)
    txt(ax, 9.2, 4.7, "Quadrat der Summe", bold=True, fs=18)
    box(ax, 3.2, 3.5, 4.8, 0.9, "(+1)² + (−1)² = 2", "blau", fs=18)
    box(ax, 3.2, 2.3, 4.8, 0.9, "(+1)² + (+1)² = 2", "blau", fs=18)
    box(ax, 9.2, 3.5, 4.8, 0.9, "(+1 − 1)² = 0", "neu", fs=18)
    box(ax, 9.2, 2.3, 4.8, 0.9, "(+1 + 1)² = 4", "neu", fs=18)
    txt(ax, 3.2, 1.2, "Vorzeichen egal", fs=17, color=SG)
    txt(ax, 9.2, 1.2, "löscht aus / verstärkt", fs=17, color=ORANGE, bold=True)
    txt(ax, 6.0, 0.4, "Interferenz = Vorzeichen zählen", fs=19, bold=True)


# ------------------------------------------------------------------ P7
def z_a4_lindblad(ax):
    _ax4(ax, 1.3, 1.0, 9.8, 3.5, "Zeitschritte", "Größe des Zustands")
    t = np.linspace(0, 1, 50)
    ax.plot(1.3 + t * 9.8, 1.0 + (0.45 + 0 * t) * 3.5, color=BLAU, lw=4, zorder=4)
    ax.plot(1.3 + t * 9.8, 1.0 + (0.45 * np.exp(-2.2 * t) + 0.07) * 3.5, color=ORANGE, lw=4, zorder=4)
    ax.plot(1.3 + t * 9.8, 1.0 + np.clip(0.2 * np.exp(2.0 * t), 0, 1) * 3.5, color=ROT, lw=3, ls="--", zorder=4)
    txt(ax, 8.4, 2.8, "rein unitär: bleibt gleich", fs=15, color=BLAU)
    txt(ax, 8.2, 1.5, "mit Dämpfung: klingt ab", fs=15, color=ORANGE, bold=True)
    txt(ax, 3.8, 4.5, "instabil: explodiert", fs=15, color=ROT)
    txt(ax, 6.0, 0.15, "Skizze", fs=13, color=SG)


# ------------------------------------------------------------------ P8
def z_a4_dequant(ax):
    box(ax, 2.0, 3.6, 3.4, 1.2, "Quanten-\nAlgorithmus", "ein", fs=18)
    box(ax, 6.0, 3.6, 3.0, 1.2, "Tang:\nklassisch nachbauen", "neu", fs=16)
    box(ax, 10.0, 3.6, 3.4, 1.2, "schneller\nklassischer Algo", "aus", fs=18)
    pf(ax, 3.8, 3.6, 4.4, 3.6); pf(ax, 7.6, 3.6, 8.2, 3.6)
    box(ax, 3.3, 1.3, 5.4, 1.1, "Quantenphysik = Ideengeber", "weiss", fs=17)
    box(ax, 9.3, 1.3, 5.0, 1.1, "Ausführung klassisch", "weiss", fs=17)
    txt(ax, 6.0, 0.25, "quanten-inspirierter Vorteil", fs=18, bold=True, color=ORANGE)


# ------------------------------------------------------------------ F01
def z_a4_lagen_zahl(ax):
    _ax4(ax, 1.3, 1.0, 9.0, 3.4, "Zahl der Lagen k (n = 8)", "Parameter")
    for k in range(1, 9):
        h = 8 * k / 64 * 3.0
        ax.add_patch(Rectangle((1.5 + (k - 1) * 1.1, 1.0), 0.8, h, fc=ORANGE if k < 8 else "#D5E0EF", ec=DUNKEL, lw=1.0, zorder=2))
        txt(ax, 1.9 + (k - 1) * 1.1, 0.75, str(k), fs=15)
    ax.plot([1.3, 10.3], [4.0, 4.0], color=BLAU, lw=3, ls="--", zorder=3)
    txt(ax, 11.2, 4.0, "dicht:\n64", fs=16, color=BLAU, bold=True)
    txt(ax, 4.0, 4.5, "je Lage 8 Zahlen: k·8", fs=16, color=ORANGE, bold=True)


# ------------------------------------------------------------------ F02
def z_a4_kernrechnung(ax):
    txt(ax, 6.0, 4.7, "a = (1, 2),  b = (3, 1)", bold=True, fs=19)
    box(ax, 3.0, 3.4, 5.2, 1.0, "a·b = 3 + 2 = 5", "ein", fs=19)
    box(ax, 3.0, 1.9, 5.2, 1.0, "Quadrat: 5² = 25", "neu", fs=19)
    pf(ax, 3.0, 2.85, 3.0, 2.45)
    box(ax, 9.3, 3.4, 4.6, 1.0, "Merkmale z²\nerst, dann a·b", "blau", fs=16)
    box(ax, 9.3, 1.9, 4.6, 1.0, "9 + 12 + 4 = 25", "aus", fs=19)
    pf(ax, 9.3, 2.85, 9.3, 2.45)
    txt(ax, 6.0, 0.8, "beide Wege: gleiche Zahl 25", fs=19, bold=True, color=ORANGE)


# ------------------------------------------------------------------ F03
def z_a4_sampl_fehler(ax):
    _ax4(ax, 1.3, 1.0, 9.0, 3.4, "Stichproben s", "Fehler")
    t = np.linspace(1, 64, 100)
    ax.plot(1.3 + t / 64 * 9.0, 1.0 + 3.0 / np.sqrt(t), color=ORANGE, lw=4, zorder=4)
    for s, f in [(4, "1/2"), (16, "1/4"), (64, "1/8")]:
        x = 1.3 + s / 64 * 9.0
        y = 1.0 + 3.0 / np.sqrt(s)
        ax.plot([x], [y], "o", color=DUNKEL, ms=11, zorder=5)
        txt(ax, x, 0.6, "s=%d" % s, fs=14)
        txt(ax, x + 0.1, y + 0.5, f, fs=16, bold=True)
    txt(ax, 8.0, 3.5, "4-mal so viele\nProben: halber Fehler", fs=16, color=ORANGE, bold=True)
