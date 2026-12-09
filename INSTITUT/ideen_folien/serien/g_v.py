"""Grafiken der Serie V. Hilfsfunktionen aus grafiken.py stehen als globale Namen bereit."""


def _kurve(ax, x0, y0, xs, ys, farbe, lw=3.5, ls="-"):
    ax.plot(x0 + np.array(xs), y0 + np.array(ys), color=farbe, lw=lw, ls=ls, zorder=4)


def _achsen(ax, x0=1.2, y0=0.9, w=6.0, h=3.4, xl="", yl=""):
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color=DUNKEL, lw=1.5, zorder=2)
    if xl:
        txt(ax, x0 + w / 2, y0 - 0.78, xl, fs=17)
    if yl:
        txt(ax, x0 - 0.5, y0 + h / 2, yl, fs=17, rot=90)


def z_v_flopgleich(ax):
    box(ax, 2.0, 3.6, 3.0, 1.1, "Ks\n49.162 Par.", "neu", fs=18)
    box(ax, 2.0, 1.6, 3.0, 1.1, "Kklein\n≈ 49.700 Par.", "blau", fs=18)
    txt(ax, 4.6, 3.6, "viel\nRechnung", fs=17, color=SG)
    txt(ax, 4.6, 1.6, "wenig\nRechnung", fs=17, color=SG)
    box(ax, 8.2, 3.6, 3.6, 1.1, "Kklein-F: gleiche FLOPs", "neu", fs=18)
    box(ax, 8.2, 1.6, 3.6, 1.1, "mehr Parameter", "aus", fs=18)
    pf(ax, 8.2, 3.0, 8.2, 2.2)
    txt(ax, 6.4, 4.7, "neuer starker Gegner", fs=17, color=ORANGE, bold=True)


def z_v_gitterrand(ax):
    _achsen(ax, xl="Epochen", yl="Genauigkeit")
    xs = [1.4, 2.4, 3.4, 4.4]
    for x, v in zip(xs, [1.4, 2.4, 3.1, 3.5]):
        ax.add_patch(Circle((x + 0.6, 0.9 + v - 0.2), 0.12, fc=BLAU, ec="none", zorder=5))
    _kurve(ax, 0, 0, [2.0, 3.0, 4.0, 5.0], [1.2, 2.2, 2.9, 3.3], BLAU)
    ax.plot([5.0, 5.0], [0.9, 4.3], color=ROT, lw=3, ls="--", zorder=3)
    txt(ax, 5.0, 4.6, "Gitterende 48", color=ROT, fs=17, bold=True)
    for lab, x in [("24", 2.0), ("36", 3.0), ("48", 5.0)]:
        txt(ax, x, 0.45, lab, fs=15)
    pf(ax, 7.6, 2.6, 8.8, 2.6)
    box(ax, 10.2, 2.6, 3.0, 1.6, "Gitter\n96 → 192", "neu", fs=19)


def z_v_orth_kopf(ax):
    box(ax, 1.5, 2.5, 2.2, 1.2, "Bild-\nmerkmale", "ein", fs=18)
    pf(ax, 2.7, 2.5, 3.6, 2.5)
    box(ax, 5.4, 3.8, 3.0, 1.0, "Hadamard", "neu", fs=19)
    box(ax, 5.4, 1.2, 3.0, 1.0, "Zufalls-Orth.", "blau", fs=19)
    pf(ax, 3.2, 2.8, 3.9, 3.7)
    pf(ax, 3.2, 2.2, 3.9, 1.3)
    pf(ax, 7.0, 3.8, 8.2, 2.9)
    pf(ax, 7.0, 1.2, 8.2, 2.1)
    box(ax, 10.0, 2.5, 3.2, 1.4, "z² + linear\ngleich gut?", "aus", fs=18)


def z_v_aktiv_kopf(ax):
    for i, (t, k) in enumerate([("z²", "neu"), ("GELU", "blau"), ("relu²", "ein")]):
        box(ax, 2.0, 4.0 - i * 1.4, 2.4, 0.9, t, k, fs=19)
        pf(ax, 3.3, 4.0 - i * 1.4, 5.0, 2.6 + (1 - i) * 0.1)
    box(ax, 6.4, 2.6, 2.6, 1.6, "gleicher\nKopf Ks", "grau", fs=19)
    pf(ax, 7.8, 2.6, 8.8, 2.6)
    box(ax, 10.4, 2.6, 3.0, 1.4, "nur die\nAktivierung", "aus", fs=18)


def z_v_ptq_n10(ax):
    txt(ax, 2.4, 4.5, "n = 5", bold=True, fs=19)
    txt(ax, 8.2, 4.5, "n = 10", bold=True, fs=19, color=ORANGE)
    for i in range(5):
        ax.add_patch(Rectangle((0.8 + i * 0.6, 1.6), 0.45, 2.4, fc=BLAU, ec="none", zorder=3))
    txt(ax, 2.4, 1.0, "beste Aussage: p ≥ 0,094", fs=17)
    for i in range(10):
        ax.add_patch(Rectangle((6.0 + i * 0.4, 1.6), 0.3, 2.4, fc=ORANGE, ec="none", zorder=3))
    txt(ax, 8.2, 1.0, "H2 sicherbar", fs=17)
    pf(ax, 4.5, 2.8, 5.6, 2.8)
    box(ax, 5.1, 4.5, 3.0, 0.7, "Rate nach oben offen", "neu", fs=15)


def z_v_qat(ax):
    box(ax, 1.9, 3.5, 2.8, 1.0, "PTQ: erst\ntrainieren", "blau", fs=18)
    pf(ax, 3.3, 3.5, 4.3, 3.5)
    box(ax, 5.6, 3.5, 2.2, 1.0, "dann\nrunden", "grau", fs=18)
    box(ax, 1.9, 1.5, 2.8, 1.0, "QAT: Rotation\nim Training", "neu", fs=18)
    pf(ax, 3.3, 1.5, 4.3, 1.5)
    box(ax, 5.6, 1.5, 2.2, 1.0, "4 Stufen\n(2 Bit)", "neu", fs=18)
    pf(ax, 6.8, 3.5, 8.4, 2.7)
    pf(ax, 6.8, 1.5, 8.4, 2.3)
    box(ax, 10.2, 2.5, 3.0, 1.5, "Klein-4Bit\nschlagen?", "aus", fs=18)


def z_v_trainflop(ax):
    _achsen(ax, xl="Trainings-FLOPs", yl="bpc")
    _kurve(ax, 0.9, 0, [0.4, 1.4, 2.8, 4.2, 5.6], [3.0, 2.2, 1.7, 1.45, 1.35], BLAU)
    _kurve(ax, 0.9, 0, [0.4, 1.4, 2.8, 4.2, 5.6], [3.2, 2.5, 1.9, 1.55, 1.3], ORANGE, ls="--")
    ax.plot([4.6, 4.6], [0.9, 4.3], color=DUNKEL, lw=2, ls=":", zorder=3)
    txt(ax, 4.6, 4.6, "gleiche FLOPs", fs=17)
    txt(ax, 9.6, 3.6, "Klein-4Bit", color=BLAU, fs=18, bold=True)
    txt(ax, 9.6, 2.5, "QAT-Rot", color=ORANGE, fs=18, bold=True)


def z_v_stufen(ax):
    txt(ax, 3.0, 4.6, "bisher: 3 Stufen", fs=18, bold=True)
    for i in range(3):
        ax.add_patch(Rectangle((1.6, 1.0 + i * 1.0), 2.8, 0.7, fc=BLAU, ec=DUNKEL, zorder=3))
    ax.add_patch(Rectangle((1.6, 4.0), 2.8, 0.0, fc="none"))
    kreuz(ax, 3.0, 4.1, 0.0, 0.0)
    txt(ax, 9.0, 4.6, "richtig: 4 Stufen", fs=18, bold=True, color=ORANGE)
    for i in range(4):
        ax.add_patch(Rectangle((7.6, 0.8 + i * 0.9), 2.8, 0.65, fc=ORANGE, ec=DUNKEL, zorder=3))
    pf(ax, 4.7, 2.2, 7.3, 2.2)
    txt(ax, 6.0, 2.6, "2 Bit", fs=17)


def z_v_orbit(ax):
    box(ax, 2.0, 3.7, 3.0, 1.0, "Orbit-8D", "neu", fs=19)
    box(ax, 2.0, 2.4, 3.0, 1.0, "E8", "blau", fs=19)
    box(ax, 2.0, 1.1, 3.0, 1.0, "Zufallsorbit", "grau", fs=19)
    for y in (3.7, 2.4, 1.1):
        pf(ax, 3.6, y, 5.6, 2.4)
    box(ax, 7.2, 2.4, 2.4, 1.6, "gleiche\nBytes", "aus", fs=19)
    pf(ax, 8.5, 2.4, 9.5, 2.4)
    txt(ax, 11.0, 2.4, "TOST\n±0,02 bpc", fs=18, bold=True)


def z_v_sz_lk(ax):
    box(ax, 2.2, 3.7, 3.4, 1.0, "Sz (Fastfood+z²)", "neu", fs=18)
    box(ax, 2.2, 2.4, 3.4, 1.0, "Di_z2 (alt, schwach)", "grau", fs=17)
    box(ax, 2.2, 1.1, 3.4, 1.0, "Lk_z2-ideal (neu)", "blau", fs=17)
    kreuz(ax, 4.55, 2.4, 0.2, 0.2, SG)
    box(ax, 9.0, 3.2, 4.0, 1.0, "gleiche ideale Operationen", "aus", fs=18)
    pf(ax, 3.9, 1.1, 7.0, 2.8)
    pf(ax, 3.9, 3.7, 7.0, 3.4)
    txt(ax, 9.0, 1.4, "stärkster Gegner zuerst", fs=18, color=ORANGE, bold=True)


def z_v_kernel(ax):
    txt(ax, 3.0, 4.6, "heute: Torch", fs=18, bold=True)
    ax.add_patch(Rectangle((1.4, 0.9), 1.2, 0.6, fc=BLAU, ec="none", zorder=3))
    ax.add_patch(Rectangle((3.4, 0.9), 1.2, 3.2, fc=BLAU, ec="none", zorder=3))
    txt(ax, 2.0, 0.55, "dicht", fs=15)
    txt(ax, 4.0, 0.55, "Sz", fs=15)
    txt(ax, 7.0, 2.5, "→", fs=34)
    txt(ax, 9.4, 4.6, "mit C-Kernel", fs=18, bold=True, color=ORANGE)
    ax.add_patch(Rectangle((8.2, 0.9), 1.2, 1.4, fc=BLAU, ec="none", zorder=3))
    ax.add_patch(Rectangle((10.2, 0.9), 1.2, 0.8, fc=ORANGE, ec="none", zorder=3))
    txt(ax, 8.8, 0.55, "dicht", fs=15)
    txt(ax, 10.8, 0.55, "Sz", fs=15)


def z_v_wenigdaten(ax):
    _achsen(ax, xl="Datenmenge", yl="bpc")
    _kurve(ax, 0.9, 0, [0.5, 1.8, 3.2, 4.8, 5.6], [3.6, 2.7, 2.1, 1.7, 1.5], BLAU)
    _kurve(ax, 0.9, 0, [0.5, 1.8, 3.2, 4.8, 5.6], [3.2, 2.4, 1.95, 1.75, 1.65], ORANGE)
    txt(ax, 9.6, 3.7, "dicht", color=BLAU, bold=True, fs=19)
    txt(ax, 9.6, 2.8, "Sz", color=ORANGE, bold=True, fs=19)
    txt(ax, 9.8, 1.5, "Sz vorn bei\nwenig Text", fs=17)


def z_v_z2_gelu(ax):
    _achsen(ax, xl="Trainingsschritte T", yl="z² − GELU")
    ax.plot([1.2, 7.2], [2.6, 2.6], color=SG, lw=1.5, ls="--", zorder=2)
    _kurve(ax, 0.9, 0, [0.4, 1.8, 3.2, 4.8, 5.8], [4.0, 3.5, 2.9, 2.4, 2.0], ORANGE)
    txt(ax, 9.7, 4.0, "kurz: z² vorn", fs=18, color=ORANGE, bold=True)
    txt(ax, 9.7, 1.4, "lang: kippt?", fs=18, color=ROT, bold=True)


def z_v_kurzbudget(ax):
    ax.add_patch(Rectangle((1.2, 0.9), 2.0, 3.4, fc=P_NEU, ec="none", zorder=1))
    _achsen(ax, xl="Schritte", yl="Verlust")
    _kurve(ax, 0.9, 0, [0.3, 1.0, 2.0, 3.5, 5.5], [3.6, 2.3, 1.9, 1.6, 1.4], BLAU)
    _kurve(ax, 0.9, 0, [0.3, 1.0, 2.0, 3.5, 5.5], [3.1, 1.9, 1.7, 1.55, 1.4], ORANGE)
    txt(ax, 2.2, 4.6, "Zielregime", fs=17, bold=True, color=ORANGE)
    txt(ax, 9.7, 3.4, "Struktur", color=ORANGE, bold=True, fs=19)
    txt(ax, 9.7, 2.4, "dicht", color=BLAU, bold=True, fs=19)


def z_v_lagen(ax):
    _achsen(ax, xl="Lagen", yl="Verlust")
    pts = [(1.8, 3.5), (2.9, 2.7), (4.3, 2.2), (6.2, 1.9)]
    _kurve(ax, 0, 0, [p[0] for p in pts], [p[1] for p in pts], ORANGE)
    for i, (x, y) in enumerate(pts):
        ax.add_patch(Circle((x + 1.2 - 1.2 + 0.0, y + 0.0), 0.0, fc="none"))
        ax.add_patch(Circle((x, y), 0.14, fc=ORANGE if i < 3 else "white", ec=ORANGE, lw=2.5, zorder=6))
    ax.plot([1.2, 7.2], [1.6, 1.6], color=BLAU, lw=2.5, ls="--", zorder=3)
    txt(ax, 8.6, 1.6, "lora_r1", color=BLAU, bold=True, fs=18, ha="left")
    for lab, x in [("10", 1.8), ("20", 2.9), ("40", 4.3), ("80", 6.2)]:
        txt(ax, x, 0.55, lab, fs=15)
    txt(ax, 6.2, 3.1, "neu", fs=16, color=ORANGE)


def z_v_budget600(ax):
    for i, (v, k) in enumerate([(3.2, BLAU), (2.5, ORANGE), (2.0, ORANGE)]):
        pass
    xs = [2.2, 4.2, 6.2, 8.2]
    labs = ["L10\n300", "L10\n600", "L40\n300", "L40\n600"]
    hs = [3.0, 2.6, 2.0, 1.7]
    cols = [ORANGE, ORANGE, ORANGE, ORANGE]
    for x, h, l in zip(xs, hs, labs):
        ax.add_patch(Rectangle((x - 0.6, 0.9), 1.2, h, fc=ORANGE, ec="none", zorder=3))
        txt(ax, x, 0.45, l, fs=14)
    ax.plot([1.2, 9.4], [1.2, 1.2], color=BLAU, lw=2.5, ls="--", zorder=4)
    txt(ax, 10.6, 1.2, "lora_r1", color=BLAU, bold=True, fs=18)
    txt(ax, 6.0, 4.6, "Verlust: Lücke zu LoRA bei mehr Schritten?", fs=18)
    kreuz(ax, 4.2, 3.9, 0.0, 0.0)


def z_v_adapter_flop(ax):
    box(ax, 2.0, 3.6, 3.0, 1.0, "FF-Adapter", "neu", fs=19)
    box(ax, 2.0, 2.3, 3.0, 1.0, "LoRA gleiche\nParameter", "blau", fs=17)
    box(ax, 2.0, 1.0, 3.0, 1.0, "LoRA gleiche\nFLOPs", "ein", fs=17)
    txt(ax, 6.4, 3.6, "80,3 M", fs=18, bold=True)
    txt(ax, 6.4, 2.3, "1,18 M", fs=18, bold=True)
    txt(ax, 6.4, 1.0, "= FF", fs=18, bold=True)
    txt(ax, 9.6, 3.6, "FLOPs je Token", fs=17, color=SG)
    box(ax, 10.0, 1.7, 3.6, 1.0, "Pareto, nicht Budget", "aus", fs=17)


def z_v_zielkonflikt(ax):
    _achsen(ax, xl="Parameter", yl="Information + Genauigkeit")
    ax.plot([1.6, 1.6], [0.9, 4.3], color=ROT, lw=2.5, ls=":", zorder=3)
    ax.plot([6.4, 6.4], [0.9, 4.3], color=ORANGE, lw=2.5, ls=":", zorder=3)
    txt(ax, 1.9, 4.6, "384", fs=17, color=ROT, bold=True)
    txt(ax, 6.4, 4.6, "32.640", fs=17, color=ORANGE, bold=True)
    for x in [2.8, 3.8, 4.8, 5.6]:
        ax.add_patch(Circle((x, 2.6), 0.13, fc="white", ec=DUNKEL, lw=2, zorder=5))
    txt(ax, 4.2, 3.4, "?", fs=40, color=SG)
    txt(ax, 10.0, 3.4, "lösbar ab\nwelcher Größe?", fs=18)


def z_v_merkmalsdosis(ax):
    fluss(ax, 3.4, [("Netz\nEp. 1", "blau"), ("Ep. 5", "blau"), ("Ep. 20", "blau"), ("Ep. 48", "blau")], h=1.1, fs=17)
    txt(ax, 1.4, 1.5, "−6,33 pp", fs=18, color=ROT, bold=True)
    txt(ax, 10.4, 1.5, "+0,96 pp", fs=18, color=ORANGE, bold=True)
    pf(ax, 3.0, 1.5, 9.0, 1.5)
    txt(ax, 6.0, 0.8, "Kopf Ks: wo kippt der Gewinn?", fs=17)


def z_v_entropie(ax):
    box(ax, 1.6, 3.6, 2.2, 1.1, "Gewichte", "ein", fs=18)
    pf(ax, 2.7, 3.6, 3.6, 3.6)
    box(ax, 4.9, 3.6, 2.2, 1.1, "Rotation", "neu", fs=18)
    pf(ax, 6.0, 3.6, 7.1, 3.6)
    box(ax, 8.4, 3.6, 2.2, 1.1, "Indizes", "grau", fs=18)
    for i, h in enumerate([0.3, 0.7, 1.2, 0.7, 0.3]):
        ax.add_patch(Rectangle((5.6 + i * 0.5, 0.8), 0.4, h, fc=ORANGE, ec="none", zorder=3))
    pf(ax, 8.4, 1.4, 9.2, 1.4)
    box(ax, 10.6, 1.4, 2.0, 1.0, "weniger\nBytes", "aus", fs=17)
    txt(ax, 2.6, 1.4, "ungleich häufig\n= packbar", fs=17)
