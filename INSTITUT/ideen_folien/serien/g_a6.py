"""Grafiken zu den Erklärfolien, Gruppe 6 (L09-L18, P9-P21). Hilfen aus grafiken.py stehen global bereit."""


def _bars(ax, x0, y0, werte, hmax, mx, farbe, dx=0.9, bw=0.6, fmt="{:g}", fs=17, zahlen=True, farben=None):
    for i, v in enumerate(werte):
        h = abs(v) / mx * hmax
        yb = y0 if v >= 0 else y0 - h
        ax.add_patch(Rectangle((x0 + i * dx, yb), bw, h, fc=(farben[i] if farben else farbe), ec="none", zorder=2))
        if zahlen:
            txt(ax, x0 + i * dx + bw / 2, (y0 + h + 0.28) if v >= 0 else (y0 - h - 0.28), fmt.format(v), fs=fs)
    ax.plot([x0 - 0.1, x0 + len(werte) * dx - 0.2], [y0, y0], color=DUNKEL, lw=1.5, zorder=3)


def z_a6_logits_koeff(ax):
    txt(ax, 1.9, 4.6, "Logits x", bold=True)
    _bars(ax, 0.4, 1.0, [4, 2, 2, 0], 2.8, 4, BLAU, dx=0.9)
    pf(ax, 4.1, 2.4, 5.2, 2.4)
    box(ax, 5.9, 2.4, 1.1, 1.0, "H", "neu", bold=True)
    pf(ax, 6.6, 2.4, 7.5, 2.4)
    txt(ax, 9.6, 4.6, "Koeffizienten", bold=True)
    _bars(ax, 7.8, 1.0, [8, 4, 4, 0], 2.8, 8, ORANGE, dx=1.0, farben=[ORANGE, ORANGE, ORANGE, GRAU])
    txt(ax, 10.6, 0.5, "weglassen", fs=17, color=SG)


def z_a6_skizze_bindung(ax):
    box(ax, 1.5, 3.9, 2.4, 0.9, "A = 3", "blau")
    box(ax, 1.5, 2.4, 2.4, 0.9, "B = 1", "blau")
    txt(ax, 1.5, 1.2, "mal Schlüssel", fs=18, color=SG)
    pf(ax, 2.8, 3.7, 4.4, 3.0)
    pf(ax, 2.8, 2.6, 4.4, 2.9)
    txt(ax, 6.0, 4.6, "Zustand (4, 2, 4, 2)", bold=True, fs=18)
    _bars(ax, 4.8, 1.0, [4, 2, 4, 2], 2.8, 4, ORANGE, dx=0.9)
    pf(ax, 8.6, 2.8, 9.4, 3.6)
    pf(ax, 8.6, 2.2, 9.4, 1.4)
    box(ax, 10.7, 3.8, 2.0, 0.9, "A = 3", "aus")
    box(ax, 10.7, 1.2, 2.0, 0.9, "B = 1", "aus")


def z_a6_tiefe_auswahl(ax):
    v = [0.5, 0.1, 0.9, 0.2, 0.7, 0.1]
    top = sorted(v)[-3:]
    farben = [ORANGE if x in top else GRAU for x in v]
    _bars(ax, 0.6, 1.0, v, 3.0, 1.0, ORANGE, dx=1.2, bw=0.8, farben=farben, fmt="{:g}")
    ax.plot([0.4, 7.6], [1.0 + 0.4 * 3.0] * 2, color=ROT, lw=2.5, ls="--", zorder=4)
    txt(ax, 2.0, 4.7, "Betrag² je Wort", bold=True)
    box(ax, 10.0, 3.6, 3.4, 1.1, "Block\n(3 Wörter)", "neu", fs=18)
    box(ax, 10.0, 1.9, 3.4, 1.1, "Abkürzung\n(3 Wörter)", "grau", fs=18)
    txt(ax, 10.0, 0.7, "Hälfte der Blockrechnung", fs=17, color=SG)


def z_a6_grad_drehen(ax):
    txt(ax, 2.0, 4.7, "vorher", bold=True)
    _bars(ax, 0.5, 1.0, [0.1, 0.2, -0.1, 3.0], 3.0, 3.0, BLAU, dx=0.9, farben=[GRAU, GRAU, GRAU, BLAU], fmt="{:g}", fs=16)
    pf(ax, 4.3, 2.5, 5.4, 2.5)
    box(ax, 6.0, 2.5, 1.1, 1.0, "H", "neu", bold=True)
    pf(ax, 6.6, 2.5, 7.4, 2.5)
    txt(ax, 9.7, 4.7, "nachher", bold=True)
    _bars(ax, 7.9, 2.4, [1.6, -1.6, -1.3, 1.5], 1.9, 3.0, ORANGE, dx=1.0, fmt="{:g}", fs=16)
    txt(ax, 2.0, 0.4, "Kleine werden zu 0", fs=17, color=ROT)
    txt(ax, 9.7, 0.4, "alle gleich fein", fs=17, color=SG)


def z_a6_slice_kanaele(ax):
    v = [0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.1, 0.05]
    farben = [ORANGE] * 6 + [GRAU, GRAU]
    _bars(ax, 0.6, 1.0, v, 3.0, 1.0, ORANGE, dx=1.0, bw=0.7, farben=farben, fmt="{:g}", fs=15)
    txt(ax, 4.0, 4.7, "mittlere Energie je Kanal", bold=True, fs=18)
    kreuz(ax, 6.95, 1.5, 0.3, 0.3)
    kreuz(ax, 7.95, 1.5, 0.3, 0.3)
    pf(ax, 9.0, 2.6, 9.7, 2.6)
    box(ax, 11.0, 2.6, 2.0, 1.2, "6 von 8\nbleiben", "neu", fs=17)
    txt(ax, 7.4, 0.4, "streichen", fs=17, color=ROT)


def z_a6_patch_mischen(ax):
    for i, (c, n) in enumerate(zip("Haus", [72, 97, 117, 115])):
        x = 0.9 + i * 1.5
        box(ax, x, 3.9, 1.2, 0.9, c, "ein", bold=True)
        txt(ax, x, 3.1, str(n), fs=16, color=SG)
        pf(ax, x, 2.8, 3.3 + 0.0 * i, 2.1 + 0.0)
    box(ax, 4.2, 1.5, 3.4, 1.0, "Fastfood fest", "neu", fs=18)
    pf(ax, 6.0, 1.5, 7.4, 1.5)
    box(ax, 9.0, 1.5, 3.0, 1.0, "Patch-Vektor", "aus", fs=18)
    txt(ax, 9.0, 3.9, "ein Patch =\nvier Bytes", fs=18)
    txt(ax, 6.0, 0.4, "nichts wird gelernt", fs=17, color=SG)


def z_a6_evict_cache(ax):
    v = [0.3, 0.9, 0.1, 0.6, 0.2, 0.8, 0.05, 0.5]
    keep = sorted(v)[-4:]
    farben = [ORANGE if x in keep else GRAU for x in v]
    _bars(ax, 0.5, 1.0, v, 3.0, 1.0, ORANGE, dx=1.1, bw=0.8, farben=farben, fs=15)
    txt(ax, 4.5, 4.7, "Gewicht je Cache-Eintrag", bold=True, fs=18)
    pf(ax, 9.5, 2.6, 10.1, 2.6)
    box(ax, 11.3, 3.4, 1.9, 1.0, "4 bleiben", "neu", fs=17)
    box(ax, 11.3, 1.8, 1.9, 1.0, "4 fliegen", "grau", fs=17)
    txt(ax, 4.5, 0.4, "orange = behalten", fs=17, color=SG)


def z_a6_selbstspek_pruefen(ax):
    for i, (w, ok) in enumerate([("Das", 1), ("Haus", 1), ("ist", 1), ("klein", 0)]):
        x = 1.0 + i * 2.1
        box(ax, x, 3.7, 1.8, 0.9, w, "neu" if ok else "rot", fs=18)
        txt(ax, x, 2.5, "ok" if ok else "falsch", fs=18, color=BLAU if ok else ROT, bold=True)
    txt(ax, 4.2, 4.7, "Entwurf der ersten Lagen", bold=True, fs=18)
    pf(ax, 4.2, 2.0, 4.2, 1.4)
    box(ax, 4.2, 0.8, 8.0, 0.8, "3 Wörter in einem Durchlauf angenommen", "aus", fs=17)


def z_a6_zipf_bits(ax):
    v = [5, 3, 2, 1.2, 0.8, 0.5, 0.35, 0.25, 0.18, 0.12]
    farben = [ORANGE] * 3 + [GRAU] * 7
    _bars(ax, 0.6, 1.0, v, 3.0, 5, ORANGE, dx=0.8, bw=0.6, farben=farben, zahlen=False)
    txt(ax, 1.9, 4.7, "häufig", bold=True, color=ORANGE)
    txt(ax, 6.0, 4.7, "selten", bold=True, color=SG)
    txt(ax, 1.9, 0.5, "4 Bit", fs=18, color=ORANGE, bold=True)
    txt(ax, 6.0, 0.5, "1 Bit", fs=18, color=SG, bold=True)
    box(ax, 10.2, 3.4, 3.0, 1.2, "Mittel\n1,3 Bit", "neu", fs=18)
    box(ax, 10.2, 1.6, 3.0, 1.2, "sonst\n4 Bit", "blau", fs=18)


def z_a6_walsh_pos(ax):
    n = 8
    Hm = BI.hadamard(n)
    idx = [sum(1 for b in range(3) if (p >> b) & 1 and (k >> b) & 1) % 2 for p in range(n) for k in range(n)]
    M = np.array([1.0 if i == 0 else 0.0 for i in idx]).reshape(n, n)
    BI.raster(ax, 0.8, 0.7, 3.8, M, ORANGE, gitter=GRAU, lw=0.8)
    txt(ax, 2.7, 4.8, "Stelle k →", fs=17)
    txt(ax, 0.35, 2.6, "Position p", fs=17, rot=90)
    ax.add_patch(Rectangle((0.8, 0.7 + 3.8 * 3 / 8), 3.8, 3.8 / 8, fc="none", ec=ROT, lw=3, zorder=6))
    txt(ax, 8.0, 3.8, "orange = +1, weiß = −1", fs=18)
    txt(ax, 8.0, 2.8, "rot: p = 5", fs=18, color=ROT)
    txt(ax, 8.0, 1.8, "k niedrig: langsam", fs=18, color=SG)
    txt(ax, 8.0, 1.1, "k hoch: schnell", fs=18, color=SG)


def z_a6_skizze_kosten(ax):
    txt(ax, 3.0, 4.6, "alle Zeilen", bold=True, color=BLAU)
    ax.add_patch(Rectangle((1.5, 0.9), 3.0, 3.0, fc=BLAU, ec="none"))
    txt(ax, 3.0, 2.4, "10 Mrd.", fs=22, color="white", bold=True)
    txt(ax, 8.6, 4.6, "Skizze", bold=True, color=ORANGE)
    ax.add_patch(Rectangle((8.1, 0.9), 1.0, 0.03 + 3.0 / 100, fc=ORANGE, ec="none"))
    txt(ax, 8.6, 1.6, "100 Mio.", fs=18, color=ORANGE, bold=True)
    txt(ax, 6.0, 0.4, "Multiplikationen: 100-mal weniger", fs=17, color=SG)


def z_a6_cheb_kurven(ax):
    x = np.linspace(-1, 1, 200)
    X0, Y0, Bx, By = 0.8, 0.9, 6.0, 3.4
    ax.plot([X0, X0 + Bx], [Y0 + By / 2] * 2, color=DUNKEL, lw=1)
    for k, c in [(1, GRAU), (2, BLAU), (3, ORANGE)]:
        T = np.polynomial.chebyshev.chebval(x, [0] * k + [1])
        ax.plot(X0 + (x + 1) / 2 * Bx, Y0 + By / 2 + T * By / 2, color=c, lw=3)
    ax.plot([X0 + 0.75 * Bx] * 2, [Y0, Y0 + By], color=ROT, lw=1.5, ls="--")
    txt(ax, 3.8, 4.7, "T₁, T₂, T₃ auf [−1, 1]", fs=18, bold=True)
    txt(ax, X0 + 0.75 * Bx, 0.4, "x = 0,5", fs=17, color=ROT)
    txt(ax, 10.0, 3.8, "T₂(0,5) = −0,5", fs=19, color=BLAU)
    txt(ax, 10.0, 2.8, "T₃(0,5) = −1", fs=19, color=ORANGE)
    txt(ax, 10.0, 1.6, "nur Matrix-Vektor", fs=17, color=SG)


def z_a6_zeilen_ziehen(ax):
    l2 = np.array([9, 1, 4, 2])
    p = l2 / l2.sum()
    for i, (a, q) in enumerate(zip(l2, p)):
        y = 4.0 - i * 1.0
        ax.add_patch(Rectangle((1.0, y - 0.3), a * 0.35, 0.6, fc=ORANGE if i in (0, 2) else GRAU, ec="none"))
        txt(ax, 0.5, y, f"Z{i+1}", fs=17)
        txt(ax, 1.0 + a * 0.35 + 0.8, y, f"{round(q*100)} %", fs=18)
    txt(ax, 3.0, 4.8, "Länge² je Zeile", fs=18, bold=True)
    pf(ax, 6.6, 2.5, 7.6, 2.5)
    box(ax, 9.3, 3.3, 3.2, 1.0, "2 Zeilen\ngezogen", "neu", fs=17)
    box(ax, 9.3, 1.7, 3.2, 1.0, "Unterraum", "aus", fs=17)
    pf(ax, 9.3, 2.85, 9.3, 2.25)


def z_a6_mehrheit_code(ax):
    box(ax, 1.0, 4.0, 1.5, 0.9, "1", "ein", bold=True)
    pf(ax, 1.9, 4.0, 3.2, 4.0)
    for i, b in enumerate("111"):
        box(ax, 4.0 + i * 0.9, 4.0, 0.8, 0.9, b, "neu", fs=19)
    txt(ax, 8.2, 4.0, "gespeichert", fs=17, color=SG, ha="left")
    for i, b in enumerate("101"):
        box(ax, 4.0 + i * 0.9, 2.4, 0.8, 0.9, b, "rot" if i == 1 else "weiss", fs=19)
    txt(ax, 8.2, 2.4, "Bit kippt", fs=17, color=ROT, ha="left")
    pf(ax, 5.0, 1.9, 5.0, 1.3)
    box(ax, 5.0, 0.8, 3.6, 0.8, "Mehrheit: 1", "aus", fs=18)
    txt(ax, 10.6, 0.8, "3-facher Speicher", fs=16, color=SG)


def z_a6_adiabat_plan(ax):
    t = np.linspace(0, 1, 100)
    X0, Y0, Bx, By = 1.2, 0.9, 5.2, 3.2
    ax.plot([X0, X0 + Bx], [Y0, Y0], color=DUNKEL, lw=1.5)
    ax.plot([X0, X0], [Y0, Y0 + By], color=DUNKEL, lw=1.5)
    ax.plot(X0 + t * Bx, Y0 + t * By, color=GRAU, lw=3)
    lam = 0.5 + 0.5 * np.tanh(2.2 * (t - 0.5)) / np.tanh(1.1)
    lam = (lam - lam.min()) / (lam.max() - lam.min())
    ax.plot(X0 + t * Bx, Y0 + lam * By, color=ORANGE, lw=3)
    txt(ax, 3.8, 4.7, "Überblendung λ über die Zeit", fs=18, bold=True)
    txt(ax, 3.8, 0.35, "Zeit →", fs=17, color=SG)
    txt(ax, 8.9, 3.4, "grau: gleichmäßig", fs=18, color=SG)
    txt(ax, 8.9, 2.5, "orange: langsam,", fs=18, color=ORANGE)
    txt(ax, 8.9, 1.9, "wo die Lücke klein ist", fs=18, color=ORANGE)


def z_a6_pfade_ziehen(ax):
    v = [30, 20, 15, 12, 10, 7, 4, 2]
    farben = [ORANGE, ORANGE] + [GRAU] * 6
    _bars(ax, 0.6, 1.2, v, 2.8, 30, ORANGE, dx=1.2, bw=0.8, farben=farben, fmt="{:g}", fs=15)
    for i, lab in enumerate(["000", "001", "010", "011", "100", "101", "110", "111"]):
        txt(ax, 1.0 + i * 1.2, 0.8, lab, fs=13, color=SG)
    txt(ax, 5.0, 4.7, "Pfade und ihre Wahrscheinlichkeit in %", fs=17, bold=True)
    box(ax, 11.2, 3.0, 1.9, 1.2, "2 von 8\ngerechnet", "neu", fs=15)


def z_a6_tunnel_sprung(ax):
    x = np.linspace(0, 1, 300)
    y = 0.6 * np.cos(2 * np.pi * 2 * x) * 0.5 + 0.9 * np.exp(-((x - 0.5) / 0.07) ** 2) + 0.3 * (x - 0.5) ** 2 * 4
    X0, Y0, Bx, By = 0.8, 0.9, 7.0, 2.2
    y = (y - y.min()) / (y.max() - y.min())
    ax.plot(X0 + x * Bx, Y0 + y * By, color=BLAU, lw=3)
    i1, i2 = 60, 240
    ax.scatter([X0 + x[i1] * Bx], [Y0 + y[i1] * By + 0.15], s=200, color=ROT, zorder=5)
    ax.scatter([X0 + x[i2] * Bx], [Y0 + y[i2] * By + 0.15], s=200, color=ORANGE, zorder=5)
    ax.annotate("", xy=(X0 + x[i2] * Bx, Y0 + 3.6), xytext=(X0 + x[i1] * Bx, Y0 + 3.6),
                arrowprops=dict(arrowstyle="-|>", lw=3, color=ORANGE, connectionstyle="arc3,rad=-0.3"))
    txt(ax, X0 + 3.5, 4.7, "Tunnelschritt über die Barriere", fs=18, bold=True)
    txt(ax, 10.2, 3.2, "Barriere", fs=19, color=SG)
    txt(ax, 10.2, 2.3, "schmal und hoch", fs=18, color=SG)
    txt(ax, 10.2, 1.4, "mehrere Bits\nzugleich", fs=18, color=ORANGE)


def z_a6_zeno_takt(ax):
    t = np.linspace(0, 1, 200)
    X0, Y0, Bx, By = 1.0, 0.9, 6.5, 3.3
    for g in range(5):
        ax.plot([X0, X0 + Bx], [Y0 + g * By / 4] * 2, color=GRAU, lw=1, ls=":")
    ax.plot(X0 + t * Bx, Y0 + t * By * 0.9 + 0.35 * np.sin(2.0 * np.pi * 3 * t), color=BLAU, lw=2.5)
    zz = np.round(t * 0.9 * 4 + 0.3 * np.sin(2.0 * np.pi * 3 * t)) / 4
    ax.plot(X0 + t * Bx, Y0 + zz * By, color=ORANGE, lw=3)
    txt(ax, 4.2, 4.7, "Gewicht über die Zeit", fs=18, bold=True)
    txt(ax, 9.9, 3.5, "blau: nur am Ende\nrunden", fs=18, color=BLAU)
    txt(ax, 9.9, 2.2, "orange: oft\nzurücksetzen", fs=18, color=ORANGE)
    txt(ax, 9.9, 1.0, "gepunktet: Gitter", fs=17, color=SG)


def z_a6_wigner_ziehen(ax):
    _bars(ax, 0.8, 1.0, [1, 1, 1, 1], 2.4, 2, BLAU, dx=0.9, bw=0.6, zahlen=False)
    txt(ax, 2.5, 4.5, "(1, 1, 1, 1)", fs=19, bold=True, color=BLAU)
    txt(ax, 2.5, 0.4, "Verhältnis 2 → 4 Stichproben", fs=16)
    _bars(ax, 7.0, 1.0, [2, 0, 0, 0], 2.4, 2, ORANGE, dx=0.9, bw=0.6, zahlen=False)
    txt(ax, 8.7, 4.5, "(2, 0, 0, 0)", fs=19, bold=True, color=ORANGE)
    txt(ax, 8.7, 0.4, "Verhältnis 1 → 1 Stichprobe", fs=16)


def z_a6_zirkulante(ax):
    n = 4
    s = 1.0
    cols = [ORANGE, BLAU, GRAU, ROT]
    X0, Y0 = 0.7, 1.2
    for i in range(n):
        for j in range(n):
            ax.add_patch(Rectangle((X0 + j * s, Y0 + (n - 1 - i) * s), s, s, fc=cols[(j - i) % n], ec=DUNKEL, lw=1.2, alpha=0.8))
    txt(ax, X0 + 2, 5.0 - 0.45, "16 Felder, nur 4 Zahlen", fs=17, bold=True)
    pf(ax, 5.2, 3.2, 6.3, 3.2)
    txt(ax, 5.75, 3.8, "Fourier", fs=16, color=SG)
    for k in range(4):
        box(ax, 7.2 + k * 1.2, 3.2 - k * 0.0, 0.9, 0.9, "1×1", "neu", fs=15)
    txt(ax, 9.3, 2.2, "4 unabhängige Blöcke", fs=17, color=SG)


def z_a6_seed_senden(ax):
    box(ax, 1.6, 3.6, 2.6, 1.2, "Sender\nSeed 7", "ein", fs=18)
    box(ax, 10.4, 3.6, 2.6, 1.2, "Empfänger\nSeed 7", "aus", fs=18)
    pf(ax, 3.0, 3.6, 9.0, 3.6)
    txt(ax, 6.0, 4.2, "12 Byte", fs=20, bold=True, color=ORANGE)
    txt(ax, 6.0, 3.1, "Seed-Nr. + 1 Skalar", fs=17)
    box(ax, 6.0, 1.5, 9.0, 1.0, "statt 4 Megabyte Gewichtsänderung", "grau", fs=18)


def z_a6_grover_runden(ax):
    gruppen = [("vorher", [0.4, 0.3, 0.2, 0.1], BLAU), ("1 Runde", [0.53, 0.30, 0.13, 0.03], ORANGE),
               ("2 Runden", [0.72, 0.23, 0.05, 0.003], ORANGE)]
    for g, (name, v, c) in enumerate(gruppen):
        x0 = 0.5 + g * 4.0
        _bars(ax, x0, 1.0, v, 3.0, 0.75, c, dx=0.85, bw=0.6, fmt="{:.2f}", fs=13)
        txt(ax, x0 + 1.6, 4.7, name, bold=True, fs=18)


def z_a6_wasserstand(ax):
    ev = [16, 4, 1, 0.25]
    bits = [2, 1, 0, 0]
    _bars(ax, 0.8, 1.0, ev, 3.2, 16, BLAU, dx=1.3, bw=0.9, zahlen=False, farben=[BLAU, BLAU, GRAU, GRAU])
    ax.plot([0.5, 6.2], [1.0 + 3.2 / 16] * 2, color=ROT, lw=2.5, ls="--", zorder=5)
    txt(ax, 6.9, 1.35, "Wasserstand 1", fs=16, color=ROT, ha="left")
    for i, (e, b) in enumerate(zip(ev, bits)):
        txt(ax, 1.25 + i * 1.3, 0.55, f"{b} Bit", fs=17, bold=True, color=ORANGE)
        txt(ax, 1.25 + i * 1.3, 4.2 if i == 0 else 1.0 + e / 16 * 3.2 + 0.3, f"{e:g}", fs=16)
    txt(ax, 3.5, 4.8, "Eigenwerte der Richtungen", fs=17, bold=True)
    box(ax, 10.2, 3.2, 3.0, 1.1, "3 Bit,\nFehler 3,25", "neu", fs=16)
    box(ax, 10.2, 1.8, 3.0, 1.1, "4 Bit,\nFehler 5,31", "blau", fs=16)
