"""Grafiken Serie L (QIRE-LM). Funktionen z_l_<name>(ax); Hilfen aus grafiken.py sind global."""


def z_l_akt4(ax):
    xs = np.arange(16)
    v = np.abs(RNG.standard_normal(16)) * 0.4 + 0.2
    v[5] = 3.0
    txt(ax, 2.0, 4.6, "vorher", bold=True)
    balken(ax, 0.4, 1.4, v, 3.2, 2.6, BLAU, mx=3.0)
    txt(ax, 2.0, 0.8, "Ausreißer-Kanal", color=ROT, fs=18)
    pf(ax, 4.0, 2.6, 5.2, 2.6)
    box(ax, 6.0, 2.6, 1.5, 1.3, "H", "neu", bold=True)
    pf(ax, 6.8, 2.6, 8.0, 2.6)
    w = np.abs(RNG.standard_normal(16)) * 0.15 + 0.6
    txt(ax, 10.0, 4.6, "nachher: 4 Bit", bold=True)
    balken(ax, 8.4, 1.4, w, 3.2, 2.6, ORANGE, mx=3.0)
    txt(ax, 10.0, 0.8, "gleichmäßig", fs=18, color=SG)


def z_l_born_dekod(ax):
    p = np.array([0.5, 0.25, 0.12, 0.08, 0.05])
    txt(ax, 2.2, 4.6, "Logit-Verteilung", bold=True)
    balken(ax, 0.5, 1.4, p, 3.4, 2.8, GRAU, mx=0.5)
    pf(ax, 4.2, 2.8, 5.4, 2.8)
    txt(ax, 6.9, 4.6, "softmax", bold=True, color=BLAU)
    q = np.exp(np.log(p) * 1.3); q /= q.sum()
    balken(ax, 5.6, 1.4, q, 2.6, 2.8, BLAU, mx=0.9)
    txt(ax, 10.6, 4.6, "z² (Born)", bold=True, color=ORANGE)
    r = p ** 2; r /= r.sum()
    balken(ax, 9.0, 1.4, r, 2.6, 2.8, ORANGE, mx=0.9)
    txt(ax, 7.0, 0.7, "anderer Rand der Verteilung", color=SG, fs=18)


def z_l_medusa(ax):
    box(ax, 1.6, 2.5, 2.4, 1.6, "Rumpf\n(fest)", "blau")
    for i, (y, t) in enumerate([(4.1, "Wort +1"), (2.5, "Wort +2"), (0.9, "Wort +3")]):
        pf(ax, 2.9, 2.5, 4.4, y)
        box(ax, 6.0, y, 3.2, 1.0, "Fastfood + z²", "neu", fs=18)
        pf(ax, 7.7, y, 8.8, y)
        box(ax, 10.2, y, 2.4, 1.0, t, "aus", fs=18)


def z_l_ausgabe(ax):
    box(ax, 1.4, 2.5, 1.8, 1.2, "d", "ein")
    box(ax, 5.0, 3.7, 4.2, 1.1, "dicht: d × V", "blau")
    box(ax, 5.0, 1.3, 4.2, 1.1, "Fastfood-Stapel", "neu")
    pf(ax, 2.3, 2.7, 2.9, 3.6); pf(ax, 2.3, 2.3, 2.9, 1.4)
    pf(ax, 7.2, 3.7, 8.6, 2.8); pf(ax, 7.2, 1.3, 8.6, 2.2)
    box(ax, 10.2, 2.5, 3.0, 1.2, "V Wörter", "aus")
    txt(ax, 5.0, 2.5, "viel weniger Gewichte", color=SG, fs=18)


def z_l_walsh_emb(ax):
    box(ax, 1.4, 2.5, 2.0, 1.2, "Wort-\nNummer", "ein", fs=18)
    pf(ax, 2.5, 2.5, 3.6, 2.5)
    BI.raster(ax, 3.8, 0.9, 3.2, (BI.hadamard(8) > 0).astype(float), ORANGE, gitter=GRAU, lw=0.8)
    txt(ax, 5.4, 4.5, "feste Zeile", bold=True)
    txt(ax, 7.6, 2.5, "×", fs=34)
    box(ax, 9.0, 2.5, 2.0, 1.2, "kleine\nDiagonale", "neu", fs=18)
    txt(ax, 9.0, 1.4, "gelernt", color=SG, fs=18)
    txt(ax, 11.2, 2.5, "= Vektor", fs=18)


def z_l_koepfe(ax):
    for i, y in enumerate([4.0, 3.0, 2.0, 1.0]):
        box(ax, 1.5, y, 2.0, 0.7, f"Kopf {i + 1}", "ein", fs=18)
        pf(ax, 2.5, y, 4.1, 2.5)
    box(ax, 5.6, 2.5, 2.8, 1.5, "H · D\n(fest, 1 Diag.)", "neu", fs=18)
    pf(ax, 7.0, 2.5, 8.3, 2.5)
    box(ax, 10.0, 2.5, 3.0, 1.2, "Ausgabe", "aus")
    txt(ax, 5.6, 1.35, "statt dichter W_O", color=SG, fs=18)


def z_l_teilen_emb(ax):
    box(ax, 6.0, 4.1, 3.0, 0.9, "Tabelle E (1×)", "neu")
    box(ax, 2.0, 2.3, 2.6, 1.1, "Eingabe:\nE direkt", "ein", fs=18)
    box(ax, 9.9, 2.3, 3.2, 1.1, "Ausgabe:\nH·D·E", "aus", fs=18)
    pf(ax, 4.8, 3.7, 3.0, 2.9); pf(ax, 7.0, 3.7, 8.6, 2.9)
    box(ax, 6.0, 0.8, 6.8, 0.8, "eigener Schlüssel D (nur Vorzeichen)", "blau", fs=18)


def z_l_patch(ax):
    h = [0.2, 0.3, 0.9, 0.25, 0.2, 0.3, 1.0, 0.2, 0.25, 0.8, 0.2]
    n = len(h)
    for i, v in enumerate(h):
        ax.add_patch(Rectangle((0.8 + i * 0.95, 1.5), 0.7, v * 2.0, fc=ORANGE if v > 0.7 else "#FDE9D9", ec=DUNKEL, lw=1.2, zorder=3))
    txt(ax, 6.0, 4.4, "Unsicherheit je Byte (Born-Entropie)", bold=True, fs=19)
    for k in (3, 7, 10):
        ax.plot([0.8 + k * 0.95 - 0.12] * 2, [1.0, 3.9], color=ROT, lw=3, ls="--", zorder=4)
    txt(ax, 6.0, 0.6, "neuer Patch bei hoher Unsicherheit", color=SG, fs=18)


def z_l_logits(ax):
    box(ax, 1.5, 3.3, 2.3, 1.2, "Lehrer-\nLogits", "blau", fs=18)
    pf(ax, 2.7, 3.3, 3.8, 3.3)
    box(ax, 5.1, 3.3, 2.2, 1.2, "Hadamard", "neu", fs=18)
    pf(ax, 6.2, 3.3, 7.3, 3.3)
    box(ax, 8.6, 3.3, 2.4, 1.2, "wenige\nKoeffizienten", "aus", fs=18)
    pf(ax, 9.8, 3.3, 10.4, 3.3)
    box(ax, 11.2, 3.3, 1.3, 1.2, "Schüler", "ein", fs=17)
    box(ax, 6.0, 1.2, 9.4, 0.9, "gespeichert: wenige Zahlen je Wort statt V", "blau", fs=19)


def z_l_skizze(ax):
    for i in range(6):
        box(ax, 0.9 + i * 0.8, 3.9, 0.65, 0.65, "", "grau")
    txt(ax, 3.0, 4.7, "alte Wörter", color=SG, fs=18)
    pf(ax, 5.7, 3.9, 6.8, 3.9)
    box(ax, 8.1, 3.9, 2.4, 1.2, "feste Skizze\n(Größe fix)", "neu", fs=18)
    for i in range(3):
        box(ax, 1.4 + i * 0.8, 1.4, 0.65, 0.65, "", "ein")
    txt(ax, 2.6, 0.6, "neue Wörter", color=SG, fs=18)
    pf(ax, 4.2, 1.4, 6.2, 1.4)
    pf(ax, 8.1, 3.2, 8.1, 2.0)
    box(ax, 8.1, 1.4, 3.6, 1.0, "lesen per Entbinden", "aus", fs=18)


def z_l_tiefe(ax):
    for i, (v, rechnet) in enumerate([(0.3, False), (1.2, True), (0.4, False), (1.0, True), (0.2, False)]):
        x = 1.2 + i * 1.0
        ax.add_patch(Rectangle((x - 0.3, 0.9), 0.6, v * 1.5, fc=ORANGE if rechnet else "#FDE9D9", ec=DUNKEL, lw=1.2, zorder=3))
    txt(ax, 3.2, 4.3, "Zustand z je Wort", bold=True, fs=19)
    txt(ax, 3.2, 0.4, "Höhe = z²", color=SG, fs=17)
    box(ax, 8.2, 3.9, 3.0, 1.0, "z² groß: Block", "neu", fs=18)
    box(ax, 8.2, 2.5, 3.0, 1.0, "z² klein: Abkürzung", "grau", fs=18)
    box(ax, 8.2, 1.1, 3.0, 0.8, "Router ohne Parameter", "blau", fs=17)


def z_l_grad4(ax):
    box(ax, 1.4, 3.6, 2.0, 1.1, "vorwärts", "ein", fs=18)
    box(ax, 1.4, 1.4, 2.0, 1.1, "rückwärts", "aus", fs=18)
    for y in (3.6, 1.4):
        pf(ax, 2.5, y, 3.7, y)
        box(ax, 4.6, y, 1.6, 1.1, "H", "neu", bold=True)
        pf(ax, 5.5, y, 6.7, y)
        box(ax, 8.0, y, 2.2, 1.1, "4 Bit", "neu", fs=19)
        pf(ax, 9.2, y, 9.9, y)
    box(ax, 10.9, 3.6, 1.7, 1.1, "Matmul", "weiss", fs=17)
    box(ax, 10.9, 1.4, 1.7, 1.1, "Matmul", "weiss", fs=17)


def z_l_slice(ax):
    n = 8
    m = RNG.random((n, n)) * 0.3
    BI.raster(ax, 0.6, 0.9, 3.4, m, BLAU, gitter=GRAU, lw=0.8)
    txt(ax, 2.3, 4.5, "Zustand (d Kanäle)", bold=True, fs=18)
    pf(ax, 4.2, 2.6, 5.2, 2.6)
    box(ax, 6.0, 2.6, 1.3, 1.2, "H", "neu", bold=True)
    pf(ax, 6.7, 2.6, 7.7, 2.6)
    m2 = m.copy(); m2[:, 5:] = 0
    BI.raster(ax, 7.9, 0.9, 3.4, np.where(m2 > 0, 0.8, 0.0), ORANGE, gitter=GRAU, lw=0.8)
    txt(ax, 9.6, 4.5, "kleinstes z² streichen", bold=True, fs=18)


def z_l_patchkod(ax):
    for i in range(4):
        box(ax, 0.9 + i * 0.9, 2.5, 0.75, 0.9, "B", "ein", fs=17)
    txt(ax, 2.5, 3.5, "4 Bytes", color=SG, fs=18)
    pf(ax, 4.6, 2.5, 5.7, 2.5)
    box(ax, 7.0, 2.5, 2.4, 1.4, "Fastfood\n(fest)", "neu", fs=18)
    pf(ax, 8.2, 2.5, 9.3, 2.5)
    box(ax, 10.6, 2.5, 2.2, 1.2, "Patch-\nVektor", "aus", fs=18)
    txt(ax, 7.0, 1.1, "ohne Tokenizer-Tabelle, V = 256", color=SG, fs=18)


def z_l_evict(ax):
    w = [0.9, 0.2, 0.3, 1.1, 0.15, 0.25, 0.8, 0.2]
    for i, v in enumerate(w):
        keep = v > 0.5
        ax.add_patch(Rectangle((0.8 + i * 1.2, 1.4), 0.9, v * 2.0, fc=ORANGE if keep else "#EEEEEE", ec=DUNKEL, lw=1.2, zorder=3))
        if not keep:
            ax.plot([0.8 + i * 1.2 + 0.1, 0.8 + i * 1.2 + 0.8], [1.5, 2.2], color=ROT, lw=3, zorder=5)
    txt(ax, 6.0, 4.5, "Aufmerksamkeit (Betrag²) je Cache-Eintrag", bold=True, fs=19)
    txt(ax, 6.0, 0.7, "kleine Einträge fliegen raus", color=SG, fs=18)


def z_l_selbstspek(ax):
    for i in range(5):
        box(ax, 1.0 + i * 1.1, 3.9, 0.9, 0.8, f"L{i + 1}", "neu" if i < 2 else "ein", fs=17)
    txt(ax, 3.6, 4.7, "ein Modell, alle Lagen", color=SG, fs=18)
    pf(ax, 1.0, 3.45, 1.0, 2.65)
    pf(ax, 2.1, 3.45, 2.1, 2.65)
    box(ax, 2.1, 2.1, 3.6, 1.0, "Frühkopf rät 3 Wörter", "neu", fs=18)
    pf(ax, 4.0, 2.1, 6.4, 2.1)
    box(ax, 8.4, 2.1, 3.6, 1.0, "alle Lagen prüfen", "aus", fs=18)
    box(ax, 6.0, 0.6, 11.0, 0.8, "kein zweites Modell nötig", "blau", fs=18)


def z_l_zipf(ax):
    x = np.linspace(0.8, 5.6, 100)
    ax.plot(x, 1.0 + 3.0 / (1 + 3.0 * (x - 0.8)), color=BLAU, lw=3, zorder=3)
    ax.plot([0.8, 0.8, 5.8], [4.4, 0.9, 0.9], color=DUNKEL, lw=1.5, zorder=2)
    txt(ax, 3.4, 0.4, "Wörter nach Häufigkeit", fs=18)
    txt(ax, 2.6, 4.2, "Zipf", color=BLAU, bold=True, fs=18)
    pf(ax, 6.2, 2.6, 7.2, 2.6)
    box(ax, 9.0, 3.9, 3.4, 0.9, "häufig: 4 Bit", "neu", fs=18)
    box(ax, 9.0, 2.7, 3.4, 0.9, "mittel: 2 Bit", "ein", fs=18)
    box(ax, 9.0, 1.5, 3.4, 0.9, "selten: 1 Bit", "grau", fs=18)


def z_l_walsh_pos(ax):
    n = 8
    mat = (BI.hadamard(n) > 0).astype(float)
    BI.raster(ax, 0.6, 0.6, 3.4, mat, ORANGE, gitter=GRAU, lw=0.8)
    txt(ax, 2.3, 4.55, "Walsh-Zeilen = Positionen", bold=True, fs=18)
    pf(ax, 4.6, 2.7, 5.6, 2.7)
    box(ax, 7.0, 2.7, 2.6, 1.4, "Position\ncodiert", "neu", fs=18)
    pf(ax, 8.3, 2.7, 9.2, 2.7)
    box(ax, 10.6, 2.7, 2.4, 1.2, "keine\nParameter", "aus", fs=18)
