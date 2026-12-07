#!/usr/bin/env python3
"""Baut QIRE_AG_Vortrag.pptx nach PLAN Aufgabe 2 (nur Schwarz/Grau/Weiß außerhalb der Bilder)."""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from bilder import BILDER
from vortrag_inhalt import ABSCHNITTE, STICHPUNKTE

HIER = Path(__file__).parent
SCHWARZ, GRAU = RGBColor(0, 0, 0), RGBColor(0x80, 0x80, 0x80)
BOX = (0.65, 1.3, 12.0, 5.6)  # links, oben, Breite, Höhe (Zoll)


def text(folie, x, y, b, h, s, pt, farbe=SCHWARZ, fett=False):
    tb = folie.shapes.add_textbox(Inches(x), Inches(y), Inches(b), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    r = tf.paragraphs[0].add_run()
    r.text = s
    r.font.name, r.font.size, r.font.bold = "Calibri", Pt(pt), fett
    r.font.color.rgb = farbe
    return tb


def abschnitt_von(datei):
    for name, minuten, dateien in ABSCHNITTE:
        if datei in dateien:
            return name, minuten
    raise KeyError(datei)


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    leer = prs.slide_layouts[6]
    for nr, (datei, titel, quelle) in enumerate(BILDER, 1):
        f = prs.slides.add_slide(leer)
        f.background.fill.solid()
        f.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
        if nr == 1:
            text(f, 0.5, 0.35, 12.3, 0.7, titel, 32, fett=True)
            text(f, 0.5, 1.05, 6.0, 0.5, "Malte Liebscher", 20)
            text(f, 0.5, 1.5, 6.0, 0.5, "Jugend-forscht-AG, Dezember 2026", 20)
            # Titelfolie: Bild kleiner, damit Name und Datum Platz haben
            box = (0.65, 2.1, 12.0, 4.8)
        else:
            text(f, 0.5, 0.35, 12.3, 0.7, titel, 32, fett=True)
            box = BOX
        bx, by, bw, bh = box
        b, h = Image.open(HIER / "bilder" / datei).size
        sk = min(bw / b, bh / h)
        w, hh = b * sk, h * sk
        x, y = bx + (bw - w) / 2, by + (bh - hh) / 2
        f.shapes.add_picture(str(HIER / "bilder" / datei), Inches(x), Inches(y), Inches(w), Inches(hh))
        if quelle:
            text(f, bx, y + hh + 0.05, bw, 0.35, quelle, 12, GRAU)
        name, minuten = abschnitt_von(datei)
        notiz = [f"[{name}, {minuten} min]"] + ["• " + p for p in STICHPUNKTE[datei]]
        f.notes_slide.notes_text_frame.text = "\n".join(notiz)
    prs.save(HIER / "QIRE_AG_Vortrag.pptx")
    print("gespeichert:", len(prs.slides), "Folien")


if __name__ == "__main__":
    main()
