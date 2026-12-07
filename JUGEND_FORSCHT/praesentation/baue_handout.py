#!/usr/bin/env python3
"""Baut QIRE_AG_Handout.docx (schlicht: Calibri 11 pt, schwarz, keine Bilder)."""
from pathlib import Path

from docx import Document
from docx.shared import Cm, Pt, RGBColor

from bilder import BILDER
from vortrag_inhalt import ABSCHNITTE, BEGRIFFE, FRAGEN, STICHPUNKTE

HIER = Path(__file__).parent
TITEL = {d: t for d, t, _ in BILDER}
NR = {d: i for i, (d, _, _) in enumerate(BILDER, 1)}


def fmt(par, fett=False, vor=0, nach=0, einzug=None, gross=11):
    pf = par.paragraph_format
    pf.space_before, pf.space_after = Pt(vor), Pt(nach)
    pf.line_spacing = 1.0
    if einzug is not None:
        pf.left_indent = Cm(einzug)
    for r in par.runs:
        r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(gross), RGBColor(0, 0, 0)
        if fett:
            r.font.bold = True


def absatz(doc, s, **kw):
    p = doc.add_paragraph(s)
    fmt(p, **kw)
    return p


def stichpunkt(doc, s, einzug=0.6):
    p = doc.add_paragraph()
    p.add_run("• " + s)
    fmt(p, einzug=einzug)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    return p


def begriff(doc, b, e, einzug=1.2, gross=11):
    p = doc.add_paragraph()
    r = p.add_run(b)
    r.bold = True
    p.add_run(" – " + e)
    fmt(p, einzug=einzug, gross=gross)
    for r in p.runs[:1]:
        r.font.bold = True
    return p


def ueberschrift(doc, s, ebene, vor=8):
    p = doc.add_paragraph(s)
    fmt(p, fett=True, vor=vor, nach=2, gross={0: 16, 1: 13, 2: 11}[ebene])
    p.paragraph_format.keep_with_next = True
    return p


def main():
    doc = Document()
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Cm(1.2)
        s.left_margin = s.right_margin = Cm(1.5)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)
    st.font.color.rgb = RGBColor(0, 0, 0)
    ueberschrift(doc, "QIRE: quanten-inspirierte, sparsame KI", 0, vor=0)
    absatz(doc, "Jugend-forscht-AG, Dienstag, 20 min", nach=2)
    absatz(doc, "Malte Liebscher, Dezember 2026", nach=2)
    for name, minuten, dateien in ABSCHNITTE:
        ueberschrift(doc, f"{name} ({minuten} min)", 1, vor=10)
        for d in dateien:
            ueberschrift(doc, f"Folie {NR[d]} – {TITEL[d]}", 2, vor=2)
            for s in STICHPUNKTE[d]:
                stichpunkt(doc, s)
            if BEGRIFFE[d]:
                absatz(doc, "Begriffe:", fett=True, vor=0, einzug=0.6)
                for b, e in BEGRIFFE[d]:
                    begriff(doc, b, e, gross=10)
    from docx.enum.section import WD_SECTION
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    ueberschrift(doc, "Glossar (alphabetisch)", 1, vor=12)
    neu = doc.add_section(WD_SECTION.CONTINUOUS)
    sp = OxmlElement("w:cols")
    sp.set(qn("w:num"), "2")
    sp.set(qn("w:space"), "425")
    neu._sectPr.append(sp)
    alle = sorted((b, e) for v in BEGRIFFE.values() for b, e in v)
    alle.sort(key=lambda x: x[0].lower().replace("|", "").replace("ä", "a").replace("ö", "o").replace("ü", "u"))
    for b, e in alle:
        begriff(doc, b, e, einzug=0.0, gross=10)
    ueberschrift(doc, "Mögliche Fragen", 1, vor=12)
    for fr, ant in FRAGEN:
        absatz(doc, fr, fett=True, vor=2, nach=0)
        for a in ant:
            stichpunkt(doc, a)
    doc.save(HIER / "QIRE_AG_Handout.docx")
    print("gespeichert")


if __name__ == "__main__":
    main()
