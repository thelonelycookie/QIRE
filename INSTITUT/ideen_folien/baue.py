#!/usr/bin/env python3
"""Baut IDEEN_QIRE.pptx aus ideen.py (Grafiken zuerst: python3 grafiken.py). Stil nach STYLESHEET.md."""
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
from ideen import IDEEN, STATI  # noqa: E402
from triage import CLUSTER  # noqa: E402

SCHWARZ, GRAU, HELL = RGBColor(0, 0, 0), RGBColor(0x80, 0x80, 0x80), RGBColor(0xF2, 0xF2, 0xF2)
MONATE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober", "November", "Dezember"]
BEDEUTUNG = {
    "Idee": "noch nicht geplant, nicht gebaut",     "geplant": "Skript noch nicht gebaut", "gebaut": "Skript fertig, noch nicht gelaufen", "läuft": "Lauf aktiv",
    "grün": "besser als härteste Kontrolle", "gelb": "gleichauf / unklar", "rot": "verliert klar trotz fairem Test (Protokoll v2)", "grau": "Test nicht aussagekräftig – Idee lebt weiter",
    "gestrichen": "verworfen (mit Verweis)", "in Welle 2": "in Welle 2, Ergebnis offen", "im Flaggschiff": "Teil einer großen Linie (I-0xx)",
}


def text(f, x, y, b, h, s, pt, farbe=SCHWARZ, fett=False, align=None):
    tb = f.shapes.add_textbox(Inches(x), Inches(y), Inches(b), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    if align: p.alignment = align
    r = p.add_run(); r.text = s
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(pt), fett, farbe
    return tb


def neue_folie(prs, titel):
    f = prs.slides.add_slide(prs.slide_layouts[6])
    f.background.fill.solid(); f.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
    text(f, 0.5, 0.3, 12.3, 0.7, titel, 32, fett=True)
    return f


def zeile(f, label, inhalt, p):
    r = p.add_run(); r.text = label + " "
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(18), True, SCHWARZ
    r = p.add_run(); r.text = inhalt
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = "Calibri", Pt(18), False, SCHWARZ


def erster_satz(s):
    return re.split(r"(?<=[.!?])\s", s, maxsplit=1)[0]


def titelfolie(prs):
    f = neue_folie(prs, "QIRE – Ideensammlung")
    d = date.today()
    text(f, 0.5, 1.05, 12, 0.5, f"Stand {d.day}. {MONATE[d.month - 1]} {d.year} · {len(IDEEN)} Ideen", 20)
    text(f, 0.5, 1.85, 12, 0.5, "Legende Status (Anzahl)", 20, fett=True)
    z = Counter(i["status"] for i in IDEEN)
    tb = f.shapes.add_textbox(Inches(0.5), Inches(2.4), Inches(12.3), Inches(4.5))
    tf = tb.text_frame; tf.word_wrap = True
    for k, st in enumerate(STATI):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = f"{st} ({z.get(st, 0)}): {BEDEUTUNG[st]}"
        r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(20), SCHWARZ
        p.space_after = Pt(4)
    text(f, 0.5, 6.7, 12.3, 0.4, "P = vorab geschätzte Erfolgschance (Idee besser als härteste klassische Kontrolle). Wirkung ist klassisch (I-038): „quanten-inspiriert“.", 14, GRAU)
    f.notes_slide.notes_text_frame.text = "Ideen leben in INSTITUT/ideen_folien/ideen.py. Neue Idee = neuer Eintrag, dann grafiken.py und baue.py laufen lassen."


def uebersicht(prs, teil, n_teile, ideen):
    f = neue_folie(prs, f"Übersicht ({teil}/{n_teile})")
    rows = len(ideen) + 1
    gt = f.shapes.add_table(rows, 5, Inches(0.5), Inches(1.05), Inches(12.3), Inches(0.27 * rows))
    t = gt.table
    for c, b in enumerate([1.2, 6.7, 2.4, 1.0, 1.0]): t.columns[c].width = Inches(b)
    for r in range(rows):
        t.rows[r].height = Inches(0.27)
        werte = ["ID", "Titel", "Status", "P", "Kl."] if r == 0 else [ideen[r - 1]["id"], ("★ " if ideen[r - 1].get("favorit") else "") + ideen[r - 1]["titel"], ideen[r - 1]["status"], ideen[r - 1]["p_vorab"], (ideen[r - 1].get("triage") or {}).get("klasse", "")]
        for c, w in enumerate(werte):
            cell = t.cell(r, c)
            cell.fill.solid(); cell.fill.fore_color.rgb = HELL if r == 0 else RGBColor(255, 255, 255)
            cell.margin_top = cell.margin_bottom = Inches(0.01)
            p = cell.text_frame.paragraphs[0]
            run = p.add_run(); run.text = w
            run.font.name, run.font.size, run.font.bold = "Calibri", Pt(12), r == 0
            run.font.color.rgb = GRAU if (r > 0 and c >= 2) else SCHWARZ


def clusterfolien(prs, ideen, pro=21):
    """Je Cluster 1–6 eine (oder mehrere) Übersichtsfolie(n): Tabelle der Ideen nach Score sortiert."""
    for n, name in CLUSTER.items():
        liste = sorted([i for i in ideen if (i.get("triage") or {}).get("cluster") == n],
                       key=lambda i: (-i["triage"]["score"], i["id"]))
        teile = [liste[k:k + pro] for k in range(0, len(liste), pro)] or [[]]
        for tn, teil in enumerate(teile, 1):
            titel = f"Cluster {n}: {name}" + (f" ({tn}/{len(teile)})" if len(teile) > 1 else "")
            f = neue_folie(prs, titel)
            rows = len(teil) + 1
            t = f.shapes.add_table(rows, 6, Inches(0.5), Inches(1.05), Inches(12.3), Inches(0.27 * rows)).table
            for c, b in enumerate([1.1, 6.6, 0.8, 1.0, 1.0, 1.8]): t.columns[c].width = Inches(b)
            for r in range(rows):
                t.rows[r].height = Inches(0.27)
                if r == 0:
                    werte = ["ID", "Titel", "Kl.", "Score", "N·M/K", "Status"]
                else:
                    i = teil[r - 1]; tr = i["triage"]
                    werte = [i["id"], i["titel"], tr["klasse"], f"{tr['score']:.1f}", f"{tr['nutzen']}·{tr['machbar']}/{tr['kosten']}", i["status"]]
                for c, w in enumerate(werte):
                    cell = t.cell(r, c)
                    cell.fill.solid(); cell.fill.fore_color.rgb = HELL if r == 0 else RGBColor(255, 255, 255)
                    cell.margin_top = cell.margin_bottom = Inches(0.01)
                    run = cell.text_frame.paragraphs[0].add_run(); run.text = w
                    run.font.name, run.font.size, run.font.bold = "Calibri", Pt(12), r == 0
                    run.font.color.rgb = GRAU if (r > 0 and c >= 2) else SCHWARZ
            f.notes_slide.notes_text_frame.text = "Sortiert nach Score = Nutzen·Machbarkeit/Kosten (Phase 0, triage.py). Reihenfolge im Lauf: stärkste Kontrolle zuerst."


def ideenfolie(prs, i):
    f = neue_folie(prs, f"{i['id']} · {i['titel']}")
    if i.get("favorit"):
        text(f, 10.3, 0.05, 2.7, 0.4, "★ Favorit", 16, SCHWARZ, fett=True, align=PP_ALIGN.RIGHT)
    png = HIER / "bilder" / f"{i['id']}.png"
    b, h = Image.open(png).size
    hh = 4.3; w = hh * b / h
    f.shapes.add_picture(str(png), Inches((13.333 - w) / 2), Inches(0.95), Inches(w), Inches(hh))
    tb = f.shapes.add_textbox(Inches(0.5), Inches(5.35), Inches(12.3), Inches(1.5))
    tf = tb.text_frame; tf.word_wrap = True
    for k, (lab, inh) in enumerate([("Idee:", erster_satz(i["erklaerung"])), ("Quanten-Bild:", i["quanten_bild"]), ("Test:", i["test"])]):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        zeile(f, lab, inh, p)
    text(f, 7.3, 6.95, 5.5, 0.4, f"{i['status']} · P vorab {i['p_vorab']}", 14, GRAU, align=PP_ALIGN.RIGHT)
    tr = i.get("triage")
    if tr:
        text(f, 0.5, 6.95, 6.5, 0.4, f"Klasse {tr['klasse']} · Cluster {tr['cluster']} · Score {tr['score']:.1f}", 14, GRAU)
    if i.get("ergebnis"):
        text(f, 0.5, 0.95, 12.3, 0.4, "Rauchtest: " + i["ergebnis"], 14, fett=True)
    f.notes_slide.notes_text_frame.text = f"{i['erklaerung']}\n\nWelle: {i['welle']}\n{('Favorit: ' + i['favorit'] + chr(10)) if i.get('favorit') else ''}Härteste Kontrolle / Test: {i['test']}"


def detailfolie(prs, i, n, fo):
    t = re.sub(r"^\s*" + re.escape(i["id"]) + r"\s*[·:–—-]?\s*", "", fo["titel"])
    f = neue_folie(prs, f"{i['id']} · {t}")
    text(f, 0.5, 0.95, 12.3, 0.4, f"{i['titel']} – Erklärung {n}/{len(i['ausfuehrlich'])}", 14, GRAU)
    png = HIER / "bilder" / f"{i['id']}_{n}.png"
    mit_bild = bool(fo.get("bild")) and png.exists()
    breite = 6.0 if mit_bild else 12.3
    if mit_bild:
        b, h = Image.open(png).size
        w = 6.4; hh = w * h / b
        f.shapes.add_picture(str(png), Inches(6.6), Inches(1.5), Inches(w), Inches(hh))
    tb = f.shapes.add_textbox(Inches(0.5), Inches(1.5), Inches(breite), Inches(5.6))
    tf = tb.text_frame; tf.word_wrap = True
    for k, s in enumerate(fo["punkte"]):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = "• " + s
        r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(16 if mit_bild else 18), SCHWARZ
        p.space_after = Pt(6)


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    titelfolie(prs)
    pro = 21
    teile = [IDEEN[k:k + pro] for k in range(0, len(IDEEN), pro)]
    for n, t in enumerate(teile, 1):
        uebersicht(prs, n, len(teile), t)
    clusterfolien(prs, IDEEN)
    for i in IDEEN:
        ideenfolie(prs, i)
        for n, fo in enumerate(i.get("ausfuehrlich", []), 1):
            detailfolie(prs, i, n, fo)
    prs.save(HIER / "IDEEN_QIRE.pptx")
    print("gespeichert:", len(prs.slides), "Folien")


if __name__ == "__main__":
    main()
