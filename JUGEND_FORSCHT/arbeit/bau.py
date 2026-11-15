#!/usr/bin/env python3
"""Baut QIRE_Arbeit_Entwurf.pdf aus den Markdown-Kapiteln (pandoc -> HTML/MathML -> Chromium-Druck).
Aufruf: python3 JUGEND_FORSCHT/arbeit/bau.py   (kein Netz nötig; Abbildungen: .pdf-Verweise werden zu .png)"""
import re, subprocess, sys, os, json, tempfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
REIHE = ["titel.md", "ueberblick*.md", "kap01*.md", "kap02_grundlagen.md", "kap03_literatur.md", "kap04_methode.md",
         "kap05_06.md", "kap07_08.md", "kap09_10.md", "kap11*.md", "quellen.md"]
AUS = HIER / "QIRE_Arbeit_Entwurf.pdf"
NODE_PATH = "/opt/node-tools/node_modules"

CSS = """
@page { size: A4; }
body { font-family: "Liberation Sans", Arimo, Arial, sans-serif; font-size: 11pt; line-height: 1.5;
       margin: 0; text-align: justify; hyphens: auto; }
h1 { font-size: 15pt; line-height: 1.3; margin: 1.2em 0 .4em; break-after: avoid; }
h2 { font-size: 12.5pt; line-height: 1.3; margin: 1em 0 .3em; break-after: avoid; }
h3 { font-size: 11pt; line-height: 1.3; margin: .8em 0 .2em; break-after: avoid; }
p { margin: 0 0 .5em; orphans: 2; widows: 2; }
h1.kap, h2.kap { font-size: 15pt; margin-top: 1.2em; }
figure { margin: .6em auto; width: 8cm; text-align: center; break-inside: avoid; }
figure img { width: 8cm; max-width: 100%; height: auto; }
figcaption { font-size: 10pt; line-height: 1.3; text-align: left; margin-top: .2em; }
img { max-width: 100%; }
body, p, li, td { overflow-wrap: anywhere; }
code { white-space: pre-wrap; word-break: break-all; }
pre { white-space: pre-wrap; }
math { max-width: 100%; }
table { border-collapse: collapse; font-size: 9.5pt; line-height: 1.3; margin: .6em 0; width: 100%; break-inside: avoid; }
th, td { border: .5pt solid #666; padding: 1.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #eee; }
code { font-family: "Liberation Mono", monospace; font-size: 9.5pt; }
math[display="block"] { margin: .4em 0; }
blockquote { margin: .5em 1cm; font-size: 10pt; }
.platzhalter { color: #c00; font-weight: bold; }
.titelblatt { break-after: page; text-align: center; padding-top: 6cm; }
.ueberblick, .inhalt { break-after: page; }
.quellen { break-before: page; }
.inhalt h1 { font-size: 15pt; margin-top: 0; }
.toc { list-style: none; padding: 0; margin: 0; }
.toc li { display: flex; align-items: baseline; margin: 0 0 .35em; text-align: left; }
.toc .t { flex: 0 1 auto; }
.toc .p { flex: 1 1 auto; border-bottom: 1pt dotted #444; margin: 0 .3em; height: .7em; }
.toc .n { flex: 0 0 auto; min-width: 1.5em; text-align: right; }
"""

KAP = re.compile(r"^#{1,2}\s+((Kapitel\s+)?\d+[\s:]|Quellenverzeichnis|Unterstützungsleistungen)")

def lade():
    teile, fehlt = [], []
    for muster in REIHE:
        d = sorted(HIER.glob(muster))
        if not d:
            fehlt.append(muster)
        teile += d
    for m in fehlt:
        print(f"WARNUNG: {m} fehlt, übersprungen", file=sys.stderr)
    return teile

def vorbereiten(text):
    text = re.sub(r"[ \t]*<!--.*?-->", "", text, flags=re.S)                      # Q-Kommentare
    def bild(m):
        pfad = re.sub(r"\.pdf(?=[)\s#])", ".png", m.group(0))
        return pfad
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", bild, text)
    text = re.sub(r"^(#{1,2} .*?)\s*$", lambda m: m.group(1) + " {.kap}" if KAP.match(m.group(1)) else m.group(1), text, flags=re.M)
    text = re.sub(r"(\[PLATZHALTER[^\]]*\])", r"[\1]{.platzhalter}", text)
    return text

def kopf(md):
    """(Titel) der Kapitelüberschriften einer Datei, in Reihenfolge."""
    out = []
    for z in md.split("\n"):
        m = re.match(r"(#{1,2} .*?)\s*\{\.kap\}\s*$", z)
        if m:
            out.append(re.sub(r"[*_`$\\]", "", m.group(1).lstrip("# ")).strip())
    return out

def inhalt_html(titel, seiten):
    import html as H
    li = "".join(f'<li><span class="t">{H.escape(t)}</span><span class="p"></span><span class="n">{seiten.get(t, "00")}</span></li>'
                 for t in titel)
    return f'<section class="inhalt"><h1>Inhaltsverzeichnis</h1><ul class="toc">{li}</ul></section>'

def html_bauen(kapitel, seiten):
    teile, titel, toc_da = [], [], False
    for name, md in kapitel:
        titel += kopf(md)
    for name, md in kapitel:
        (TMP / "k.md").write_text(md, encoding="utf-8")
        h = subprocess.run(["pandoc", "-f", "markdown+tex_math_dollars+pipe_tables-smart", "-t", "html5",
                            "--mathml", "--wrap=none", "-o", "-", str(TMP / "k.md")],
                           capture_output=True, text=True, check=True, cwd=HIER).stdout
        if name.startswith("titel"):
            h = f'<section class="titelblatt">{h}</section>'
        elif name.startswith("ueberblick"):
            h = f'<section class="ueberblick">{h}</section>'
        elif name.startswith("quellen"):
            h = f'<section class="quellen" data-kap="{name}">{h}</section>'
        else:
            if not toc_da:   # Inhaltsverzeichnis direkt vor das erste Kapitel
                h = inhalt_html(titel, seiten) + f'<section data-kap="{name}">{h}</section>'
                toc_da = True
            else:
                h = f'<section data-kap="{name}">{h}</section>'
        teile.append(h)
    return (f'<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><title>QIRE Entwurf</title>'
            f'<base href="file://{HIER}/"><style>{CSS}</style></head><body>' + "\n".join(teile) + "</body></html>"), titel

JS = r"""
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + process.argv[2]);
  await p.waitForLoadState('load');
  const m = { top: '95px', right: '97px', bottom: '76px', left: '95px' };
  await p.pdf({ path: process.argv[3], format: 'A4', printBackground: true, margin: m,
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-family:Liberation Sans,Arial,sans-serif;font-size:9px;width:100%;text-align:center;"><span class="pageNumber"></span></div>' });
  await p.pdf({ path: process.argv[4], format: 'A4', printBackground: true, margin: m });
  await b.close();
})();
"""

def drucken(html):
    (TMP / "arbeit.html").write_text(html, encoding="utf-8")
    (TMP / "druck.js").write_text(JS)
    env = dict(os.environ, NODE_PATH=NODE_PATH)
    subprocess.run(["node", str(TMP / "druck.js"), str(TMP / "arbeit.html"), str(TMP / "mit.pdf"), str(TMP / "ohne.pdf")],
                   check=True, env=env)
    from pypdf import PdfReader, PdfWriter
    mit, ohne = PdfReader(str(TMP / "mit.pdf")), PdfReader(str(TMP / "ohne.pdf"))
    w = PdfWriter()
    w.add_page(ohne.pages[0])              # Titelseite ohne Seitenzahl
    for p in mit.pages[1:]:
        w.add_page(p)
    with open(AUS, "wb") as f:
        w.write(f)

def seitenfinden(titel, toc_seite=1):
    """Seite (1-basiert) je Kapitelüberschrift (15 pt), gesucht ab der Seite nach dem Inhaltsverzeichnis."""
    import pdfplumber
    res, pos = {}, toc_seite
    with pdfplumber.open(AUS) as pdf:
        gross = [re.sub(r"\s+", "", "".join(c["text"] for c in s.chars if c["size"] >= 14.5)) for s in pdf.pages]
        n = len(pdf.pages)
        for t in titel:
            key = re.sub(r"\s+", "", t)[:20]
            for i in range(pos, n):
                if key in gross[i]:
                    res[t] = i + 1; pos = i; break
    return res, n

TMP = Path(tempfile.mkdtemp(prefix="qirebau_"))

def main():
    dateien = lade()
    if not dateien:
        sys.exit("keine Kapitel gefunden")
    kapitel = [(f.name, vorbereiten(f.read_text(encoding="utf-8"))) for f in dateien]
    seiten = {}
    html, titel = html_bauen(kapitel, seiten)
    for lauf in range(3):   # Durchläufe, bis die Seitenzahlen im Inhaltsverzeichnis stabil sind
        drucken(html)
        # Seite des Inhaltsverzeichnisses: suchen
        import pdfplumber
        with pdfplumber.open(AUS) as pdf:
            tocs = next(i for i, s in enumerate(pdf.pages) if "Inhaltsverzeichnis" in (s.extract_text() or "")[:60])
        neu, n = seitenfinden(titel, tocs + 1)
        if neu == seiten:
            break
        seiten = neu
        html, _ = html_bauen(kapitel, seiten)
    auswerten(kapitel, titel, seiten, tocs, n)

def auswerten(kapitel, titel, seiten, tocs, n):
    import pdfplumber
    with pdfplumber.open(AUS) as pdf:
        txt = [(s.extract_text() or "").replace("\n", " ") for s in pdf.pages]
        alle = " ".join(txt)
        leer = re.findall(r".{12} [.,;:)]", alle)
        print(f"\nSeiten gesamt: {n}   Datei: {AUS.name}  {AUS.stat().st_size/1024:.0f} KB   Inhaltsverzeichnis: S. {tocs+1}")
        print(f"Leerzeichen vor . , ; : ): {len(leer)}", leer[:5])
        # Ränder (in cm) über alle Seiten, ohne Fußzeile
        x0 = min(c["x0"] for s in pdf.pages for c in s.chars if c["text"].strip())
        x1 = max(c["x1"] for s in pdf.pages for c in s.chars if c["text"].strip())
        top = min(c["top"] for s in pdf.pages for c in s.chars if c["text"].strip())
        W, Hh = float(pdf.pages[0].width), float(pdf.pages[0].height)
        fuss = Hh - 2.0 / 2.54 * 72
        bot = max(c["bottom"] for s in pdf.pages for c in s.chars if c["text"].strip() and c["bottom"] < fuss + 2)
        cm = lambda v: v / 72 * 2.54
        print(f"Ränder: links {cm(x0):.3f}  rechts {cm(W-x1):.3f}  oben {cm(top):.3f}  unten {cm(Hh-bot):.3f} cm")
        # Textseiten: Beginn Kap. 1 bis Ende Kap. 11 (vor Quellenverzeichnis), Dezimalzahl
        k1 = next((t for t in titel if re.match(r"1[\s:]", t) or t.startswith("1 ")), None)
        qv = seiten.get("Quellenverzeichnis")
        if k1 and qv:
            a, e = seiten[k1] - 1, qv - 2     # 0-basiert: erste Seite Kap. 1, letzte Seite Kap. 11
            s = pdf.pages[e]
            unten = max(c["bottom"] for c in s.chars if c["text"].strip() and c["bottom"] < fuss)
            oben = 2.5 / 2.54 * 72
            fill = (unten - oben) / (fuss - oben)
            ts = (e - a) + fill
            print("Textseiten (Kap. 1 bis Ende Kap. 11): " + f"{ts:.1f}".replace(".", ",") + f"  (S. {a+1} bis {e+1}, letzte Seite {fill*100:.0f} % gefüllt)  Ziel <= 15")
            if ts > 15:
                print(f"WARNUNG: Textseiten {ts:.1f} > 15".replace(".", ","), file=sys.stderr)
        else:
            print("WARNUNG: Kap. 1 oder Quellenverzeichnis nicht gefunden", file=sys.stderr)
    print("Inhaltsverzeichnis:", {t[:25]: p for t, p in seiten.items()})
    wsum = sum(len(re.findall(r"\w+", md)) for _, md in kapitel)
    print(f"Wörter gesamt (grob): {wsum}")

if __name__ == "__main__":
    main()
