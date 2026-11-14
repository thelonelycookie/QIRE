#!/usr/bin/env python3
"""Baut QIRE_Arbeit_Entwurf.pdf aus den Markdown-Kapiteln (pandoc -> HTML/MathML -> Chromium-Druck).
Aufruf: python3 JUGEND_FORSCHT/arbeit/bau.py   (kein Netz nötig; Abbildungen: .pdf-Verweise werden zu .png)"""
import re, subprocess, sys, os, json, tempfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
REIHE = ["titel.md", "kap01*.md", "kap02_grundlagen.md", "kap03_literatur.md", "kap04_methode.md",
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
h1.kap { break-before: page; margin-top: 0; }
h1.kap.erstes { break-before: auto; }
figure { margin: .6em auto; width: 8cm; text-align: center; break-inside: avoid; }
figure img { width: 8cm; max-width: 100%; height: auto; }
figcaption { font-size: 9.5pt; line-height: 1.3; text-align: left; margin-top: .2em; }
img { max-width: 100%; }
table { border-collapse: collapse; font-size: 9.5pt; line-height: 1.3; margin: .6em 0; width: 100%; break-inside: avoid; }
th, td { border: .5pt solid #666; padding: 1.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #eee; }
code { font-family: "Liberation Mono", monospace; font-size: 9.5pt; }
math[display="block"] { margin: .4em 0; }
blockquote { margin: .5em 1cm; font-size: 10pt; }
.platzhalter { color: #c00; font-weight: bold; }
.titelblatt { break-after: page; text-align: center; padding-top: 6cm; }
"""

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
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)                      # Q-Kommentare
    def bild(m):
        pfad = re.sub(r"\.pdf(?=[)\s#])", ".png", m.group(0))
        return pfad
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", bild, text)
    text = re.sub(r"(\[PLATZHALTER[^\]]*\])", r"[\1]{.platzhalter}", text)
    return text

def main():
    dateien = lade()
    if not dateien:
        sys.exit("keine Kapitel gefunden")
    kapitel = []   # (name, markdown)
    for f in dateien:
        kapitel.append((f.name, vorbereiten(f.read_text(encoding="utf-8"))))
    tmp = Path(tempfile.mkdtemp(prefix="qirebau_"))
    teile = []
    for i, (name, md) in enumerate(kapitel):
        (tmp / "k.md").write_text(md, encoding="utf-8")
        h = subprocess.run(["pandoc", "-f", "markdown+tex_math_dollars+pipe_tables-smart", "-t", "html5",
                            "--mathml", "--wrap=none", "-o", "-", str(tmp / "k.md")],
                           capture_output=True, text=True, check=True, cwd=HIER).stdout
        if name.startswith("titel"):
            h = f'<section class="titelblatt">{h}</section>'
        else:
            h = h.replace("<h1", '<h1 class="kap%s"' % (" erstes" if i == 0 else ""), 1)
            h = f'<section data-kap="{name}">{h}</section>'
        teile.append(h)
    html = (f'<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><title>QIRE Entwurf</title>'
            f'<base href="file://{HIER}/"><style>{CSS}</style></head><body>' + "\n".join(teile) + "</body></html>")
    (tmp / "arbeit.html").write_text(html, encoding="utf-8")
    js = r"""
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + process.argv[2]);
  await p.waitForLoadState('load');
  await p.pdf({ path: process.argv[3], format: 'A4', printBackground: true,
    margin: { top: '2.5cm', right: '2.5cm', bottom: '2cm', left: '2.5cm' },
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-family:Liberation Sans,Arial,sans-serif;font-size:9px;width:100%;text-align:center;"><span class="pageNumber"></span></div>' });
  await b.close();
})();
"""
    (tmp / "druck.js").write_text(js)
    env = dict(os.environ, NODE_PATH=NODE_PATH)
    subprocess.run(["node", str(tmp / "druck.js"), str(tmp / "arbeit.html"), str(AUS)], check=True, env=env)
    auswerten(kapitel)

def auswerten(kapitel):
    import pdfplumber
    with pdfplumber.open(AUS) as pdf:
        seiten = [(s.extract_text() or "") for s in pdf.pages]
    n = len(seiten)
    print(f"\nSeiten gesamt: {n}   Datei: {AUS.name}  {AUS.stat().st_size/1024:.0f} KB")
    # Kapitelanfang = erste Seite, die die erste Überschrift enthält
    start = []
    pos = 0
    for name, md in kapitel:
        m = re.search(r"^#\s+(.+)$", md, flags=re.M)
        titel = re.sub(r"[*_`$\\]", "", m.group(1)).strip() if m else None
        s = None
        if titel:
            key = titel[:25]
            for i in range(pos, n):
                if key in seiten[i].replace("\n", " "):
                    s = i; break
        if s is not None:
            pos = s
        start.append(s)
    textseiten = 0
    for k, (name, md) in enumerate(kapitel):
        w = len(re.findall(r"\w+", re.sub(r"\$[^$]*\$|[#*`|]", " ", md)))
        s = start[k]
        if s is None:
            print(f"  {name:24s} Wörter {w:5d}  Seiten ?"); continue
        e = next((x for x in start[k+1:] if x is not None), n)
        e = max(e, s + 1) if e == s else e
        anz = e - s
        zaehlt = not (name.startswith("titel") or name.startswith("quellen"))
        if zaehlt: textseiten += anz
        print(f"  {name:24s} Wörter {w:5d}  S. {s+1}-{e}  ({anz} S.){'' if zaehlt else ' [zählt nicht]'}")
    print(f"Textseiten (ohne Titel/Quellen, grob, Kapitel beginnen auf neuer Seite): {textseiten}  (Ziel <= 15)")

if __name__ == "__main__":
    main()
