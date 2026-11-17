"""Baut Mathe_Aufgaben_QIRE.pdf aus auftrag.md (pandoc + Chromium)."""
import json, re, subprocess, tempfile, os
from pathlib import Path
HIER = Path(__file__).resolve().parent
J = HIER.parent

def ohne_kommentare(t): return re.sub(r"\s*<!--.*?-->", "", t, flags=re.S)
def tiefer(t): return re.sub(r"^(#+)", lambda m: m.group(1) + "#", t, flags=re.M)

md = (HIER / "auftrag.md").read_text()
md = md.replace("@@RECHNUNG_PY@@", (J / "spicker/rechnung.py").read_text().rstrip())
d = json.loads((J / "spicker/rechnung.json").read_text())
t1 = d["teil1"]
tab = ["**Teil 1** ($n = 4$, $N = 16$): maximale Abweichung Schaltung gegen Formel "
       f"{t1['max_abweichung']:.1e}; Summe der Born-Wahrscheinlichkeiten {t1['born_p_summe']:.15f}; "
       f"Gatter der Mischung: {t1['gatter_mischung']['H']} H, {t1['gatter_mischung']['CZ']} CZ; "
       f"Laden eines beliebigen Vektors: {t1['laden_cx']} CNOT nach Transpilieren.", "",
       "Mittlerer größter Schätzfehler der Wahrscheinlichkeiten bei $S$ Schüssen: " +
       ", ".join(f"$S={s}$: {t1['fehler_S'+str(s)]:.4f}" for s in (10, 100, 1000, 10000)) + ".", "",
       f"**Teil 2** ($S = {d['teil2']['S']}$ Schüsse):", "",
       "| $n$ | $N$ | dicht | klassisch (FWHT) | Mischung/Schuss | Fall A gesamt | Fall B gesamt | $S^*$ |",
       "|---|---|---|---|---|---|---|---|"]
for z in d["teil2"]["zeilen"]:
    tab.append(f"| {z['n']} | {z['N']:,} | {z['dicht']:.3g} | {z['fwht_klassisch']:,} | {z['q_pro_schuss_mischen']} | "
               f"{z['q_gesamt_laden_beliebig']:,} | {z['q_gesamt_quantendaten']:,} | {z['S_gleichstand']:.2f} |".replace(",", "."))
t3 = d["teil3"]
tab += ["", f"**Teil 3** ($K = {t3['K']}$, $P_e = {t3['Pe']}$): $I_{{\\text{{nötig}}}} = {t3['I_noetig_bit']:.4f}$ Bit.", "",
        "| Messbasis | Information je Schuss (Bit) | $S_{\\min}$ |", "|---|---|---|"]
for k, v in t3["I_pro_schuss"].items():
    tab.append(f"| {k} | {v:.3f} | {t3['min_schuesse'][k]} |")
md = md.replace("@@RECHNUNG_JSON@@", "\n".join(tab).replace("0.", "0,") if False else "\n".join(tab))
kap9 = (J / "arbeit/kap09_10.md").read_text()
m = re.search(r"### 9\.4.*?(?=\n## )", kap9, flags=re.S)
md = md.replace("@@KAP94@@", tiefer(ohne_kommentare(m.group(0))))
md = md.replace("@@KAP2@@", tiefer(tiefer(ohne_kommentare((J / "arbeit/kap02_grundlagen.md").read_text()))))

CSS = """@page{size:A4;margin:2.5cm 2.5cm 2cm 2.5cm}
body{font-family:"Liberation Sans",Arial,sans-serif;font-size:11pt;line-height:1.45;text-align:justify;hyphens:auto}
header{text-align:center;margin-bottom:1.5em} h1.title{font-size:18pt;margin:0} p.subtitle{font-size:11pt;color:#444}
h2{font-size:14pt;margin:1.2em 0 .4em;border-bottom:1px solid #999} h3{font-size:12pt;margin:1em 0 .3em} h4{font-size:11pt}
table{border-collapse:collapse;font-size:9pt;margin:.6em 0;width:100%} th,td{border:.5pt solid #777;padding:2pt 4pt;text-align:left}
th{background:#eee} pre{font-size:7.5pt;line-height:1.25;background:#f6f6f6;padding:6pt;white-space:pre-wrap;overflow-wrap:anywhere}
code{font-family:"Liberation Mono",monospace;font-size:9.5pt} blockquote{margin:.5em 0 .5em 1em;padding-left:.6em;border-left:3px solid #bbb}
p,li{overflow-wrap:anywhere} h2{break-after:avoid} h3{break-after:avoid}"""
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "a.md").write_text(md); (tmp / "s.css").write_text(CSS)
    subprocess.run(["pandoc", str(tmp / "a.md"), "-s", "--mathml", "-c", str(tmp / "s.css"),
                    "--metadata", "lang=de", "-o", str(tmp / "a.html")], check=True)
    (tmp / "p.js").write_text("""const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();const p=await b.newPage();
await p.goto('file://'+process.argv[2]);await p.pdf({path:process.argv[3],format:'A4',preferCSSPageSize:true,displayHeaderFooter:true,
headerTemplate:'<span></span>',footerTemplate:'<div style="font-size:8pt;width:100%;text-align:center"><span class="pageNumber"></span> / <span class="totalPages"></span></div>'});await b.close();})();""")
    env = dict(os.environ, NODE_PATH="/opt/node-tools/node_modules")
    subprocess.run(["node", str(tmp / "p.js"), str(tmp / "a.html"), str(HIER / "Mathe_Aufgaben_QIRE.pdf")], check=True, env=env)
print("fertig:", HIER / "Mathe_Aufgaben_QIRE.pdf")
