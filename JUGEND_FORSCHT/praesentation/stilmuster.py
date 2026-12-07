import random
random.seed(1)
def raster(n,fill,col,cell=14,x0=0,y0=0):
    s=""
    for i in range(n):
        for j in range(n):
            c=col if fill(i,j) else "#fff"
            s+=f'<rect x="{x0+j*cell}" y="{y0+i*cell}" width="{cell}" height="{cell}" fill="{c}" stroke="#bbb" stroke-width="0.6"/>'
    return s
def had(i,j): return bin(i&j).count("1")%2==0
dense=lambda i,j: True
def slide(stil):
    if stil=="A":
        bg="#fff";tx="#222"
        body=f'''
        <g font-family="Inter,Helvetica,Arial" font-size="20" fill="#222">
        <text x="60" y="60" font-size="34" font-weight="700">Die Idee: Mischen statt Lernen</text>
        <g transform="translate(90,120)">
          <text x="120" y="-10" text-anchor="middle" font-size="18" fill="#555">klassisch</text>
          <rect x="40" y="0" width="160" height="50" rx="8" fill="#BFE4F7" stroke="#333" stroke-width="1.5"/><text x="120" y="32" text-anchor="middle">Eingabe</text>
          <rect x="40" y="90" width="160" height="70" rx="8" fill="#FFE0B5" stroke="#333" stroke-width="1.5"/><text x="120" y="122" text-anchor="middle">dichte Schicht</text><text x="120" y="146" text-anchor="middle" font-size="15">16,8 Mio. Parameter</text>
          <rect x="40" y="200" width="160" height="50" rx="8" fill="#CDE8D0" stroke="#333" stroke-width="1.5"/><text x="120" y="232" text-anchor="middle">Ausgabe</text>
          <path d="M120 50 V88 M120 160 V198" stroke="#222" stroke-width="2" marker-end="url(#p)"/>
        </g>
        <g transform="translate(480,120)">
          <text x="120" y="-10" text-anchor="middle" font-size="18" fill="#555">QIRE</text>
          <rect x="40" y="0" width="160" height="50" rx="8" fill="#BFE4F7" stroke="#333" stroke-width="1.5"/><text x="120" y="32" text-anchor="middle">Eingabe</text>
          <rect x="40" y="90" width="160" height="70" rx="8" fill="#F4C9C9" stroke="#C0392B" stroke-width="2.5"/><text x="120" y="122" text-anchor="middle">feste Mischung</text><text x="120" y="146" text-anchor="middle" font-size="15">0 Parameter</text>
          <rect x="40" y="185" width="160" height="40" rx="8" fill="#F4C9C9" stroke="#C0392B" stroke-width="2.5"/><text x="120" y="211" text-anchor="middle">|z|²</text>
          <rect x="40" y="250" width="160" height="50" rx="8" fill="#CDE8D0" stroke="#333" stroke-width="1.5"/><text x="120" y="282" text-anchor="middle">Ausgabe</text>
          <path d="M120 50 V88 M120 160 V183 M120 225 V248" stroke="#222" stroke-width="2" marker-end="url(#p)"/>
        </g>
        <text x="800" y="500" font-size="15" fill="#888" text-anchor="end">rot = neu bei QIRE</text>
        </g>'''
    elif stil=="B":
        bg="#fff";tx="#1a1a1a"
        body=f'''
        <g font-family="Latin Modern Roman,CMU Serif,Georgia,serif" fill="#1a1a1a">
        <text x="60" y="60" font-size="34">Dicht gegen strukturiert</text>
        <line x1="60" y1="75" x2="300" y2="75" stroke="#E8590C" stroke-width="3"/>
        <g transform="translate(110,130)">{raster(16,dense,"#4C78A8")}</g>
        <g transform="translate(500,130)">{raster(16,had,"#E8590C")}</g>
        <text x="222" y="400" text-anchor="middle" font-size="22">jede Zahl gelernt</text>
        <text x="612" y="400" text-anchor="middle" font-size="22">festes Muster (Hadamard)</text>
        <text x="222" y="435" text-anchor="middle" font-size="18" fill="#666">N² Parameter</text>
        <text x="612" y="435" text-anchor="middle" font-size="18" fill="#E8590C">0 Parameter · N log N</text>
        </g>'''
    else:
        bg="#fff";tx="#222"
        bars=[("dichte Schicht",16.8,"#4A72A8"),("QIRE-Struktur",0.0,"#F28E2B")]
        body=f'''
        <g font-family="Inter,Helvetica,Arial" fill="#222">
        <text x="60" y="60" font-size="34" font-weight="800">Gleich gut – fast ohne Parameter</text>
        <text x="60" y="92" font-size="18" fill="#666">Fashion-MNIST, 15 Seeds</text>
        <line x1="200" y1="140" x2="200" y2="420" stroke="#ccc"/>
        <rect x="200" y="170" width="560" height="80" fill="#4A72A8"/><text x="190" y="218" text-anchor="end" font-size="20">dicht</text><text x="745" y="220" text-anchor="end" font-size="26" font-weight="800" fill="#fff">16,8 Mio.</text>
        <rect x="200" y="300" width="6" height="80" fill="#F28E2B"/><text x="190" y="348" text-anchor="end" font-size="20">QIRE</text><text x="220" y="350" font-size="26" font-weight="800" fill="#F28E2B">≈ 0 gelernt · Genauigkeit +0,23 pp</text>
        <text x="200" y="455" font-size="16" fill="#888">Mischparameter</text>
        </g>'''
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="880" height="495" viewBox="0 0 880 495">
<defs><marker id="p" markerWidth="10" markerHeight="10" refX="8" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#222"/></marker></defs>
<rect width="880" height="495" fill="{bg}"/>{body}</svg>'''
names={"A":"A · Pastell-Blöcke (Transformer, Primer)","B":"B · Minimal + 1 Akzent, Raster (Monarch)","C":"C · Satte Vergleichsgrafik (FlashAttention, Chinchilla)"}
html='<html><body style="margin:0;background:#e5e5e5;font-family:Arial;padding:20px">'
for k in "ABC":
    html+=f'<h2 style="margin:10px 0">{names[k]}</h2><div style="box-shadow:0 2px 8px #0003;width:880px;margin-bottom:20px">{slide(k)}</div>'
html+='</body></html>'
open("stile.html","w").write(html)
