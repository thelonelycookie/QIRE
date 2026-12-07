# Style Sheet: QIRE-Vortrag in der Jugend-forscht-AG

*Stand 07.12.2026. Anlass: Herr Kaden, AG, Dienstag 9. Stunde. Publikum: Herr Kaden und Léandre. Länge 20 min (Malte; Kaden hatte 10 min vorgeschlagen).*

## 1. Grundsatz
- **Fast nur Bilder.** Jede Folie hat ein großes Bild, das eine Aussage trägt. Text auf der Folie gibt es nur als Überschrift und knappe Beschriftung, erklärt wird mündlich.
- **Außerhalb der Bilder: nur Schwarz auf Weiß.** Keine farbigen Überschriften, Linien, Rahmen, Kästen oder Hervorhebungen. Farbe gibt es nur in den Bildern.
- Der Stil ist aus arXiv-Abbildungen abgeleitet (Transformer 1706.03762, Primer 2109.08668, Monarch 2204.00595, FlashAttention 2205.14135, Chinchilla 2203.15556). Vorschau: `stilvorschlaege.png`.

## 2. Folie
| Element | Regel |
|---|---|
| Format | PowerPoint (.pptx), 16:9 |
| Hintergrund | komplett weiß `#FFFFFF`, kein Logo, keine Fußleiste |
| Schrift | PowerPoint-Standard (Theme-Schrift Calibri; erscheint im Office auf dem Vortrags-PC als dessen Standardschrift) |
| Überschrift | links oben, schwarz, 32 pt, fett, höchstens eine Zeile |
| Text | schwarz, ≥ 20 pt, höchstens 1–2 kurze Zeilen pro Folie |
| Bild | so groß wie möglich, zentriert unter der Überschrift |
| Quellenangabe | nur bei übernommenen oder nachgezeichneten Inhalten: unter dem Bild, grau `#808080`, 12 pt, z. B. „nach Vaswani et al. 2017, arXiv:1706.03762“; bei eigenen Daten „Daten: eigene Läufe I-0xx“ |
| Seitenzahl | keine |

## 3. Bilder (alle neu gezeichnet, aus `INSTITUT/ergebnisse/*.json`, nichts neu gerechnet)
- **Eine Aussage pro Bild.** Bildtext ≥ 18 pt bei Folienbreite, sans-serif (Carlito, gleich breit wie Calibri), Dezimalkomma.
- **Farbe hat feste Bedeutung, auf allen Folien gleich:**
  - Orange `#F28E2B` = QIRE / feste Struktur (das Neue)
  - Blau `#4A72A8` = dicht / klassische Vergleichsmodelle
  - Grau `#BBBBBB` = Neutrales, Hilfslinien
  - Rot `#D62728` nur für „versagt / nicht belegt“
  - Pastell nur in Ablaufbildern (Primer/Transformer-Prinzip): Eingabe `#BFE4F7`, Ausgabe `#CDE8D0`, das Neue `#FFE0B5` mit orangem Rand
- **Drei Bildtypen:**
  1. *Ablauf* (Idee, Schaltkreis): abgerundete Kästen, 1,5 px dunkelgraue Kontur, schwarze Pfeile, 1–3 Wörter pro Kasten.
  2. *Raster* (dicht gegen Hadamard): Matrix als Kästchen, gefüllt = Zahl, weiß = 0.
  3. *Vergleich* (Ergebnisse): dicke Balken oder Punkte mit Fehlerbalken, die Kernzahl groß direkt am Balken, keine Legende (stattdessen direkt beschriften), dünnes graues Gitter nur, wenn nötig.
- Ehrlichkeit: „quanten-inspiriert“, nie „Quantenvorteil“; Zahlen nur aus `KERNAUSSAGE_2026-11-15.md`/`befunde.md` mit Lauf-ID.

## 4. Ablauf (16 Folien, von Malte bestätigt 07.12.)
1. **Idee (≈ 5 min):** Titel · Problem (KI riesig) · Inspiration Quantenschaltkreis (mischen, messen |z|²) · Idee (feste Hadamard-Mischung statt gelernter Schicht)
2. **Stand (≈ 7 min):** QIRE-Zelle = feste Mischung (I-038) · Vorteil aus Struktur, nicht Born · Fashion: ersetzt 16,8-Mio-Schicht (I-042) · schneller ab N ≥ 4.096 · Sprachmodell kompakter, nicht besser (I-045-v5)
3. **Probleme (≈ 5 min):** kein Quantenvorteil · CIFAR-Rohpixel versagt · Sprachmodell-Frühregime-Effekt · Rechenzeit und Vorregistrierung
4. **Ziel bis Januar (≈ 3 min):** offene Läufe (I-053, I-043-1B, I-050/051) · Zeitstrahl (Rechenstopp 12.12., Abgabe Januar, Regional Februar) · Kernsatz als Bild

## 5. Umsetzung (meine Entscheidungen, korrigierbar)
- Bilder als PNG (300 dpi) mit matplotlib, Skript `bilder.py`; Folien mit python-pptx, Skript `baue_folien.py`; Ausgabe `QIRE_AG_Vortrag.pptx`.
- Sprechernotizen pro Folie mit 2–4 Stichpunkten (was du sagst), damit die Folien selbst bildlich bleiben.
