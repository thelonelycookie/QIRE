# QIRE-AG-Vortrag: Umsetzungsplan

> **Für ausführende Agenten:** Aufgaben der Reihe nach abarbeiten, Checkboxen (`- [ ]`) abhaken.

**Ziel:** 16 neu gezeichnete Bilder und daraus eine PowerPoint (`QIRE_AG_Vortrag.pptx`) mit Sprechernotizen, genau nach `STYLESHEET.md`.
**Aufbau:** `bilder.py` zeichnet je Folie ein PNG (matplotlib, Daten über `lade()` aus `JUGEND_FORSCHT/arbeit/abbildungen/erzeuge.py`). `baue_folien.py` setzt die PNGs mit python-pptx auf weiße 16:9-Folien.
**Technik:** Python 3, matplotlib, numpy, python-pptx, Schrift Carlito (Bilder) / Calibri (Folien).
**Spec:** `JUGEND_FORSCHT/praesentation/STYLESHEET.md`

## Globale Regeln (aus dem Style Sheet)
- Alles auf Deutsch, Dezimalkomma, Tausenderpunkt.
- Farben in Bildern: Orange `#F28E2B` = QIRE/Struktur, Blau `#4A72A8` = dicht/klassisch, Grau `#BBBBBB` = neutral, Rot `#D62728` nur „versagt/nicht belegt“. Pastell nur in Ablaufbildern: Eingabe `#BFE4F7`, Ausgabe `#CDE8D0`, das Neue `#FFE0B5` mit orangem Rand.
- Bildtext ≥ 18 pt bei Bildgröße 12,0 × 5,6 Zoll (passt unter die Überschrift), 300 dpi, weißer Hintergrund, keine Legende (direkt beschriften), kein Bildtitel (der steht auf der Folie), Rahmenlinien oben/rechts aus.
- Zahlen nur aus `INSTITUT/ergebnisse/*.json` (neueste Datei je ID, Funktion `lade`) bzw. aus `INSTITUT/KERNAUSSAGE_2026-11-15.md`, `JUGEND_FORSCHT/arbeit/befunde.md`, `INSTITUT/LABORBUCH.md`, `JUGEND_FORSCHT/ZEITLEISTE.md`. Nichts neu rechnen außer Mittelwerten und KIs (`ki` aus `erzeuge.py`).
- „quanten-inspiriert“, nie „Quantenvorteil“ als Behauptung.
- Commits als Malte: `git -c user.name="Malte Liebscher" -c user.email="liebschermalte@gmail.com" commit`, keine weiteren Zeilen; auf `main`, vorher `git pull --no-rebase`.

## Prüfschwerpunkte
1. Schrift im Bild zu klein auf dem Beamer → jede Beschriftung ≥ 18 pt, im Render geprüft.
2. Zahl im Bild stimmt nicht mit Kernaussage/befunde überein → `pruefe_zahlen()` vergleicht die Kernzahlen.
3. Bild sprengt die Folie oder überdeckt die Quellenzeile → feste Bildbox in `baue_folien.py`.
4. Farbe außerhalb der Bilder → `baue_folien.py` setzt nur Schwarz und Grau `#808080`.
5. PowerPoint öffnet die Datei nicht sauber → Prüfung durch Neu-Laden mit python-pptx und Rendern über LibreOffice (falls vorhanden) zu PNG.

---

### Aufgabe 1: Bilder (`bilder.py`)

**Dateien:** neu `JUGEND_FORSCHT/praesentation/bilder.py`, Ausgabe `JUGEND_FORSCHT/praesentation/bilder/fNN_name.png`

**Schnittstellen:** erzeugt `BILDER: list[tuple[str, str, str]]` = (Dateiname, Folienüberschrift, Quellenzeile) in Folienreihenfolge; `baue_folien.py` importiert diese Liste. `python3 bilder.py` erzeugt alle PNGs; `python3 bilder.py --pruefe` druckt die Kernzahlen aus den JSONs.

| Datei | Folienüberschrift | Inhalt | Daten |
|---|---|---|---|
| f01_titel | QIRE: quanten-inspirierte, sparsame KI | großes Hadamard-Raster (16×16, orange) als Titelbild | keine |
| f02_problem | KI-Modelle sind riesig | dichte Matrizen als blaue Quadrate für N = 256, 1.024, 4.096, flächentreu, darunter „65.536“, „1,05 Mio.“, „16,8 Mio. Zahlen“ | N² |
| f03_inspiration | Die Inspiration: mischen, dann messen | Ablaufbild: Qubit-Leitungen → Mischgatter (Kasten) → Messung → \|z\|² | Schema nach 1907.02085 (Quelle angeben) |
| f04_idee | Die Idee: festes Muster statt gelernter Zahlen | links dichtes Raster (blau, „jede Zahl gelernt“, „N² Parameter“), rechts Hadamard-Raster (orange, „festes Muster“, „0 Parameter · N log N“) | keine |
| f05_aequivalenz | Gelernt oder fest: kein Unterschied | I-038: drei Vergleiche als Punkte mit 90-%-KI in grauem Band ±0,5 pp, MNIST und Fashion | I-038 (wie `abb02`) |
| f06_struktur | Der Gewinn kommt aus der Mischung | I-038: Differenz zu „Mischung + Quadrat“: ohne Mischung (blau, weit links) gegen mit Mischung + ReLU/tanh/\|z\| (orange, nahe 0); Text „Quadrat nicht besonders“ | I-038 (wie `abb03`) |
| f07_fashion | 16,8 Mio. Parameter ersetzt | Fashion N = 16.384: links Parameter (blau 16,8 Mio. gegen orange ≈ 0 Mischparameter), rechts Genauigkeit beide Balken fast gleich hoch, Differenz „+0,23 pp“ groß | I-042 (Kernzahl +0,23 / +0,26 pp, 15 Seeds) |
| f08_zeit | Ab N = 4.096 auch schneller | Zeitverhältnis dicht ÷ Fastfood über N, Linie orange, Bereich > 1 beschriftet „Fastfood schneller“; Spanne 3,6–19× (Fashion) | I-042 Zeitmessung, sonst I-041 (wie `abb04` b) |
| f09_sprache | Sprachmodell: kleiner, aber nicht besser | I-045-v5 d = 256, T = 16.000: bpc je Arm als Punkte mit KI, daneben FFN-Parameter (43 k gegen 2,38 Mio.) | I-045-v5 (wie `abb07` b) |
| f10_kein_quanten | Problem 1: kein Quantenvorteil | Ablaufbild: Schaltkreis = Hadamard-Matrix × Vektor = klassisch nachrechenbar; Text „Wirkung klassisch erklärbar (I-038)“ in Rot | keine (Schema) |
| f11_cifar | Problem 2: auf CIFAR versagt es | Balken CIFAR-10 dicht 55,3 % gegen Fastfood 49,0 % (Differenz rot „−6,3 pp“), daneben Fashion gleichauf | I-042-r (wie `abb05` a) |
| f12_frueh | Problem 3: früher Vorsprung war Täuschung | zwei Zeitpunkte (1.000 / 16.000 Schritte): Rang/bpc von Fastfood + z² gegen bestes dichtes Modell, Linien kreuzen sich | I-045-v2, I-045-v5 |
| f13_arbeitsweise | Problem 4: wenig Rechenzeit, strenge Regeln | Ablaufbild Vorregistrierung → Lauf (4 Kerne / PC / Raven) → Auswertung → Laborbuch, Zahl der Läufe aus `agenda.json` | `INSTITUT/agenda.json` |
| f14_offen | Was noch läuft | drei Karten I-053, I-043-1B, I-050/I-051 mit Status (aus LABORBUCH/agenda, Stand heute) | LABORBUCH, agenda |
| f15_zeitstrahl | Ziel bis Januar | Zeitstrahl: heute 07.12. → Rechenstopp 12.12. → Abgabe Arbeit Jan. 2027 → Regional Feb. → Land Apr. → Bund 27.–30.05. (unsichere Daten mit „?“) | ZEITLEISTE.md |
| f16_kernsatz | Kernsatz | großes blaues Quadrat „16,8 Mio.“ = kleines oranges Hadamard-Raster „0 Mischparameter“, darunter „gleich gut – quanten-inspiriert, klassisch erklärt“ | wie f07 |

Quellenzeile: bei Daten „Daten: eigene Läufe I-0xx, n Seeds“, bei Schemata nach Paper „nach Pérez-Salinas et al. 2020, arXiv:1907.02085“, sonst leer.

- [ ] Schritt 1: `bilder.py --pruefe` schreiben und laufen lassen; erwartete Ausgabe enthält die Kernzahlen aus KERNAUSSAGE §2 (I-042 Fashion +0,23 pp, I-042-r CIFAR −6,3 pp, I-045-v5 Sz-FFN 43 k / 2,38 Mio.). Abweichung → anhalten und melden.
- [ ] Schritt 2: alle 16 Zeichenfunktionen schreiben, `python3 bilder.py` → 16 PNGs.
- [ ] Schritt 3: jedes PNG ansehen (Read-Tool): Schrift lesbar, nichts abgeschnitten, Farben nach Regel. Nachbessern.
- [ ] Schritt 4: Commit „Präsentation AG: Bilder“.

### Aufgabe 2: Folien (`baue_folien.py`)

**Dateien:** neu `JUGEND_FORSCHT/praesentation/baue_folien.py`, Ausgabe `JUGEND_FORSCHT/praesentation/QIRE_AG_Vortrag.pptx`

**Schnittstellen:** nutzt `BILDER` aus `bilder.py`; `NOTIZEN: dict[str, list[str]]` (Dateiname → 2–4 Stichpunkte) in `baue_folien.py`.

- 16:9 (13,333 × 7,5 Zoll), Layout „leer“, Hintergrund weiß.
- Überschrift: Textfeld links oben (0,5 / 0,35 Zoll), Calibri 32 pt fett schwarz. Titelfolie: Name „Malte Liebscher“ und „Jugend-forscht-AG, Dezember 2026“ 20 pt schwarz.
- Bild: in Box 0,65 / 1,3 Zoll, 12,0 × 5,6 Zoll, seitenverhältnistreu zentriert.
- Quellenzeile: unter dem Bild, 12 pt, Grau `#808080`, nur wenn nicht leer.
- Sprechernotizen: Stichpunkte aus KERNAUSSAGE/befunde, einfache Sprache, Zeitangabe je Abschnitt (Idee 5 / Stand 7 / Probleme 5 / Ziel 3 min).

- [ ] Schritt 1: Skript schreiben, `python3 baue_folien.py` → pptx.
- [ ] Schritt 2: Prüfung: pptx neu laden, 16 Folien, jede mit Bild und Notiz, keine Schriftfarbe außer `000000`/`808080`. Falls `soffice` verfügbar: pptx → PDF → PNG rendern und ansehen.
- [ ] Schritt 3: Commit „Präsentation AG: Folien“, Push.
