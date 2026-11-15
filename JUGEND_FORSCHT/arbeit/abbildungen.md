# Abbildungen der schriftlichen Arbeit

*Stand 14.11.2026 (Abb. 4b/5b/7 überarbeitet; Überlappungen in Abb. 4b und 4a behoben). Erzeugung: `python3 JUGEND_FORSCHT/arbeit/abbildungen/erzeuge.py` (Vektor-PDF + PNG 150 dpi, Breite 3,5 Zoll = halbe Seitenbreite, Schrift 8 pt, Dezimalkomma, Okabe-Ito-Farben). Alle Zahlen kommen aus `INSTITUT/ergebnisse/*.json` (neueste Datei je ID), nichts wurde neu gerechnet. Konfidenzintervalle: 90 %, t-Intervall, gepaart je Seed (`labor.statistik.t_ki`).*

## 1. Inventar vorhandener Abbildungen

| Datei | Inhalt | Datenquelle | Erzeugt von | Verwendung |
|---|---|---|---|---|
| `INSTITUT/abbildungen/i039_genauigkeit.{pdf,png}` | I-039: Genauigkeit je Arm, 20 Seeds | `ergebnisse/I-039__20261006_051108.json` | `INSTITUT/labor/abbildungen.py` (`beispiele()`) | Stilbeispiel; ersetzt durch Abb. 4a |
| `INSTITUT/abbildungen/c_clifford_differenz.{pdf,png}` | C-clifford: Differenz zur vollen Ebene | `ergebnisse/C-clifford__20260924_160847.json` | ebd. | Clifford-/Magie-Linie, nur Kap. 11 (Absatz) |
| `INSTITUT/abbildungen/i008_schuesse.{pdf,png}` | I-008: Born-Messung gegen Schusszahl, Ziffern | `ergebnisse/I-008__20260924_183851.json` | ebd. | Hintergrund zu Kap. 9, optional |
| `B/abbildungen/abb1` bis `abb4` (`.png`), Kopie unter `UEBERARBEITUNG_2026-09-23/B/abbildungen/` | Projekt B (Rang, Dosis) | Projekt-B-Daten | Projekt B | nicht Teil dieser Arbeit |
| `JUGEND_FORSCHT/dashboard/erzeuge.py` | Befund-Dashboard (HTML) | `agenda.json`, `ergebnisse/*.json` | eigenes Skript | Quelle für die Überblickstabelle (GLIEDERUNG A1), keine Abbildung |

Das Skript `INSTITUT/labor/abbildungen.py` liefert Stil und Hilfsfunktionen (`stil`, `komma`, `FARBEN`); `erzeuge.py` baut darauf auf. Der Hinweis in `GLIEDERUNG.md` §5, die Datei existiere noch nicht, ist überholt.

## 2. Vorschlag: 7 Abbildungen

Eine je Ergebniskapitel 5 bis 10 (GLIEDERUNG §3) plus Übersichtsskizze. Kapitel 7 hat zwei Teilbilder (Genauigkeit und Zeit), Kapitel 8 ebenso.

| Nr | Datei (`JUGEND_FORSCHT/arbeit/abbildungen/`) | Kapitel | Aussage | Quelle (JSON) | GLIEDERUNG §5 |
|---|---|---|---|---|---|
| 1 | `abb01_qire_zelle` | 2 / 5 | Schema: gelernte QIRE-Zelle (Ry-Lagen, CNOT, Born) gegen feste Fastfood-Mischung + Quadrat; gleichwertig | keine Daten (Skizze; Gleichwertigkeit I-038) | neu |
| 2 | `abb02_aequivalenz` | 5 | QIRE gelernt, Zufallswinkel, Fastfood-2 und Haar² liegen im Band ±0,5 pp (H-A, H-B, H-C) | `I-038__20261006_065007.json` | A2 |
| 3 | `abb03_nichtlinearitaet` | 6 | Mischung und Quadrat tragen gegenüber Pixel-Softmax und linear; |z| ist knapp (MNIST −0,35 pp) oder gleichwertig | `I-038__20261006_065007.json` | A3 (teilweise; I-041/I-042 nicht eingearbeitet) |
| 4 | `abb04_effizienz` | 7 | (a) 80,5 % MNIST mit 110 Parametern gegen Vergleichsarme; (b) Fastfood schneller ab N = 1.024 (Batch 1), Operationsverhältnis | `I-039__20261006_051108.json`, `I-041__20261006_100927.json` | A4 (teilweise) + A5 |
| 5 | `abb05_grenzen` | 8 | (a) CIFAR-10 N = 16.384: Fastfood 49,0 % gegen dicht 55,3 %, Fashion gleichauf; (b) CNN-Kopf, Epochenreihe 4/12/24/48 (I-044-v4): Strukturkopf unter linearem bei 4, darüber ab 12 Epochen | `I-042-r__20261007_095606.json`, `I-044-v4__20261028_132339.json` | A6 |
| 6 | `abb06_pareto_schuss` | 9 | Zielkonflikt Genauigkeit gegen Information pro Schuss (id, Haar, λ-Reihe) | `I-046__20261007_155333.json` | A7 |
| 7 | `abb07_sprachmodell` | 10 / 6 | (a) Frühregime I-045-v2: Fastfood + z² am besten; (b) volles Training I-045-v5 (d = 256, 16.000 Schritte): Vorsprung gegen starke Gegner weg | `I-045-v2__20261007_112736.json`, `I-045-v5__20261028_141022.json` | A8 |

Nicht als Abbildung: Überblickstabelle aller Befunde (A1) wird eine Tabelle, erzeugbar aus dem Dashboard-Skript. T-ternaer (Pareto Bit gegen Genauigkeit) hat nur wenige Seeds; dafür keine Abbildung, bis T-ternaer-mehr vorliegt.

## 3. Hinweise für die Bildunterschriften (ehrlich)

- **Abb. 4a** stammt aus I-039 und ist bei den Bits nicht fair; der Vorsprung ist laut I-039-v2 kein Born-Effekt, sondern Mischung plus Gruppierung. Das muss in der Unterschrift stehen.
- **Abb. 5a**: N = 16.384 mit 15 Seeds (I-042-r, Seeds 2210 bis 2224). **Abb. 5b**: I-044-v4, 10 Seeds, Lernrate je Arm und Epochenzahl getunt, Band 90-%-KI; ersetzt die v3-Reihe (v3-Rückgang war Ratenartefakt).
- **Abb. 4b**: Daten aus I-041 (einzelne Schicht, Verhältnis 1,06 bis 87,9 bei Batch 1). Der Text in Kap. 7.2 nennt 3,58 bis 19,39 aus I-042 (Fashion, N ≥ 4096), eine andere Messung; die Bildunterschrift weist darauf hin.
- **Abb. 6**: gelernte U hat 32.640 freie Parameter, kein fairer Budgetvergleich mit den festen Mischungen.
- **Abb. 7b**: I-045-v5, d = 256, T = 16.000, volle Datenmenge, 16 Seeds; Gegner dicht GELU, dicht z² (gleiche FLOP, gleiche Operationen, gleiche Parameter). Fastfood + z² schlägt nur die Arme mit gleichen Operationen/Parametern, nicht GELU und FLOP-gleich.
- **Abb. 7**: ein Datensatz, ein Modell (4 Lagen, d = 256); Replikation offen. Differenz Sz gegen D_z2 siehe Laborbuch 07.10.2026.
- Abb. 2 und 3: Fehlerbalken 90-%-KI, Mittel über 20 Seeds (Seeds 2000 bis 2019).

## 4. Größe

Alle sieben PDFs zusammen etwa 200 kB, die PNGs etwa 450 kB. Das ist weit unter dem Ziel von 5 MB für die gesamte Arbeit.
