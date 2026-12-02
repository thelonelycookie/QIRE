ID: FLAGGSCHIFF-QIRE-LM
KLASSE: vorregistrierung
BETRIFFT: INSTITUT/PLAN_2026-12-02_flaggschiff.md, INSTITUT/vorreg_entwurf/I-05*.md, INSTITUT/abteilungen/quant_drehung.py, INSTITUT/abteilungen/tensornetz_lm.py, INSTITUT/abteilungen/destillation_lm.py, INSTITUT/abteilungen/energie_messung.py, INSTITUT/abteilungen/born_aufmerksamkeit.py, INSTITUT/abteilungen/struktur_kopf_fair.py, INSTITUT/abteilungen/struktur_gross.py, INSTITUT/tests_labor/**, INSTITUT/recherche/2026-12_flaggschiff/**, MPI/**
VORREGISTRIERUNG: INSTITUT/vorreg_entwurf/I-052.md
VORTEST: -
FREIGABE: ja

# Flaggschiff QIRE-LM: eine quanten-inspirierte deutsche Sprach-KI, besser als jede normale KI gleicher Größe

*Entwurf 02.12.2026. FREIGABE: ja durch Malte persönlich bestätigt am 02.12.2026. Die FREIGABE-Zeile setzt nur Malte. Sie deckt Modulbau, Vortests, Recherche und Entwürfe. Jeder einzelne vorregistrierte Lauf braucht weiter Maltes eigene Zustimmung (CLAUDE.md). LABORBUCH, agenda.json und seeds.json sind bewusst nicht enthalten; sie werden je Lauf mit eigenem Vorhaben geändert.*

## Was geaendert wird
Das Projekt bekommt eine Hauptlinie: QIRE-LM. LLäMmlein-1B wird quanten-inspiriert verkleinert: Tensornetz (MPO, Mathematik der Vielteilchen-Quantenphysik), Hadamard-Drehung und 2 Bit. Danach heilt Destillation den Verlust, und am Gerät wird die Energie gemessen. Ziel (Malte, 02.12.): besser als jede normale KI gleicher Größe.

Stufenleiter des Ziels (vorab fest):
1. Stufe 1: QIRE-LM auf 240 MB (= Größe von LLäMmlein-120M in fp16) ist auf deutschem Text klar besser als LLäMmlein-120M.
2. Stufe 2: Bei jeder Größe von 60 bis 600 MB liegt QIRE-LM vor allen normalen Vergleichsmodellen: kleine dichte Modelle, normal quantisierte, ausgedünnte. Die Kurve „Güte gegen MB“ und „Güte gegen Joule“ liegt überall darüber.
3. Stufe 3 (Fernziel): Mit 1/10 der Größe wird die Güte eines viel größeren Modells erreicht.
Nicht behauptet wird: besser als große Firmenmodelle. Die Wirkung bleibt klassisch (I-038), formuliert wird „quanten-inspirierter Vorteil“. Bekannte Bausteine werden zitiert (CompactifAI, QuIP#, QuaRot, BitNet).

## Spuren
| Spur | Inhalt | Läufe (Entwurf) | Ort |
|---|---|---|---|
| 1 Kern | Hadamard-2-Bit (I-052) → MPO-Kompression mit V-kompass-Reihenfolge (I-054) → Destillation/Heilung → Hauptmessung Stufe 1/2 (I-055) → Energie am Gerät (I-056) | I-052, I-054, I-055, I-056 | Raven GPU, Gerät |
| 2 Absicherung | Strukturkopf-Replikation CIFAR-100/SVHN/96 Epochen | I-053 | Raven CPU oder Ryzen |
| 3 Erweiterungen | D 1,58-Bit als Heilungsvariante in Spur 1; G Born-Aufmerksamkeit (Fastfood-Zufallsmerkmale, O(N)) als Kleinversuch; F deutsche Spezialaufgabe für den Stand | I-057, I-058 | Raven GPU, nur nach Tor 2 |
| 4 Papier | C (strukturiert von Grund auf) als Literaturteil; Photonik-Abbildung der Schicht mit Energieabschätzung | keine | Recherche |

## Zeitplan (Rechenschluss für die Arbeit So 03.01.2027)
Wichtig: Die Abgabe der schriftlichen Arbeit liegt laut ZEITLEISTE „im Januar“, nach dem Vorjahresmuster etwa am 15.01. Deshalb heißt es Rechenschluss am 03.01. und Schreiben vom 04. bis 14.01. auf Grundlage des vorhandenen Rohentwurfs. Spätere Ergebnisse gehen an den Stand und ins Jurygespräch, was erlaubt ist. Der genaue Abgabetag muss geklärt werden (Malte bei der Wettbewerbsleitung).

| Zeit | Spur 1 | Spur 2–4 | Tor |
|---|---|---|---|
| Do 03.12. – So 06.12. | Raven-Login; I-050/I-051/I-043-1B einsammeln; Downloads (LLäMmlein-120M/1B, Wikipedia-de, CIFAR-100, SVHN); Module I-052, I-054 bauen und vortesten | Profil I-053 bauen und vortesten; Recherche: Vergleichsmodelle 60–600 MB, deutsche Testsätze, Energiemessung | – |
| Mo 07.12. – So 13.12. | I-052 rechnen; I-054-Erkundung auf Tuning-Seeds: MPO auf 120M, dann 1B | I-053 rechnen | Tor 1 (So 13.12.): I-052 ausgewertet; MPO auf 120M bei halber Größe ≤ 10 % Perplexitätsverlust nach Heilung (Tuning-Seed). Sonst wird Spur 1 auf Hadamard-2-Bit + Destillation ohne MPO verengt |
| Mo 14.12. – So 20.12. | MPO + 2 Bit + Destillation auf 1B (Tuning-Seed); I-055 vorregistrieren (Vergleichsliste und Testsätze vorab fest) | Spur 3 Module bauen | Tor 2 (So 20.12.): Auf dem Tuning-Seed ist QIRE-LM bei 240 MB besser als LLäMmlein-120M. Sonst wird Stufe 1 auf 360/480 MB verschoben und Spur 3 gestrichen |
| Mo 21.12. – So 27.12. | I-055 Hauptmessung (läuft über Weihnachten allein auf Raven) | Spur 3 Kleinversuche (I-057/I-058); Papier-Spur | – |
| Mo 28.12. – So 03.01. | I-056 Energie am Gerät; Auswertung, LABORBUCH, Abbildungen | Auswertung I-053 und Spur 3 | Rechenschluss So 03.01. |
| Mo 04.01. – ca. 14.01. | Schreiben: stärkster Befund ausführlich, die anderen kurz; Endfassung in Maltes Worten | – | Abgabe (Tag klären) |
| bis Februar | Demo am Stand (QIRE-LM auf dem Gerät, Live-Zähler MB/Joule), Jury-Übung zu allen Spuren | – | Regionalwettbewerb |

## Arbeitsteilung
- Opus (Hauptsession): plant, schreibt die Vorregistrierungen und Urteile, wertet aus, committet unter Maltes Namen.
- Sonnet-Agenten: Modulbau, Vortests, Protokoll-Mechanik (Zwischendateien, Abbildungen), Recherche. Je Spur ein Agent mit eigenen Dateien, keine zwei Schreiber auf derselben Datei, kein git durch Agenten.
- Malte: Raven-Login mit 2FA, Zustimmung je Lauf, Downloads, eventuell Messgerät, Endfassung in eigenen Worten.

## Warum
Bisher heißen die Befunde meist „gleichwertig, aber kleiner“. Für Jugend forscht und für das Ziel braucht das Projekt eine fertige KI, die bei gleichem Budget messbar besser ist und ihre Sparsamkeit am Gerät beweist.

## Welche Dateien
Neu: INSTITUT/PLAN_2026-12-02_flaggschiff.md (Abschrift dieses Plans), INSTITUT/vorreg_entwurf/I-052.md bis I-058.md, Module quant_drehung.py, tensornetz_lm.py, destillation_lm.py, energie_messung.py, born_aufmerksamkeit.py, Tests in INSTITUT/tests_labor/, Recherche in INSTITUT/recherche/2026-12_flaggschiff/, Slurm-Skripte in MPI/.
Geändert: struktur_kopf_fair.py (Profil lauf_v5), struktur_gross.py (Lader CIFAR-100, SVHN).

## Wie nachgeprueft wird
- Jedes Modul bekommt einen Vortest, der jeden Urteilszweig auf synthetischen Daten erzwingt; nur Tuning-Seeds.
- python -m pytest -m "not langsam" bleibt grün.
- Seeds werden mit werkzeuge/seeds_pruefen.py geprüft.
- An den Toren 1 und 2 wird nach den vorab festgelegten Grenzen entschieden, nicht nach Gefühl.

## Was dagegen spricht
- Zeit: Vier Wochen Rechnen inklusive Weihnachten. Ein einziger Raven-Ausfall oder ein Login-Problem kostet Tage. Deshalb gibt es die Tore und die Absicherung I-053.
- Neuheit: Die Bausteine sind bekannt; neu sind die Kombination, das deutsche Modell, die MI-Reihenfolge, die Byte-Fairness und die Energiemessung.
- Stufe 2 kann scheitern: Ein gut quantisiertes normales Modell ist ein harter Gegner (I-048: bei gleichen Bytes gewann oft das kleine dichte Modell). Dann bleibt Stufe 1 oder ein ehrliches Negativergebnis.
- Abgabetermin: Liegt er vor dem 15.01., wird der Rechenschluss vorgezogen.

## Entscheidungen Malte (02.12.2026)
- **Weitergabe:** Eine komprimierte LLäMmlein-Fassung darf für Arbeit und Demo weitergegeben werden. Die RAIL-M-Lizenz (mit ihren Nutzungsbeschränkungen) wird jeder Weitergabe beigelegt.
- **Energiemessung:** Malte besorgt ein Steckdosen-Messgerät (möglichst mit Energiezähler in Wh). I-056 misst damit absolut, RAPL nur relativ.
- **Modellgröße (gilt für alle Vergleiche, vorab fest):** Größe = alle Gewichte einschließlich Einbettungen, Skalen, Nullpunkte, Vorzeichen und Codebücher, in Bytes. Die Tokenizer-Datei zählt nicht mit; ihre Größe wird je Modell in einer eigenen Spalte ausgewiesen (wichtig für GGUF, wo der Tokenizer in der Datei steckt).
- **Downloads:** Für diese Session und die Desktop-Session erlaubt (Modelle und Datensätze aus dem Plan).
- **Pflichtgegner (Malte, 02.12., nach I-051):** In I-055 steht „LLäMmlein-120M mit 4 Bit (GPTQ g64)“ fest in der Vergleichsliste. Tor 2 und Stufe 1 gelten nur als erreicht, wenn QIRE-LM bei gleichen Bytes auch diesen Arm schlägt.
- **I-052 erhält einen Vektorquantisierungs-Arm (Malte, 02.12., nach I-050):** „Hadamard + Orbit-8D bzw. E8“ (Code aus `phase2/runde1/i050_lauf.py`), siehe Entwurf I-052.
