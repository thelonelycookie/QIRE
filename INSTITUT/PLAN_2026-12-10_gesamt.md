# Gesamtplan ab 10.12.2026: alle Ideen der PPTX abarbeiten, bis der zweite Pi 5 da ist

Rahmen:
- Es gelten `ENTSCHEIDUNGEN_2026-12-09.md` und `METHODIK.md`.
- Läufe gibt es erst nach Maltes Startsignal, je Phase.
- Fernziel ist `VORHABEN/GROSSMODELL_AUF_PI5.md`.

## Ausgangslage
- **183 Ideen** in `ideen_folien/`:
  - 141 „Idee“
  - 21 „in Welle 2“
  - 15 „gebaut“ (Welle 3)
  - 4 „im Flaggschiff“
  - 2 „gestrichen“
- Rechenleistung:
  - Container: 4 Kerne
  - Maltes PC: 6 Kerne
  - Raven über die Pi-Session (nur Slurm-Jobs)
- Engpass: Wir können nicht 183 Ideen einzeln gründlich rechnen. Deshalb wird gesiebt, gebündelt und billig vorgetestet.

## Leitidee: Trichter statt Liste
Erst sortieren, dann gemeinsame Bausteine einmal bauen, dann billig sieben, und nur die Sieger teuer rechnen. Den Vorzug bekommen Ideen, die zugleich zum Pi-5-Großmodell führen: Rotation mit 2 Bit, spekulatives Dekodieren, MoE und Sparsamkeit.

## Phase 0: Triage (ohne Rechnen, sofort möglich)
Jede Idee bekommt eine Klasse:
- **D** Dublette oder schon erledigt: zusammenlegen bzw. auf Welle-2- oder Flaggschiff-Ergebnis verweisen.
- **T** Theorie: Herleitung bzw. Literatur, kein Lauf (z. B. F01–F09, P8, F03).
- **K** billiger Rauchtest im Container (unter etwa 30 min, Tuning-Seeds 950–989).
- **R** braucht Raven (lange Läufe, Sprachmodell, viele Seeds).
- **Π** braucht den Pi oder echte Hardware: parken bis zur Lieferung (W25, D13–D28-Teile, Energie).

Dazu bekommt jede Idee eine Punktzahl: Nutzen für den Durchbruch bzw. Pi-Ziel (1–5) × Machbarkeit (1–5) ÷ Kosten (1–5).

Ergebnis: Tabelle `ideen_folien/TRIAGE.md` und ein neues Feld `klasse` in den Folien.

## Phase 1: Gemeinsame Werkbank (Modulbau, keine Freigabe nötig)
Viele Ideen teilen Bausteine. Jeder wird einmal sauber gebaut und mit Unit-Tests versehen, in `INSTITUT/labor/qire_bausteine/`:
1. **Born-Sampling** (Längenquadrat-Ziehen für Matmul, Gradienten und Beispiele): P1, TR01, TR02, TR13, TR17, L15, P11.
2. **Rotation + Quantisierer** (Hadamard bzw. Zufalls-Orthogonale, 2/3/4 Bit, korrigiert nach I-048): L01, L12, V06, V08, P12, P21, TR10, V20.
3. **Schneller FWHT-Kern** (C bzw. NEON-fähig): V11, Zeitmessung aller Strukturideen, später der Pi.
4. **Struktur-Lagen** (Fastfood, z², Born-Softmax, Floquet-Teilung): Teile von W, P27, L04–L06.
5. **Kleines LM-Prüfgestell** (Byte-LM wie I-045, Spekulations-Harness, MoE-Router): L-Serie, Spekulation, MoE.
6. **Methodik-Helfer** (`labor/methodik_next.py` gibt es schon): Ratengitter, Randwarnung, Pflichtzählungen.

## Phase 2: Sieben in Clustern (billige Rauchtests, nach Startsignal)
Die Cluster laufen nacheinander, innerhalb eines Clusters gilt: **stärkste Kontrolle zuerst** (Methodik 4). Fällt eine Idee im Rauchtest klar hinter ihre stärkste Kontrolle, wird sie „rot“ markiert, ohne weiteren Aufwand. Die Reihenfolge richtet sich nach dem Pi-Ziel und der Durchbruch-Chance:
1. **Rotation/Low-Bit** (Kern des Pi-Großmodells): L01, V08, V06, P12, P21, L12, L17, TR10.
2. **Born-Sampling** (stärkster Physik-Kandidat): P1, TR17, TR01, TR02, TR13, P11.
3. **Spekulation, Sparsamkeit und Frühausstieg:** L03, L16, W06, D14, L11, TR14, P28, P20.
4. **Struktur-Architektur:** V01–V04, V19, P27, L04–L07, P4, P7, P9, P10.
5. **Training:** restliche TR-Ideen, P13, P15, P16, D7, D12.
6. **Rest der Physik- und Anwendungsideen:** P14, P17–P19, P22–P26, F10–F18.

Welle 3 (W01–W15) ist schon gebaut und wird im jeweils passenden Cluster mitgenommen. Für jeden Cluster gibt es einen kurzen Bericht, und die Folienstatus werden aktualisiert (gebaut → grün/gelb/rot).

## Phase 3: Sieger absichern (Raven, nach Startsignal und Vorregistrierung)
- Pro Cluster gehen 1–2 Sieger weiter. Es gilt das volle Methodik-Profil: Ratengitter, mindestens 3 Zeitpunkte, zweiter Datensatz, Pflichtzählungen, mindestens 10 Mess-Seeds.
- Parallel laufen die Verbesserungen V05, V09, V13 und I-053-Folge (mit Entwürfen in `VERBESSERUNGEN_ENTWUERFE_2026-12-09.md`).

## Phase 4: Kombinieren der Sieger (das eigentliche Potenzial)
- **Einzelne Ideen bringen meist wenig.** Der Durchbruch entsteht eher, wenn Sieger gestapelt werden, zum Beispiel Rotation + 2 Bit + Born-Sampling + Spekulation.
- **Methode:**
  - Die Gewinne der Sieger werden schrittweise gestapelt, mit Ablation: Jeder Baustein wird einzeln weggelassen.
  - Dabei wird geprüft, ob sich die Gewinne addieren oder gegenseitig auslöschen.
- **Ziel:** ein „QIRE-Stapel“ als Kandidat für das Pi-Großmodell.

## Rückkopplung: neue Ideen aus Ergebnissen
- Nach jedem Cluster gibt es 15 Minuten Ideenrunde: Warum hat etwas funktioniert oder versagt? Daraus entstehen neue Folien.
- Auch rote Ergebnisse werden für die Arbeit genutzt: Sie zeigen ehrlich, wo die Grenze von QIRE liegt.
- Für jede Idee werden Vorab-Wahrscheinlichkeit und Ergebnis festgehalten (Brier-Wert, METHODIK 5). Mit der Zeit lernen wir so, welche Ideenart trägt.

## Parallel: Theorie (Klasse T)
- F01–F09, F03 als Garantie für P1, P8 als roter Faden der Arbeit.
- Prüfung aller Literaturangaben: Die Serien V/P/L/TR/F sind teils aus dem Gedächtnis zitiert.

## Parallel: Pi-Vorbereitung (ohne Pi)
- Bandbreite und Token/s auf dem PC mit llama.cpp nachstellen: kleines MoE, Rotation mit 2 Bit (Cluster 1).
- Den FWHT-Kern für ARM vorbereiten.
- Messprotokoll für den Pi schreiben (Token/s, Watt, Qualität), damit am Liefertag sofort gemessen werden kann.

## Reihenfolge und grobe Dauer (ohne feste Termine)
1. Phase 0 + Phase 1: etwa 1–2 Tage Agentenarbeit.
2. Phase 2, Cluster 1–3: zuerst, das sind die Pi-relevanten.
3. Phase 2, Cluster 4–6, und Phase 3 überlappend.
4. Theorie und Pi-Vorbereitung laufen nebenher.

## Was Malte entscheidet
- Startsignal für Phase 2 (Rauchtests im Container).
- Startsignal je Raven-Lauf in Phase 3.
- Hardware: Pi 5 mit 16 GB, Kühlung, NVMe-SSD und Strommessgerät.
