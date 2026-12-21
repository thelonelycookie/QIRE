# Raven-Station: nächste Schritte (Stand 21.12.2026)

**Vorbedingung:** Läufe starten erst nach Maltes Startsignal (ENTSCHEIDUNGEN_2026-12-09 Nr. 7, CLAUDE.md). Gebaut und im Container getestet (Zufallsmodelle, Seed 959) sind alle vier Jobs; **nichts davon wurde auf Raven ausgeführt**. Alle Jobs rechnen nur auf Tuning-Seeds 950–952.

## Jobs und Ketten (höchstens 3 gleichzeitig)
| Job | Ordner | Knoten | Dauer (Schätzung, Limit) | Frage |
|---|---|---|---|---|
| `pruefstand_v2_rotation` (alt) | `jobs/pruefstand_v2_rotation` | CPU 72 Kerne | 4–8 h (16 h) | Rotation/Quantisierung an 120M |
| `pruefstand_v2_skala` (neu) | `jobs/pruefstand_v2_skala` | **A100 (GPU)**, `nach = pruefstand_v2_rotation` | 6–9 h (16 h) | Skalierung 120M → 1B, „kleineres Modell gleicher Bytes“ |
| `born_stufeA` (neu) | `jobs/born_stufeA` | CPU 72 Kerne | 2–4 h (10 h) | Born-Sampling im Heimatregime |
| `cluster3_spekulativ` (neu) | `jobs/cluster3_spekulativ` | CPU 72 Kerne (Vollknoten, wegen Zeitmessung) | 2–3 h (6 h) | Spekulation und Frühausstieg am 1B |

- **Kette 1:** `pruefstand_v2_rotation` → `pruefstand_v2_skala` (in der `station.toml` des Skala-Jobs steht `nach = "pruefstand_v2_rotation"`).
- **Kette 2:** `born_stufeA`. **Kette 3:** `cluster3_spekulativ`.
- Das sind genau 3 Ketten. Die Jobs sind inhaltlich unabhängig. Soll Skala sofort laufen, ohne den alten Job: `python MPI/station/baue_job.py pruefstand_v2_skala --gpu` neu bauen (ohne `--nach`) und dafür einen anderen Job warten lassen.
- Keine Geräte-Variante ist die einzige: GPU-Variante von Skala ist gebaut (bevorzugt, GPTQ läuft dort auf der GPU). CPU-Fallback: `baue_job.py pruefstand_v2_skala` (ohne `--gpu`); dann rechnet das 1B nur die RTN-Familie, GPTQ-Arme des 1B entfallen (steht im Log und in `ausgelassen.json`).

## Nachtests Welle 3 (neu, 21.12.)
Aus `INSTITUT/erkundung/AUDIT_WELLE3.md`, Protokoll v2. Gebaut und im Container auf Ersatzdaten getestet (Seed 959); **nicht auf Raven ausgeführt**. Tuning-Seeds 950–958, nur Erkundung.

| Reihenfolge | Job (`jobs/…`) | Knoten | Dauer (Schätzung, Limit) | Frage |
|---|---|---|---|---|
| 1 | `w14_ausduennen` | CPU 72 Kerne | 1–2 h (6 h) | Ausdünnen nach a²·‖w_aus‖² gegen bekannte Kriterien |
| 2 | `w06_ausstieg` | CPU 40 Kerne | 1–2 h (8 h) | Σp² nur als Ausstiegskriterium |
| 3 | `w12_rekurrenz` | CPU 72 Kerne | 4–7 h (20 h) | Fastfood-Rekurrenz: Gedächtnisaufgaben und Byte-LM |

- Keine Vorgänger-Jobs (`nach`). Höchstens 3 Jobs gleichzeitig, also nach den Jobs oben oder statt wartender Ketten einreichen.
- Daten wie bei `born_stufeA` (`J3_DATEN`); `vorbereiten_login.sh` ist unverändert. Wer es schon nach dem 17.12. ausgeführt hat, muss nichts tun.
- Einreichen: `raven push MPI/station/jobs/<job>`. Auswerten: `python MPI/station/auswerten_w14.py <ergebnisse>` (bzw. `_w06`, `_w12`).
- Grenzen: W14 ohne CIFAR-Merkmale (nicht auf Raven); W12 Stufe A mit nur 4000 Schritten, ein Scheitern bei langen Lücken gilt nur für dieses Budget.

## Was Malte tut
1. **Einmalig (und erneut, weil neu: 1B-Modell und Daten für `born_stufeA`):** auf dem Login-Knoten `bash vorbereiten_login.sh` ausführen, z. B. `ssh raven 'bash -s' < MPI/station/vorbereiten_login.sh`.
   - Lädt zusätzlich LLäMmlein-1B (ca. 4,4 GB, `LSX-UniWue/LLaMmlein_1B`), MNIST, Fashion-MNIST und UD_German-GSD nach `/ptmp/$USER/pruefstand_v2/`. Schon Vorhandenes wird übersprungen.
   - Erfolgreich, wenn am Ende „Tokenizer 1B gleich 120M: True“, „Selbsttest OK“ und die Datei `VORBEREITET_1B.json` mit `"ok": true` stehen. Der Tokenizer ist laut Hash-Vergleich (17.12.) tatsächlich identisch.
   - Geht der Download von MNIST/Fashion nicht, die Dateien von Maltes PC (`INSTITUT/daten/{mnist,fashion_mnist}.npz`, `de_gsd_*.conllu`) per `scp` nach Raven legen und mit `QIRE_DATEN_QUELLE=<ordner>` ausführen.
2. **Startsignal geben** (Freigabe aller Läufe, siehe Vorbedingung).
3. **Einreichen** (auf Maltes PC, im Repo): `raven push MPI/station/jobs/pruefstand_v2_rotation`, dann `.../born_stufeA`, `.../cluster3_spekulativ`, `.../pruefstand_v2_skala`. Danach **jeden Job in der App freigeben**. Skala wartet wegen `nach` auf den Rotations-Job.
4. **Zwischendurch:** Läuft ein Job in das Zeitlimit, setzt er sich selbst mit `--requeue` fort (Wiederaufnahme je Konfiguration, höchstens 8 Neustarts). Bricht er ab, denselben Ordner erneut mit `raven push` einreichen.
5. **Ergebnisse zurückholen:** liegen unter `/data/raven/ergebnisse/qire/<job>/` (Laufwerk R:). Nach `MPI/station/ergebnisse/<job>/` im Repo kopieren (ohne `*.out`/`*.err`, wenn groß), dann auswerten:
   - `python MPI/station/auswerten_pruefstand_v2.py MPI/station/ergebnisse/pruefstand_v2_rotation`
   - `python MPI/station/auswerten_skala_v2.py MPI/station/ergebnisse/pruefstand_v2_skala`
   - `python MPI/station/auswerten_born_stufeA.py MPI/station/ergebnisse/born_stufeA`
   - `python MPI/station/auswerten_cluster3_spekulativ.py MPI/station/ergebnisse/cluster3_spekulativ`
   - Jede Auswertung schreibt `auswertung/tabellen.md` und `auswertung.json` mit den vorab festgelegten Urteilsregeln und der Checkliste aus Protokoll v2 §4 (Kopf des jeweiligen Skripts).
6. **Ergebnis-Push** (nur unter Maltes Namen, nur `main`): `git pull --no-rebase`, Ergebnisse und Auswertung hinzufügen, committen, pushen. Dazu Eintrag in `INSTITUT/LABORBUCH.md` und `agenda.json` am Lauftag (METHODIK Nr. 6).

## Worauf beim ersten Blick zu achten ist
- `pruefstand_v2_skala`: `schaetzung.json` (Start) gegen die Schätzung oben; `ausgelassen.json` darf bei der GPU-Variante nicht entstehen. Erster echter GPU-Lauf des GPTQ-Pfads (`_gptq_geraet` ist im Container nur gegen das CPU-Original geprüft, nicht auf einer GPU).
- `born_stufeA`: Positivkontrolle (RMS gegen DKM-Formel) und Placebo müssen in `tabellen.md` stehen, sonst „grau“. Lernraten am Gitterrand werden ausgewiesen.
- `cluster3_spekulativ`: Zeitmessung nur auf einem ungestörten Vollknoten sinnvoll. Quantisierte Entwürfe sind als Werte nachgebildet; Token/s-Vorteile niedriger Bits gibt es nur im Bytemodell (Rechnung), nicht gemessen. Frühausstieg ohne trainierte Köpfe ist eine untere Grenze.

## Offene Entscheidungen für Malte
1. Gibt es eine mittlere Größe? Von LSX-UniWue gibt es nur 120M, 1B, 7B und 32B (kein 370M; HF-Suche 17.12.). 7B passt nicht in den Prüfstand (fp32-Kopien); ein Punkt mit 7B bräuchte Umbau (bf16, Gewichts-Streaming) und ist eine eigene Entscheidung. Bis dahin hat die Reihe zwei Größen plus die Ausreißerstatistik.
2. Reihenfolge der Ketten wie oben, oder Skala zuerst (dann Kette 1 umbauen)?
3. Freigabe der Läufe (Startsignal).
