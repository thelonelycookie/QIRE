# I-052 Rauchtest — Tuning-Seed 3290, KEIN BEFUND

*02.12.2026. Nur Tuning-Seed 3290, nur 20 Testabschnitte (10.240 Tokens), 128 Kalibrierabschnitte, 100 Wörter. Eine Konfiguration je Arm. Alle Zahlen sind Einzelwerte ohne Streuung und dürfen nicht als Ergebnis gelesen werden. Rohdaten: `I-052_rauchtest.json`.*

Aufbau: `LSX-UniWue/LLaMmlein_120M` (fp32 gespeichert, auf fp16 gerundet), CPU, 2 Threads (4-Kern-Container), `abteilungen/quant_drehung.py`. Daten: Wikipedia-de (HF streaming, `INSTITUT/daten/i052/`, gitignored): 20 Test- und 200 Pool-Abschnitte à 512 Tokens. Bibliotheken: torch 2.15.0, transformers 5.25.1, numpy 2.5.3, scipy 1.18.1, datasets 5.2.0.

## Ergebnis bei 2 Bit (Pflichtteil)
| Arm | NLL nats/Token | Perplexität | Wort (100) | MB gesamt | Quantisierzeit | Bewertung 10k Tokens |
|---|---|---|---|---|---|---|
| F (fp16) | 3,163 | 23,6 | 0,09 | 249,5 | – | 10,5 s |
| G | 11,540 | 102.749 | 0,00 | 122,13 | 16,0 s | 10,5 s |
| HG | 10,361 | 31.608 | 0,00 | 122,15 | 19,8 s | 10,5 s |
| ZG | 9,876 | 19.447 | 0,00 | 122,15 | 55,0 s | 10,2 s |
| R | 11,752 | 127.027 | 0,00 | 122,13 | 0,4 s | 10,5 s |
| HR | 9,682 | 16.028 | 0,00 | 122,15 | 2,6 s | 11,2 s |

- **Alle quantisierten Arme sind bei 2 Bit zusammengebrochen** (ln 32064 = 10,38 = reines Raten; G und R liegen sogar darüber). Die Unterschiede zwischen den Armen sind hier bedeutungslos.
- Kollapsregel-Probe (nicht festgeschrieben, `entscheidungspunkt.json` wurde NICHT geschrieben): G@2 hat die 4.347-fache Perplexität von F, also würde der Hauptvergleich auf **3 Bit** wandern.
- Bytes: Vorzeichen HG/HR/ZG 20.352 B (0,02 MB), Gruppen-Skalen 4,72 MB, Indizes 18,87 MB. **Der fp16-Rest (Einbettung + Ausgabeschicht, je 24,6 Mio. Parameter) belegt 98,5 MB von 122 MB.** „2 Bit“ meint nur die Linearschichten der Blöcke (75,5 Mio. Gewichte, effektiv 2,5 Bit mit Skala/Nullpunkt); die Gesamtdatei hat rund 8,1 Bit je Parameter.

## Zusatz (nicht verlangt, gleiche 20 Abschnitte, Tuning-Seed)
| Rate | G | HG | R | HR | F |
|---|---|---|---|---|---|
| 3 Bit | 3,878 | 4,104 | 4,443 | 4,562 | 3,163 |
| 4 Bit | 3,280 | 3,306 | 3,365 | 3,402 | 3,163 |

Auffälligkeiten (Einzelwerte, kein Befund, aber für die Planung wichtig):
1. **Drehung hilft hier nicht**: HG liegt bei 3 und 4 Bit hinter G, HR hinter R, obwohl der relative Ausgabefehler (Hessian-gewichtet) mit Drehung kleiner ist (3 Bit: 0,0109 gegen 0,0121). Der Vortest-Fall mit Ausreißerspalten zeigt die Wirkung (relativer Fehler G 0,34 gegen HG 0,13 bei 2 Bit), Einbindung und Rechnung sind also korrekt; ob das Modell diesen Vorteil hat, entscheiden erst die Messseeds. Mögliche Erklärung: Die Drehung mischt über die ganze Zeile und hebt die lokale Anpassung der 64er-Gruppen auf.
2. **PK-Risiko**: G@4 Bit liegt +0,117 nats über F (Grenze der PK: 0,05). Mit diesem Min-Max-Quantisierer ohne Clipping-Suche würde die Positivkontrolle voraussichtlich durchfallen, dann wären alle Urteile HU. Siehe Meldung unten (Entscheidung bei Malte/Planer).
3. **Wortvervollständigung**: F erreicht bei 100 Wörtern nur 9 % (< 10 %-Grenze der Vorregistrierung), 3-Buchstaben-Kontext mit 64 Tokens Vorlauf ist für 120M schwer. Mit 2.000 Wörtern ist das genauer; sonst nur beschreibend (so vorgesehen).

## Laufzeit je Konfiguration (CPU, 2 Threads, gemessen)
- Hessian (128 Abschnitte, einmal je Seed): 97,5 s. Quantisieren: G 16 s, HG 20 s, ZG 55 s (dichte QR-Drehungen), R 0,4 s, HR 2,6 s. Modell laden 2,4 s.
- Test-NLL: 10,5 s je 10.240 Tokens, also **≈ 1.050 s (17,5 min) je Konfiguration für die 1 Mio. Tokens**.
- Wortvervollständigung: 45 s je 100 Wörter, also **≈ 15 min je Konfiguration für 2.000 Wörter** (ohne KV-Cache, 8 Schritte, 64 Tokens Kontext).
- Vorhersage mit/ohne Laufzeit-Drehung (4 Abschnitte, CPU, Python-Butterfly): HG 1,94 s gefaltet gegen 5,11 s mit Laufzeit-Drehung (2,6x); ZG 1,64 s gegen 4,57 s. Größte Logit-Abweichung 2e-4. Beschreibend; die schnelle WHT ist hier nicht in C optimiert.

## Hochrechnung (150 Konfigurationen = 5 Arme x 3 Raten x 10 Seeds, plus F und Entscheidungspunkt)
- **Ryzen 5 3600 / CPU-Notlösung:** je Konfiguration ≈ 17,5 min NLL + 15 min Wörter + Quantisieren (0,5–1 min; ZG ≈ 1 min) ≈ 33–34 min; mal 150 ≈ **83 h**, plus 10 Hessians (je ≈ 100 s, zusammen ≈ 17 min). Bei 6 statt 2 Threads schätzungsweise 1,5–2,5x schneller: **≈ 35–55 h, also 1,5–2,5 Tage** (die Schätzung des Entwurfs 2–4 Tage passt). Die Wortvervollständigung ist die Hälfte der Zeit; ohne sie ≈ 40 h gegen 83 h bei 2 Threads.
- **Raven GPU (A100):** nicht gemessen, nur geschätzt: 1 Mio. Tokens NLL ≈ 0,5–1 min, Wörter ≈ 1 min, GPTQ-Schleifen (Python über Spalten) ≈ 30–90 s, ZG-QR auf der GPU wenige s. ⇒ ≈ 2–4 min je Konfiguration, ≈ **5–10 h** insgesamt (wie im Entwurf). Speicher: Hessians ≈ 300 MB, kein Problem.

## Abweichungen und Hinweise
- GPTQ-Hessians werden einmal am ungequantelten Modell gerechnet (nicht schichtweise nachgeführt), Min-Max-Quantisierer ohne Clipping-Suche, act-order aus, Dämpfung 1 %. Im Entwurf nicht näher festgelegt; im Modulkopf dokumentiert.
- ZG-Bytes werden wie HG gezählt ((o+i)/8 je Matrix), damit beide bytegleich sind.
- Rest-Bytes (Einbettung, Ausgabeschicht, Normen) in fp16 = 2 B je Parameter; das Modell liegt auf dem Hub in fp32.
