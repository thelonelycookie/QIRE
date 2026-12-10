# Triage Phase 0 (10.12.2026)

Einschätzung ohne Rechnung, Quelle: `triage.py` (183 Ideen). Score = Nutzen·Machbarkeit/Kosten. Nutzen = Beitrag zum Durchbruch bzw. Pi-Großmodell (Rotation 2 Bit, Spekulation, MoE, Sparsamkeit). Kosten 1 = unter 10 min, 2 = unter 30 min, 3 = 1–2 h Raven, 4 = viele Seeds, 5 = Hardware/Tage.

Welle-2-Ideen (K01–K20, E3) und Welle-3-Ideen (W01–W15): Skripte gebaut, im LABORBUCH steht kein Ergebnis, daher als offen behandelt. Flaggschiff-Ideen (I-052/053/054/058) behalten Klasse R, sie sind eigene vorregistrierte Läufe.

## Zählung je Klasse

| Klasse | Anzahl | Bedeutung |
|---|---|---|
| D | 20 | Dublette/erledigt |
| T | 7 | Theorie, kein Lauf |
| K | 125 | Container-Rauchtest |
| R | 25 | braucht Raven |
| Π | 6 | braucht Pi/Hardware (geparkt) |
| Summe | 183 | |

## Cluster: Reihenfolge nach Score

### Cluster 1: Rotation und Low-Bit (19 Ideen)

| # | ID | Titel | Kl. | N·M/K | Score | Bausteine | Grund |
|---|---|---|---|---|---|---|---|
| 1 | V08 | Quantisierer mit echten 4 Stufen: I-048 wiederholen | K | 5·5/1 | 25.0 | rotation_quant | Quantisierer auf 2^b Stufen korrigieren, Voraussetzung für alles Low-Bit. |
| 2 | V20 | Entropiecodierung nach der Rotation | K | 4·5/1 | 20.0 | rotation_quant | Entropiecodierung nach Rotation, rein rechnerisch, spart Bytes ohne Verlust. |
| 3 | K05 | Cache-Bytes: Rotation, 1-Bit-Skizze | K | 5·5/2 | 12.5 | rotation_quant, lm_gestell | Rotierter 1–2-Bit-Cache, direkter Pi-Hebel; schluckt P11. |
| 4 | D1 | Unitäre Integer-Netze | K | 3·4/1 | 12.0 | fwht, rotation_quant | Integer-Netze ohne Kalibrierung, norm-erhaltend, billig prüfbar. |
| 5 | D10 | Pythagoras-Drehungen | K | 2·5/1 | 10.0 | fwht, rotation_quant | Pythagoras-Drehungen exakt in Integer, billig, Grundlage von D1. |
| 6 | L01 | Rotierte 4-Bit-Aktivierungen | K | 5·4/2 | 10.0 | rotation_quant, lm_gestell | W4A4 gedreht gegen SmoothQuant, Kern der Low-Bit-Linie. |
| 7 | K03 | Codebuch ohne Speicher | K | 4·4/2 | 8.0 | rotation_quant | Codebuch aus Seed, kostet 0 Bytes, Gegner E8 und Rotation. |
| 8 | P21 | Schumacher-Bitbudget für Aktivierungen | K | 4·4/2 | 8.0 | rotation_quant | Bitbudget nach Eigenwerten; Vorarbeit Z1_bitzuteilung vorhanden. |
| 9 | K06 | Haar/Walsh-Basis für Gewichte | K | 3·5/2 | 7.5 | rotation_quant | Haar-Bitverteilung für Gewichte; schluckt P26 (Basiswahl). |
| 10 | K20 | Beschränkte Schwellen-Aktivierung | K | 3·5/2 | 7.5 | rotation_quant, lm_gestell | Beschränkte Aktivierung für 3–4-Bit-Aktivierungen, hilft W4A4. |
| 11 | L17 | Bits nach Worthäufigkeit | K | 3·5/2 | 7.5 | rotation_quant, lm_gestell | Zipf-Bits für Einbettung, billig. |
| 12 | I-052 | Hadamard-2-Bit für ein echtes Sprachmodell (Flaggschiff) | R | 5·4/3 | 6.7 | rotation_quant, lm_gestell | Hadamard-2-Bit auf LLäMmlein, vorregistriert, Kern des Pi-Wegs. |
| 13 | E3 | Abkühlen zur Quantisierung (→ E3) | K | 3·4/2 | 6.0 | rotation_quant, lm_gestell | Weiches Abkühlen auf 2 Bit, ergänzt Rotation im Training (V06). |
| 14 | L12 | 4-Bit-Gradienten im Hadamard-Raum | R | 4·3/4 | 3.0 | rotation_quant, lm_gestell | 4-Bit-Training gedreht, Zeitgewinn nur real messbar; schluckt TR10. |
| 15 | P12 | Codewort-Gewichte (Stabilisatorcode für Low-Bit) | K | 2·3/2 | 3.0 | rotation_quant | Codewort-Gewichte, Genauigkeit gegen Bitfehler simulierbar, Energie nur Hardware. |
| 16 | V05 | Kleinmodell gegen PTQ: n = 10 und offener Ratenrand | R | 3·4/4 | 3.0 | rotation_quant, lm_gestell | n=10 und offener Ratenrand, sichert I-051 H2. |
| 17 | V06 | Rotation im Training mit vollen 4 Stufen bei 2 Bit | R | 4·3/4 | 3.0 | rotation_quant, lm_gestell | QAT mit Rotation und echten Stufen, Vorbefund spricht dagegen. |
| 18 | V07 | Kleines Modell mit gleichen Trainings-FLOPs | R | 3·4/4 | 3.0 | rotation_quant, lm_gestell | FLOP-gleiches Kleinmodell, sichert I-051-Vergleich. |
| 19 | V09 | Orbit-8D gegen E8 mit exakt gleichen Bytes | R | 2·4/4 | 2.0 | rotation_quant, lm_gestell | Orbit-8D gegen E8, 15 Seeds, marginaler Nutzen. |

### Cluster 2: Born-Sampling (7 Ideen)

| # | ID | Titel | Kl. | N·M/K | Score | Bausteine | Grund |
|---|---|---|---|---|---|---|---|
| 1 | K10 | Born-Stichprobe der FFN-Spalten | K | 4·5/1 | 20.0 | born_sampling | Born-Stichprobe der FFN-Spalten, billigster P1-Vortest; D4 verweist hierher. |
| 2 | P1 | Born-Sampling-Matmul (Tang-Dequantisierung) | K | 5·4/2 | 10.0 | born_sampling, rotation_quant | Born-Sampling-Matmul, stärkster Physik-Kandidat; Kontrollen Top-k und uniform. |
| 3 | L15 | Cache-Verdrängung nach Born-Gewicht | K | 4·4/2 | 8.0 | born_sampling, rotation_quant, lm_gestell | Cache-Verdrängung nach Born-Gewicht, getrennt von K05 (Quantisierung). |
| 4 | TR17 | Rückwärts-Matmul per Born-Ziehen | K | 4·4/2 | 8.0 | born_sampling, lm_gestell | Rückwärts-Matmul per Born-Ziehen, Trainings-FLOPs, Kontrollen vorhanden. |
| 5 | TR01 | Gradientenkompression: Hadamard + Born-Ziehen | K | 3·4/2 | 6.0 | born_sampling, fwht | Gradientenkompression Hadamard + Born-Ziehen, Training sparsamer. |
| 6 | TR02 | Beispielauswahl nach Born-Wichtigkeit | K | 3·4/2 | 6.0 | born_sampling | Beispielauswahl nach Gradientenlänge, bekannte Wichtigkeitsziehung. |
| 7 | TR13 | Kernmenge per Gradienten-Skizze | K | 3·3/3 | 3.0 | born_sampling, fwht | Kernmenge per Gradientenskizze, braucht Skizzen je Beispiel. |

### Cluster 3: Spekulation, Sparsamkeit, Frühausstieg (16 Ideen)

| # | ID | Titel | Kl. | N·M/K | Score | Bausteine | Grund |
|---|---|---|---|---|---|---|---|
| 1 | K18 | 2-Bit-Zwilling als Entwurf | K | 5·4/2 | 10.0 | rotation_quant, lm_gestell | 2-Bit-Zwilling als Entwurfsmodell, Spekulation ist Pi-Hebel 3. |
| 2 | W06 | Born-Kaskade: frühes Aussteigen | K | 4·5/2 | 10.0 | lm_gestell | Frühausstieg spart Lesezugriffe, Pi-Hebel 4; schluckt D14. |
| 3 | W14 | Born-Wichtigkeit fürs Ausdünnen | K | 2·5/1 | 10.0 | born_sampling | Ausdünnen nach z², billig, Kontrolle Betrag ist stark. |
| 4 | D24 | Bitebenen-Rechnung | K | 2·4/1 | 8.0 | lagen | Bitebenen mit Frühstopp, billig; Nähe zu W06. |
| 5 | P20 | Amplitudenverstärkung als Sparsifizierer (Grover) | K | 2·4/1 | 8.0 | lm_gestell | Quadrier-Schärfung gleich Temperatur, Gegner Top-k stark. |
| 6 | L03 | Medusa-Köpfe als Strukturköpfe | K | 5·3/2 | 7.5 | lm_gestell, lagen | Medusa-Strukturköpfe, Spekulation ist Pi-Hebel 3; Byte-LM-Gestell. |
| 7 | L16 | Selbst-spekulatives Dekodieren mit Struktur-Frühkopf | K | 5·3/2 | 7.5 | lm_gestell, lagen | Selbst-spekulatives Dekodieren, kein zweites Modell, Pi-Hebel. |
| 8 | W07 | Mischung aus Basen (MoE aus Drehungen) | K | 3·5/2 | 7.5 | lm_gestell, lagen | Router über feste Drehungen, MoE-Vorstufe im Kleinen. |
| 9 | L11 | Mixture-of-Depths mit Born-Router | K | 4·3/2 | 6.0 | lm_gestell | Mixture-of-Depths mit Born-Router; schluckt TR14. |
| 10 | P28 | qDRIFT-Auswahl der Köpfe und Experten | K | 4·3/2 | 6.0 | born_sampling, lm_gestell | Zufällige Auswahl nach Norm, MoE-Bezug; Expertenmodell fehlt im Kleinen. |
| 11 | L02 | Born-Tokenauswahl beim Dekodieren | K | 2·5/2 | 5.0 | born_sampling, lm_gestell | Born-Ziehen beim Dekodieren, nur Temperaturform, Qualitätsmaß nötig. |
| 12 | L13 | Abschneiden im Hadamard-Raum | K | 3·3/2 | 4.5 | rotation_quant, lm_gestell | Hadamard-Kürzung nach SliceGPT, getrennt von W14. |
| 13 | D25 | Wächter-Kaskade | K | 2·4/2 | 4.0 | lagen | Wächter-Kaskade, Genauigkeit billig, Energie nur am Gerät. |
| 14 | P2 | Schatten-Attention (Classical Shadows) | K | 3·3/3 | 3.0 | born_sampling, fwht, lm_gestell | Attention-Skizze, Gegner Performer stark, Nutzen bei langem Kontext. |
| 15 | P3 | Verschränkungsbudget | K | 3·3/3 | 3.0 | lm_gestell | Rangbudget nach Entropie, Kontrolle fester Rang ist stark. |
| 16 | L08 | Patches an Born-Entropie schneiden | R | 3·2/4 | 1.5 | lm_gestell | Entropie-Patching, Patch-Modell nötig, aufwendig. |

### Cluster 4: Struktur-Architektur (54 Ideen)

| # | ID | Titel | Kl. | N·M/K | Score | Bausteine | Grund |
|---|---|---|---|---|---|---|---|
| 1 | D8 | Clifford-Kern als Bitrechnung (Gottesman–Knill) | K | 2·5/1 | 10.0 | lagen | Clifford-Bitkern, I-005-v2 belegt Training; Operationszählung billig. |
| 2 | K01 | Schlüssel-Superposition über Lagen | K | 4·5/2 | 10.0 | lagen, lm_gestell | Geteilte Matrix mit Vorzeichen-Schlüsseln, Speicherhebel; schluckt P27. |
| 3 | K09 | Born-Normierung der FFN-Mitte | K | 2·5/1 | 10.0 | lagen | Born-Normierung der FFN-Mitte, billig, Nähe zu W17/V13. |
| 4 | K16 | Trotter-Stapel mit Skip | K | 2·5/1 | 10.0 | lagen | Trotter-Stapel mit Skip, billig auf MNIST. |
| 5 | V01 | Strukturkopf gegen Kklein bei gleichen Kopf-FLOPs | K | 2·5/1 | 10.0 | lagen | Zusatzarm der I-053-Folge, Merkmale liegen in daten. |
| 6 | V03 | Strukturkopf mit Zufalls-Orthogonalen | K | 2·5/1 | 10.0 | lagen | Zufalls-Orthogonale im Kopf, billig auf gespeicherten Merkmalen. |
| 7 | V04 | z² im Strukturkopf: Ks gegen Ks-gelu | K | 2·5/1 | 10.0 | lagen | z² gegen GELU im Kopf, billig, gleiche Merkmale. |
| 8 | W01 | Strukturkopf auf vortrainierten Merkmalen | K | 2·5/1 | 10.0 | lagen | Merkmale liegen vor, Strukturkopf-Linie, kleiner erwarteter Gewinn. |
| 9 | W04 | 1-Bit-Fastfood | K | 2·5/1 | 10.0 | lagen, fwht | Multiplikationsfreie Schicht, billig, Nutzen eher für Kleinstgeräte. |
| 10 | W05 | Walsh-Spektrum sagt Nutzen voraus | K | 2·4/1 | 8.0 | keins | Nur Auswertung vorhandener Ergebnisse, sagt voraus, wo Struktur hilft. |
| 11 | K02 | Aufgaben-Superposition | K | 3·5/2 | 7.5 | lagen | Aufgaben-Superposition, schluckt D17, Nutzen für Mehrfachköpfe. |
| 12 | K04 | Eingefrorene Seed-Aufwärtsschicht | K | 3·5/2 | 7.5 | lagen | Seed-Aufwärtsschicht, 0 Bytes; trägt D22 mit. |
| 13 | L07 | Einbettung mit Rotations-Schlüssel teilen | K | 3·5/2 | 7.5 | lm_gestell, lagen | Geteilte Einbettung mit Schlüssel, anderes Objekt als K01. |
| 14 | W03 | Born-Softmax: p ∝ z² statt exp | K | 3·5/2 | 7.5 | lm_gestell, lagen | Born-Softmax billig prüfbar, Grundlage für Born-Frühausstieg und I-058. |
| 15 | W13 | Verschränkte Einbettung (Kronecker) | K | 3·5/2 | 7.5 | lm_gestell, lagen | Kronecker-Einbettung spart Tabellenbytes, billig im Byte-LM. |
| 16 | L04 | Fastfood-Ausgabeschicht | K | 3·4/2 | 6.0 | lm_gestell, lagen | Fastfood-Ausgabeschicht spart viel bei kleinem Modell. |
| 17 | L05 | Walsh-Code-Einbettung | K | 3·4/2 | 6.0 | lm_gestell, lagen | Walsh-Code-Einbettung, Tabelle fällt weg. |
| 18 | V11 | Echter Hadamard-Kernel für die Zeitmessung von Sz | K | 3·4/2 | 6.0 | fwht | Echter FWHT-Kern, Zeitmessung; schluckt W16, später Pi. |
| 19 | D21 | Born ohne Multiplizierer | K | 1·5/1 | 5.0 | lagen | Quadrat per Tabelle, Genauigkeit billig, Energie nur am Gerät. |
| 20 | K12 | Bit-Baum / Hadamard-Code als Ausgabe | K | 2·5/2 | 5.0 | lm_gestell | Bit-Baum-Ausgabe, spart Ausgabe-Operationen, bei großem Vokabular relevanter. |
| 21 | K19 | Lokale Blöcke auf der Pixelseite | K | 1·5/1 | 5.0 | lagen | Z-Kurven-Blöcke auf Pixeln, Bildthema. |
| 22 | W02 | Zwei Messbasen (Z und X) | K | 1·5/1 | 5.0 | lagen, fwht | Zwei Basen auf MNIST billig, Pi-Nutzen gering. |
| 23 | W09 | Amplituden-Normierung vor der Mischung | K | 1·5/1 | 5.0 | lagen | L2-Normierung vor Mischung, kleiner Effekt, billig. |
| 24 | W18 | JPEG-Messbasis (8×8-DCT + z²) | K | 1·5/1 | 5.0 | lagen | DCT-Blöcke auf Rohpixeln, Bildthema ohne Pi-Bezug. |
| 25 | W19 | Walsh-Pyramide | K | 1·5/1 | 5.0 | lagen | Walsh-Pyramide auf Rohpixeln, verwandt mit W11 und K19. |
| 26 | W26 | Basen-Ensemble | K | 1·5/1 | 5.0 | lagen | Basen-Ensemble, ähnlich K17, kleiner Effekt. |
| 27 | F07 | Brücke zu Butterfly und Monarch | K | 2·4/2 | 4.0 | lagen, fwht | Butterfly mit wachsendem Lernanteil, trägt Strukturargument. |
| 28 | I-058 | Born-Aufmerksamkeit | R | 3·4/3 | 4.0 | lm_gestell, lagen | Born-Attention gegen Softmax, getrennt von W03 (andere Stelle). |
| 29 | L06 | Hadamard-Mischung über die Köpfe | K | 2·4/2 | 4.0 | lm_gestell, lagen | Köpfemischung als Hadamard, spart ein Viertel Aufmerksamkeitsgewichte. |
| 30 | L18 | Walsh-Positionscodierung | K | 2·4/2 | 4.0 | lm_gestell, fwht | Walsh-Positionscodierung, billiger Längentest im Byte-LM. |
| 31 | P9 | Skizzen-Regression statt dichter Kopf (HHL dequantisiert) | K | 2·4/2 | 4.0 | born_sampling | Skizzen-Regression, Nyström ist starke Kontrolle. |
| 32 | V17 | Strukturadapter mit billiger Walsh-Mischung | K | 2·4/2 | 4.0 | fwht, lagen | Adapter-FLOPs mit FWHT zählen, Zählung billig. |
| 33 | W12 | Unitäre Fastfood-Rekurrenz | K | 2·4/2 | 4.0 | lm_gestell, lagen | Unitäre Rekurrenz, I-049 sah LRU schwach, Gewinn unsicher. |
| 34 | W23 | Gelernte 1-Bit-Diagonalen | K | 2·4/2 | 4.0 | lagen | Gelernte ±1-Diagonalen per STE, Fortsetzung von W04. |
| 35 | I-053 | Strukturkopf-Replikation | R | 2·5/3 | 3.3 | lagen | Strukturkopf-Replikation, vorregistriert, Absicherung einer vorhandenen Linie. |
| 36 | P10 | Polynom-Schicht nach QSVT (Chebyshev-Filter) | K | 2·3/2 | 3.0 | fwht, lagen | Chebyshev-Polynomschicht, Nutzen offen. |
| 37 | V13 | z² gegen GELU: eine Familie, Rate je T | R | 3·4/4 | 3.0 | lm_gestell | z² gegen GELU je Breite und T; schluckt W17. |
| 38 | V10 | Sz gegen Niedrigrang-FFN gleicher idealer Operationen | R | 2·4/3 | 2.7 | lm_gestell, lagen | Niedrigrang-Gegner für Sz, sichert Hauptbefund. |
| 39 | W08 | Quantenspaziergang als lokale Mischung | K | 1·5/2 | 2.5 | lagen | Quantenwalk auf Rohpixeln, kaum Bezug zum Sprachmodell. |
| 40 | W11 | Haar-Interferenz-Pooling im CNN | K | 1·5/2 | 2.5 | lagen | Walsh-Pooling im CNN, Bildthema, kein Pi-Großmodell-Bezug. |
| 41 | F05 | Skalierungsgesetz für Strukturmodelle | R | 3·3/4 | 2.2 | lm_gestell, lagen | Skalierungsgesetz braucht vier Modellgrößen, Raven. |
| 42 | I-054 | MPO-Kompression | R | 2·3/3 | 2.0 | lagen | MPO-Kompression; I-047 zeigte Tensor-Train-FFN schwächer. |
| 43 | L14 | Fester Patch-Kodierer statt Vokabular | R | 2·3/3 | 2.0 | lm_gestell, lagen | Fester Patch-Kodierer, kein Tokenizer, Raven. |
| 44 | P7 | Lindblad-Rekurrenz | R | 2·3/3 | 2.0 | lm_gestell, lagen | Lindblad-Rekurrenz gegen LRU, I-049 sah LRU nicht überlegen. |
| 45 | V02 | Epochengitter des Strukturkopfs nach oben öffnen | K | 1·4/2 | 2.0 | lagen | Gitter nach oben öffnen, nur falls I-053 am Rand landet. |
| 46 | V12 | Sz im Überanpassungs-Regime: wenig Text | R | 2·3/3 | 2.0 | lm_gestell, lagen | Sz bei wenig Text, Regularisierungseffekt prüfen. |
| 47 | W20 | QIRE-Kopf hinter einem Sprachmodell | R | 2·3/3 | 2.0 | lagen | Strukturkopf hinter LLäMmlein, braucht Textmerkmale und Raven. |
| 48 | W22 | Gelernte Reihenfolge vor fester Mischung | K | 1·4/2 | 2.0 | lagen | Gelernte Permutation vor Mischung, Sinkhorn, kleiner Effekt. |
| 49 | L10 | Holografische Kontextskizze | R | 3·2/4 | 1.5 | lm_gestell | Holografische Kontextskizze, lange Texte, aufwendig. |
| 50 | P4 | MERA-Netz (Renormierungsgruppe) | R | 3·2/4 | 1.5 | lm_gestell | MERA-Hierarchie, aufwendig, Bezug zum Pi-Ziel schwach. |
| 51 | V19 | Strukturkopf: Dosis der Merkmalsqualität | R | 2·3/4 | 1.5 | lagen | Merkmalsqualität-Dosis braucht CNN-Training je Epochenzahl. |
| 52 | W10 | Tensornetz-Born-Maschine als Sprachmodell | R | 2·2/4 | 1.0 | lm_gestell | Tensornetz-Sprachmodell, P=10 %, teuer und weit vom Ziel. |
| 53 | V15 | T-006: Lernrate sauber und vier Lagen-Punkte | R | 1·3/4 | 0.8 | lm_gestell | T-006 Projekt A, Ratensuche und L80, Adapter-Linie. |
| 54 | V16 | T-006: doppeltes Budget bei 40 Lagen | R | 1·3/4 | 0.8 | lm_gestell | T-006 doppeltes Budget, Adapter-Linie, teuer. |

### Cluster 5: Training (30 Ideen)

| # | ID | Titel | Kl. | N·M/K | Score | Bausteine | Grund |
|---|---|---|---|---|---|---|---|
| 1 | K17 | Zufallsmerkmale + geschlossener Kopf | K | 2·5/1 | 10.0 | lagen | Zufallsmerkmale + geschlossener Kopf, starke Kontrolle für P22. |
| 2 | TR06 | Bandbreiten-Curriculum im Walsh-Raum | K | 2·4/1 | 8.0 | fwht, lagen | Walsh-Bandbreiten-Curriculum, billig. |
| 3 | W15 | Training auf Walsh-komprimierten Eingaben | K | 2·4/1 | 8.0 | fwht | Training auf Walsh-Top-k, nur Rechenersparnis im Kleinen. |
| 4 | K07 | Optimiererzustand rotiert, 2–4 Bit | K | 3·5/2 | 7.5 | rotation_quant | Optimiererzustand rotiert und gerundet, spart Trainingsspeicher. |
| 5 | TR04 | Nur die Diagonalen lernen | K | 3·5/2 | 7.5 | lagen, lm_gestell | Nur Diagonalen lernen, winziger Optimiererzustand. |
| 6 | TR15 | Isometrische Initialisierung ohne Warmup | K | 3·5/2 | 7.5 | lagen, fwht | Isometrische Initialisierung, könnte Warmup sparen, billig. |
| 7 | K08 | Adam in gedrehter Basis | K | 3·4/2 | 6.0 | rotation_quant, fwht | Adam in gedrehter Basis, nützt nur wenn schneller konvergiert. |
| 8 | TR07 | Vorwärts-Gradient mit Hadamard-Richtungen | K | 3·4/2 | 6.0 | fwht, lagen | Vorwärtsgradient ohne Rückwärtslauf; schluckt D3. |
| 9 | TR09 | Niedrigrang-Update mit fester Hadamard-Projektion | K | 3·4/2 | 6.0 | fwht, rotation_quant | GaLore mit Hadamard-Projektion; schluckt TR03. |
| 10 | TR11 | Rückrechnung mit Vorzeichen-Bit | K | 3·4/2 | 6.0 | lagen, fwht | Rückrechnung mit Vorzeichen-Bit, spart Aktivierungsspeicher; schluckt D7. |
| 11 | K13 | Grob-zu-fein-Curriculum | K | 2·5/2 | 5.0 | lm_gestell | Textlängen-Curriculum, kleiner Trainingsgewinn. |
| 12 | K14 | Wachsendes Modell | K | 2·5/2 | 5.0 | lm_gestell | Wachsende Breite, spart Trainings-FLOPs. |
| 13 | K15 | Rotiertes Dropout | K | 1·5/1 | 5.0 | rotation_quant | Rotiertes Dropout, Regularisierung, kein Hebel für Pi. |
| 14 | L09 | Walsh-komprimierte Lehrer-Logits | K | 2·4/2 | 4.0 | rotation_quant, lm_gestell | Walsh-Lehrer-Logits spart Speicher beim Destillieren. |
| 15 | P16 | Zeno-Rundung: häufiges Messen hält die Gewichte fest | K | 2·4/2 | 4.0 | rotation_quant | Zeno-Rundung, QAT-Variante, passt zu V06. |
| 16 | TR05 | Tiefenwachstum mit Identitäts-Lagen | K | 2·4/2 | 4.0 | lagen, lm_gestell | Tiefenwachstum mit Identitäts-Lagen, Pendant zu K14. |
| 17 | TR12 | Frühes Stoppen per Spektrum | K | 1·4/1 | 4.0 | lagen | Spektrum-Frühstopp, kleiner Nutzen. |
| 18 | TR16 | Lagen einfrieren nach Konvergenz | K | 2·4/2 | 4.0 | lagen | Lagen einfrieren nach Spektrum, spart Rückwärtslauf. |
| 19 | V14 | Kurzes Training als Zielregime | K | 2·4/2 | 4.0 | lagen, lm_gestell | Kurzes Budget als Zielregime, einfache Umdeutung. |
| 20 | W21 | Destillation in den Strukturkopf | K | 2·4/2 | 4.0 | lagen | Destillation in Strukturkopf, Lehrer-Kopf auf Merkmalen billig. |
| 21 | W24 | Vom Dichten zur Struktur abkühlen | K | 2·4/2 | 4.0 | lagen | Dicht-zu-Struktur-Übergang, getrennt von E3 und P13, gleicher Zeitplan. |
| 22 | D19 | Energie als Verlustterm | K | 2·3/2 | 3.0 | keins | Energieterm im Training, nur mit Operationsmodell prüfbar. |
| 23 | P13 | Adiabatischer Lernplan mit Lückenregel | K | 2·3/2 | 3.0 | lagen | Adiabatischer Lernplan, getrennt von E3/W24, gleicher Zeitplan-Baustein. |
| 24 | TR08 | Forward-Forward mit Born-Güte | K | 2·3/2 | 3.0 | lagen | Forward-Forward mit Born-Güte, getrennt von P5. |
| 25 | D12 | Quanten-natürlicher Gradient | K | 2·3/3 | 2.0 | lagen | Natürlicher Gradient für Winkelschichten, Metrik teuer. |
| 26 | P5 | DMRG-Training (lagenweises Sweepen) | K | 2·3/3 | 2.0 | lagen | DMRG-artiges Sweepen, Training ohne Rückpropagation, Gegner Adam stark. |
| 27 | D2 | Trotter-Replika-Training | R | 3·2/4 | 1.5 | lagen | Replika-Training braucht P Kopien, teuer, unsichere Mehrleistung. |
| 28 | P15 | Tunnel-Sprünge für 1-Bit-Training | K | 1·3/2 | 1.5 | keins | Tunnel-Sprünge für 1-Bit-Training, kleine Netze, geringer Nutzen. |
| 29 | TR18 | Billiges SAM mit Hadamard-Zufallsrichtung | K | 1·3/2 | 1.5 | fwht | Billiges SAM, Randthema. |
| 30 | F06 | Lottery-Ticket in der Hadamard-Basis | R | 1·3/3 | 1.0 | lagen | Lottery-Ticket in Hadamard-Basis, iteratives Beschneiden teuer. |

### Cluster 6: Rest Physik und Anwendungen (24 Ideen)

| # | ID | Titel | Kl. | N·M/K | Score | Bausteine | Grund |
|---|---|---|---|---|---|---|---|
| 1 | D16 | Delta-Mischung für Sensorströme | K | 1·5/1 | 5.0 | fwht | Delta-Mischung für Sensorströme, nur Operationszählung. |
| 2 | F16 | Fehlerkorrektur-Decoder: Reed-Muller per Hadamard + z² | K | 1·5/1 | 5.0 | fwht | Reed-Muller-Decoder mit FWHT, rein numerisch. |
| 3 | F17 | Datenschutz: Rotation vor dem Rauschen | K | 1·5/1 | 5.0 | rotation_quant | Rotation vor Rauschen, numerischer Test billig. |
| 4 | K11 | Fliegen-Hash-Kopf | K | 1·5/1 | 5.0 | keins | Fliegen-Hash-Kopf, kein Bezug zum Pi-Ziel. |
| 5 | P23 | Thermalisierungs-Abbruch der Tiefe (ETH) | K | 3·3/2 | 4.5 | lm_gestell | Tiefenkappung per Maß, Kontrolle CKA-Pruning ist stark. |
| 6 | D20 | Lehrer in der Cloud, Schüler auf dem Pi | K | 2·4/2 | 4.0 | lagen | Nur Skalen lernen, Genauigkeit billig; Gerätenutzen später. |
| 7 | D6 | Messen statt Senden | K | 1·4/1 | 4.0 | keins | Genauigkeit gegen gesendete Bytes billig, Pi-Großmodell-Bezug fehlt. |
| 8 | F12 | Verlustbehaftete Kompression mit Hadamard-Transformcode | K | 1·4/1 | 4.0 | fwht, rotation_quant | Transformcode, mit CIFAR statt Kodak billig. |
| 9 | P22 | Pretty-Good-Measurement-Kopf | K | 1·4/1 | 4.0 | keins | Geschlossener Kopf, getrennt von K17, dessen Ridge ist Kontrolle. |
| 10 | D11 | Messung → Bitstrom (Stochastic Computing) | K | 2·3/2 | 3.0 | keins | Stochastisches Rechnen, Genauigkeit gegen Bitstromlänge; schluckt D15. |
| 11 | P14 | Pfad-Stichproben-Inferenz | K | 3·3/3 | 3.0 | born_sampling | Pfad-Stichproben, Nähe zu P1, Qualitätsabfall unklar. |
| 12 | P17 | Negativitäts-Budget (Wigner-Funktion) | K | 2·3/2 | 3.0 | born_sampling | Negativitäts-Regularisierer, Gegner l1 stark. |
| 13 | P18 | Symmetrie-Blöcke (Superauswahl) | K | 2·3/2 | 3.0 | lagen | Symmetrie-Blöcke, braucht äquivariante Aufgabe. |
| 14 | P24 | Fermionen-Auswahl (Determinantenprozess) | K | 3·3/3 | 3.0 | lm_gestell | DPP-Auswahl für Cache, getrennt von L15. |
| 15 | P19 | Teleportations-Update: geteilter Seed plus wenige Bits | K | 1·4/2 | 2.0 | keins | Seed-Update, FedKSeed bekannt, kein Bezug zum Großmodell. |
| 16 | P6 | Interferenz-Attention | K | 1·4/2 | 2.0 | lagen | Interferenz-Attention, r3 zeigte Phase gleich Quadrat. |
| 17 | V18 | Zielkonflikt Genauigkeit gegen Information: Parameterkurve | K | 1·4/2 | 2.0 | lagen | Parameterkurve zwischen 384 und 32.640, Nebenlinie. |
| 18 | F13 | Wissenschafts-Surrogat: Operatorlernen mit Hadamard-Mischung | K | 1·3/2 | 1.5 | fwht | Operatorlernen auf Burgers, Daten synthetisch erzeugbar. |
| 19 | F10 | Zeitreihen-Anomalie mit Walsh-Fenstern | K | 1·2/2 | 1.0 | fwht | Anomalie mit Walsh-Fenstern; NAB/SKAB nicht in daten. |
| 20 | F11 | Audio: Walsh statt Spektrogramm | K | 1·2/2 | 1.0 | fwht | Audio-Walsh; Speech Commands nicht in daten. |
| 21 | F14 | Empfehlungssysteme: Einbettungstabelle aus Hadamard-Hash | K | 1·2/2 | 1.0 | fwht | Empfehler-Einbettung; MovieLens/Criteo nicht in daten. |
| 22 | F15 | Graphen: Spektralfilter in Walsh-Basis | K | 1·2/2 | 1.0 | fwht | Graphen im Walsh-Raum; Cora nicht in daten; trägt D5. |
| 23 | F18 | Ähnlichkeitssuche: Bit-Index mit Popcount | K | 1·2/2 | 1.0 | fwht | Bit-Index; SIFT1M nicht in daten. |
| 24 | P25 | Permanenten-Merkmale (Gaussian Boson Sampling) | K | 1·3/3 | 1.0 | lagen | Permanenten-Merkmale, Polynomkern ist Kontrolle, Nutzen gering. |

## Dubletten und Entscheidungen

Zusammengelegt (Klasse D, die Idee wird im Ziel mitgemacht):

| Idee | geht auf in | Entscheidung |
|---|---|---|
| W16 | V11 | FWHT-Zeitmessung ist dasselbe; V11 ist genauer (C-Kernel, Batch 1). |
| W17 | V13 | z² gegen GELU: V13 ist die saubere Familie je Breite und T. |
| D3 | TR07 | Vorwärtsgradient mit Hadamard-Richtungen; Winkelschicht-Variante wird Zusatzarm, Kontrolle MeZO/SPSA. |
| D4 | P1 (Vortest K10) | Born-Sampling-Matmul; K10 ist die gebaute Vorstufe. |
| D5 | F15 | Graphenschicht; Quantenwalk als Zusatzarm. |
| D7 | TR11 | Umkehrbar/Rückrechnung; RevNet (additive Kopplung) als Kontrollarm. |
| D9 | D8 / I-005-v3 | 4 Magiewinkel schon gemessen; Pareto-Achse läuft in D8 mit. |
| D14 | W06 | Born-Frühausstieg: gleiche Idee; Strukturnetz-Variante als Zusatzarm. |
| D15 | D11 | Stochastisches Rechnen; ganzes Netz als zweite Stufe von D11. |
| D17 | K02 | Ein Kern, mehrere Aufgaben: K02 prüft das mit Schlüsseln. |
| D18 | P1 | Ausgabeschicht als weiterer Sampling-Ort von P1. |
| D22 | K04 / K03 | Seed-Modell ist ein Prinzip; Bytes werden in K04/K03 gemessen. |
| P11 | K05 | PCA-Skizze ist Kontrollarm in K05; randomisierte SVD ist ohnehin die Kontrolle. |
| P26 | K06 | Basiswahl je Schicht als Zusatzarm von K06 (Haar/Walsh). |
| P27 | K01 | Floquet-Takt = geteilte Matrix mit Vorzeichen-Schlüsseln je Lage (neu entdeckt, nicht von den Serien genannt). |
| TR03 | TR09 | Hadamard-Skizze von Gradient oder Moment: ein Verfahren. |
| TR10 | L12 | Rotiertes Mixed-Precision-Training; L12 ist die genauere Fassung. |
| TR14 | L11 | Born-Auswahl der Token = Mixture-of-Depths mit Born-Router. |
| X01 | Welle 27.10. r3 | Erledigt, rot. |
| X02 | T-005 | Erledigt, rot. |

Getrennt gehalten (ähnlich, aber eigenes Objekt oder eigene Kontrolle):

| Paar | Entscheidung |
|---|---|
| TR08 / P5 | Forward-Forward (Güte lokal) und DMRG-Sweepen (geschlossene Lösung) sind verschiedene Verfahren; gemeinsamer Aufbau in Cluster 5. |
| P22 / K17 | Gleiche Familie (geschlossener Kopf); K17-Ridge ist die Kontrolle für P22. Beide klein, getrennt. |
| L07 / K01 | L07 betrifft die Einbettung (Ein-/Ausgabe), K01 die Lagen; gleicher Baustein, eigener Lauf. |
| L15 / K05 / I-052 | L15 verdrängt Einträge, K05 quantisiert den Cache, I-052 die Gewichte; Kombination erst in Phase 4. |
| L13 / W14 | L13 kürzt Kanäle im Residualstrom nach Drehung, W14 FFN-Neuronen; W14 ist Vorversuch. |
| W03 / I-058 | Born-Softmax am Ausgang gegen Born-Attention; selbe Rechnung, anderer Ort. |
| W24 / P13 / E3 | Dicht→Struktur, konvex→echt, fp→2 Bit: drei Überblendungen, ein Zeitplan-Baustein. |
| K10 / P1 | K10 ist der gebaute Rauchtest, P1 die volle Fassung mit Rotation und Kernel. |
| W11 / W19 / K19 / W08 / W18 | Lokale Mischung auf Rohpixeln, jeweils andere Basis; alle niedrig priorisiert (Bildthema). |

## Klasse Π (geparkt bis Hardware da ist)

- W25 · QIRE auf dem Raspberry Pi: Echte Strommessung am Pi, parken bis Hardware da ist.
- D13 · Popcount-Inferenz: Popcount auf NEON, nur am Pi messbar, parken.
- D23 · Modell im Cache: Cache-Sprung nur am Pi messbar, parken.
- D26 · Pi-Schwarm: Mehrere Pis nötig, Pi-Schwarm parken.
- D27 · QIRE auf dem Mikrocontroller: Mikrocontroller-Hardware, parken.
- D28 · Energie-Genauigkeits-Kurve als Hauptergebnis: Pareto Joule gegen Genauigkeit braucht Strommessung am Pi.

Teile, die erst am Gerät zählen, aber vorher im Container ohne Energie vorbereitbar sind (Klasse K): D12-frei: D16, D20, D21, D25, P12.

## Top-15 insgesamt (nach Score, nur K/R)

| # | ID | Titel | Kl. | Cl. | Score | Grund |
|---|---|---|---|---|---|---|
| 1 | V08 | Quantisierer mit echten 4 Stufen: I-048 wiederholen | K | 1 | 25.0 | Quantisierer auf 2^b Stufen korrigieren, Voraussetzung für alles Low-Bit. |
| 2 | K10 | Born-Stichprobe der FFN-Spalten | K | 2 | 20.0 | Born-Stichprobe der FFN-Spalten, billigster P1-Vortest; D4 verweist hierher. |
| 3 | V20 | Entropiecodierung nach der Rotation | K | 1 | 20.0 | Entropiecodierung nach Rotation, rein rechnerisch, spart Bytes ohne Verlust. |
| 4 | K05 | Cache-Bytes: Rotation, 1-Bit-Skizze | K | 1 | 12.5 | Rotierter 1–2-Bit-Cache, direkter Pi-Hebel; schluckt P11. |
| 5 | D1 | Unitäre Integer-Netze | K | 1 | 12.0 | Integer-Netze ohne Kalibrierung, norm-erhaltend, billig prüfbar. |
| 6 | K18 | 2-Bit-Zwilling als Entwurf | K | 3 | 10.0 | 2-Bit-Zwilling als Entwurfsmodell, Spekulation ist Pi-Hebel 3. |
| 7 | L01 | Rotierte 4-Bit-Aktivierungen | K | 1 | 10.0 | W4A4 gedreht gegen SmoothQuant, Kern der Low-Bit-Linie. |
| 8 | P1 | Born-Sampling-Matmul (Tang-Dequantisierung) | K | 2 | 10.0 | Born-Sampling-Matmul, stärkster Physik-Kandidat; Kontrollen Top-k und uniform. |
| 9 | K01 | Schlüssel-Superposition über Lagen | K | 4 | 10.0 | Geteilte Matrix mit Vorzeichen-Schlüsseln, Speicherhebel; schluckt P27. |
| 10 | W06 | Born-Kaskade: frühes Aussteigen | K | 3 | 10.0 | Frühausstieg spart Lesezugriffe, Pi-Hebel 4; schluckt D14. |
| 11 | D10 | Pythagoras-Drehungen | K | 1 | 10.0 | Pythagoras-Drehungen exakt in Integer, billig, Grundlage von D1. |
| 12 | D8 | Clifford-Kern als Bitrechnung (Gottesman–Knill) | K | 4 | 10.0 | Clifford-Bitkern, I-005-v2 belegt Training; Operationszählung billig. |
| 13 | K09 | Born-Normierung der FFN-Mitte | K | 4 | 10.0 | Born-Normierung der FFN-Mitte, billig, Nähe zu W17/V13. |
| 14 | K16 | Trotter-Stapel mit Skip | K | 4 | 10.0 | Trotter-Stapel mit Skip, billig auf MNIST. |
| 15 | K17 | Zufallsmerkmale + geschlossener Kopf | K | 5 | 10.0 | Zufallsmerkmale + geschlossener Kopf, starke Kontrolle für P22. |

## Auffällige Entscheidungen

- Plan nannte F01–F09 als Theorie. Nur F01–F04, F08, F09 sind T; F05 (vier Modellgrößen) und F06 (iteratives Beschneiden) brauchen Raven, F07 ist ein billiger Lauf.
- F10, F11, F14, F15, F18 haben nur Machbarkeit 2: NAB, Speech Commands, MovieLens, Cora, SIFT1M liegen nicht in `INSTITUT/daten/`.
- V01, V03, V04 sind K (Merkmale `merkmale_resnet18_cifar10.npz` liegen vor); V19 braucht CNN-Training je Epochenzahl, daher R.
- Cluster 1 verliert TR10 (in L12) und P26 (in K06); Cluster 3 verliert D14 und TR14.
- Die Cluster-Zuordnung der Welle-2-Ideen und aller nicht im Plan genannten Ideen (z. B. P2, P3 nach 3, P5 nach 5) ist meine Wahl und kann geändert werden.
- Nutzen bewusst streng: Bild- und Anwendungsideen (W08, W11, K19, F10–F18) bekommen 1, weil sie dem Pi-Großmodell nicht dienen.
- Folien: Der Nutzen-Wert ist eine Schätzung ohne Messung; ein hoher Score heißt nur „zuerst billig prüfen“, nicht „wird funktionieren“.
