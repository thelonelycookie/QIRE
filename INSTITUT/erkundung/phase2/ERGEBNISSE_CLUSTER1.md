# Phase 2, Cluster 1 (Rotation/Low-Bit): Rauchtests auf Tuning-Seeds

Erkundung, keine Befunde, keine Einträge in LABORBUCH oder agenda. Seeds 950–952 (K03, K05, K06, K20, E3: 950–951), 2 Threads, ein Prozess zur Zeit.
Rohdaten: `INSTITUT/erkundung/roh/phase2_<ID>_s<seed>.json` (Feld `haupt`). Skripte: `INSTITUT/erkundung/phase2/<ID>.py` (K03, K05, K06, K20, E3 sind Wrapper um die bestehenden Skripte). Gemeinsame Hilfen: `_p2.py`.
Differenz immer A − B, positiv = A besser. Modell, wo nicht anders genannt: Byte-LM d=128, 4 Lagen, T=4000 normal trainiert (fp32 Val-bpc 2,43 / 2,35 / 2,37), PTQ, Val-bpc.
Containerneustart während des Laufs: die Warteschlange wurde mit Wiederaufnahme je Seed neu gestartet; fertige Seeds blieben erhalten.

## Übersicht

| ID | Urteil | Kernzahl |
|---|---|---|
| V08 | grün | 4 Stufen statt ternär: +0,37–0,41 bpc bei 2 Bit; gedreht 2 Bit verliert trotzdem gegen kleines fp16 |
| V20 | gelb | Entropiecodierung −2,6…−5,9 % Bytes; gegen Entropie ohne Rotation ±0,003 bpc |
| K05 | rot | Cache 2,25 Bit: gedreht = ungedreht, Gleitfenster besser (2,52 gegen 2,75 bpc) |
| D1 | gelb | W4A4 ohne Eichdaten: MNIST +8…+21 pp, Fashion −5…−22 pp gegen dichtes Netz |
| L01 | gelb | Hadamard-W4A4 schlägt SmoothQuant um 0,42–0,65 bpc, gleichauf mit dichter Drehung |
| D10 | gelb | Pythagoras-Winkelgitter = Gleichgitter (±0,6 pp); exakt ~47 Bit je Schicht |
| P21 | grün (mit Vorbehalt) | PCA-Wasserfüllen 3 Bit: 2,43–2,48 bpc gegen Hesse-MP 2,76–2,85 |
| K03 | gelb | Seed-Codebuch 2 Bit: Fashion +0,5…+1,1 pp, MNIST ±0,3 pp |
| L17 | gelb | Zipf-Bits: 0,004–0,011 bpc besser, unter Schwelle |
| K20 | rot | Hill 2,44/2,51 bpc gegen z² 2,40 |
| K06 | rot | Haar 93,2/93,0 pp gegen Orthogonale/Hadamard 93,7/93,4 pp |
| E3 | gelb | Abkühlen 98,3/98,4 % = QAT 98,4/98,5 % |
| P12 | gelb | Hamming(7,4) +0,9…+1,5 pp bei p = 1e-2, kostet 1,75× Bytes |
| I-052, V05, V06, V07, L12, V09 | nicht getestet | Klasse R, Budget und Raven nötig; Status in den Folien unverändert |

## V08 Quantisierer mit echten 4 Stufen
Aufbau: Stufenzählung (2/3/4 Bit: alt 3/7/15, neu 4/8/16, rotation_quant 4/8/16); LM PTQ roh/had/orth × alt/neu bei 2/3/4 Bit; MLP Fashion; Kontrolle kleines dichtes fp16-LM gleicher Linear-Bytes (d=64/48, beste nach Val).
| Seed | had2 alt − neu | had2 neu | roh2 neu | orth2 neu | klein fp16 (2 Bit-Bytes) | had3 neu | klein (3 Bit-Bytes) |
|---|---|---|---|---|---|---|---|
| 950 | +0,411 | 2,788 | 2,793 | 2,766 | 2,626 | 2,489 | 2,551 |
| 951 | +0,369 | 2,687 | 2,874 | 2,721 | 2,595 | 2,420 | 2,476 |
| 952 | +0,387 | 2,770 | 2,829 | 2,743 | 2,624 | 2,452 | 2,502 |
Urteil grün: Der alte Quantisierer verfälschte die 2-Bit-Arme deutlich (0,37–0,41 bpc), bei 3 Bit +0,017, bei 4 Bit ~0. MLP: roh2 +5…+13 pp, had2 +0…+1,2 pp.
Lehre: Nach der Korrektur bleibt gedrehtes 2 Bit PTQ ohne Nachtraining 0,16 bpc hinter dem kleinen fp16-Modell, bei 3 Bit gewinnt es um 0,05–0,06 bpc. Hadamard schlägt Zufalls-Orthogonale bei 2 Bit nicht (−0,02 bis −0,03 bpc), bei 3/4 Bit leicht (+0,003…+0,007). Frühere I-048-Aussagen zu 2 Bit sind mit dem Fehler behaftet.
Nächster Schritt: I-048 und I-051 mit korrigiertem Quantisierer wiederholen (Vorregistrierung); 2 Bit nur mit GPTQ/Nachtraining.

## V20 Entropiecodierung nach der Rotation
Aufbau: feste Breite gegen ideale/Huffman-Entropiecodierung der Codes; gleichmäßiger Quantisierer (ECSQ, Schritt c·RMS je Gruppe) als Kurve bpc gegen Gesamt-Bytes, mit und ohne Rotation; Tabellen, Skalen, Vorzeichen gezählt.
Ersparnis der festen Codes durch Entropiecodierung (mit Rotation): 2 Bit 2,6 %, 3 Bit 4,9 %, 4 Bit 5,8 % (alle Seeds). bpc bei gleichen Bytes wie fest_had3 (Huffman): ECSQ+had 2,468 / 2,397 / 2,419, ECSQ roh 2,472 / 2,395 / 2,422, fest_had 2,481 / 2,419 / 2,439. Differenz zur stärksten Kontrolle (ECSQ ohne Rotation): +0,003 / −0,002 / +0,003.
Urteil gelb: Der Gewinn kommt vom Entropiecodieren (gleichmäßiger Quantisierer + Codierung), nicht von der Rotation. Bei 4 Bit liegt der Vergleichspunkt außerhalb der Kurve (nicht ausgewertet). Decodierzeit nicht gemessen.
Nächster Schritt: nur falls Entropiecodierung im Pi-Weg gebraucht wird (Decoder-Kosten messen).

## K05 Cache-Bytes
Wrapper um die bestehende K05 (T=4000, K/V nur bei der Auswertung quantisiert). Test-bpc (Tuning-Seed), 2,25 Bit je Wert: Seed 950 had 2,748, roh 2,746, Gleitfenster 2,517, alter_bits 2,506, fp 2,490; Seed 951 had 2,580, roh 2,571, Fenster 2,450, alter_haar 2,425, fp 2,409. 1,25 Bit: had 3,62/3,31 gegen Fenster 2,62/2,51. 3,25 Bit: had 2,552/2,450 gegen Fenster 2,498/2,427.
Urteil rot: Rotation ändert gegenüber ungedreht nichts (≤ 0,01 bpc), und das Gleitfenster ist bei gleichen Bits durchweg besser. Einschränkung: Kontext nur 128, ein Byte-LM schaut meist lokal; bei langem Kontext könnte sich das ändern.
Nächster Schritt: nur mit langem Kontext (Raven) und echter Cache-Länge erneut prüfen, sonst P11/K05 abhaken.

## D1 Unitäre Integer-Netze (UNI)
Aufbau: 3 Givens-Schmetterlings-Schichten (15 360 Winkel) + MaxMin, Kopf 1024→10; Aktivierungsskala aus der erhaltenen Norm (keine Eichdaten). Kontrolle: dichtes MLP 784-h-h-10 mit gleichen Bytes (4 Bit, h = 28; 13,2 kB), Aktivierungen 4 Bit statisch kalibriert bzw. dynamisch. Datensätze MNIST, Fashion; Lernrate je Arm aus Gitter.
W4A4-Genauigkeit UNI gegen dichtes (dynamisch) in pp: MNIST 94,0/86,0 · 94,3/73,4 · 90,2/81,7; Fashion 71,9/76,6 · 56,2/78,2 · 71,1/77,0. fp32: UNI 98,2–98,6 (MNIST), 89,2–89,7 (Fashion), dicht 97,4 / 87,6–88,2.
Urteil gelb: Bei gleichen Bytes ist die Struktur in fp32 etwas besser (+1 bis +1,6 pp), W4A4 ohne Eichdaten bricht aber auf Fashion ein. Randwarnung der Lernrate wurde je Arm gespeichert (`lr.rand_*`).
Lehre: Norm erhalten ≠ Bereich je Kanal klein; die feste Skala r·‖x‖/√n ist zu grob. Nächster Schritt: Skala je Kanal/Schicht einmal aus der Norm herleiten und 8 Bit prüfen.

## L01 Rotierte 4-Bit-Aktivierungen
Aufbau: W4 (Gruppe 64) und A4 je Token für alle Linear-Eingaben; Clip 1,0/0,9 und SmoothQuant-α je Arm gewählt (Val). Kontrollen: ungedreht pro Token, SmoothQuant, dichte Zufallsdrehung, kleines fp16-Modell gleicher Gewichts-Bytes.
| Seed | fp32 | w4 | had A4 | zufall_orth A4 | roh A4 | smooth A4 | had A8 |
|---|---|---|---|---|---|---|---|
| 950 | 2,426 | 2,445 | 2,494 | 2,499 | 3,016 | 2,910 | 2,441 |
| 951 | 2,346 | 2,368 | 2,412 | 2,409 | 3,018 | 2,961 | 2,365 |
| 952 | 2,370 | 2,386 | 2,436 | 2,434 | 3,174 | 3,084 | 2,386 |
Urteil gelb: Hadamard-W4A4 schlägt ungedreht und SmoothQuant klar (0,42–0,74 bpc), liegt aber gleichauf mit der dichten Zufallsdrehung (+0,006 / −0,003 / −0,002), die n² statt n·log n Operationen kostet. Gegen das kleine fp16-Modell gewinnt es um 0,07–0,16 bpc (Gewichts-Bytes gleich, Aktivierungen nicht gezählt). Kosten durch A4 gegenüber nur W4: 0,05 bpc. Bekannter QuaRot-Befund bestätigt.
Nächster Schritt: GPTQ statt RTN für die Gewichte, Pro-Kanal-Clip; echte Zeit mit FWHT-Kern.

## D10 Pythagoras-Drehungen
Teil A (Drift, 30 Schichten à 10 Stufen, Vektor 1024, int16-artige Eingabe; exakt per Brüchen): relative Normdrift fp32 ~1e-7, fp16 2,2e-2, Festkomma Q14 1,0–1,2e-3, Pythagoras mit Runden je Stufe 3e-6…1,4e-4; exakte Ganzzahlrechnung braucht ~47 Bit Zuwachs je Schicht (10 Stufen). Teil B (UNI aus D1, Winkel auf 2^k Winkel gerundet, Mittel MNIST/Fashion, 4 Bit): Pythagoras 83,09 / 84,70 / 83,73 gegen Gleichgitter 83,0 / 85,07 / 83,13 pp (fp 93,8–94,1).
Urteil gelb: Exaktheit ist teuer (Bitwachstum); mit Runden driftet es 7–300× weniger als Festkomma, aber mehr als fp32. Als Winkelgitter kein Vorteil.
Nächster Schritt: nur sinnvoll, wenn Integer-Hardware ohne Gleitkomma gefordert ist.

## P21 Schumacher-Bitbudget für Aktivierungen
Aufbau: Eingaben aller Linear auf im Mittel b Bit; Gauß-Gitter, statische Skalen aus 4096 Eichtokens; Basis roh/Hadamard/PCA; Bits gleich, nach Eigenwerten (Wasserfüllen), nach Hesse. Während der Rauchtests gefunden und behoben: PCA-Arme zogen den Eichmittelwert nicht ab (Bug im ersten schnellen Lauf, vor den Messläufen korrigiert).
Val-bpc bei 3 Bit (Seeds 950/951/952): roh gleich 3,05/2,92/2,90, Hadamard gleich 2,65/2,55/2,59, Hesse-MP roh 2,85/2,76/2,81, PCA gleich 3,49/3,30/3,44, PCA-Wasserfüllen 2,48/2,43/2,47, PCA+Hesse 2,47/2,40/2,43 (fp 2,43/2,35/2,37). Gleiches Muster bei 2 und 4 Bit (2 Bit: 2,60/2,57/2,63 gegen Hadamard 3,39/3,25/3,35).
Urteil grün (mit Vorbehalt): Gegen die genannte stärkste Kontrolle (Hesse-Mixed-Precision in Rohbasis) und gegen Hadamard gewinnt es auf allen Seeds und Bitbreiten klar; die in den Armen mitgeführte Variante PCA+Hesse ist aber auf allen Seeds noch 0,01–0,03 bpc besser. Vorbehalt: PCA ist dicht (n² MACs je Linear und Token, bei d=128 im Mittel 1,2 Mio je Token zusätzlich, etwa so viel wie die Schicht selbst) und braucht Eichdaten; Hadamard kostet n·log n. Es ist die Basiswahl, nicht die Bitzuteilung, die trägt (PCA gleich ist schlecht).
Nächster Schritt: Kompromissbasis (Hadamard-Blöcke + wenige PCA-Richtungen) und echte Kosten; KV-Cache statt Linear-Eingaben.

## K03 Codebuch ohne Speicher
MNIST und Fashion-MLP 784-512-512-10, 30 Epochen, 2 Bit je Gewicht, 8er-Blöcke. Bestes rotiertes Codebuch gegen bestes Skalar (4 Stufen): MNIST 98,6 / 98,6 (950: rm), 98,6 / 98,4 (951: hex); Fashion 89,6 (Zufall) / 89,1 (950), 89,7 / 88,6 (951). Zufallsbuch ohne Rotation 97,6/97,9 (MNIST), E8 roh 96,3/94,8 (MNIST).
Urteil gelb: Auf Fashion klarer Vorsprung des Zufalls-Codebuchs (+0,5 / +1,1 pp), auf MNIST gleichauf; Mittel +0,24 / +0,69 pp unter bzw. an der Schwelle von 0,3 pp, und die Auswahl des besten Codebuchs ist optimistisch (4 Bücher gegen 4 Skalararme). Rotation ist der größere Faktor (roh −1 bis −5 pp). Nur 2 Seeds.
Nächster Schritt: ein festes Codebuch vorab wählen, Seeds 3, LM statt MLP.

## L17 Bits nach Worthäufigkeit
BPE-4096-LM (gebundene Einbettung 524 288 Parameter, 40 % des Modells), T=3000, PTQ nur der Einbettung, gleiche Gesamt-Bytes, Bitkarte mitgezählt.
Val-bpc (Bytes je Wert 2 Bit): gleich roh/had 2,4979/2,4964 · 2,4525/2,4477 · 2,5699/2,5741; Zipf 2,4879/2,4876 · 2,4432/2,4367 · 2,5657/2,5672; Zipf mit vertauschter Zuordnung 2,535 · 2,503 · 2,595; Niedrigrang fp16 2,504 · 2,467 · 2,572; fp 2,462 · 2,411 · 2,548.
Urteil gelb: Zipf ist auf allen Seeds besser als gleiche Bits (0,004–0,011 bpc), aber unter der Schwelle von 0,01 und im Mittel nur ein Viertel der Lücke zu fp. Die Zuordnung zählt (vertauscht −0,04 bpc), also trägt die Häufigkeit. Bei 3 Bit +0,001–0,002.
Nächster Schritt: nur sinnvoll mit größerem Vokabular/Modell und Hesse-basierter Verteilung.

## K20 Beschränkte Schwellen-Aktivierung (Hill)
Wrapper um die bestehende K20: 4-Bit-Aktivierung in der FFN-Mitte (STE), T=4000, Test-bpc. Seed 950: hill 2,442, gelu 2,430, z² 2,401, relu6 2,459; Seed 951: hill 2,511, gelu 2,420, z² 2,400, relu6 2,446.
Urteil rot: Hill verliert auf beiden Seeds gegen z² (0,04 / 0,11 bpc) und gegen GELU. Randwarnung: alle Arme wählten 1e-3, das untere Ende des 2-Wert-Gitters, so dass die Raten unterversorgt sein können; Lernraten-Gitter ist in der Originalskript fest.
Nächster Schritt: Gitter nach unten und oben erweitern, wenn jemand die Idee weiterverfolgen will.

## K06 Haar/Walsh-Basis
MNIST und Fashion-MLP, 2 Bit, alle Schichten, ohne Nachtraining. Bester Haar/Walsh-Arm (haar_alloc) gegen beste Kontrolle: 98,3 / 98,5 (orth) und 88,2 / 88,9 (had) pp auf Seed 950, 98,3 / 98,5 und 87,8 / 88,4 (orth_alloc) auf 951; Mittel 93,24 / 93,05 gegen 93,73 / 93,43.
Urteil rot: Haar-Bitverteilung ist besser als gleiche Haar-Bits (+1…+6 pp), aber auf allen Seeds hinter Zufallsrotation. Walsh ohne Vorzeichen ist schlecht (Fashion 67,7 %), SVD bricht ein (10–20 %), Top-m-Koeffizienten ebenfalls.
Nächster Schritt: keiner (P26 mit abgehakt).

## E3 Abkühlen zur Quantisierung
Wrapper um E03 mit auf 4 Stufen korrigiertem Quantisierer (E03 rechnete bei 2 Bit ternär; zur Laufzeit ersetzt, Stufenzählung 4). MNIST-MLP 10 Epochen, 2 Bit, Val: Seed 950 lin_had 98,28, luecke_had 98,32, qat_had 98,40, ptq_had 98,16, zeno_had 96,64, klein_fp16 97,82, fp 98,38; Seed 951 lin_had 98,44, luecke 98,34, qat_had 98,48, ptq_had 98,32, klein 97,70, fp 98,50.
Urteil gelb: Abkühlen ist gleichauf mit QAT von Schritt 0 (−0,08 / −0,04 pp) und praktisch gleich fp32; Spielraum nur ~0,2 pp, der Test trennt kaum. Alle gedrehten 2-Bit-Arme schlagen das kleine fp16-Modell (+0,3…+0,8 pp).
Nächster Schritt: schwierigere Aufgabe (LM, 2 Bit) mit Abkühlplan gegen QAT.

## P12 Codewort-Gewichte
MLP 784-256-256-10, 4-Bit-Gewichte, Bitfehler je gespeichertem Bit, MNIST und Fashion; Kontrollen: ungeschützt, bitfehler-robust trainiert (Stutz et al., p_train 1e-3/1e-2), 7-Bit ungeschützt (gleiche Bytes), 3-fach-Wiederholung. Hamming(7,4) getestet: korrigiert alle Einzelfehler (Test im Skript geprüft).
MNIST Val bei p = 1e-2 (950/951/952): Hamming 93,91 / 93,81 / 93,88 gegen roh4 92,44 / 92,54 / 91,46, robust4 92,44 / 92,82 / 92,96, roh7 91,76 / 92,92 / 92,98; bei p = 3e-2: Hamming 93,4 / 93,1 / 93,4 gegen beste Kontrolle 88,8 / 89,7 / 90,3. Bei p ≤ 1e-3 kein Unterschied (alle ≈ 93,8–94,0). Die Mittel über MNIST und Fashion stehen in `haupt.je_rate`.
Urteil gelb: Der Code hält die Genauigkeit bis p = 3e-2 (+3…+5 pp gegen gleichbyte-robuste Kontrollen), kostet aber 1,75× Bytes; bei p = 1e-2 liegt der Vorsprung (+0,9…+1,5 pp) an der Schwelle. 3-fach-Wiederholung (3× Bytes) erreicht dasselbe. Energie nicht gemessen (nur Hardware), also ist die Kernbehauptung (Spannung senken) nicht getestet.
Nächster Schritt: erst mit Messdaten zur Fehlerrate gegen Spannung am Pi sinnvoll; sonst Theorie-Notiz.

## Nicht getestet
I-052, V05, V06, V07, L12, V09 (Klasse R): Es blieb kein Budget, und sie brauchen Raven (LLäMmlein bzw. viele Seeds). Status unverändert. Für I-052 gilt der Befund aus V08: Quantisierer vorher prüfen.

## Grenzen
Ein kleines Byte-LM (d=128, 2,4 bpc) und MLPs; 2–3 Tuning-Seeds, keine Tests auf Mess-Seeds, keine Signifikanztests. Gruppierung aus den Tabellen: gelb heißt gleichauf/uneinheitlich. PTQ ohne Nachtraining und ohne GPTQ.
