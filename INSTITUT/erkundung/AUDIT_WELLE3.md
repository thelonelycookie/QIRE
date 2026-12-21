# Audit der Erkundung Welle 3 (W01–W15) nach Bewertungsprotokoll v2

Stand 21.12.2026. Geprüft: `W01.py`–`W15.py`, die gemeinsamen Hilfsmodule, Rohdaten `roh/W*_s95*.json` (Seeds 950–954), `auswertung_w3.md`. Dazu kurze Nachrechnungen auf den Tuning-Seeds 959–961 (`audit_w3/`, Zahlen in `audit_w3/ergebnisse.txt`). Alles bleibt Erkundung, kein Befund. Nichts wurde vorregistriert.

Urteile: **grün** (schlägt die stärkste faire Kontrolle), **rot** (auch ein fairer Test verliert klar), **gelb** (gleichauf), **grau** (Test nicht aussagekräftig, Idee lebt).

## Gesamtbild

| Urteil | Anzahl | Ideen |
|---|---|---|
| grün | 0 | – |
| gelb | 3 | W04, W09, W15 |
| rot | 2 | W01, W02 |
| grau | 10 | W03, W05, W06, W07, W08, W10, W11, W12, W13, W14 |

Die Ampel aus `auswertung_w3.md` (14 × rot, 1 × gelb) ist damit in den meisten Fällen nicht gedeckt.

Querbefunde:
1. **Keine Positivkontrolle und kein Placebo-Arm** in irgendeinem W-Test. Das Rauschen ist nur über die Streuung der 5 Seeds bekannt.
2. **Ein einziger Betriebspunkt** fast überall (Ausnahmen: W06 τ-Reihe, W14 50/75 %, W15 drei k).
3. **Lernraten am Gitterrand:** W01 und W09 (CIFAR-Merkmale, 3e-4 unten), W12 (alle Arme 7e-3 oben), W13 (kleine Arme 6e-3 oben), W10 (MPS χ=16: 0,03 oben).
4. **Wahl der Lernrate auf dem Plateau:** W03, W06, W07 (250 Schritte) und W12, W13 (150 Schritte). Die Werte liegen dort dicht beieinander (z. B. W03 3,74–3,82 bpc).

## Prüfmatrix

J = ja, T = teilweise, N = nein, – = nicht zutreffend.

| ID | Heimregime | Kontrollen fair | ≥4 Betriebspunkte | Tuning-Parität | Anwendungsart | Größe | Kosten | Urteil |
|---|---|---|---|---|---|---|---|---|
| W01 | T | J | J (nach Nachrechnung) | J (nach Nachrechnung, CIFAR-10) | J | J | J | **rot** |
| W02 | J | J | J (nach Nachrechnung) | J | J | T | J | **rot** |
| W03 | N | T (ε fest) | N | N | J | N | J | grau |
| W04 | J | N (ungleiche Bits) | J (nach Nachrechnung) | J | J | J | T | **gelb** |
| W05 | N | N | – (2 Datenpunkte) | – | – | – | – | grau |
| W06 | N | N (Kriterium und Kopf vermischt) | J (τ) | N | N | N | T | grau |
| W07 | N | T | N | N | J | N | J | grau |
| W08 | J | J | N (t am Rand) | N | J | J | J | grau |
| W09 | T | J | N | J (nach Nachrechnung) | J | J | J | **gelb** |
| W10 | N | J | N (2 χ) | N (nicht gesättigt) | J | N | J | grau |
| W11 | T | J (strided) | N | N (lr fest) | J | N | T | grau |
| W12 | N | J | N | N (Rand) | J | N | J | grau |
| W13 | N | J | N (2 Größen) | N (Rand) | J | N | J | grau |
| W14 | J | N (Kriterium falsch gebaut) | N (2 Stufen) | – | T (kein Nachtraining) | T | J | grau |
| W15 | T (ResNet-Merkmale ohne Ortsstruktur) | J | N (3 k) | J | J | J | J | **gelb** |

## Einzelurteile

### W01 Strukturkopf auf ResNet-Merkmalen: rot
- Fastfood + z² verliert gegen den **linearen Kopf mit weniger Parametern** (CIFAR-10 82,3 gegen 86,2; CIFAR-100 60,5 gegen 65,1; SVHN 51,0 gegen 61,7; 0/5 Seeds).
- Nachrechnung CIFAR-10 mit offenem Lernratengitter: N = 512/1024/2048/4096/8192 ergibt 77,7/80,1/82,0/84,4/85,6 %. Selbst mit 98 000 Parametern bleibt der Kopf unter dem linearen Kopf mit 5 130 (86,0).
- Gilt für diese Form (nur z²-Merkmale) auf vortrainierten Merkmalen. Der Befund auf eigenen CNN-Merkmalen (I-044) bleibt davon unberührt. Die Variante „x und z² zusammen“ ist eine andere Idee und nicht getestet.

### W02 Zwei Messbasen (Pixel + Hadamard): rot
- Verliert gegen zwei Hadamard-Basen, zwei Zufallsbasen und doppelte Breite (−0,6 bis −0,9 pp, 0/5).
- Nachrechnung Budgetkurve (64/128/256/512 Merkmale, MNIST und Fashion, 3 Seeds): an **allen 8 Punkten** hinter beiden Kontrollen (MNIST bei 64 Merkmalen −3,5 pp, Fashion bei 512 −0,5 pp).
- Ursache: Pixel-z² ist eine schwache Hälfte (allein 82,9 %, linear 87,2 %).
- Einschränkung: nur 2 Datensätze, linearer Kopf.

### W03 Born-Softmax: grau
- Byte-LM 3,04 gegen 2,34 bpc, MNIST 97,6 gegen 98,3 %.
- ε = 1e-4 ist fest und nie abgestimmt; die Lernrate wird auf dem Plateau gewählt. Mit gelernter Skala schrumpft der Abstand (2,71 bpc; 98,1 %).
- Nachrechnung MNIST (Seed 959): ε von 1e-4 bis 1 ändert nichts (97,7–97,8 gegen 98,2 %). Auf MNIST ist es also nicht ε.
- Heimregime fehlt: Der bekannte Vorteil sphärischer Softmax-Formen ist rechnerisch (Ausgabeschicht bei sehr großem Vokabular, Vincent u. a. 2015), nicht Genauigkeit. Hier sind es 256 bzw. 10 Klassen.

### W04 1-Bit-Fastfood: gelb
- Der Hauptvergleich nahm als „härteste Kontrolle“ Fastfood in voller Genauigkeit. Das ist der Preis der 1 Bit (−3,9 pp), keine faire Kontrolle.
- Gegen XNOR mit gleichen Mischbits (2048): **+6,0 pp**, aber dort bleiben nur 8 Merkmale. Gegen trainiertes XNOR gleicher Breite (128-fache Bits): −0,9 pp.
- Nachrechnung: **feste zufällige Binärschicht** gleicher Breite ist bei 64/256/1024 Merkmalen gleichauf (±0,7 pp).
- Also: gleiche Güte wie binäre Zufallsmerkmale bei etwa 14-mal weniger Additionen. Der Speichervorteil (2 kbit gegen 256 kbit) entfällt, wenn die Zufallsmatrix aus einem Seed erzeugt wird.

### W05 Walsh-Spektrum als Vorhersage: grau (Fehler gefunden)
**Ursache von ρ-Differenz = 0 bei sd = 0:**
1. `bekannt()` in `W05.py` fand nur **2 Datenpunkte** (`fashion32_roh`, `cifar10_roh`). Die drei ResNet-Differenzen aus W01 fehlen (`bekannte_differenzen_pp` hat keinen `*_resnet`-Eintrag, obwohl die Spektren da sind): W05 (0,7 min) lief, bevor die W01-Ergebnisse (14 min) vorlagen. Kein Fehler wird gemeldet, das Glob liefert leer.
2. Bei 2 Punkten ist Spearman immer ±1. Verglichen wird |ρ|, also 1 gegen 1: Differenz exakt 0, in jedem Seed gleich (die bekannten Differenzen sind feste Zahlen).
3. **Entwurfsfehler:** Auch mit allen 5 Punkten (nachgerechnet aus den gespeicherten Spektren) ist ρ(Walsh) = +0,2 und ρ(Zufallsbasis) = −0,2, |ρ|-Differenz wieder 0. Der Vergleich der Beträge verwirft das Vorzeichen, und die 5 Punkte mischen zwei Regime (Rohpixel und ResNet-Merkmale).

### W06 Born-Kaskade: grau
- 3,03 gegen 2,60 (Softmax-Kaskade) und 2,41 bpc (kleines Modell).
- Der Born-Arm trainiert auch die **Köpfe** mit Born und erbt damit die Schwäche aus W03 (schon die volle Tiefe 2,8–3,5 bpc). Das Kriterium „Born-Sicherheit“ selbst wurde nie getrennt geprüft.
- Geteilter Kopf und ungewichtete Verlustsumme kosten auch die Softmax-Kaskade (volle Tiefe 2,58 gegen 2,32).

### W07 Mischung aus Basen: grau
- Der Router fällt zusammen: in Seed 950 und 951 nutzt er zu 96–97 % eine Drehung (Entropie 0,2 von 2 Bit). Getestet wurde also fast „eine feste Drehung“.
- Keine Lastverteilungs-Strafe, kein Datensatz mit verschiedenen Teilgebieten (Heimregime von MoE), keine Positivkontrolle.

### W08 Quantenspaziergang: grau
- Alle drei t-Werte steigen monoton, der beste liegt am Gitterrand (t = 2).
- Nachrechnung (Seed 959): CIFAR-10 28,4 / 31,8 / **34,8 %** bei t = 2/4/8, Fashion32 82,9 / 84,4 / 84,3 %. Fashion liegt damit über dem 2×2-Walsh (83,1), CIFAR noch unter Fastfood (40,9) und dem linearen Kopf (38,3), steigt aber weiter.

### W09 Amplituden-Normierung: gelb
- MNIST/Fashion: ±0,1 pp, gleichauf. CIFAR-Merkmale: +0,54 bis +0,67 pp, aber alle Arme an der unteren Lernratenkante.
- `l2_zentriert` und `ln_davor` sind bis auf den festen Faktor √d dasselbe und unterschieden sich trotzdem um 0,57 pp: ein Skalenartefakt.
- Nachrechnung mit Gitter bis 1e-5: `ln_davor` 81,73, `ln_davor/√d` 81,81, `l2` 81,84, `l2·√d` 81,43, `ohne` 81,43. Bei gleicher Skala ist L2 gleich `ohne` (81,43 gegen 81,43) und nicht besser als `ln_davor`; der Unterschied entsteht allein durch die Größe der z²-Merkmale gegen das ε der LayerNorm.

### W10 Tensornetz-Born-Maschine: grau
- 2,77 (χ=32) gegen 2,25 (Transformer) und 2,22 bpc (5-Gramm).
- Beide MPS fallen am Ende noch, χ=16 wählt die obere Lernratenkante. Nicht gesättigt. Niedrige Priorität: Die Theorie sagt bei 8 Bytes Kontext keinen Vorteil gegen n-Gramme voraus.

### W11 Haar-Pooling: grau
- 71,1 gegen 73,2 (strided) und 72,1 % (max).
- Walsh-Zerlegung + 1×1-Faltung 4C→C ist **exakt dieselbe Funktionsklasse** wie die 2×2-Faltung mit Schrittweite 2 (orthogonaler Basiswechsel). Der Abstand von 2 pp kann nur aus der Optimierung stammen (Adam ist nicht drehinvariant), und die Lernrate war fest.
- Gegen `strided` ist deshalb höchstens „gleichauf“ zu erwarten. Sinnvoll wäre nur eine sparsame Form (weniger Parameter als `strided`).

### W12 Unitäre Fastfood-Rekurrenz: grau
- 2,133 gegen GRU 2,062 bpc (−0,07, 0/5). Gleichzeitig **besser als die dichte Rekurrenz** (2,152, +0,019) und als LRU (2,192).
- Alle Arme an der oberen Lernratenkante, Wahl nach 150 Schritten, eine Größe, Byte-Text ohne erzwungene lange Abhängigkeiten (Heimregime unitärer Netze: Kopier- und Gedächtnisaufgaben).

### W13 Kronecker-Einbettung: grau
- 2,90 gegen 2,75 bpc (kleine dichte Einbettung).
- Lernrate an der oberen Kante, Wahl nach 150 Schritten. Die volle Einbettung streut zwischen 2,21 und 2,69 bpc (je nach gewählter Rate): Der Prüfstand ist instabil. Vokabular 4096 ist klein für das Heimregime.

### W14 Born-Wichtigkeit: grau (stärkste Spur der Welle)
- Die „Idee“ nutzt z² **vor** ReLU. Ein Neuron mit stark negativer Voraktivierung (immer aus) gilt damit als sehr wichtig. Das ist nicht die Messwahrscheinlichkeit des Zustands.
- Der Nebenarm a² (nach ReLU) ist in den Rohdaten im Byte-LM klar besser als jede Kontrolle: +0,28 bpc bei 75 %, +0,16 bei 50 %, 5/5. In den MLPs uneinheitlich (−1,5 bis +1,4 pp).
- Nachrechnung mit **a² · ‖w_aus‖²** (Born-Gewicht mal ausgehende Energie, Seeds 959–961), ohne Nachtraining:

| Ausdünnung | a²·‖w‖² | a² | beste alte Kontrolle |
|---|---|---|---|
| MNIST 50 % | **97,0** | 96,9 | 93,7 (Zufall) |
| MNIST 75 % | **84,3** | 78,7 | 79,5 (Zufall) |
| Fashion 50 % | **87,9** | 84,1 | 85,7 (Gewicht) |
| Fashion 75 % | **78,7** | 71,2 | 73,1 (Zufall) |

- Nachträglich gefunden, deshalb kein Urteil. Das Kriterium ist klassisch bekannt (erwarteter Beitrag zum Rekonstruktionsfehler) und muss so zitiert werden. Dass Zufall die Betragskriterien schlägt, zeigt: Die alten Kontrollen waren schwach.

### W15 Walsh-komprimiertes Training: gelb
- Das Gesamtmittel (−3,5 pp) mischt zwei Regime. Auf ResNet-Merkmalen (keine Ortsstruktur, −2,7 bis −12 pp gegen PCA) ist die Walsh-Basis nicht zu Hause.
- Auf Bildern: Fashion16 −0,03, Fashion32 +0,03, MNIST16 −0,66 pp gegen PCA (bei k=32 −2,3, bei k=128 +0,6). Gegen verkleinerte Pixel und Zufallsprojektion klar besser.
- Gleichauf mit PCA bei deutlich billigerer Vorverarbeitung (Fashion32, k=64: 10 240 Additionen gegen 131 072 Operationen).

## Nachtests (Skizzen, nicht ausgeführt)

Für alle gilt: je ein Placebo-Arm (Grundlinie mit anderem Seed), Lernratengitter nach beiden Seiten offen, Äquivalenzgrenze vorab (0,5 pp bzw. 0,010 bpc), Zeiten auf 1 Kern geschätzt.

### 1. W14: Ausdünnen nach Born-Beitrag (Priorität 1)
- **Vorhersage:** a²·‖w_aus‖² schlägt Betrag, Gewicht und Zufall bei jeder Stufe, mit und ohne Nachtraining. Widerlegt, wenn nach Nachtraining gleichauf mit der besten bekannten Methode.
- **Arme:** a²·‖w_aus‖² | a² | Taylor 1. Ordnung (|a·∂L/∂a|) | |a|·‖w_aus‖ | Gewichtsnorm ein×aus | Zufall | „gleich klein neu trainieren“ | Placebo. Je ohne Nachtraining und mit 2 Epochen (LM: 500 Schritten) Nachtraining.
- **Betriebspunkte:** 25/50/62,5/75/87,5 %. MNIST, Fashion, CIFAR-Merkmale, FFN des Byte-LM (2 Größen).
- **Positivkontrolle:** gepflanzte nutzlose Neuronen (Ausgangsgewichte 0) müssen zuerst fallen.
- **Kosten:** MLP etwa 3 min je Seed und Datensatz, LM etwa 15 min je Seed; mit 5 Seeds rund 2 Stunden.

### 2. W06: Born-Sicherheit nur als Ausstiegskriterium (Priorität 2)
- **Vorhersage:** Bei gleichem, mit Softmax trainiertem Netz liefert Σp² (Born-Kollisionswahrscheinlichkeit) eine bessere bpc-FLOP-Front als max p. Widerlegt, wenn gleichauf oder schlechter.
- **Arme** (ein Netz, nur Auswertung): max p | Σp² | Entropie | z²-Normierung der Logits | Zufallsausstieg | Orakel. Vorher das Netz verbessern: eigener Kopf je Lage, Verluste gewichtet 1:2:3:4.
- **Kontrolle:** 2-, 3-, 4-Lagen-Modell gleicher FLOPs. **Betriebspunkte:** 20/30/40/50 % Ersparnis.
- **Kosten:** 4 Modelle je Seed, etwa 30 min; Kriterien kosten fast nichts. 5 Seeds etwa 2,5 Stunden.

### 3. W12: Fastfood statt dichter Rekurrenzmatrix (Priorität 3)
- **Vorhersage:** H·D ist auf Gedächtnisaufgaben mindestens so gut wie die dichte Matrix, bei O(d log d). Widerlegt, wenn es bei langen Lücken klar verliert.
- **Stufe A:** Kopieraufgabe und Additionsaufgabe mit Lücke 50/100/200/400. Positivkontrolle: orthogonale dichte Matrix schlägt tanh-RNN mit Zufallsmatrix.
- **Stufe B:** Byte-LM, d = 64/128/256. **Arme:** ff, ff_unit, dicht (orthogonal), LRU, GRU, Placebo. Lernraten 3e-3/7e-3/2e-2, Wahl nach 800 Schritten.
- **Kosten:** Stufe A etwa 30 min je Seed, Stufe B etwa 1,5 Stunden je Seed und Größe.

### W03: Born-Softmax
- **Stufe A (Heimregime):** Vokabular 4k/16k/64k (BPE bzw. synthetisch), Zeit je Schritt der Ausgabeschicht mit exaktem Born-Gradienten ohne volle Matrix gegen Softmax und gesampelte Softmax. Ohne diese Rechenform gibt es keinen Grund für die Idee.
- **Stufe B:** ε ∈ {1e-4, 1e-2, 1} × Skala gelernt, gleiches Suchbudget für Softmax (Temperatur). Start mit softmax-vortrainierter Einbettung als Zusatzarm (Nulldurchgang von z²).
- **Kosten:** etwa 1 Stunde je Seed im Byte-LM.

### W09: Normierung (nur falls weiterverfolgt)
- Arme `ohne`, `ln_davor`, `l2`, jeweils mit auf Varianz 1 gebrachten z²-Merkmalen (LayerNorm-ε = 0), damit nur die Normierung pro Beispiel zählt. N = 512/1024/2048/4096/8192, CIFAR-10/100, SVHN. Positivkontrolle: Eingaben mit zufälliger Helligkeit je Beispiel (hier muss L2 helfen).
- **Kosten:** nur lineare Köpfe, unter 10 min je Seed.

### W15: Walsh-Auswahl bei gleichen Kosten
- Bilder in mindestens 3 Größen (32×32 Fashion, CIFAR-10 grau und je Kanal), k = 16/32/64/128/256. **Arme:** Walsh-Top-k, PCA, DCT-Top-k (stärkste bildtypische Kontrolle), verkleinerte Pixel, Zufall, voll.
- Verglichen wird die Front Güte gegen Vorverarbeitungs- plus Trainings-FLOPs.
- **Kosten:** etwa 15 min je Seed.

### Weitere (niedrig)
- **W04:** Zufallsbinär aus Seed als Kontrolle, gemessene Zeit mit Bit-Kern, CIFAR-Merkmale.
- **W07:** Lastverteilungs-Strafe, gemischter Korpus (Deutsch/Code), Arm „eine feste Drehung“.
- **W08:** t = 4/8/16/32 auf Validierung, 3 Datensätze.
- **W13:** Lernraten bis 2e-2, Wahl nach 1000 Schritten, Vokabular 16k+, 4 Budgets.
- **W05:** nach W01 erneut, ρ mit Vorzeichen, mindestens 10 Datensätze eines Regimes.

## Zusammenfassung
- Sicher verworfen sind nur **W01** (in dieser Form) und **W02**.
- **W04, W09, W15** sind gleichauf: kein Genauigkeitsgewinn, bei W04 und W15 aber weniger Rechnung.
- Beste Spur: **W14** mit a²·‖w_aus‖² (noch kein Befund).
- Fehler im Prüfstand: W05 (Reihenfolge der Läufe und Betragsvergleich), W14 (z² vor ReLU), W07 (Router-Kollaps), W09 (Skalenartefakt).
