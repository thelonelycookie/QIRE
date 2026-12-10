"""Ausführliche Erklärfolien, Gruppe 1: W01-W23."""


def _f(titel, punkte, bild=None):
    return dict(titel=titel, punkte=punkte, bild=bild)


AUSFUEHRLICH = {
    "W01": [
        _f("W01 – Das Problem: ein Kopf mit vielen Zahlen", [
            "Ein fertiges Bildnetz (ResNet-18, auf ImageNet vortrainiert) macht aus jedem Bild 512 Merkmale, also 512 Zahlen, die das Bild beschreiben.",
            "„Eingefroren“ heißt: Das Netz wird nicht mehr verändert. Nur der letzte Teil, der „Kopf“, lernt die Entscheidung (Klasse).",
            "Üblich ist ein dichter Kopf: Jede Eingangszahl hängt über ein eigenes Gewicht an jeder Ausgangszahl. Das sind sehr viele Gewichte.",
            "Jedes Gewicht kostet Speicher, Rechenzeit und Energie. Auf kleinen Geräten (Sensor, Handy) ist das knapp.",
            "Frage: Reicht ein Kopf mit viel weniger lernbaren Zahlen, wenn die Merkmale schon gut sind?",
        ]),
        _f("W01 – So funktioniert der Strukturkopf", [
            "Schritt 1, Mischen: Eine feste Hadamard-Matrix H (nur +1 und −1) verrechnet alle Zahlen miteinander. Nur Additionen, nichts wird gelernt.",
            "Schritt 2, Diagonale D: Jede Zahl wird mit einem eigenen lernbaren Faktor multipliziert. Das sind die einzigen Zahlen, die lernen.",
            "Schritt 3, z²: Jede Zahl wird quadriert. Das ist die Born-Regel der Quantenphysik: Wahrscheinlichkeit = Amplitude zum Quadrat.",
            "Zum Mitrechnen (Bild rechts, Mischen mit H durch 2): (3, 1, 2, 0) wird (3, 2, 1, 0), nach z² (9, 4, 1, 0).",
            "Danach LayerNorm (Zahlen auf einen Maßstab bringen) und ein einfacher linearer Auslesekopf. Quanten-Bild: Zustand mischen, dann messen.",
        ], "z_a1_mischbeispiel"),
        _f("W01 – Warum es sparen könnte und was dagegen spricht", [
            "Dicht: jede Zahl einzeln lernbar. Struktur: H ist fest, nur die Diagonalen lernen (Bild rechts). Das sind sehr viel weniger Gewichte.",
            "Härteste Kontrollen: dichter Kopf mit gleicher Zahl lernbarer Gewichte, derselbe mit z² statt ReLU und ein rein linearer Kopf.",
            "Risiko: Auf guten Merkmalen reicht oft schon ein linearer Kopf. Dann zeigt sich kein Vorteil der Mischung.",
            "Bekannt: Auf Merkmalen eines kleinen CNN trug der Strukturkopf bereits (Lauf I-044). Neu ist hier ein großes vortrainiertes Netz.",
            "Getestet wird auf CIFAR-10, CIFAR-100 und SVHN; der Gewinn gilt nur bei mindestens 0,5 Prozentpunkten Vorsprung vor der besten Kontrolle.",
            "Wirkung klassisch: ein quanten-inspirierter Vorteil, kein Quantenvorteil.",
        ], "z_a1_kopf_vgl"),
    ],
    "W02": [
        _f("W02 – Worum es geht: zwei Blickwinkel auf ein Bild", [
            "Ein Bild lässt sich auf zwei Arten lesen: Pixel für Pixel (wie hell ist Punkt i?) oder als Muster über viele Pixel (nach der Hadamard-Mischung).",
            "In der Quantenphysik ist das die Tomografie: Man misst denselben Zustand in zwei zueinander „unverträglichen“ Basen und gewinnt mehr Wissen.",
            "Pixel und Hadamard-Muster sind maximal verschieden: Ein einzelnes Pixel trägt zu jedem Muster gleich wenig bei.",
            "Idee: beide Messungen zusammenhängen. Das gibt 256 Pixel-Quadrate plus 256 Hadamard-Quadrate, also 512 Merkmale, auf Bildern von 16×16.",
        ]),
        _f("W02 – So funktioniert es, zum Mitrechnen", [
            "Beispielbild x = (3, 1, 2, 0). Pixel-Messung: quadrieren, also (9, 1, 4, 0).",
            "Hadamard-Messung: erst mischen (3, 2, 1, 0), dann quadrieren: (9, 4, 1, 0). Das Beispiel lässt die Zufallsvorzeichen weg.",
            "Beide Reihen werden hintereinandergelegt: 8 Merkmale statt 4. Danach folgt wie sonst LayerNorm und ein linearer Kopf.",
            "Nur der Kopf wird trainiert, beide Messungen sind fest.",
            "Härteste Kontrollen: zwei verschiedene Hadamard-Basen gleicher Merkmalzahl, eine doppelt so breite Basis und zwei Zufallsbasen.",
            "Risiko: Das Pixel-Quadrat bringt womöglich wenig Neues. Vorab-Chance 35 %; Daten: MNIST und Fashion.",
        ], "z_a1_zwei_basen"),
    ],
    "W03": [
        _f("W03 – Worum es geht: Wahrscheinlichkeiten ausgeben", [
            "Am Ende eines Netzes steht eine Ausgabeschicht. Sie macht aus Rohwerten z (Logits) Wahrscheinlichkeiten, die sich zu 1 summieren.",
            "Üblich ist Softmax: p = e^z geteilt durch die Summe aller e^z. Die Exponentialfunktion ist rechenaufwendig und wächst sehr schnell.",
            "Born-Regel der Quantenphysik: Wahrscheinlichkeit = Amplitude zum Quadrat, dann auf Summe 1 normieren. Also p = z² geteilt durch die Summe aller z².",
            "Idee: Das Quadrat ersetzt die Exponentialfunktion. Der Verlust bleibt die übliche Kreuzentropie (−log p).",
        ]),
        _f("W03 – So funktioniert es, zum Mitrechnen", [
            "Rohwerte z = (3, 2, 1).",
            "Softmax: e³ = 20,1; e² = 7,4; e¹ = 2,7; Summe 30,2. Ergebnis: 67 %, 24 %, 9 %.",
            "Born: 9, 4, 1; Summe 14. Ergebnis: 64 %, 29 %, 7 %. Ähnlich, aber der Rand der Verteilung sieht anders aus.",
            "Das Vorzeichen fällt weg: z und −z geben dieselbe Wahrscheinlichkeit. Bei z = 0 wäre p = 0, deshalb kommt ein winziges eps (10⁻⁴) dazu.",
            "Zusatzvariante „born_skala“: Skala und Temperatur sind lernbar, damit die Verteilung schärfer oder flacher werden kann.",
        ], "z_a1_born_vs_soft"),
        _f("W03 – Was es bringt und was dagegen spricht", [
            "Erwartung: Quadrieren ist billiger als e^z. Die Ausgabeschicht ist aber nur ein kleiner Teil der Gesamtrechnung, der Gewinn bleibt klein.",
            "Härteste Kontrolle: normales Softmax mit je Variante getunter Lernrate, auf Byte-Sprachmodell (bits pro Zeichen) und MNIST-MLP.",
            "Risiko: Born-Wahrscheinlichkeiten sind bei kleinen z² empfindlich, Gradienten können groß werden. Das Training könnte unruhiger sein.",
            "Vorab-Einschätzung laut Plan: 30 % für einen Vorsprung, 50 % für Gleichstand. Ein Gleichstand wäre schon ein ehrliches Ergebnis.",
            "Zeit der Ausgabeschicht wird mitgemessen, damit „billiger“ nicht nur behauptet wird.",
        ]),
    ],
    "W04": [
        _f("W04 – Das Problem: Multiplikationen kosten Energie", [
            "In einem Netz ist die Multiplikation die teure Grundrechnung: viel Chipfläche, viel Strom. Addieren ist deutlich billiger.",
            "1-Bit-Netze kennen nur +1 und −1. Dann ersetzt ein einfacher Vergleich (XNOR) die Multiplikation. Aber eine dichte Binärschicht hat viele Vorzeichen-Gewichte.",
            "Quanten-Vorbild: Clifford-Gatter (Hadamard und Vorzeichenwechsel) lassen sich auf einem normalen Computer leicht simulieren, sie sind „ohne Magie“.",
            "Idee: Eine Schicht nur aus Vorzeichenwechseln und Additionen, mit festen Zahlen, ohne eine einzige Multiplikation.",
        ]),
        _f("W04 – So funktioniert es, zum Mitrechnen", [
            "Vom Eingang bleibt nur das Vorzeichen: (+, −, +, +).",
            "D: feste Vorzeichenfolge, hier (+, +, −, +). Es werden nur Vorzeichen getauscht: (+, −, −, +).",
            "H ohne Normierung: nur Zeilen addieren und subtrahieren. Ergebnis (0, 0, 0, 4).",
            "Aktivierung |z| (Betrag) statt z²: ebenfalls ohne Multiplikation und gleichwertig in der Wirkung (Befund I-041).",
            "Danach lernt nur ein linearer Kopf. Variante „idee_1bit“ rundet auch die Merkmale auf 1 Bit.",
        ], "z_a1_signkette"),
        _f("W04 – Was es bringt und was dagegen spricht", [
            "Die Merkmalsstufe braucht null Multiplikationen. Die Vorzeichen sind fest, es wird fast nichts gespeichert.",
            "Kontrolle 1: dichte Binärschicht gleicher Breite. Sie braucht laut Plan 128-mal mehr Bits (262 144 statt 2 048).",
            "Kontrolle 2: dichte Binärschicht mit gleich vielen Bits. Dann bleiben ihr nur 8 Merkmale. Kontrolle 3: Fastfood in voller Genauigkeit.",
            "Risiko: Das Vorzeichen am Eingang wirft Information weg. Die Genauigkeit könnte deutlich unter fp32 liegen.",
            "Vorab-Chance 30 %; getestet auf MNIST und Fashion (16×16, 1024 Merkmale).",
        ]),
    ],
    "W05": [
        _f("W05 – Worum es geht: wann hilft die feste Mischung?", [
            "Beobachtung: Die Strukturschicht gewinnt nicht überall. Auf Fashion lag sie +0,23 Prozentpunkte vor dicht, auf CIFAR-10-Rohpixeln −6,33 (Lauf I-042-r).",
            "Wunsch: schon vor dem Training sagen können, ob sich Struktur lohnt.",
            "Werkzeug: das Walsh-Spektrum. Man mischt alle Daten mit Hadamard und fragt, wie sich die Energie (z²) auf die Koeffizienten verteilt.",
            "Quanten-Bild: Verteilung der Messwahrscheinlichkeiten in der X-Basis. Es werden keine Netze trainiert.",
        ]),
        _f("W05 – So wird gemessen, zum Mitrechnen", [
            "Energie je Koeffizient E_k = Mittel der Quadrate. p = E geteilt durch die Summe. Flachheit = Entropie von p geteilt durch ihren Höchstwert.",
            "Flach: vier gleiche Anteile (0,25 je) ergeben Flachheit 1. Spitz: (0,90; 0,05; 0,03; 0,02) ergibt etwa 0,31.",
            "Hypothese: Ist das Spektrum in Walsh-Basis auffällig flach oder spitz im Vergleich zu Zufallsbasen, sagt das den Nutzen der Struktur voraus.",
            "Prüfung: Rangkorrelation zwischen Flachheit und bekanntem Gewinn der Struktur über viele Datensätze. Kontrolle: fünf zufällige Basen.",
            "Risiko: nur wenige Datensätze, also wackelige Korrelation; Spektrum ist nicht dasselbe wie Genauigkeit. Vorab-Chance 40 %.",
        ], "z_a1_spektrum_flach"),
    ],
    "W06": [
        _f("W06 – Das Problem: jedes Zeichen rechnet gleich viel", [
            "Ein Sprachmodell hat mehrere Lagen (hier 4). Jedes Zeichen läuft durch alle Lagen, egal ob die Vorhersage leicht oder schwer ist.",
            "Bei leichten Stellen (z. B. das letzte Zeichen eines Wortes) steht das Ergebnis oft schon nach Lage 2 fest. Der Rest ist Verschwendung.",
            "Frühes Aussteigen: Das Modell hört auf, sobald es sich sicher genug ist.",
            "Quanten-Bild: Die Messung bricht ab, wenn das Ergebnis klar ist. Maß der Sicherheit ist die Born-Wahrscheinlichkeit des wahrscheinlichsten Ausgangs.",
        ]),
        _f("W06 – So funktioniert es", [
            "Nach jeder Lage sitzt derselbe Ausgabekopf. Er liefert Born-Wahrscheinlichkeiten p = z² geteilt durch Summe (wie W03).",
            "Training: Die Verluste aller vier Ausgänge werden addiert, damit jede Lage schon eine brauchbare Vorhersage lernt.",
            "Betrieb: Ein Zeichen steigt in der ersten Lage aus, deren größte Wahrscheinlichkeit max p mindestens τ beträgt (Beispiel τ = 0,9).",
            "Beispiel im Bild: max p = 0,40, dann 0,70, dann 0,95. Nach Lage 3 ist Schluss, Lage 4 wird gespart.",
            "Die Beispielzahlen sind erfunden und dienen nur der Anschauung.",
        ], "z_a1_kaskade"),
        _f("W06 – Warum es sparen könnte und was dagegen spricht", [
            "Erwartung: weniger Rechenschritte (FLOPs) bei fast gleicher Qualität. Gezählt wird ehrlich: Jeder geprüfte Ausgang kostet seinen Kopf.",
            "Kontrolle 1: dieselbe Kaskade mit Softmax-Sicherheit. Kontrolle 2: ein kleineres Modell mit gleich vielen FLOPs (2, 3 oder 4 Lagen).",
            "Verglichen wird die Qualität (Bits pro Zeichen) bei 30 % weniger Rechenaufwand.",
            "Einschränkung: In der Auswertung werden übersprungene Lagen für spätere Zeichen dennoch gerechnet. Das ist optimistisch und wird offen als Hinweis ausgewiesen.",
            "Risiko: Mehrfach-Training kann den vollen Ausgang verschlechtern. Vorab-Chance 35 %.",
        ]),
    ],
    "W07": [
        _f("W07 – Worum es geht: ein Router wählt die Drehung", [
            "Mixture of Experts: Mehrere „Experten“ stehen bereit, ein kleiner Router wählt je Wort einen aus. Teuer, weil jeder Experte eigene Gewichte hat.",
            "Hier sind die Experten keine neuen Schichten, sondern vier feste Drehungen R = H·D (Hadamard mal feste Vorzeichen). Sie kosten null Parameter.",
            "Dahinter sitzt eine einzige gemeinsame Schicht (FFN). Sie sieht dasselbe Wort in verschiedenen Basen.",
            "Quanten-Bild: ein Zustand, gemessen in einer vom Zustand abhängigen Basis.",
        ]),
        _f("W07 – So funktioniert es", [
            "Der Router ist eine winzige lineare Schicht von der Breite d auf 4 Werte (516 Parameter je Lage bei d = 128).",
            "Im Training wählt eine harte Gumbel-Auswahl (mit Straight-Through) eine Drehung, im Betrieb der größte Wert.",
            "Bild: Der Router gibt z. B. Drehung 2 vor, das Wort wird gedreht und geht durch die gemeinsame FFN.",
            "Kontrollen: zufällige Drehung ohne Router, gar keine Drehung und eine dichte FFN mit gleicher Parameterzahl.",
            "Risiko: Die FFN lernt die nötige Drehung vielleicht selbst. Der Router könnte immer dieselbe Drehung wählen; deshalb wird die Nutzung je Drehung mitgemessen. Vorab-Chance 25 %.",
        ], "z_a1_router"),
    ],
    "W08": [
        _f("W08 – Das Problem: Fastfood mischt zu global", [
            "Fastfood verrechnet alle Pixel miteinander. Bei Bildern gehören aber Nachbarpixel zusammen (Kanten, Flächen). Das geht verloren.",
            "Befund: Auf CIFAR-10-Rohpixeln verlor die Fastfood-Struktur 6,33 Prozentpunkte gegen dicht (Lauf I-042-r).",
            "Hypothese: Eine lokale Mischung, die nur Nachbarn verrechnet, rettet die Rohpixel.",
            "Quantenvorbild: der kontinuierliche Quantenspaziergang, ein Teilchen, das sich über ein Gitter ausbreitet.",
        ]),
        _f("W08 – So funktioniert der Quantenspaziergang", [
            "Das Pixelgitter 32×32 wird zu einem Graphen: Jeder Knoten ist mit seinen vier Nachbarn verbunden (Matrix A).",
            "Die Bildwerte sind die Anfangsamplituden ψ eines Teilchens (auf Länge 1 normiert). Die Zeit t lässt die Welle laufen: ψ(t) = exp(−iAt) ψ.",
            "Gemessen wird |ψ(t)|², die Wahrscheinlichkeit je Knoten. Nachbarn interferieren, die Reichweite wächst mit t (hier 0,5; 1; 2).",
            "Das Bild zeigt die Ausbreitung eines einzelnen hellen Pixels (gerechnet nur für diese Grafik, 7×7-Gitter).",
            "Die Matrix wird einmal berechnet, es gibt null gelernte Mischparameter.",
        ], "z_a1_walk"),
        _f("W08 – Was es bringt und was dagegen spricht", [
            "Kontrollen: globales Fastfood mit z², lokaler 2×2-Walsh-Block mit z² und reine Pixelquadrate. Alle bekommen dasselbe normierte Bild.",
            "Der beste Walk-Arm wird auf der Validierung gewählt, nicht auf dem Test. Daten: CIFAR-10-Rohpixel und Fashion.",
            "Ehrlich: Die Walk-Matrix ist dicht (1024×1024). Das ist ein Qualitätsversuch, kein Rechensparer.",
            "Risiko: Ein einfacher 2×2-Block ist vielleicht ebenso gut. Vorab-Chance 25 %.",
        ]),
    ],
    "W09": [
        _f("W09 – Worum es geht: ein Zustand hat Länge 1", [
            "Ein Quantenzustand hat immer die Länge 1: Die Quadrate der Amplituden summieren sich zu 1 und sind Wahrscheinlichkeiten.",
            "Bilder sind verschieden hell oder kontrastreich. Das bringt Größenunterschiede in die Mischung, die nichts mit dem Inhalt zu tun haben.",
            "Idee: Die Eingabe wird vor Fastfood und z² durch ihre Länge geteilt (L2-Normierung). Die Mischung erhält die Länge, also summieren sich auch die z² zu 1.",
            "Kontrollen: LayerNorm vor der Mischung (Mittelwert 0, Streuung 1) und gar keine Normierung.",
        ]),
        _f("W09 – So funktioniert es, zum Mitrechnen", [
            "Dunkles Bild (3, 4): Länge 5, geteilt ergibt (0,6; 0,8). Helles Bild (6, 8): Länge 10, geteilt ergibt ebenfalls (0,6; 0,8).",
            "Die Gesamthelligkeit ist damit egal. Probe: 0,6² + 0,8² = 0,36 + 0,64 = 1.",
            "LayerNorm würde (3, 4) zu (−1, +1) machen und zusätzlich den Mittelwert löschen. Die L2-Normierung behält ihn.",
            "Danach wie sonst: Fastfood fest, z², LayerNorm, linearer Kopf. Getestet auf MNIST, Fashion und ResNet-Merkmalen.",
            "Risiko: Bei MNIST sind die Bilder ohnehin ähnlich hell; der Gewinn könnte null sein. Vorab-Chance 25 %.",
        ], "z_a1_norm"),
    ],
    "W10": [
        _f("W10 – Das Problem: ein Sprachmodell aus Quantenmathematik", [
            "Ein Sprachmodell sagt das nächste Zeichen voraus: 256 mögliche Bytes, jedes bekommt eine Wahrscheinlichkeit.",
            "Tensornetze beschreiben in der Physik Vielteilchen-Zustände mit wenigen Parametern. Eine Born-Maschine (Han u. a. 2018) macht daraus ein Wahrscheinlichkeitsmodell.",
            "Der Matrix-Produkt-Zustand (MPS) ist eine Kette kleiner Matrizen, eine je Position im Kontext.",
            "Das Experiment ist ausdrücklich „verrückt“: Es darf schlecht ausgehen und dient vor allem dem Lernen.",
        ]),
        _f("W10 – So funktioniert es", [
            "Kontext: die letzten 8 Bytes c₁ … c₈. Je Position i gibt es für jedes Byte eine kleine Matrix Aᵢ[c] der Größe χ×χ.",
            "Ein Startvektor läuft durch die Kette: Er wird nacheinander mit A₁[c₁], A₂[c₂] … A₈[c₈] verrechnet. Länge wird laufend auf 1 gebracht.",
            "Ein Ausgabetensor macht daraus eine Amplitude ψ(y) für jedes mögliche nächste Byte y.",
            "Born-Regel: p(y) = ψ(y)² geteilt durch die Summe aller ψ². Training mit dem üblichen Verlust −log p.",
            "Größe: χ = 16 etwa 0,53 Mio. Parameter, χ = 32 etwa 2,1 Mio.",
        ], "z_a1_mps"),
        _f("W10 – Was dagegen spricht", [
            "Kontrollen: kleiner Transformer mit gleicher Parameterzahl und n-Gramm-Modelle (Witten-Bell-Glättung) über denselben 8 Bytes.",
            "Der Kontext ist fest auf 8 Bytes begrenzt; ein n-Gramm-Modell kann dann sehr stark sein.",
            "Die Kette hat nur lokale Matrizen. Weit zurückliegende Zeichen lassen sich schlecht behalten.",
            "Vorab-Chance nur 10 %. Auch ein klares Scheitern wäre eine ehrliche, nützliche Aussage über Tensornetze.",
        ]),
    ],
    "W11": [
        _f("W11 – Das Problem: Pooling wirft Information weg", [
            "Ein Bildnetz (CNN) verkleinert das Bild zwischendurch (Pooling). Max-Pooling nimmt aus je vier Pixeln (2×2) nur den größten Wert.",
            "Die anderen drei Werte sind verloren, auch die Lage der Kanten im Fenster.",
            "Idee: Aus den vier Pixeln werden vier neue Werte berechnet, aus denen sich alle vier zurückgewinnen lassen: Summe und drei Differenzen.",
            "Quanten-Bild: Hadamard auf zwei Qubits (Zeile und Spalte des Fensters) ist Interferenz der vier Pixelamplituden.",
        ]),
        _f("W11 – So funktioniert es, zum Mitrechnen", [
            "Fenster: oben 4 und 2, unten 1 und 3. Alle Rechnungen durch 2.",
            "Summe (4+2+1+3) = 5. Links minus rechts: (4+1−2−3) = 0. Oben minus unten: (4+2−1−3) = 1. Diagonale: (4−2−1+3) = 2.",
            "Probe: Quadrate vorher 16+4+1+9 = 30, nachher 25+0+1+4 = 30. Nichts geht verloren (die Mischung ist orthogonal).",
            "Max-Pooling hätte nur die 4 behalten. Die Differenzen zeigen Kanten, die sich im Fenster „auslöschen“ oder „verstärken“.",
            "Danach mischt eine gelernte 1×1-Faltung die vier Kanäle auf den ursprünglichen Wert zurück.",
        ], "z_a1_haar"),
        _f("W11 – Was dagegen spricht", [
            "Kontrollen mit gleich vielen Parametern: Max-Pooling (0 Parameter) und eine gelernte Faltung mit Schrittweite 2.",
            "Kostet etwas mehr Rechnung und Parameter als Max-Pooling. Der Gewinn muss sich in der Genauigkeit zeigen.",
            "Test: kleines CNN auf CIFAR-10, 12 Epochen; für alle Arme dieselbe Lernrate 3e-3 (wegen der Rechenzeit vorab festgelegt, kein Gitter).",
            "Risiko: Die feste Lernrate könnte einen Arm benachteiligen. Vorab-Chance 30 %.",
        ]),
    ],
    "W12": [
        _f("W12 – Das Problem: ein Gedächtnis mit großer Matrix", [
            "Eine rekurrente Schicht liest Zeichen für Zeichen und trägt einen Zustand h (einen Vektor) als Gedächtnis weiter.",
            "Übliche Regel: neuer Zustand = tanh( W · alter Zustand + Eingabe ). Die dichte Matrix W hat d² Zahlen und kostet d² Rechnungen je Schritt.",
            "Ein Vorteil gegenüber Attention: Der Speicher wächst nicht mit der Textlänge.",
            "Problem: Mit dichtem W kann der Zustand über viele Schritte anwachsen oder verschwinden.",
        ]),
        _f("W12 – So funktioniert es", [
            "W wird ersetzt durch H·D. H ist die feste Hadamard-Matrix, D eine lernbare Diagonale (nur d Zahlen). Die schnelle Transformation kostet d·log d Additionen.",
            "Ist jeder Wert von D genau +1 oder −1 (Variante ff_unit), dreht H·D den Zustand nur, seine Länge bleibt exakt erhalten.",
            "Quanten-Bild: unitäre Zeitentwicklung. Die Länge des Zustands ändert sich nie, nur seine Richtung.",
            "Im Bild: links nur Drehung auf dem Kreis, rechts bei einer dichten Matrix wandert der Zustand nach außen oder innen.",
            "Das tanh dazwischen wirkt wie eine „Messung“ und erhält die Länge nicht mehr genau.",
        ], "z_a1_unitaer"),
        _f("W12 – Was dagegen spricht", [
            "Kontrollen mit gleicher Gesamtparameterzahl: LRU (diagonale komplexe Rekurrenz), GRU und dieselbe Rekurrenz mit dichter Matrix.",
            "Test: Byte-Sprachmodell, Kontext 256, Bits pro Zeichen. Parameter und FLOPs werden ausgewiesen.",
            "Risiko: LRU ist ein sehr starker Gegner; eine feste Mischung hat weniger Freiheit als eine freie Matrix.",
            "Erwartete Rechenzeit je Seed etwa 43 Minuten; Vorab-Chance 25 %.",
        ]),
    ],
    "W13": [
        _f("W13 – Das Problem: die Wort-Tabelle ist groß", [
            "Ein Sprachmodell gibt jedem Token (Wort- oder Silbenstück) einen Vektor, die Einbettung. Bei 4096 Token und Breite 128 sind das 524 288 Zahlen.",
            "In kleinen Modellen ist diese Tabelle oft der größte Speicherposten.",
            "Quanten-Vorbild: Ein zusammengesetzter Zustand ist das Tensorprodukt kleiner Zustände. Verschränkung heißt, mehrere solcher Produkte werden addiert.",
            "Idee (word2ket, Panahi u. a. 2020): Den Vektor nicht speichern, sondern aus zwei kleinen Vektoren erzeugen.",
        ]),
        _f("W13 – So funktioniert es, zum Mitrechnen", [
            "Token t = 64·i + j wird zum Paar (i, j) von 64 × 64 Möglichkeiten. Zu i gehört ein kleiner Vektor a (8 Zahlen), zu j einer b (16 Zahlen).",
            "Der Token-Vektor ist das Kronecker-Produkt von a und b: alle Produkte aller Einträge, 8 · 16 = 128 Zahlen.",
            "Kleines Beispiel: a = (1, 2), b = (3, 4, 5) ergibt (3, 4, 5, 6, 8, 10). Gespeichert: 5 Zahlen, erzeugt: 6.",
            "Mit Rang r werden r solche Produkte addiert (das ist die Verschränkung). Für r = 4 sind es 6 144 statt 524 288 Zahlen.",
            "Die Ausgabeschicht teilt sich dieselbe erzeugte Tabelle.",
        ], "z_a1_kronecker"),
        _f("W13 – Was dagegen spricht", [
            "Kontrollen: niedriger Rang gleicher Parameterzahl und eine kleinere dichte Einbettung. Verglichen wird Speicher gegen Bits pro Zeichen.",
            "Schwachpunkt: Tokens mit gleichem i teilen sich den Faktor a. Die Token-Nummern sind aber willkürlich vergeben, also ist diese Verwandtschaft sinnlos.",
            "Ein höherer Rang gleicht das teilweise aus, kostet aber wieder Parameter.",
            "Bekanntes Verfahren (word2ket); neu wäre nur der Vergleich im eigenen Aufbau. Vorab-Chance 40 %.",
        ]),
    ],
    "W14": [
        _f("W14 – Worum es geht: Neuronen entfernen", [
            "Ausdünnen (Pruning) heißt, unwichtige Neuronen zu entfernen, damit das Netz kleiner wird. Im Idealfall ohne neu zu trainieren.",
            "Üblich: Neuronen mit kleinen Gewichten streichen. Das sagt aber nicht, wie oft ein Neuron wirklich angeregt wird.",
            "Idee: Ein Neuron ist so wichtig wie seine Messwahrscheinlichkeit, das mittlere z² (Quadrat der Vor-Aktivierung) über die Trainingsdaten.",
            "Quanten-Bild: Zustände mit kleiner Aufenthaltswahrscheinlichkeit werden verworfen, wie bei der Kürzung von Tensornetzen.",
        ]),
        _f("W14 – So funktioniert es, zum Mitrechnen", [
            "Vier Neuronen, je drei Beispiele. Neuron 1: (3, −2, 4) gibt als mittleres z² (9+4+16)/3 = 9,67. Neuron 2: (0,5; 0,2; −0,3) gibt 0,13.",
            "Neuron 3: (1, 1, −1) gibt 1,0. Neuron 4: (2, −3, 0) gibt 4,33.",
            "Die zwei kleinsten (Neuron 2 und 3) fallen bei 50 % Ausdünnung weg, ohne Nachtraining.",
            "Kontrollen: Betrag der ausgehenden Gewichte, mittlere Aktivierung |a| und Zufall. Getestet bei 50 % und 75 %.",
            "Daten: MNIST- und Fashion-MLP sowie die FFN eines Byte-Sprachmodells.",
            "Risiko: Mittleres z² und mittleres |a| ordnen die Neuronen vielleicht fast gleich. Vorab-Chance 35 %.",
        ], "z_a1_born_wichtig"),
    ],
    "W15": [
        _f("W15 – Das Problem: die Eingabe ist groß", [
            "Ein Bild von 32×32 hat 1024 Eingangswerte. Die erste Schicht eines Netzes hat dafür besonders viele Gewichte; auch das Training wird teuer.",
            "Viele Pixel sind redundant: Das meiste Wissen steckt in wenigen Mustern.",
            "Idee: Das Bild einmal mit Hadamard in Walsh-Werte umrechnen und nur die k stärksten behalten (k = 32, 64 oder 128).",
            "Die Rangfolge wird einmal vorab aus der mittleren Energie der Trainingsdaten festgelegt. Quanten-Bild: Tomografie mit wenigen, gut gewählten Messungen.",
        ]),
        _f("W15 – So funktioniert es, zum Mitrechnen", [
            "Bild x = (3, 1, 2, 0). Walsh-Werte (nach H durch 2): (3, 2, 1, 0). Die Energie ist 9+4+1+0 = 14.",
            "Behalte k = 2: (3, 2). Das sind 9 + 4 = 13 von 14, also 93 % der Energie.",
            "Zurückrechnen (die Rechnung läuft rückwärts): (2,5; 0,5; 2,5; 0,5). Das ähnelt dem Original (3, 1, 2, 0) grob.",
            "Das Netz sieht nur die k Werte. Die erste Schicht wird k×h statt D×h, das Training billiger.",
        ], "z_a1_walsh_top"),
        _f("W15 – Was dagegen spricht", [
            "Härteste Kontrolle ist PCA (Hauptkomponenten): datenangepasste Projektion, meist besser als eine feste Basis, aber teurer in der Vorverarbeitung.",
            "Weitere Kontrollen: kleinere Pixelbilder gleicher Dimension und eine Zufallsprojektion. Nebenarme: zufällige Walsh-Werte und die volle Eingabe.",
            "Ausgewiesen werden Trainings-FLOPs und Vorverarbeitung je Bild (Walsh: D·log D Additionen).",
            "Risiko: PCA nutzt die Daten genauer. Der Vorteil von Walsh wäre vor allem billige Vorverarbeitung. Vorab-Chance 35 %.",
        ]),
    ],
    "W16": [
        _f("W16 – Das Problem: Matrixprodukte sind teuer", [
            "Eine dichte Matrixmultiplikation mit n Zahlen braucht n² Multiplikationen. Bei n = 1024 sind das über eine Million.",
            "Multiplikationen kosten auf kleiner Hardware viel Energie und Zeit; Additionen sind viel billiger.",
            "Die Hadamard-Mischung geht anders: Die schnelle Walsh-Hadamard-Transformation (FWHT) braucht nur log₂ n Stufen mit je n Additionen oder Subtraktionen.",
            "Quanten-Bild: Hadamard-Gatter auf allen Qubits, eines nach dem anderen. Bei ganzen Zahlen gibt es keine Rundungsfehler.",
        ]),
        _f("W16 – So funktioniert die schnelle Transformation", [
            "Beispiel n = 4, Eingabe (3, 1, 2, 0). Stufe 1: Paare (3, 1) und (2, 0) werden zu Summe und Differenz: (4, 2) und (2, 2).",
            "Stufe 2: Nun die Paare im Abstand 2: (4, 2) wird (6, 2) und (2, 2) wird (4, 0). Ergebnis (6, 4, 2, 0).",
            "Das ist genau dasselbe, was die volle Matrix H ausrechnet (hier ohne Division durch 2).",
            "Zählung: 8 Additionen oder Subtraktionen statt 16 Multiplikationen. Allgemein n·log₂ n gegen n².",
            "Bei n = 1024: etwa 10 240 Additionen gegen 1 048 576 Multiplikationen.",
        ], "z_a1_butterfly"),
        _f("W16 – Was dagegen spricht", [
            "Die Kontrolle ist die dichte Matrixmultiplikation gleicher Größe, gemessen in Zeit und Energie.",
            "Ehrlich: Dichte Matrixprodukte sind auf CPU und GPU extrem gut optimiert. Bei kleinem n kann das dichte Produkt trotz mehr Rechnungen schneller sein.",
            "Der Gewinn zeigt sich eher dort, wo Multiplizieren teuer ist, etwa auf kleinen Chips oder dem Raspberry Pi (siehe W25).",
            "Die Idee hat noch kein Messskript; es gibt keine Zahlen, nur die Zählung der Rechenschritte.",
        ]),
    ],
    "W17": [
        _f("W17 – Worum es geht: eine Aktivierung ohne Schnickschnack", [
            "Nach jeder Schicht braucht ein Netz eine Nichtlinearität (Aktivierung), sonst bleibt es eine einzige Matrix. Üblich: ReLU oder GELU.",
            "z² ist die einfachste Alternative: einfach quadrieren. Die Born-Regel der Quantenphysik liefert ebenfalls ein Quadrat.",
            "In unseren Läufen schlug z² die GELU dreimal knapp (I-047 H3, I-043-1B H2, I-045-v2 H3).",
            "Aber Vorsicht: Bei längerem Training gewinnen dichte Arme wieder (I-045-v3). Der kleine Vorteil kam dort vom knappen Trainingsbudget.",
        ]),
        _f("W17 – So sieht der Unterschied aus", [
            "Beispiel z = −2: ReLU gibt 0, GELU etwa −0,05, z² gibt 4. Das Quadrat macht negative Werte positiv.",
            "z² hat keinen Knick und ist glatt, wächst aber schnell. Darum kommt danach in der Regel eine LayerNorm.",
            "Bei z = 0 ist die Steigung null; kleine Werte lernen langsam.",
            "Der Test: dichte FFN mit Breite d ≥ 1024, mehrere Trainingslängen, z² gegen GELU.",
            "Es zählt nur, ob der kleine Vorsprung im größeren Netz bleibt oder verschwindet.",
        ], "z_a1_aktivierung"),
        _f("W17 – Was dagegen spricht", [
            "Quadrieren ist billiger als GELU (keine Fehlerfunktion), der Gewinn an Rechenzeit ist aber klein.",
            "Härteste Kontrolle: GELU gleicher Größe mit gleichem Trainingsbudget und getunter Lernrate.",
            "Bekannt: „squared ReLU“ aus der Primer-Arbeit (So u. a. 2021). Neu wäre nur die Prüfung im eigenen Aufbau.",
            "Risiko: bei langem Training Gleichstand oder Verlust, wie I-045-v3 zeigt.",
        ]),
    ],
    "W18": [
        _f("W18 – Das Problem: globale Mischung passt schlecht zu Bildern", [
            "Auf CIFAR-Rohpixeln verlor Fastfood deutlich gegen dicht (I-042-r). Eine globale Mischung ignoriert, dass Nachbarpixel zusammengehören.",
            "JPEG löst das lange: Das Bild wird in 8×8-Blöcke zerlegt, jeder Block wird in Frequenzmuster zerlegt (Diskrete Cosinus-Transformation, DCT).",
            "Niedrige Frequenzen (glatte Muster) tragen die meiste Energie, hohe (feine Kanten) wenig.",
            "Idee: statt Hadamard diese lokale DCT als feste Mischung nehmen, danach z². Quanten-Bild: Messung in einer lokalen Frequenzbasis.",
        ]),
        _f("W18 – So funktioniert es", [
            "Das 32×32-Bild wird je Farbkanal in 16 Blöcke zu je 8×8 Pixeln geteilt.",
            "Jeder Block wird mit 64 festen Cosinus-Mustern verglichen. Je Muster entsteht ein Koeffizient: wie stark ist dieses Muster im Block?",
            "Danach z² (Quadrat) auf jedem Koeffizienten, dann der übliche Kopf. Gelernte Mischparameter: null.",
            "Das Bild rechts zeigt links die Blockeinteilung, rechts 16 der 64 Muster (links oben glatt, nach rechts und unten feiner).",
        ], "z_a1_dct"),
        _f("W18 – Was dagegen spricht", [
            "Kontrollen: globales Fastfood und ein dichter Kopf. Daten: CIFAR-Rohpixel.",
            "Die DCT braucht Kosinuswerte, ist also nicht multiplikationsfrei wie Hadamard. Dafür ist sie blockweise billig.",
            "Verwandt mit W08 (Quantenwalk) und W19 (Pyramide): alle drei testen, ob lokale Mischung die Rohpixel rettet.",
            "Die Idee hat noch kein Skript und keine Zahlen.",
        ]),
    ],
    "W19": [
        _f("W19 – Worum es geht: lokal mischen, Stufe für Stufe", [
            "Bei Rohpixeln zählen zuerst Nachbarschaften. Schon der 2×2-Block allein trägt viel (Befund I-036).",
            "Idee: nicht einmal global mischen, sondern viele kleine 2×2-Hadamard-Blöcke lagenweise stapeln, jede Lage gröber als die davor.",
            "Das ist eine Haar-Pyramide (Haar-Wavelet): Die Summen der 2×2-Blöcke werden wieder zu 2×2-Blöcken zusammengefasst.",
            "Quanten-Bild: Schaltkreis aus lokalen Gattern, Lage für Lage.",
        ]),
        _f("W19 – So funktioniert es", [
            "Stufe 1 (8×8-Beispiel): 64 Werte werden zu 16 Summen und 48 Differenzen (Kanten in drei Richtungen).",
            "Stufe 2: Die 16 Summen bilden ein 4×4-Bild und werden wieder in 4 Summen und 12 Differenzen zerlegt.",
            "Stufe 3: 4 Summen werden zu 1 Summe und 3 Differenzen. Insgesamt 48 + 12 + 3 + 1 = 64: Nichts geht verloren.",
            "Danach z² auf den Koeffizienten und der übliche Kopf. Es werden nur etwa 4/3·n Additionen gebraucht.",
        ], "z_a1_pyramide"),
        _f("W19 – Was dagegen spricht", [
            "Kontrolle: globale Mischung (Fastfood). Test auf CIFAR-Rohpixeln.",
            "Verwandt mit W11 (Walsh-Pooling im CNN): Dort ersetzt es das Pooling in einem Netz mit Faltungen, hier steht es allein.",
            "Risiko: Ohne gelernte Faltungen fehlen Muster, die mehrere Blöcke überspannen, etwa gerade Linien über das ganze Bild.",
            "Die Idee hat noch kein Skript und keine Zahlen.",
        ]),
    ],
    "W20": [
        _f("W20 – Worum es geht: ein Sprachmodell als Merkmalsgeber", [
            "LLäMmlein ist ein kleines deutsches Sprachmodell. Es versteht Texte und macht aus jedem Text einen Vektor aus vielen Zahlen.",
            "„Eingefroren“ heißt: Das Modell bleibt unverändert, nur ein kleiner Kopf obendrauf lernt, z. B. das Thema oder die Stimmung des Textes.",
            "Wie bei W01 (dort Bilder) ersetzt unser fester Mischkopf (Fastfood, z², linear) den dichten Kopf.",
        ]),
        _f("W20 – So funktioniert es und was dagegen spricht", [
            "Ablauf: Text, dann das eingefrorene Sprachmodell, dann Textvektor, dann Fastfood und z², dann Klasse (siehe Bild).",
            "Nur der Kopf wird trainiert. Beispiele und Parameter werden gezählt.",
            "Kontrollen: dichter Kopf gleicher Parameterzahl und ein linearer Kopf.",
            "Ehrlich: Bei wenigen Klassen ist ein linearer Kopf schon winzig. Ein Vorteil entsteht nur, wenn der dichte Kopf eine breite Zwischenschicht braucht.",
            "Die Idee hat noch kein Skript und keine Zahlen; der Datensatz ist noch festzulegen.",
        ], "z_a1_textkopf"),
    ],
    "W21": [
        _f("W21 – Worum es geht: von einem Lehrer lernen", [
            "Ein kleines Modell lernt aus einem harten Etikett („Katze“) wenig: Es sagt nur, was richtig ist, nicht wie ähnlich andere Klassen sind.",
            "Destillation (Hinton u. a. 2015): Ein großer Lehrer gibt weiche Wahrscheinlichkeiten vor, z. B. 70 % Katze, 25 % Luchs, 5 % Hund.",
            "Darin steckt mehr Wissen je Bild, nämlich welche Klassen sich ähneln.",
            "Idee: Der kleine Strukturkopf wird der Schüler. Quanten-Bild: Der Lehrer gibt die Messwerte vor.",
        ]),
        _f("W21 – So funktioniert es", [
            "Der Lehrer (großer dichter Kopf) liefert zu jedem Bild eine Verteilung über alle Klassen.",
            "Der Schüler (kleiner Strukturkopf) soll diese Verteilung nachbilden. Gemessen wird der Abstand (KL-Divergenz); oft kommt das harte Etikett mit kleinem Gewicht dazu.",
            "Im Bild: links nur „Katze“, rechts die weiche Ausgabe des Lehrers mit dem Luchs als Nachbarn.",
            "Im Betrieb bleibt nur der kleine Schüler. Der Lehrer wird nur zum Trainieren gebraucht.",
        ], "z_a1_weich"),
        _f("W21 – Was dagegen spricht", [
            "Vorgesehene Kontrolle: gleich großer Strukturkopf ohne Lehrer.",
            "Fairer wäre zusätzlich ein gleich kleiner dichter Schüler mit demselben Lehrer: Destillation hilft auch dichten Modellen.",
            "Risiko: Der Lehrer hilft jedem Schüler ähnlich viel, dann bleibt kein besonderer Vorteil der Struktur.",
            "Erfahrung aus einem Vorversuch zur Destillation in einen 2-Bit-Schüler (Erkundung Z1): Das Hauptrisiko war genau dieses Gleichziehen.",
            "Die Idee hat noch kein Skript und keine Zahlen.",
        ]),
    ],
    "W22": [
        _f("W22 – Das Problem: die Reihenfolge der Eingaben ist willkürlich", [
            "Die Hadamard-Mischung koppelt zuerst Eingaben mit nahen Nummern, später die weiter entfernten. Die Nummerierung entscheidet, wer zuerst gemischt wird.",
            "Bei einem Bild in Zeilenreihenfolge liegen horizontale Nachbarn nahe, vertikale Nachbarn weit auseinander.",
            "Eine gute Reihenfolge stellt zusammengehörige Eingaben nebeneinander.",
            "Quanten-Bild: Die Anordnung der Qubits bestimmt, welche Qubits ein Gatter zuerst verbindet.",
        ]),
        _f("W22 – So funktioniert es", [
            "Eine Permutationsmatrix P ordnet die Eingaben um: genau eine 1 je Zeile und Spalte. Sie wird vor die feste Mischung gesetzt.",
            "Lernen geht nur mit weichen Werten. Sinkhorn: Abwechselnd Zeilen und Spalten auf Summe 1 bringen (bis beide stimmen).",
            "Das Ergebnis ist eine „weiche“ Permutation; am Ende wird sie hart gemacht (jede Zeile bekommt genau eine 1).",
            "Im Bild: Start mit beliebigen positiven Werten, Sinkhorn-Normierung, harte Permutation. Das Beispiel (4×4) ist nur zur Anschauung gerechnet.",
        ], "z_a1_sinkhorn"),
        _f("W22 – Was dagegen spricht", [
            "Kontrollen: feste Reihenfolge und zufällige Reihenfolge.",
            "Nach dem Härten kostet die Reihenfolge nur n Zahlen, keine Rechnung.",
            "Risiko 1: Das Optimieren über Permutationen ist schwierig und kann in schlechten Lösungen hängen bleiben.",
            "Risiko 2: Zwei Fastfood-Lagen mischen ohnehin schon alles; die Reihenfolge könnte egal sein.",
            "Die Idee hat noch kein Skript und keine Zahlen.",
        ]),
    ],
    "W23": [
        _f("W23 – Das Problem: 1-Bit-Werte kann man schlecht lernen", [
            "W04 benutzt feste Diagonalen aus +1 und −1. Mit gelernten Vorzeichen könnte die Schicht besser werden und bliebe ohne Multiplikation.",
            "Aber: Ein Vorzeichen kennt nur zwei Zustände. Es gibt keinen kleinen Schritt, also keine Steigung, nach der der Lernalgorithmus fragt.",
            "Lösung aus der Praxis: der Straight-Through-Schätzer (Bengio u. a. 2013).",
            "Quanten-Bild: Clifford-Vorzeichen (Pauli-Z-Gatter), die nur das Vorzeichen einer Amplitude umkehren.",
        ]),
        _f("W23 – So funktioniert es, zum Mitrechnen", [
            "Jeder Diagonaleintrag hat einen verborgenen Wert a (nur im Training). Vorwärts zählt nur sign(a), also +1 oder −1.",
            "Rückwärts tut man so, als wäre sign die Identität: Die Steigung wird einfach durchgereicht.",
            "Beispiel: a = 0,3 gibt +1. Ein Lernschritt von −0,5 macht a = −0,2, das Vorzeichen kippt auf −1.",
            "Nach dem Training wird nur das Vorzeichen gespeichert: 1 Bit je Eintrag, keine Multiplikation.",
        ], "z_a1_ste"),
        _f("W23 – Was dagegen spricht", [
            "Kontrollen: feste ±1 (W04) und Diagonalen in voller Genauigkeit.",
            "Test: gelernte Bits gegen feste Bits und gegen fp32, jeweils mit Parametern und Multiplikationen ausgewiesen.",
            "Risiko: Vorzeichen flackern bei Rauschen; das Training kann unruhig sein.",
            "Mit Zufallsvorzeichen ist eine Schicht oft schon gut; der Nutzen des Lernens muss sich zeigen. Die Idee hat noch kein Skript und keine Zahlen.",
        ]),
    ],
}
