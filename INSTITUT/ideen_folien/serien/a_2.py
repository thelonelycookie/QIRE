"""Ausführliche Erklärfolien Gruppe 2: W24-W26, I-052/053/054/058, X01/X02, E3, K01-K13.
Zahlenbeispiele sind Rechenbeispiele zum Nachvollziehen, keine Messwerte. Befundzahlen nur mit Lauf-ID."""

AUSFUEHRLICH = {
    # ------------------------------------------------------------------ W24
    "W24": [
        dict(titel="Das Problem: Struktur von Anfang an ist hart", bild=None, punkte=[
            "Eine dichte Schicht (jede Eingabe mit jeder Ausgabe verbunden) hat n² Zahlen. Eine Strukturschicht (Hadamard + Diagonalen) hat nur etwa n.",
            "Weniger Zahlen heißt weniger Speicher und weniger Rechenschritte, aber das Netz hat weniger Freiheit beim Lernen.",
            "Fängt das Training sofort mit der engen Struktur an, kann es früh in einer schlechten Lösung hängen bleiben.",
            "Dichte Schichten lernen am Anfang oft leichter. Frage: Kann man von dort sanft zur Struktur hinüberwechseln?",
        ]),
        dict(titel="So funktioniert es: ein Regler λ", bild="z_a2_w24_regler", punkte=[
            "Die Schicht ist eine Mischung: W = (1 − λ) · dicht + λ · Struktur. Beide Teile werden anfangs gelernt.",
            "Der Regler λ steht zuerst auf 0 (ganz dicht) und wird im Lauf des Trainings langsam auf 1 (nur Struktur) gedreht.",
            "Am Ende bleibt allein die feste Struktur übrig: Das fertige Netz braucht den dichten Teil nicht mehr.",
            "Physikalisches Vorbild: adiabatischer Übergang. Ein System wird so langsam verändert, dass es im günstigen Zustand bleibt.",
        ]),
        dict(titel="Schritt für Schritt: Beispiel zum Mitdenken", bild="z_a2_w24_formel", punkte=[
            "Schritt 1: Training mit λ = 0. Das Netz lernt wie ein normales dichtes Netz.",
            "Schritt 2: λ wächst z. B. von 0 auf 1 über die mittleren Trainingsschritte. Der Strukturteil übernimmt immer mehr Arbeit.",
            "Schritt 3: Bei λ = 1 ist der dichte Teil abgeschaltet. Der Rest des Trainings feilt nur an der Struktur.",
            "Wichtig: Der Zeitplan (wann, wie schnell) ist selbst eine Stellschraube und muss fair getunt werden.",
        ]),
        dict(titel="Warum es helfen könnte, und was dagegen spricht", bild=None, punkte=[
            "Hoffnung: Das Netz findet im dichten Raum einen guten Bereich und wird dann sanft in die Struktur gezogen.",
            "Stärkste Kontrolle laut Idee: Struktur von Anfang an (gleiche Endgröße). Nur wenn der Übergang diese schlägt, zählt er.",
            "Kosten: Während des Übergangs wird dichter gerechnet. Die Trainings-FLOPs sinken also nicht, nur das fertige Netz wird klein.",
            "Status: Idee ohne Messung. Es gibt noch kein Skript und keinen Befund; jede Zahl dazu wäre erfunden.",
        ]),
    ],
    # ------------------------------------------------------------------ W25
    "W25": [
        dict(titel="Das Problem: Rechenschritte sind nicht Energie", bild="z_a2_w25_zugriff", punkte=[
            "FLOPs (Rechenschritte) zu zählen ist bequem, aber ein Handy-Akku zählt Joule (Energie), nicht Schritte.",
            "Auf echter Hardware kostet das Holen von Zahlen aus dem Speicher oft weit mehr Energie als das Rechnen selbst.",
            "QIRE nutzt nur Plus und Minus (Hadamard) und wenige Zahlen. Ob das auf einem echten Gerät Energie spart, ist offen.",
            "Darum soll gemessen statt geschätzt werden: auf einem Raspberry Pi (kleiner Computer, wie in Geräten am Rand).",
        ]),
        dict(titel="So funktioniert es: Energie am Gerät messen", bild="z_a2_w25_ablauf", punkte=[
            "Das Netz läuft mit Integer-Hadamard: Ganzzahlen statt Kommazahlen, die schnelle Hadamard-Transformation nur mit Plus und Minus.",
            "Ein USB-Messgerät steckt zwischen Netzteil und Pi und liest die Leistung in mW (Milliwatt).",
            "Erst Leerlauf messen, dann das Netz viele Bilder rechnen lassen. Energie = Leistung × Zeit.",
            "Gemeldet wird die Energie je Vorhersage: (Leistung − Leerlauf) × Zeit ÷ Anzahl Bilder, in Joule.",
        ]),
        dict(titel="Was das Messgerät sieht", bild="z_a2_w25_leistung", punkte=[
            "Die Leistungskurve steigt, solange das Netz rechnet. Die Fläche über dem Leerlauf ist die Energie in Joule.",
            "Ein schnelleres Netz hat eine schmalere Fläche, ein sparsameres eine niedrigere. Beides zählt.",
            "Verglichen wird mit einem dichten Netz gleicher Genauigkeit, damit der Vorteil nicht aus schlechterer Qualität kommt.",
        ]),
        dict(titel="Warum es sparen könnte, und was dagegen spricht", bild=None, punkte=[
            "Hoffnung: Weniger Zahlen laden und nur addieren spart Joule, nicht nur Schritte.",
            "Gegen: Kleine dichte Netze passen in den schnellen Zwischenspeicher. Dann ist die dichte Rechnung billiger als gedacht.",
            "Gegen: Gut optimierte Bibliotheken für dichte Matrizen sind schwer zu schlagen; eigener Hadamard-Code muss gleich gut optimiert sein.",
            "Fairness: gleiche Genauigkeit, gleiche Taktfrequenz, gleiche Messdauer, mehrere Wiederholungen.",
            "Status: Idee, von Malte am 09.12. als Favorit markiert. Noch keine Messung.",
        ]),
    ],
    # ------------------------------------------------------------------ W26
    "W26": [
        dict(titel="Das Problem: Eine Mischung ist Zufall", bild=None, punkte=[
            "QIRE mischt die Eingabe mit festen Zufallsvorzeichen und Hadamard. Eine andere Wahl der Vorzeichen ergibt eine andere Mischung.",
            "Die eine zufällig gezogene Mischung kann besser oder schlechter zum Problem passen. Man weiß es vorher nicht.",
            "Gelernt wird nur ein kleiner Kopf (die letzte Auswertungsschicht). Er sieht nur, was die feste Mischung ihm zeigt.",
            "Frage: Hilft es, dasselbe Bild durch mehrere Mischungen zu schicken und die Antworten zu mitteln?",
        ]),
        dict(titel="So funktioniert es: Ensemble aus Basen", bild="z_a2_w26_ens", punkte=[
            "Mehrere feste Mischungen, jede mit eigenen Vorzeichen aus einem eigenen Seed. Sie kosten 0 gelernte Parameter.",
            "Hinter jeder Mischung sitzt ein kleiner gelernter Kopf. Alle Köpfe sehen dasselbe Bild in anderer Basis.",
            "Am Ende werden die Ausgaben gemittelt, wie bei einer Abstimmung mehrerer Gutachter.",
            "Quanten-Bild: Dieselbe Größe wird in mehreren Messbasen gemessen. Jede Basis zeigt eine andere Seite des Zustands.",
        ]),
        dict(titel="Der faire Vergleich: gleiche Parameterzahl", bild="z_a2_w26_vergleich", punkte=[
            "Rechenbeispiel: 4 Köpfe zu je 1000 gelernten Parametern gegen 1 Kopf mit 4000. Beide haben 4000 gelernte Zahlen.",
            "Nur dann ist der Vergleich fair: Das Ensemble darf nicht mehr gelernte Parameter haben als der Einzelkopf.",
            "Bekannt: Mitteln mehrerer Modelle (Ensembles) und Zufallsmerkmale (Rahimi und Recht 2007) sind etablierte Ideen.",
            "Risiko: Die Mischungen sind zu ähnlich, dann bringt das Mitteln wenig. Das Ensemble kostet außerdem mehrfach Rechenzeit.",
            "Status: Idee, ohne Skript und ohne Messung.",
        ]),
    ],
    # ------------------------------------------------------------------ I-052
    "I-052": [
        dict(titel="Das Problem: Ein Ausreißer verdirbt die Rundung", bild=None, punkte=[
            "Sprachmodelle haben viele Millionen Zahlen. Auf 2 Bit gerundet passen sie in einen Bruchteil des Speichers.",
            "Beim Runden (Quantisieren) gibt es nur wenige Stufen. Ein einzelner sehr großer Wert streckt die Stufen und die kleinen Werte gehen verloren.",
            "Hadamard-Drehung verteilt die Größe eines Ausreißers auf alle Einträge. Danach sind die Werte etwa gleich groß.",
            "Hinweis zur Zuordnung: Der Vorregistrierungs-Entwurf I-052 dreht die Gewichte des Modells; die Cache-Variante ist K05.",
        ]),
        dict(titel="So funktioniert es: Drehen vor dem Runden", bild="z_a2_i052_ablauf", punkte=[
            "Jede Gewichtsmatrix W wird mit einer festen Hadamard-Drehung mit zufälligen Vorzeichen (H·D) gedreht, dann gerundet und abgelegt.",
            "Beim Rechnen wird zurückgedreht. Das geht mit der schnellen Hadamard-Transformation, nur mit Plus und Minus.",
            "Die Vorzeichen kommen aus einem Seed und kosten fast keinen Speicher (1 Bit je Zeile oder Spalte).",
            "Vorbild aus der Quantenphysik: Hadamard-Gatter drehen den Zustand in eine andere Basis, bevor gemessen wird.",
            "Bekannt: QuIP (Chee u. a. 2023), QuIP# (Tseng 2024) und QuaRot (Ashkboos u. a. 2024). Hier ist es eine Nachmessung.",
        ]),
        dict(titel="Zahlenbeispiel mit vier Werten", bild="z_a2_i052_ausreisser", punkte=[
            "Vektor (0, 0, 0, 8): ein großer Wert, drei kleine. Die Stufen müssten bis 8 reichen und sind dadurch grob.",
            "Hadamard mit vier Einträgen (Zeilen ± 1, geteilt durch 2) macht daraus (4, −4, −4, 4).",
            "Jetzt sind alle Beträge 4. Die Stufen passen, und beim Zurückdrehen entsteht daraus wieder (0, 0, 0, 8).",
            "Die Drehung verliert nichts, denn sie ist umkehrbar. Nur das Runden danach ist verlustbehaftet.",
        ]),
        dict(titel="Was gespart wird, was dagegen spricht", bild="z_a2_i052_bits", punkte=[
            "Ersparnis: von 16 Bit je Gewicht auf etwa 2 Bit in den Linearschichten, also bis zum Faktor 8 dort.",
            "Der Rauchtest (nur Tuning-Seed 3290, kein Befund) zeigt: Einbettung und Ausgabeschicht bleiben fp16 und belegen den Großteil der Bytes.",
            "Im Rauchtest brachen bei 2 Bit alle Arme zusammen; bei 3 und 4 Bit war GPTQ ohne Drehung vorn. Einzelwerte, keine Aussage.",
            "Stärkste Kontrolle: GPTQ ohne Drehung, dichte Zufallsdrehung und ein kleineres 4-Bit-Modell (I-051: bei 2 bpw ab T = 4000 vorn).",
        ]),
    ],
    # ------------------------------------------------------------------ I-053
    "I-053": [
        dict(titel="Worum es geht: Stimmt der Befund auch woanders?", bild="z_a2_i053_plan", punkte=[
            "Ein Befund auf einem Datensatz kann Zufall oder Eigenheit sein. Wissenschaft verlangt Wiederholung (Replikation).",
            "Der Strukturkopf (Fastfood-Kopf statt dichter Kopf) war bisher nur auf CIFAR-10 besser bei gleichem Parameterbudget.",
            "I-053 wiederholt das auf CIFAR-100 (100 Klassen) und SVHN (Hausnummern) und mit 96 statt 48 Epochen.",
            "Vorregistriert heißt: Vergleiche, Seeds und Urteil stehen fest, bevor eine Zahl gemessen wird.",
        ]),
        dict(titel="Der bisherige Befund aus I-044-v4", bild="z_a2_i053_v4", punkte=[
            "Ks = Strukturkopf, Klin = dichter Kopf gleicher Parameterzahl, gemessen als Genauigkeitsunterschied in Prozentpunkten (pp).",
            "I-044-v4 (CIFAR-10, 10 Seeds): Bei 4 Epochen verliert Ks (−2,25 pp), ab 12 Epochen liegt Ks vorn (+0,98, +0,81, +0,96 pp).",
            "Ks gegen den kleinen dichten Kopf Kklein: +0,59 pp. Der Vorsprung wächst mit längerem Training (+3,20 pp gegenüber 4 Epochen).",
            "Vorbehalt: Alle Arme wählten 48 Epochen, das Ende des Gitters. Ob der Abstand weiter hält, ist offen.",
        ]),
        dict(titel="Warum die Replikation zählt", bild=None, punkte=[
            "Wird repliziert, darf die Arbeit „besser bei gleichem Budget“ schreiben, nicht nur „gleichwertig, aber kleiner“.",
            "Fällt sie durch, gilt der Befund nur für CIFAR-10 und Fashion und wird entsprechend eng formuliert.",
            "Lauf nur auf Maltes Freigabe: Der Lauf wird auf Raven gerechnet, mit grob 160 bis 170 Kernstunden. Ergebnis: noch offen.",
            "Wirkung klassisch (I-038): gemeint ist ein quanten-inspirierter Vorteil, kein Quantenvorteil.",
        ]),
    ],
    # ------------------------------------------------------------------ I-054
    "I-054": [
        dict(titel="Das Problem: Große Matrizen sind teuer", bild=None, punkte=[
            "Ein Sprachmodell besteht zum Großteil aus riesigen Gewichtsmatrizen. Jede hat n × m Zahlen.",
            "Man möchte ein Modell auf halbe Größe bringen und trotzdem möglichst wenig Qualität verlieren.",
            "Übliche Wege: kleinerer Rang (Niedrigrang), Runden auf wenige Bit oder Weglassen. Hier ein Weg aus der Vielteilchen-Physik.",
        ]),
        dict(titel="So funktioniert es: Matrix als Kette", bild="z_a2_i054_kette", punkte=[
            "MPO heißt Matrixproduktoperator. Eine große Matrix wird als Kette kleiner Tensoren (Zahlenwürfel) geschrieben.",
            "Die Eingabe- und Ausgabedimension werden in Faktoren zerlegt, z. B. 1024 = 32 × 32. Jeder Faktor bekommt einen kleinen Würfel.",
            "Die Würfel sind über eine Verbindungsdicke χ (Bonddimension) gekoppelt. Größeres χ heißt genauer, aber mehr Zahlen.",
            "Vorbild: Quanten-Vielteilchenzustände sind oft mit solchen Ketten gut beschreibbar, weil weit entfernte Teilchen nur schwach verbunden sind.",
            "Bekannt: Matrixproduktoperatoren für neuronale Netze (Gao u. a. 2020), Tensor-Train (Oseledets 2011).",
        ]),
        dict(titel="Zahlenbeispiel zum Mitrechnen", bild="z_a2_i054_zahl", punkte=[
            "Dichte Matrix 1024 × 1024 hat 1 048 576 Zahlen.",
            "Zerlege 1024 = 32 × 32 für Eingang und Ausgang. Zwei Würfel mit je 32 · 32 · χ Zahlen, mit χ = 8: 8192 je Würfel, zusammen 16 384.",
            "Das ist etwa 1/64 der dichten Zahl. Rechenbeispiel, keine Messung.",
            "Je kleiner χ, desto weniger Zahlen, aber desto gröber die Näherung der ursprünglichen Matrix.",
        ]),
        dict(titel="Was dagegen spricht und wie es geprüft wird", bild=None, punkte=[
            "Test: MPO gegen Niedrigrang und gegen eine dichte Schicht gleicher Parameterzahl, nach kurzer Nachheilung.",
            "Ehrlich: Ein Tensor-Train in der FFN verlor im Byte-LM gegen die Kontrollen (I-047, H1 und H2 nicht bestätigt).",
            "Darum nur im Flaggschiff-Plan als Baustein; Tor 1: halbe Größe mit höchstens 10 % Perplexitätsverlust nach Heilung auf einem Tuning-Seed.",
            "Wirkung klassisch (I-038). Status: Plan im Flaggschiff-Vorhaben, noch kein Messergebnis.",
        ]),
    ],
    # ------------------------------------------------------------------ I-058
    "I-058": [
        dict(titel="Das Problem: Aufmerksamkeit braucht Softmax", bild=None, punkte=[
            "Aufmerksamkeit (Attention) bewertet, welche früheren Wörter für das aktuelle wichtig sind. Jedes Paar bekommt einen Wert s.",
            "Softmax macht daraus Gewichte: e^s geteilt durch die Summe aller e^s. Die Exponentialfunktion ist teuer und empfindlich.",
            "Die Gewichte müssen positiv sein und sich zu 1 addieren, wie Wahrscheinlichkeiten.",
        ]),
        dict(titel="So funktioniert es: Quadrat statt Exponent", bild="z_a2_i058_ablauf", punkte=[
            "Born-Regel der Quantenphysik: Die Wahrscheinlichkeit ist das Quadrat der Amplitude, geteilt durch die Summe aller Quadrate.",
            "Born-Aufmerksamkeit nimmt p = s² / Σ s² statt e^s / Σ e^s. Das ist nur multiplizieren, kein exp.",
            "Quadrate sind immer positiv, das Vorzeichen des Werts fällt dabei weg. Das kann Information kosten.",
            "Im Flaggschiff-Plan zusätzlich mit Fastfood-Zufallsmerkmalen, damit der Aufwand linear in der Textlänge wächst (O(N)).",
        ]),
        dict(titel="Zahlenbeispiel zum Mitrechnen", bild="z_a2_i058_vergleich", punkte=[
            "Drei Werte s = 2, 1, 0. Softmax: e² = 7,39, e¹ = 2,72, e⁰ = 1, Summe 11,11, Gewichte 0,67 / 0,24 / 0,09.",
            "Born: 4, 1, 0, Summe 5, Gewichte 0,80 / 0,20 / 0,00. Der Gewinner wird deutlicher, der Letzte bekommt gar nichts.",
            "Born-Aufmerksamkeit ist also spitzer und kann Wörter völlig ausblenden. Gut oder schlecht je nach Aufgabe.",
        ]),
        dict(titel="Warum es sparen könnte, und was dagegen spricht", bild=None, punkte=[
            "Hoffnung: billigere Auswertung ohne Exponentialfunktion und passend zum QIRE-Prinzip z².",
            "Bekannt: Quadrierte ReLU-Aufmerksamkeit (Hua u. a. 2022, FLASH) und viele Softmax-Ersatzfunktionen.",
            "Kontrolle: Softmax-Attention im Byte-Sprachmodell, gemessen in bpc (Bit je Zeichen) und Zeit. Verwandt mit W03 (Born-Softmax).",
            "Risiko: Mit Softmax ist die Aufmerksamkeit lange erprobt; ein Ersatz muss mindestens gleich gut und schneller sein.",
            "Status: Kleinversuch im Flaggschiff-Plan, nur nach Tor 2. Kein Ergebnis.",
        ]),
    ],
    # ------------------------------------------------------------------ X01
    "X01": [
        dict(titel="Die Idee: nur die Phase nutzen", bild="z_a2_x01_zeiger", punkte=[
            "In der Quantenphysik hat ein Zustand eine Länge (Betrag) und eine Drehrichtung (Phase, ein Winkel).",
            "Die Idee: Gewichte nur als Winkel speichern und Eingaben nur drehen. Statt einer Zahl pro Gewicht genügt ein Winkel.",
            "Das wäre kompakt: Ein Winkel braucht wenige Bit und die Drehung braucht keine echte Multiplikation mit Beträgen.",
            "Gestrichen heißt: Die Idee wurde geprüft und hat nicht überzeugt.",
        ]),
        dict(titel="Warum es gestrichen wurde", bild="z_a2_x01_vergleich", punkte=[
            "Kontrolle r3 (Erkundung, Tuning-Seeds): reell mit z² 95,83 % gegen Nur-Phase 95,44 % bei gleichen FLOPs.",
            "Zufällige Phasen schnitten wie gelernte Phasen ab. Der Vorteil der Phasen kam vom Quadrieren, nicht von der Phase.",
            "Merksatz aus dem Institut: Billige, harte Kontrollen zuerst; sie entlarvten den Effekt schnell.",
            "Übrig bleibt höchstens eine Speicheraussage (Winkel statt Zahl), aber kein eigener Test.",
            "Hinweis: Erkundung, kein vorregistrierter Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ X02
    "X02": [
        dict(titel="Die Idee: QIRE und LoRA zusammen", bild="z_a2_x02_lora", punkte=[
            "Feinabstimmung (Fine-Tuning) passt ein großes Modell an eine Aufgabe an, ohne alle Gewichte zu ändern.",
            "LoRA (Hu u. a. 2021) addiert zum Gewicht W ein Produkt B·A mit kleinem Rang r. Gelernt werden nur B und A, also etwa 2·d·r Zahlen.",
            "Ein QIRE-Adapter macht dasselbe mit fester Hadamard-Mischung und gelernten Diagonalen, noch weniger Parameter.",
            "Frage: Ergänzen sich beide, wenn man sie gleichzeitig benutzt?",
        ]),
        dict(titel="Warum es gestrichen wurde", bild="z_a2_x02_zwei", punkte=[
            "Beide Adapter füllen dieselbe Lücke: Sie ändern W an derselben Stelle. Bildlich zwei Pflaster auf einer Wunde.",
            "Ergebnis T-005: „QIRE+LoRA ergänzt nicht“. Die Kombination war nicht besser als LoRA allein.",
            "Weitere Hinweise: Fastfood-Adapter ≥ LoRA gleicher Parameter wurde in I-043-1B verworfen (−0,0022 nats).",
            "In T-006 erreichte der QIRE-Adapter (qire_L40) LoRA mit Rang 1 nicht (0 von 8 Seeds).",
            "Übrig: QIRE-Adapter nur als Speicher-Argument (wenig Parameter je Gewinn), nicht als Genauigkeitsgewinn.",
        ]),
    ],
    # ------------------------------------------------------------------ E3
    "E3": [
        dict(titel="Das Problem: Plötzliches Runden schadet", bild="z_a2_e3_stufen", punkte=[
            "Auf 2 Bit gerundet hat ein Gewicht nur 4 erlaubte Werte (Stufen). Das spart Speicher.",
            "Rundet man ein fertig trainiertes Netz erst am Ende, springen alle Gewichte auf einmal und das Netz verliert Genauigkeit.",
            "Alternative: Das Netz lernt schon beim Training, mit Rundung zu leben (Quantization-Aware Training).",
            "Frage hier: Wie macht man den Übergang von „frei“ zu „gerastet“ sanft?",
        ]),
        dict(titel="So funktioniert es: Abkühlen", bild="z_a2_e3_zeitplan", punkte=[
            "Vorbild: Abkühlen eines Systems in den Grundzustand. Bei hoher Temperatur ist es frei, bei niedriger rastet es ein.",
            "Härte-Regler: Anfangs rechnet das Netz mit echten Werten, im Lauf wird der Anteil gerundeter Werte langsam erhöht.",
            "Am Ende gilt reine 2-Bit-Rundung. Das Netz hatte Zeit, sich darauf einzustellen.",
            "Bekannt: Soft-to-Hard-Quantisierung (Agustsson u. a. 2017) und Simulated Annealing (Kirkpatrick u. a. 1983).",
        ]),
        dict(titel="Zahlenbeispiel zum Mitrechnen", bild="z_a2_e3_beispiel", punkte=[
            "Gewicht w = 0,4 mit erlaubten Stufen −1, 0, 1. Nächste Stufe ist 0.",
            "Mischung mit Härte h: Wert = (1 − h) · 0,4 + h · 0. Bei h = 0,5 ist das 0,2; bei h = 1 ist es 0.",
            "Der Sprung von 0,4 auf 0 wird in kleine Schritte zerlegt, und das restliche Netz passt sich dazwischen an.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Stärkste Kontrollen: linearer Härteplan und einfach Runden am Ende. Der weiche Plan muss beide schlagen.",
            "Aus I-051: Bei 2 Bit gewinnt oft schon ein kleineres 4-Bit-Modell. Auch dieser Arm bleibt Kontrolle bei gleichen Bytes.",
            "Mehr Trainingsaufwand und mehr Stellschrauben (Plan, Lernrate). Alles muss fair getunt sein.",
            "Vorab-Chance laut Planung: 30 %. Status: Idee in Welle 2, noch ohne Messung.",
        ]),
    ],
    # ------------------------------------------------------------------ K01
    "K01": [
        dict(titel="Das Problem: Jede Lage hat eigene Matrizen", bild=None, punkte=[
            "Ein Sprachmodell besteht aus mehreren Lagen (Blöcken). Jede Lage hat eigene Gewichtsmatrizen, z. B. in der FFN (Rechenschicht).",
            "Bei 4 Lagen sind das 4 Matrixpaare, und sie machen den größten Teil der Bytes aus.",
            "Naheliegend: Alle Lagen teilen eine Matrix. Das spart viel Speicher, aber dann können die Lagen nichts Verschiedenes mehr.",
            "Frage: Kann man dieselbe Matrix pro Lage anders „lesen“, ohne weitere Parameter?",
        ]),
        dict(titel="So funktioniert es: Schlüssel aus Vorzeichen", bild="z_a2_k01_teilen", punkte=[
            "Eine Matrix W wird von allen Lagen geteilt. Jede Lage hat einen eigenen Schlüssel aus Vorzeichen (+1 oder −1).",
            "Der Schlüssel dreht Vorzeichen am Eingang, in der Mitte und am Ausgang. Zusätzlich kann eine Hadamard-Drehung mitwirken.",
            "Die Schlüssel kommen aus dem Seed und kosten 0 Bytes (gespeichert nur etwa (2d + f)/8 Bytes je Lage).",
            "Quanten-Bild: Ein Zustand, der je nach Messung andere Ergebnisse zeigt (viele Schlüssel in einem Zustand).",
        ]),
        dict(titel="Zahlenbeispiel zum Mitrechnen", bild="z_a2_k01_zahlen", punkte=[
            "W = [[1, 2], [3, 4]]. Schlüssel: Eingang (+, −), Ausgang (−, +).",
            "Eintrag (i, j) wird mit s_aus,i · s_ein,j multipliziert. Zeile 1 mit −, Spalte 2 mit −.",
            "Ergebnis: [[−1, 2], [3, −4]]. Dieselben Zahlen, andere Vorzeichen, also eine andere Matrix ohne neue Parameter.",
            "Die Matrix wird dadurch nicht mehr, nur anders „gelesen“.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Kontrollen: Teilen ohne Schlüssel (nur die Teilung) und ein kleines dichtes Modell mit gleichen Bytes.",
            "Bekannt: Geteilte Lagen (ALBERT, Lan u. a. 2020). Neu wäre nur, ob die Vorzeichen-Schlüssel etwas dazu beitragen.",
            "Vorzeichen allein ändern die Matrix nur begrenzt. Es kann sein, dass der Schlüssel nichts bringt.",
            "Je Lage wird gleich viel gerechnet; gespart werden Bytes, nicht FLOPs. Status: Erkundung geplant, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K02
    "K02": [
        dict(titel="Das Problem: Für jede Aufgabe ein Modell", bild="z_a2_k02_bytes", punkte=[
            "Ein Gerät soll mehrere Aufgaben können, z. B. Ziffern erkennen, Kleidung erkennen und andere Muster.",
            "Üblich: je Aufgabe ein eigenes Modell. Drei Aufgaben kosten dreimal die Bytes.",
            "Geteilt wird ein Gewichtssatz, den alle Aufgaben benutzen. Dann stören sich die Aufgaben leicht gegenseitig.",
            "Frage: Reichen Vorzeichen-Schlüssel, damit ein Gewichtssatz mehrere Aufgaben getrennt bedient?",
        ]),
        dict(titel="So funktioniert es: Schlüssel wählt die Aufgabe", bild="z_a2_k02_aufgaben", punkte=[
            "Ein Gewichtssatz W. Je Aufgabe ein fester Vorzeichen-Schlüssel (aus dem Seed, 0 Bytes), der W an Ein- und Ausgang umdreht.",
            "Wählt man Schlüssel 1, verhält sich das Modell wie für Aufgabe 1; mit Schlüssel 2 wie für Aufgabe 2.",
            "Trainiert wird alles zusammen: In jedem Schritt laufen die drei Aufgaben, die Verluste werden addiert.",
            "Beispielaufgaben der Erkundung: MNIST (Ziffern), Fashion-MNIST und MNIST mit fester Pixelvertauschung.",
            "Quanten-Bild: Superposition, mehrere Zustände in einem Träger, ausgelesen durch die passende Messung.",
        ]),
        dict(titel="Was gezählt wird und was dagegen spricht", bild=None, punkte=[
            "Kontrollen: Teilen nur mit aufgabenspezifischem Bias (ohne Schlüssel) und drei getrennte Modelle bei gleichen Bytes.",
            "Gelesen wird zuerst: Schlüssel gegen kein Schlüssel, danach geteilt gegen getrennt bei gleichen Bytes.",
            "Bekannt: Superposition vieler Modelle in einem (Cheung u. a. 2019). Neuheit ist nicht nötig, wichtig ist der faire Vergleich.",
            "Risiko: Die Aufgaben konkurrieren um dieselben Gewichte und Vorzeichen sind ein schwacher Trenner.",
            "Status: Erkundung, noch kein Befund; es gibt keine Zahl.",
        ]),
    ],
    # ------------------------------------------------------------------ K03
    "K03": [
        dict(titel="Das Problem: Ein Codebuch kostet selbst Speicher", bild=None, punkte=[
            "Vektorquantisierung ersetzt eine Gruppe von Gewichten (z. B. 8 Stück) durch das nächste Wort aus einem Codebuch.",
            "Gespeichert wird nur die Nummer des Worts. Bei 65 536 Wörtern sind das 16 Bit je Gruppe, also 2 Bit je Gewicht.",
            "Das Codebuch selbst muss aber auch irgendwo liegen, und bei vielen Wörtern ist es nicht klein.",
            "Frage: Kann man das Codebuch aus einer Formel oder einer Zahl erzeugen, sodass es 0 Bytes kostet?",
        ]),
        dict(titel="So funktioniert es: Wort suchen", bild="z_a2_k03_block", punkte=[
            "Das trainierte Netz wird ohne Nachtraining gespeichert. Erst dreht eine Hadamard-Drehung die Gewichte.",
            "Je Block aus 8 Gewichten wird das nächste Codewort gesucht. Gespeichert wird nur dessen 16-Bit-Nummer.",
            "Das Codebuch wird beim Laden aus einem Seed oder einer Gitter-Formel neu erzeugt und nie gespeichert.",
            "Kandidaten: Zufallswörter (Seed), Reed-Muller-Wörter, E8-Gitter und ein Sechseck-Gitter (A2).",
        ]),
        dict(titel="Bild: Gewichte rutschen auf Gitterpunkte", bild="z_a2_k03_gitter", punkte=[
            "Zweidimensionales Bild: Zwei Gewichte sind ein Punkt (orange). Die erlaubten Wörter sind Punkte eines Gitters (blau).",
            "Gespeichert wird der nächste Gitterpunkt. Die Länge des Pfeils ist der Rundungsfehler.",
            "Ein Gitter mit gutem Aufbau (E8 in 8 Dimensionen) packt die Punkte dichter als ein einfaches Raster. Das gibt kleinere Fehler.",
            "Bekannt: E8-Gitter in QuIP# (Tseng u. a. 2024). Neu wäre nur die Variante ohne gespeicherte Tabelle.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Stärkste Kontrolle: normales 2-Bit-Runden mit Hadamard (Skalar-Quantisierung) bei gleichen Bytes.",
            "Die Suche nach dem nächsten von 65 536 Wörtern kostet Rechenzeit beim Speichern, nicht beim Rechnen.",
            "Beim Laden muss jedes Wort aus der Formel erzeugt werden; das darf nicht langsamer als eine gespeicherte Tabelle sein.",
            "Vorab-Chance laut Planung: 45 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K04
    "K04": [
        dict(titel="Das Problem: Die erste Matrix ist groß", bild=None, punkte=[
            "Die FFN (Rechenschicht im Sprachmodell) hat zwei Matrizen: erst nach oben auf die Breite f, dann zurück auf d.",
            "Die erste Matrix R (f × d) ist eine der größten Zahlenmengen des Modells.",
            "Zufallsmatrizen sind oft erstaunlich brauchbar (Zufallsmerkmale, Rahimi und Recht 2007).",
            "Frage: Reicht eine nie trainierte Zufallsmatrix, wenn man sie breiter macht?",
        ]),
        dict(titel="So funktioniert es: Matrix aus dem Seed", bild="z_a2_k04_seed", punkte=[
            "R wird aus einer Zahl (Seed) gewürfelt und nie trainiert. Wer den Seed kennt, erzeugt dieselbe Matrix: 0 Bytes.",
            "Gelernt werden nur Zeilenskalen s (ein Faktor je Zeile), der Bias und die zweite Matrix W2.",
            "Die Rechnung lautet h = GELU(s · (R x) + b1), y = W2 h + b2.",
            "Kontrollvariante: R als Block aus Hadamard-Matrizen mit Zufallsvorzeichen, schneller zu rechnen als eine Gauß-Matrix.",
        ]),
        dict(titel="Warum breiter: die Rechnung mit den Bytes", bild="z_a2_k04_breit", punkte=[
            "Das dicht trainierte Modell mit f = 512 braucht Bytes für W1 und W2.",
            "Bei der Seed-Variante entfällt W1. Mit denselben Bytes kann man f auf 1024 verdoppeln.",
            "Dafür kostet die breitere Schicht mehr Rechenschritte (etwa doppelt). Gespart werden Bytes, nicht FLOPs.",
            "Zusatzarme prüfen das: dicht mit f = 1024 (gleiche FLOPs, doppelte Bytes) und Seed-Matrix mit f = 512 (halbe Bytes).",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Kontrollen: Seed-Matrix ohne Zeilenskalen und Hadamard-Matrix statt Gauß-Matrix.",
            "Ein trainiertes W1 passt sich den Daten an, eine Zufallsmatrix nicht. Bei kleinen Modellen kann das merklich Qualität kosten.",
            "Die Lernrate wird je Klasse (dicht oder eingefroren) getunt, damit der Vergleich fair bleibt.",
            "Vorab-Chance laut Planung: 33 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K05
    "K05": [
        dict(titel="Das Problem: Der Gedächtnisspeicher wächst mit dem Text", bild="z_a2_k05_wachstum", punkte=[
            "Ein Sprachmodell merkt sich zu jedem schon gelesenen Wort Schlüssel und Werte (KV-Cache). Das spart Rechenzeit.",
            "Der Cache wächst mit jedem Wort und jeder Lage. Bei langen Texten wird er zum größten Speicherfresser.",
            "Jeder Wert in 16 Bit; auf 1 bis 2 Bit gerundet wäre der Cache um den Faktor 8 bis 16 kleiner.",
            "Problem: Einzelne Kanäle haben oft Ausreißer. Beim groben Runden gehen die übrigen Werte kaputt.",
        ]),
        dict(titel="So funktioniert es: Drehen, dann runden", bild="z_a2_k05_vorzeichen", punkte=[
            "Schlüssel und Werte jedes Worts werden mit einer festen Hadamard-Drehung mit Zufallsvorzeichen gedreht. Ausreißer verteilen sich.",
            "Danach wird gerundet, je Wort und Kopf mit eigener Skala. Beim Lesen wird zurückgedreht.",
            "Äußerste Stufe: 1-Bit-Skizze. Gespeichert werden nur die Vorzeichen und ein mittlerer Betrag (siehe Bild).",
            "Gemessen wird bpc (Bit je Zeichen, kleiner ist besser) gegen die Cache-Bytes.",
        ]),
        dict(titel="Die Vergleichsarme", bild=None, punkte=[
            "Hauptarm: gedreht und gerundet (had). Kontrolle: Runden ohne Drehung (roh) und roh mit Kanalskala.",
            "PCA-Skizze: nur die wichtigsten Richtungen des Caches speichern. Das ist die stärkste klassische Konkurrenz.",
            "Gleitfenster: nur die letzten Wörter in voller Genauigkeit, ältere werden vergessen.",
            "Altersstufen: junge Wörter 4 Bit, ältere 2 Bit, ganz alte 1 Bit, alles gedreht.",
            "Bekannt: KIVI, KVQuant und QuaRot-Cache; Neuheit ist nicht nötig. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K06
    "K06": [
        dict(titel="Das Problem: Alle Gewichte gleich genau speichern?", bild=None, punkte=[
            "Beim Runden bekommt üblicherweise jedes Gewicht gleich viele Bit, z. B. überall 2 Bit.",
            "Aber nicht alle Anteile eines Gewichtsvektors sind gleich wichtig: Groben Verlauf kennt man genauer als feine Zacken.",
            "Wenn die groben Anteile mehr Bits bekommen und die feinen weniger, könnte dieselbe Gesamtzahl an Bits mehr leisten.",
            "Dazu braucht man eine Basis, in der „grob“ und „fein“ getrennt stehen: die Haar-Basis (Haar 1910).",
        ]),
        dict(titel="So funktioniert es: Haar-Zerlegung", bild="z_a2_k06_haar", punkte=[
            "Beispiel mit vier Zahlen (8, 6, 2, 4): Paare mitteln: 7 und 3. Unterschiede in den Paaren: 1 und −1.",
            "Die Mittel 7 und 3 werden noch einmal zerlegt: Mittel 5, Unterschied 2. Ergebnis: 5, 2, 1, −1.",
            "Der erste Wert ist der grobe Mittelwert, die letzten sind feinste Unterschiede. Man kann daraus alles zurückrechnen.",
            "Walsh-Hadamard ist verwandt, aber es mischt alles global, Haar trennt nach Stufen. Quanten-Bild: Basiswechsel vor der Messung.",
        ]),
        dict(titel="Bits nach Wichtigkeit verteilen", bild="z_a2_k06_bits", punkte=[
            "Je Stufe wird gemessen, wie stark sie schwankt (Varianz). Stufen mit großer Schwankung bekommen mehr Bits.",
            "Die Summe der Bits bleibt gleich (z. B. 2 Bit im Mittel). Es wird nur umverteilt: grob viel, fein wenig.",
            "Beispiel: Stufen mit 4, 3, 2 und 1 Bit im Mittel 2,5 Bit. Rechenbeispiel, keine Messung.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Stärkste Kontrollen: gleiche Bits für alle Stufen, Zufalls-Orthogonale mit eigenem Bitprofil und mit dem Haar-Bitprofil.",
            "Nur wenn die Haar-Basis besser als eine beliebige Basis mit demselben Bitprofil ist, hilft die Haar-Struktur wirklich.",
            "Gewichte haben oft kein glattes Muster; dann sind „grobe“ und „feine“ Anteile ähnlich wichtig und es gibt wenig zu holen.",
            "Vorab-Chance laut Planung: 27 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K07
    "K07": [
        dict(titel="Das Problem: Adam braucht viel Speicher", bild="z_a2_k07_speicher", punkte=[
            "Beim Training braucht man Gewichte, Gradienten (Verbesserungsrichtung) und bei Adam zusätzlich zwei Lernhilfen je Gewicht: m und v.",
            "m ist ein gleitender Mittelwert der Richtung, v der Größe der Schwankung. Jedes Modell hat von beiden eine volle Kopie.",
            "Dadurch frisst das Training etwa das Vierfache der reinen Gewichte (in 32 Bit). Bei großen Modellen ist das der Engpass.",
            "Frage: Kann man m und v auf wenige Bit runden, ohne dass das Training darunter leidet?",
        ]),
        dict(titel="So funktioniert es: Block drehen, runden", bild="z_a2_k07_runden", punkte=[
            "Zustandstensoren werden in Blöcke zu 64 Werten geteilt. Jeder Block bekommt eine Skala (fp16).",
            "m und v werden mit Hadamard gedreht (Zufallsvorzeichen), dann auf 2 bis 4 Bit stochastisch gerundet und gespeichert.",
            "Beim nächsten Schritt wird zurückgedreht, genau gerechnet und neu gespeichert. v wird über √v behandelt.",
            "Speicher je Wert: m etwa b + 0,25 Bit, v etwa b + 0,5 Bit. Zum Vergleich: 32 Bit voll.",
            "Bekannt: 8-Bit-Adam (Dettmers u. a. 2022); neu wäre die Rotation.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Kontrollen: 4 Bit ohne Rotation, 8-Bit-Adam und Adafactor (spart v durch Faktorisierung, kein m). Adafactor ist die härtere in Bytes.",
            "Ausreißer in m und v kommen vor; die Drehung soll sie verteilen. Ob das beim Lernen reicht, zeigt nur der Test.",
            "Zusatzrechnung für Drehen und Runden pro Schritt; sie wird in FLOPs mitgezählt.",
            "Maß: Test-bpc gegen Bytes des Optimiererzustands. Vorab-Chance laut Planung: 27 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K08
    "K08": [
        dict(titel="Das Problem: Adam hat feste Achsen", bild="z_a2_k08_ellipse", punkte=[
            "Adam skaliert jede Koordinate des Gradienten einzeln. Das passt gut, wenn die Probleme entlang der Achsen liegen.",
            "Oft liegt die „Täler“-Richtung der Verlustfläche schräg zu den Achsen (Ellipse im Bild links).",
            "Adam sieht dann nicht, welche Richtungen wirklich steil sind. Er macht kleine Schritte oder zickzackt.",
            "Idee: den Gradienten vor Adam so drehen, dass die Ellipse achsenparallel wird (rechts).",
        ]),
        dict(titel="So funktioniert es: in anderer Basis rechnen", bild="z_a2_k08_ablauf", punkte=[
            "Der Gradient G jeder Gewichtsmatrix wird gedreht: G' = L · G · Rᵀ, mit L und R aus Hadamard-Blöcken und Zufallsvorzeichen.",
            "Adam rechnet elementweise auf G' (in der neuen Basis), der Schritt wird zurückgedreht und auf die Gewichte angewendet.",
            "Die Gewichte selbst bleiben unverdreht. Kleine Parameter (LayerNorm, Bias) laufen normal.",
            "Quanten-Bild: Rechnen in einer anderen Basis, wie ein Wechsel zwischen X- und Z-Basis.",
            "Verwandt: SOAP (Vyas u. a. 2024) rechnet Adam in der Basis eines Shampoo-Vorkonditionierers; hier ist die Basis fest.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Kontrollen: normales Adam, nur Vorzeichen (rechnerisch identisch) und dichte Zufalls-Orthogonale als teure Mischung.",
            "Eine feste Hadamard-Basis kennt die Daten nicht und kann die Ellipse nicht gezielt ausrichten. Der Gewinn kann klein sein.",
            "Maß: Test-bpc je Trainings-FLOP; die vier Drehungen je Matrix und Schritt kosten Rechenzeit und werden mitgezählt.",
            "Lernrate je Arm getunt. Vorab-Chance laut Planung: 25 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K09
    "K09": [
        dict(titel="Das Problem: z² kann ausreißen", bild=None, punkte=[
            "Die QIRE-Schicht quadriert die Zwischenwerte (z²) statt einer üblichen Aktivierung wie GELU.",
            "Quadrate wachsen schnell: Ein einziger großer Wert dominiert, und das Training kann instabil werden.",
            "Man braucht eine Art Regelung der Größenordnung. Üblich ist LayerNorm, das aber extra Rechenschritte kostet.",
            "Die Quantenphysik hat eine natürliche Lösung: Wahrscheinlichkeiten addieren sich zu 1 (Born-Regel).",
        ]),
        dict(titel="So funktioniert es: durch die Summe teilen", bild="z_a2_k09_ablauf", punkte=[
            "Statt nur z² nimmt die FFN z² geteilt durch den Mittelwert der z² in einer Gruppe (8 oder 32 Werte der Mitte), plus kleines ε.",
            "Das ist eine divisive Normierung (bekannt aus der Neurowissenschaft, Heeger 1992).",
            "Die Werte werden so zu Anteilen. Ein großer Wert drückt die anderen herunter, wie bei der Born-Wahrscheinlichkeit.",
            "FLOPs bleiben praktisch gleich; Elementweises wird nicht gezählt, Parameter bleiben gleich.",
        ]),
        dict(titel="Zahlenbeispiel zum Mitrechnen", bild="z_a2_k09_norm", punkte=[
            "Vier Werte z = 3, 1, 1, 1. Quadrate: 9, 1, 1, 1, Summe 12.",
            "Geteilt durch die Summe: 0,75 / 0,08 / 0,08 / 0,08. Die Summe ist jetzt 1.",
            "Ohne Normierung wäre der erste Wert 9-mal so groß wie die anderen und würde alles überstimmen.",
            "Mit Normierung bleibt die Größe beschränkt, unabhängig davon, wie groß z ist.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Stärkste Kontrollen: GELU, nacktes z² und z² mit LayerNorm davor. Lernrate je Variante getunt.",
            "Normierung nimmt Information über die absolute Größe weg; manchmal ist diese wichtig.",
            "Die Division braucht zusätzliche Rechenschritte pro Wert, auch wenn sie in den FLOPs nicht auffallen.",
            "Vorab-Chance laut Planung: 30 %. Status: Erkundung, kein Befund. Verwandt mit W03 und I-058.",
        ]),
    ],
    # ------------------------------------------------------------------ K10
    "K10": [
        dict(titel="Das Problem: Alle Spalten rechnen", bild=None, punkte=[
            "Die FFN multipliziert in der zweiten Matrix alle h Spalten, auch die, deren Aktivierung fast 0 ist.",
            "Viele Aktivierungen sind klein. Ihre Spalten tragen kaum etwas zum Ergebnis bei, kosten aber trotzdem Rechenschritte.",
            "Idee: nur wenige Spalten rechnen, und zwar bevorzugt die starken.",
            "Wie wählt man, ohne das Ergebnis zu verfälschen? Mit der Born-Regel: stark = höhere Wahrscheinlichkeit.",
        ]),
        dict(titel="So funktioniert es: würfeln wie bei einer Messung", bild="z_a2_k10_wuerfeln", punkte=[
            "Jede Spalte j hat eine Aktivierung a_j. Gezogen wird mit Wahrscheinlichkeit p_j ∝ a_j² (mit 1 % Gleichverteilung gemischt).",
            "Es werden S Spalten gezogen (mit Zurücklegen), nur diese werden gerechnet.",
            "Quanten-Bild: Eine Messung wählt zufällig einen Ausgang, und zwar mit Wahrscheinlichkeit gleich Quadrat der Amplitude.",
            "Bekannt: Stichproben bei Matrixprodukten (Drineas, Kannan, Mahoney 2006) und Tang 2019 (Dequantisierung).",
        ]),
        dict(titel="Warum das Ergebnis im Mittel stimmt", bild="z_a2_k10_gewicht", punkte=[
            "Jede gezogene Spalte wird mit 1/(S · p_j) gewichtet. Selten gezogene Spalten zählen dann mehr.",
            "Im Mittel gibt das genau die volle Rechnung zurück (erwartungstreue Schätzung).",
            "Der Zufallsfehler schrumpft mit etwa 1/√S: Mehr Ziehungen heißt genauer, aber mehr Rechnung.",
            "Gespart: FLOPs der zweiten Matrix (S statt h Spalten) und die geladenen Bytes (S/h).",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Kontrollen: Gleichverteilung (zieht ohne Rücksicht auf Stärke), deterministisches Top-S und eine schmale dichte Schicht mit gleichen FLOPs.",
            "Top-S ist einfach und oft sehr stark, weil es ohne Zufall auskommt. Born-Ziehen muss das übertreffen.",
            "Die Ziehung selbst (O(h)) ist nicht mitgezählt; auf echter Hardware sind unregelmäßige Zugriffe langsam.",
            "Vorab-Chance laut Planung: 20 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K11
    "K11": [
        dict(titel="Das Problem: Dichte Köpfe sind teuer", bild=None, punkte=[
            "Der Kopf eines Klassifizierers (Entscheidungsschicht) ist meist eine dichte Schicht: jedes Merkmal mit jeder Klasse verbunden.",
            "Das kostet viele Gewichte und viele Rechenschritte.",
            "Die Biologie zeigt eine andere Lösung: Der Geruchssinn der Fliege fächert wenige Signale breit auf und nutzt nur die stärksten.",
            "Idee: Dasselbe als Kopf, mit fester Hadamard-Mischung zum Auffächern.",
        ]),
        dict(titel="So funktioniert es: auffächern, auswählen", bild="z_a2_k11_fliege", punkte=[
            "Schritt 1: Die n = 256 Eingabemerkmale werden fest auf m = 8192 aufgefächert (viele Blöcke H·D mit festen Zufallsvorzeichen).",
            "Schritt 2: Nur die k = 64 stärksten Werte bleiben (Winner-take-all), alle anderen werden 0.",
            "Schritt 3: Eine kleine gelernte Auslese ist nur für diese k aktiven Merkmale nötig.",
            "Quanten-Bild: erst breit in einen großen Zustandsraum, dann messen, wo die Amplitude am größten ist.",
            "Bekannt: FlyHash (Dasgupta u. a. 2017, Science).",
        ]),
        dict(titel="Bild: nur die stärksten zählen", bild="z_a2_k11_wta", punkte=[
            "Orange: die drei stärksten Werte. Grau: alles andere, wird auf 0 gesetzt.",
            "Das ist datenabhängig: Welche Spalten aktiv sind, bestimmt das Bild selbst.",
            "Gelernt wird nur eine Auslese für die aktiven Spalten (m × 10 Gewichte, davon je Bild nur k genutzt).",
            "Wenig Rechnung im Kopf: 2 · k · 10 Schritte plus die schnelle Hadamard-Transformation.",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Kontrollen: k feste zufällige Spalten (nicht datenabhängig), zufällige Probe je Bild und dichte Köpfe mit gleichen FLOPs oder gleichen Parametern.",
            "Die Auswahl der k stärksten kostet m Vergleiche; ob sich das gegen einen kleinen dichten Kopf lohnt, ist offen.",
            "Getestet auf MNIST und Fashion mit 1000 und 8000 Trainingsbildern.",
            "Vorab-Chance laut Planung: 40 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K12
    "K12": [
        dict(titel="Das Problem: Die Ausgabe hat 256 Wege", bild=None, punkte=[
            "Ein Byte-Sprachmodell soll das nächste Zeichen raten: 1 aus 256 möglichen Bytes.",
            "Dazu rechnet die Ausgabeschicht 256 Werte aus und macht daraus mit Softmax Wahrscheinlichkeiten. Das kostet 2·256·d Rechenschritte.",
            "Aber ein Byte besteht aus 8 Bit. Reicht es, diese 8 Bit nacheinander zu entscheiden?",
        ]),
        dict(titel="So funktioniert es: Bit für Bit", bild="z_a2_k12_baum", punkte=[
            "Bit-Baum: 8 Ja-Nein-Entscheidungen, vom höchsten Bit zum niedrigsten. Je Knoten ein gelernter Vektor (255 Knoten).",
            "Die Wahrscheinlichkeit des echten Bytes ist das Produkt der 8 Entscheidungen. Das kostet nur 8·2·d Rechenschritte.",
            "Quanten-Bild: Messung Bit für Bit, wie bei der Messung von acht Qubits.",
            "Bekannt: hierarchischer Softmax (Morin und Bengio 2005).",
        ]),
        dict(titel="Zweite Variante: Hadamard-Code", bild="z_a2_k12_code", punkte=[
            "Das Netz sagt nicht 256 Werte vorher, sondern 32 Zahlen. Jedes Byte hat ein festes ±1-Codewort der Länge 32.",
            "Das nächste Codewort zur Vorhersage gewinnt (Softmax über die 256 Korrelationen). Die Codewörter sind fest, 0 gelernte Parameter.",
            "Hadamard-Zeilen (Reed-Muller-Code) sind ideal: Je zwei Wörter unterscheiden sich in der Hälfte der Stellen, Fehler werden verziehen.",
            "Bekannt: Fehlerkorrigierende Ausgabecodes (Dietterich und Bakiri 1995).",
        ]),
        dict(titel="Was dagegen spricht", bild=None, punkte=[
            "Kontrollen: voller Softmax (gebundene Einbettung), zufälliges Codebuch und gelernter Niedrigrang-Kopf d → 32 → 256.",
            "Der Kopf ist nur ein kleiner Teil der Gesamt-FLOPs; ausgewiesen wird die Gesamtersparnis, nicht nur die des Kopfes.",
            "Bit-Baum-Entscheidungen hängen voneinander ab; ein früher Fehler verdirbt das ganze Byte.",
            "Vorab-Chance laut Planung: 25 %. Status: Erkundung, kein Befund.",
        ]),
    ],
    # ------------------------------------------------------------------ K13
    "K13": [
        dict(titel="Das Problem: Lange Texte machen Training teuer", bild="z_a2_k13_kosten", punkte=[
            "Beim Training liest das Modell Textstücke fester Länge, den Kontext (z. B. 256 Zeichen).",
            "Die Aufmerksamkeit vergleicht jedes Zeichen mit allen früheren. Die Kosten wachsen mit der Länge, bei Attention sogar quadratisch.",
            "Kurzer Kontext ist billig, lange Texte braucht man aber am Ende.",
            "Frage: Kann man mit kurzem Kontext anfangen und später verlängern, bei gleichem Gesamtaufwand?",
        ]),
        dict(titel="So funktioniert es: grob zu fein", bild="z_a2_k13_treppe", punkte=[
            "Curriculum: erst Kontext 64, dann 128, dann 256, jeweils ein Drittel der Rechenarbeit (Variante W64_256).",
            "Zweite Variante: 32, 64, 128, 256 zu je einem Viertel (S32_256).",
            "Pro Schritt werden gleich viele Zeichen gelesen: kürzerer Kontext heißt größerer Batch, damit die Rechenmenge vergleichbar bleibt.",
            "Quanten-Bild: Auflösung schrittweise erhöhen, grob messen, dann fein.",
            "Bekannt: Sequenzlängen-Aufwärmen (Li u. a. 2022).",
        ]),
        dict(titel="Fair vergleichen und was dagegen spricht", bild=None, punkte=[
            "Alle Arme bekommen dasselbe Budget an Trainings-FLOPs. Kontrollen sind fester Kontext 32, 64, 128 und 256.",
            "Das Curriculum zählt nur, wenn es den besten festen Arm schlägt, nicht nur einen schwachen.",
            "Auswertung bei mehreren Kontextlängen (32, 64, 128, 256), damit sichtbar wird, ob das Modell lange Texte wirklich kann.",
            "Risiko: Wer nur kurz geübt hat, kann bei langem Kontext schlechter werden. Vorab-Chance laut Planung: 45 %. Status: Erkundung, kein Befund.",
        ]),
    ],
}
