"""Ausführliche Erklärfolien, Gruppe 4 (D17-D28, P1-P8, F01-F03)."""


def _f(titel, punkte, bild=None):
    return dict(titel=titel, punkte=punkte, bild=bild)


AUSFUEHRLICH = {
    "D17": [
        _f("Ein Kern, viele Köpfe: das Problem", [
            "Ein Gerät soll mehrere Aufgaben können, etwa Gesten, Geräusche und Sensorwerte erkennen.",
            "Üblich: pro Aufgabe ein eigenes Netz. Jedes Netz belegt Speicher (Gewichte = gelernte Zahlen).",
            "Auf kleinen Geräten (Pi, Mikrocontroller) ist Speicher knapp und teuer.",
            "Frage: Muss wirklich alles für jede Aufgabe neu gelernt werden?"]),
        _f("So funktioniert es", [
            "Kern: feste Hadamard-Mischung (eine Rechenvorschrift aus Plus und Minus) mit festen Zufallsvorzeichen. Sie wird nicht gelernt.",
            "Jede Aufgabe bekommt nur einen winzigen lernbaren Kopf, der das gemischte Ergebnis ausliest (mit z²).",
            "Der Kern wird einmal gespeichert und von allen Aufgaben gemeinsam benutzt.",
            "Vorbild Physik: Dieselbe feste Messapparatur liefert je nach Fragestellung unterschiedliche Auslesungen.",
            "Speicher wächst nur noch mit der Zahl der Köpfe, nicht mit der Zahl ganzer Netze."], "z_a4_kern_koepfe"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: weniger Speicher bei 3 bis 5 Aufgaben. Noch nicht gemessen.",
            "Stärkste Kontrolle: je Aufgabe ein eigenes dichtes Netz gleicher Gesamtgröße.",
            "Risiko: Ein fester Kern passt nicht zu jeder Aufgabe, dann leidet die Genauigkeit.",
            "Bekannt ist das Prinzip geteilter Grundmodelle mit kleinen Adaptern (Multi-Task, LoRA); neu ist nur der feste Hadamard-Kern."]),
    ],
    "D18": [
        _f("Nur messen, was gebraucht wird: das Problem", [
            "Bei vielen Klassen (etwa tausende Wörter) ist die letzte Schicht riesig: Für jede Klasse eine Ausgabe.",
            "Fast alle dieser Ausgaben sind am Ende bedeutungslos, weil nur wenige Klassen wirklich in Frage kommen.",
            "Trotzdem wird bisher alles ausgerechnet. Das kostet Rechenoperationen und Energie.",
            "Frage: Kann man nur die aussichtsreichen Kandidaten ausrechnen?"]),
        _f("So funktioniert es", [
            "Born-Regel: Die Wahrscheinlichkeit einer Klasse ist das Quadrat ihrer Amplitude (z²).",
            "Beispiel: 10 Klassen, Klasse 3, 5 und 7 haben große z², die anderen fast null.",
            "Statt alle 10 auszurechnen, wird k = 3 Mal gezogen, und zwar bevorzugt dort, wo z² groß ist.",
            "Vorbild Physik: Eine Messung liefert auch nur einen Ausgang, nicht alle Möglichkeiten zugleich.",
            "Offene Frage: Man braucht eine billige Vorschätzung, welche Klassen gute Kandidaten sind."], "z_a4_nur_k"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: Operationen sinken ungefähr mit k statt mit der Klassenzahl. Noch nicht gemessen.",
            "Stärkste Kontrolle: Top-k mit exakter Rechnung und zufällige Kandidaten gleicher Zahl.",
            "Risiko: Die richtige Klasse wird nicht gezogen; Genauigkeit fällt bei kleinem k.",
            "Nahe verwandt: Sampled Softmax und Kandidatenlisten, also bekannt; geprüft wird das mit Born-Auswahl."]),
    ],
    "D19": [
        _f("Energie als Verlustterm: worum es geht", [
            "Training minimiert normalerweise nur den Fehler (Verlust = Abstand zur richtigen Antwort).",
            "Wie viel Energie das fertige Netz später braucht, interessiert das Training nicht.",
            "Energie entsteht vor allem durch teure Operationen wie Multiplikationen und Bitwechsel.",
            "Idee: Die Kosten gleich in das Trainingsziel schreiben."]),
        _f("So funktioniert es", [
            "Neuer Verlust = Fehler + λ · geschätzte Kosten (λ ist ein Regler: wie wichtig ist Sparen?).",
            "Kosten werden pro Operation geschätzt: Multiplikation hoch, Addition niedrig.",
            "Beispiel: Zwei Netze haben gleichen Fehler, das mit weniger Multiplikationen hat den kleineren Verlust.",
            "Das Training schiebt die Gewichte von selbst zu billigen Rechnungen.",
            "Variation von λ ergibt gleich eine ganze Reihe von Netzen, von sparsam bis genau."], "z_a4_energieterm"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: bei gleicher Genauigkeit weniger Energie als ohne Energieterm. Noch nicht gemessen.",
            "Stärkste Kontrolle: erst normal trainieren, dann nachträglich verkleinern (Pruning, Quantisierung).",
            "Risiko: Das Kostenmodell ist nur geschätzt und weicht von echten Joule ab.",
            "Bekannt: energiebewusstes Training (z. B. Regularisierer auf Operationen); hier wird es auf QIRE angewandt."]),
    ],
    "D20": [
        _f("Lehrer in der Cloud, Schüler auf dem Pi: das Problem", [
            "Ein Pi hat wenig Rechenleistung. Ein ganzes Netz darauf zu trainieren dauert lange und kostet Strom.",
            "In der Cloud ist Rechnen billig, aber Daten und Ergebnisse müssen übertragen werden.",
            "Frage: Wie viel muss das Gerät selbst lernen?"]),
        _f("So funktioniert es", [
            "Der feste Kern (Hadamard-Mischung) wird in der Cloud vom Lehrer vorbereitet und dann eingefroren.",
            "Auf dem Pi werden nur die Skalen gelernt (eine Zahl je Kanal, der kleine Magie-Teil aus D9).",
            "Beispiel: Ein Kern mit 1000 festen Zahlen braucht auf dem Pi nur wenige Dutzend Skalen als Training.",
            "So passt sich das Modell an neue Daten vor Ort an, ohne den Kern anzufassen.",
            "Vorbild Physik: Apparatur fest, nur die Einstellregler werden nachgestellt."], "z_a4_lehrer"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: fast die Genauigkeit vollen Trainings bei einem Bruchteil der Pi-Arbeit. Noch nicht gemessen.",
            "Stärkste Kontrolle: volles Training auf dem Pi und nur ein neuer Kopf (Linear Probe).",
            "Risiko: Passt der Lehrer-Kern schlecht zu den Daten vor Ort, reichen Skalen nicht.",
            "Bekannt: Destillation und Feinabstimmung weniger Parameter; neu ist nur die Kombination mit dem festen Kern."]),
    ],
    "D21": [
        _f("Born ohne Multiplizierer: das Problem", [
            "Das Auslesen quadriert jeden Wert (z²). Quadrieren ist eine Multiplikation (z mal z).",
            "Multiplizierer sind in Chips groß und brauchen mehr Energie als Addierer.",
            "Der Hadamard-Teil kommt ohne Multiplikation aus. Das Quadrat wäre der letzte Rest.",
            "Ziel: auch das Quadrat ohne Multiplikation."]),
        _f("So funktioniert es", [
            "Die Eingabe z ist ein ganzzahliger 8-Bit-Wert, also gibt es nur 256 mögliche Werte.",
            "Für jeden Wert steht z² in einer Tabelle (16 Bit, damit 255² hineinpasst).",
            "Beispiel: z = 3 → Tabelle an Stelle 3 → 9. Nachschlagen statt Rechnen.",
            "Eine Tabelle mit 256 Einträgen ist klein und passt leicht in den schnellen Speicher.",
            "Feinere Tabellen (mehr Einträge) wären genauer, brauchen aber mehr Speicher."], "z_a4_tabelle"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: gleiche Genauigkeit wie echtes Quadrat, weil die Tabelle denselben Wert liefert. Noch nicht gemessen.",
            "Stärkste Kontrolle: Born mit echter Multiplikation und int8-Netz.",
            "Risiko: Ein Tabellenzugriff kostet auf manchen Geräten mehr Energie als eine Multiplikation.",
            "Bekannt: Lookup-Tabellen für Aktivierungen; hier für das Auslesen von QIRE."]),
    ],
    "D22": [
        _f("Modell aus einem Seed: das Problem", [
            "Die feste Mischung hat Vorzeichen und Vertauschungen (Permutationen). Als Liste gespeichert braucht sie Platz.",
            "Beim Verteilen von Modellen auf viele Geräte zählt jedes Byte.",
            "Aber: Die Mischung ist fest und zufällig. Muss man sie wirklich abspeichern?"]),
        _f("So funktioniert es", [
            "Ein Zufallsgenerator erzeugt aus einem Startwert (Seed, 32 Bit) immer dieselbe Zahlenfolge.",
            "Aus dieser Folge entstehen Vorzeichen und Permutationen. Gleicher Seed bedeutet gleiche Mischung.",
            "Gespeichert wird nur der Seed (4 Bytes) plus die kleinen lernbaren Teile.",
            "Beim Laden wird die Mischung neu erzeugt. Das kostet etwas Rechenzeit, aber keinen Speicher.",
            "Vorbild Physik: Ein Rauschen mit bekanntem Keim ist reproduzierbar, nicht wirklich zufällig."], "z_a4_seed"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: gleiche Genauigkeit, deutlich weniger Bytes für die Mischung. Noch nicht gemessen.",
            "Stärkste Kontrolle: gleiches Netz mit abgespeicherter Mischung.",
            "Risiko: Manche Seeds sind schlechter als andere; deshalb werden mehrere Seeds verglichen.",
            "Bekannt: Zufallsmerkmale aus Seed (Random Features, Fastfood); die Ersparnis ist klassisch."]),
    ],
    "D23": [
        _f("Modell im Cache: das Problem", [
            "Ein Prozessor holt Daten aus dem Hauptspeicher (RAM) oder aus dem schnellen Cache (kleiner Zwischenspeicher).",
            "Auf dem Pi kostet ein Zugriff auf den RAM mehr Energie als eine Rechnung.",
            "Große Modelle müssen ständig aus dem RAM geladen werden. Das frisst die Energie."]),
        _f("So funktioniert es", [
            "Der L2-Cache auf dem Pi fasst etwa 1 MB.",
            "Das Netz wird so klein gebaut, dass alle Gewichte hineinpassen und dort bleiben.",
            "Dann entfallen fast alle teuren RAM-Zugriffe; gerechnet wird mit Daten aus dem Cache.",
            "Erwartete Kurve: Energie steigt mit der Größe langsam und springt an der Cache-Grenze.",
            "Die feste Mischung hilft: Sie wird aus Seed erzeugt (D22) und muss gar nicht im Speicher liegen."], "z_a4_cache"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: Energiesprung an der Cache-Grenze; Messung nötig, die Skizze ist nur eine Vermutung.",
            "Stärkste Kontrolle: gleiche Genauigkeit mit kleinem dichtem oder int8-Netz, ebenfalls im Cache.",
            "Risiko: Ein zu kleines Modell wird ungenau; der Gewinn liegt nur, wenn die Aufgabe klein genug ist.",
            "Bekannt: Speicherzugriff dominiert die Energie (Horowitz 2014); neu ist nur der Zuschnitt auf QIRE."]),
    ],
    "D24": [
        _f("Bitebenen-Rechnung: das Problem", [
            "Eingaben wie Sensorwerte haben 8 Bit. Bisher werden immer alle 8 Bit durchgerechnet.",
            "Oft ist die Entscheidung schon klar, bevor alle feinen Bits beachtet wurden.",
            "Frage: Kann man früh aufhören, wenn das Ergebnis sicher genug ist?"]),
        _f("So funktioniert es", [
            "Jede Zahl wird in Bitebenen zerlegt, von den wichtigsten Bits (128, 64, …) zu den feinsten (… 2, 1).",
            "Beispiel: 173 = 128 + 32 + 8 + 4 + 1. Schon die ersten drei Bits geben 160, also grob richtig.",
            "Jede Ebene läuft durch den Bit-Hadamard (nur Plus und Minus auf einzelnen Bits).",
            "Nach jeder Ebene wird die Born-Wahrscheinlichkeit geprüft: Ist ein Ausgang sicher, wird gestoppt.",
            "Vorbild Physik: Je mehr Messungen, desto schärfer das Bild; man hört auf, wenn es reicht."], "z_a4_bitebenen"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: viele Entscheidungen brauchen nur wenige Ebenen; Operationen sinken. Noch nicht gemessen.",
            "Stärkste Kontrolle: alle Ebenen immer rechnen, und feste niedrige Bitbreite (z. B. 4 Bit).",
            "Risiko: Die Prüfung der Sicherheit kostet selbst Rechnung; zu früher Stopp macht Fehler.",
            "Bekannt: Early Exit und progressive Genauigkeit; hier mit Bitebenen und Born-Sicherheit."]),
    ],
    "D25": [
        _f("Wächter-Kaskade: das Problem", [
            "Ein großes Modell ist genau, aber braucht viel Energie. Geräte laufen jedoch dauernd, auch bei langweiligen Eingaben.",
            "Beispiel: Ein Mikrofon hört stundenlang Stille und nur selten ein Kommando.",
            "Ständig das große Modell zu rechnen verschwendet fast alles."]),
        _f("So funktioniert es", [
            "Ein winziges QIRE-Netz (der Wächter) läuft immer und gibt Born-Wahrscheinlichkeiten aus.",
            "Ist die höchste Wahrscheinlichkeit groß, ist die Lage klar: Antwort direkt vom Wächter.",
            "Ist sie klein (unsicher), wird das große Modell geweckt und entscheidet.",
            "Eine Schwelle legt fest, ab welcher Unsicherheit geweckt wird: höher = genauer, aber teurer.",
            "Vorbild Physik: Ein Detektor löst nur aus, wenn ein Signal über dem Rauschen liegt."], "z_a4_waechter"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: Die mittlere Energie liegt nahe am Wächter, solange die meisten Eingaben leicht sind. Noch nicht gemessen.",
            "Stärkste Kontrolle: großes Modell allein, und kleines Modell allein.",
            "Risiko: Der Wächter ist sicher, aber falsch (zu selbstsicher); dann geht Genauigkeit verloren.",
            "Bekannt: Modell-Kaskaden und Early Exit; hier mit der Born-Wahrscheinlichkeit als Schalter."]),
    ],
    "D26": [
        _f("Pi-Schwarm: das Problem", [
            "Mehrere Geräte sollen gemeinsam lernen, ohne ihre Rohdaten zu verschicken (föderiertes Lernen).",
            "Üblich: Jedes Gerät schickt seine ganzen Gewichte. Das sind viele Bytes und kostet Funkenergie.",
            "Bei Funk und Batterie ist Übertragen oft teurer als Rechnen."]),
        _f("So funktioniert es", [
            "Statt Gewichten tauschen die Pis nur Born-Stichproben oder Bitströme aus (vgl. D11).",
            "Eine Stichprobe ist ein einzelner gezogener Index; sie braucht nur wenige Bits.",
            "Jedes Gerät fasst die empfangenen Stichproben zusammen und aktualisiert damit sein Modell.",
            "Beispiel: Statt tausender Zahlen pro Runde nur einige Dutzend Indizes.",
            "Vorbild Physik: Viele Einzelmessungen ergeben zusammen die Verteilung."], "z_a4_schwarm"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: viel weniger Bytes pro Runde. Noch nicht gemessen.",
            "Stärkste Kontrolle: föderiertes Mitteln der Gewichte (FedAvg) und komprimierte Gewichte.",
            "Risiko: Stichproben sind verrauscht; mehr Runden könnten nötig sein und die Ersparnis auffressen.",
            "Bekannt: komprimierte Gradienten (Top-k, Quantisierung); hier mit Born-Stichproben."]),
    ],
    "D27": [
        _f("QIRE auf dem Mikrocontroller: das Problem", [
            "Ein RP2040 (Pico) hat 264 KB RAM und keine Gleitkommaeinheit (FPU). Gleitkomma ist dort langsam.",
            "Normale neuronale Netze brauchen viele Multiplikationen und viel Speicher.",
            "Frage: Läuft ein Netz auf einem Chip für wenige Euro?"]),
        _f("So funktioniert es", [
            "Der Hadamard-Schritt braucht nur Addition und Subtraktion auf ganzen Zahlen.",
            "Beispiel: Aus (3, 1) wird (3 + 1, 3 − 1) = (4, 2). Das ist ein Butterfly-Schritt.",
            "Mehrere solche Schritte mischen alle Eingaben, ohne eine einzige Multiplikation.",
            "Das Quadrat z² kommt aus einer kleinen Tabelle (D21).",
            "Feste Mischung aus Seed (D22) spart zusätzlich RAM."], "z_a4_pico"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: schnell genug und sparsam in Ganzzahlen. Noch nicht gemessen.",
            "Stärkste Kontrolle: int8-Netz gleicher Größe auf demselben Pico.",
            "Risiko: Der Pico ist so klein, dass Eingabe und Kommunikation die Energie bestimmen.",
            "Bekannt: TinyML und int8-Netze auf Mikrocontrollern; hier ohne Multiplikation."]),
    ],
    "D28": [
        _f("Energie-Genauigkeits-Kurve: worum es geht", [
            "Meist wird ein Netz mit einem Wert beschrieben: z. B. 95 % Genauigkeit.",
            "Ein einzelner Punkt verschweigt, wie viel Energie nötig war und wie sich Sparen auswirkt.",
            "Wer wenig Energie hat, will wissen: Wie viel Genauigkeit bleibt bei halber Energie?"]),
        _f("So funktioniert es", [
            "Man trainiert viele Varianten (verschiedene Größen, Bitbreiten, λ aus D19) und misst jeweils Joule und Genauigkeit.",
            "Alle Punkte kommen in ein Bild: Energie rechts, Genauigkeit oben.",
            "Die Pareto-Front sind die Punkte, die kein anderer zugleich billiger und genauer schlägt.",
            "Die Front von QIRE wird mit der von dichten und 1-Bit-Netzen auf demselben Gerät verglichen.",
            "Liegt QIRE links oben, ist QIRE bei jeder Energiestufe besser."], "z_a4_pareto"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: Der Vorteil zeigt sich nur in einem Energiebereich; das Bild macht das sichtbar.",
            "Es gibt keine erfundenen Zahlen: Die Kurve in der Skizze ist nur eine Form, keine Messung.",
            "Stärkste Kontrolle: dicht, int8 und 1-Bit auf demselben Gerät mit derselben Messmethode.",
            "Risiko: Die Messung der Joule ist schwierig und fehleranfällig; ein Gerät misst anders als ein anderes."]),
    ],
    "P1": [
        _f("Born-Sampling-Matmul: das Problem", [
            "Eine Matrixmultiplikation (Matmul) ist die Hauptarbeit im Netz: viele Zahlen mal Zahlen, dann aufsummieren.",
            "Das FFN (Feed-Forward-Netz im Transformer) besteht fast nur daraus und kostet die meiste Rechenzeit.",
            "Alle Spalten durchzurechnen kostet viele Multiplikationen.",
            "Frage: Reicht es, nur einige Spalten zu nehmen, und welche?"]),
        _f("So funktioniert es", [
            "Idee von Tang und Drineas/Kannan/Mahoney: Spalte i wird mit Wahrscheinlichkeit ∝ ‖Spalte i‖² gezogen.",
            "Das ist genau die Born-Regel: Wahrscheinlichkeit gleich Betragsquadrat.",
            "Beispiel: Längen² 8, 1, 1: Ziehwahrscheinlichkeit 0,8; 0,1; 0,1 (Summe 10).",
            "Nur k gezogene Spalten werden multipliziert und passend umgewichtet. Der Schätzer ist im Mittel richtig.",
            "Der Fehler schrumpft mit wachsendem k, die Rechnung wächst nur mit k."], "z_a4_born_zeilen"),
        _f("Warum die Rotation hilft", [
            "Sind einzelne Spalten riesig und die meisten winzig, hängt das Ergebnis an wenigen Ziehungen. Das Rauschen ist groß.",
            "Eine Hadamard-Rotation vor dem Ziehen verteilt die Energie gleichmäßiger über alle Einträge.",
            "Beispiel: Ein Eintrag mit 0,9 wird auf viele Einträge mit je etwa 0,4 verteilt.",
            "Gleichmäßigere Verteilung heißt: kleinere Varianz bei gleichem k."], "z_a4_rotation_flach"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: bei gleichem k kleinerer Fehler als gleichverteiltes Ziehen. Noch nicht gemessen.",
            "Stärkste Kontrollen: Top-k und uniformes Ziehen, jeweils mit und ohne Rotation.",
            "Risiko: Top-k (die k größten Spalten) kann in der Praxis genauer sein als zufälliges Ziehen.",
            "Bekannt: die Sampling-Theorie (Tang 2019; Drineas u. a. 2006); neu ist die Anwendung im Netz mit Rotation."]),
    ],
    "P2": [
        _f("Schatten-Attention: das Problem", [
            "Attention vergleicht jedes Wort mit jedem anderen: bei n Wörtern n² Scores (Ähnlichkeitswerte).",
            "Das wird bei langen Texten sehr teuer; Rechenzeit und Speicher wachsen quadratisch.",
            "Viele Scores sind aber am Ende unwichtig oder ähnlich.",
            "Frage: Kann man alle Scores aus wenigen Messungen schätzen?"]),
        _f("So funktioniert es", [
            "Classical Shadows (Huang/Kueng/Preskill 2020): wenige zufällige Messungen eines Quantenzustands genügen, um sehr viele Größen zu schätzen.",
            "Übertragen: Jedes Wort wird mit einer zufälligen Hadamard-Rotation gemessen. Das ergibt die gemeinsame Skizze.",
            "Aus der einen Skizze werden alle Scores nur geschätzt, nicht einzeln exakt gerechnet.",
            "Mehr Zufallsmessungen: genauer, aber teurer. Das Budget wird so gewählt wie bei Performer und Linformer.",
            "Wichtig: Die Skizze wird einmal berechnet und von allen Scores wiederverwendet."], "z_a4_schatten"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: Kosten wachsen mit n mal Skizzengröße statt mit n². Noch nicht gemessen.",
            "Stärkste Kontrolle: Performer und Linformer mit gleicher Skizzengröße.",
            "Risiko: Die Garantie der Shadows gilt für Quantenzustände; für Attention muss sie neu geprüft werden.",
            "Bekannt: Zufallsskizzen für Attention (Performer, Linformer); neu wäre die Hadamard-Skizze mit Shadow-Schätzer."]),
    ],
    "P3": [
        _f("Verschränkungsbudget: das Problem", [
            "Tensornetze (MPS) zerlegen große Zahlentabellen in kleine Bausteine, verbunden durch Bonds.",
            "Die Bonddimension (Breite der Verbindung) entscheidet über Genauigkeit und Rechenzeit.",
            "Bisher wird sie meist für alle Stellen gleich gewählt. Das verschwendet Rechnung an einfachen Stellen.",
            "Frage: Wo braucht ein Modell wirklich viel Breite?"]),
        _f("So funktioniert es", [
            "In der Physik misst die Verschränkungsentropie, wie stark zwei Teile eines Systems zusammenhängen.",
            "Hoher Zusammenhang verlangt hohe Bonddimension; niedriger Zusammenhang kommt mit wenig aus.",
            "Das Modell schätzt an jeder Position eine Entropie und vergibt daraus das Budget (Rang).",
            "Das Gesamtbudget bleibt gleich: Was die einfachen Stellen sparen, bekommen die schwierigen.",
            "Bezug: Lin/Tegmark 2017 (Zusammenhang in Sprache folgt einem Potenzgesetz)."], "z_a4_budget"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: bessere Genauigkeit bei gleichen FLOPs als ein fester Rang. Noch nicht gemessen.",
            "Stärkste Kontrollen: fester Rang, und zufällige Verteilung desselben Gesamtbudgets.",
            "Risiko: Die Entropie zu messen kostet selbst Rechnung und kann ein schlechter Wegweiser sein.",
            "Bekannt: adaptive Rangwahl (z. B. AdaLoRA); neu ist die Wahl über Verschränkungsentropie."]),
    ],
    "P4": [
        _f("MERA-Netz: das Problem", [
            "Ein langer Text hat Zusammenhänge auf allen Skalen: zwischen Nachbarwörtern, Sätzen, Absätzen.",
            "Attention verbindet alles mit allem und wird bei langem Kontext teuer.",
            "Frage: Geht es mit einer Hierarchie, die immer gröber zusammenfasst?"]),
        _f("So funktioniert es", [
            "MERA (Vidal 2007) kommt aus der Physik: Renormierung, also schrittweises Vergröbern eines Systems.",
            "Disentangler entwirren zuerst benachbarte Paare, damit beim Zusammenfassen nichts Wichtiges verloren geht.",
            "Isometrien fassen dann je zwei Einträge zu einem zusammen: 8 → 4 → 2 → 1.",
            "Beispiel: 8 Wörter brauchen 3 Stufen. Bei 1024 Wörtern wären es nur 10 Stufen: logarithmische Tiefe.",
            "Jede Stufe halbiert die Länge, daher bleibt die Rechnung klein."], "z_a4_mera_baum"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: Langer Kontext zu geringen FLOPs. Noch nicht gemessen.",
            "Stärkste Kontrolle: gleiche Hierarchie ohne Disentangler, also einfaches Pooling.",
            "Risiko: Der Disentangler bringt vielleicht nichts; dann reicht das einfachere Pooling.",
            "Bekannt: hierarchische Modelle (Pyramiden, Pooling); neu wäre der Disentangler."]),
    ],
    "P5": [
        _f("DMRG-Training: das Problem", [
            "Netze werden mit Rückpropagation trainiert: Der Fehler wird durch alle Lagen zurückgereicht und alle Gewichte ändern sich in kleinen Schritten.",
            "Das braucht viele Durchläufe und viel Energie, besonders bei Netzen mit vielen Lagen.",
            "Frage: Geht es einfacher, Lage für Lage?"]),
        _f("So funktioniert es", [
            "DMRG ist ein Verfahren der Festkörperphysik: Ein Tensornetz wird optimiert, indem immer nur ein kleiner Teil gelöst wird.",
            "Eine Lage wird gewählt, alle anderen bleiben fest. Für diese Lage gibt es dann eine geschlossene Lösung (kleinste Quadrate).",
            "Dann kommt die nächste Lage. Von links nach rechts und wieder zurück: das Sweepen.",
            "Mehrere Sweeps wiederholen das, bis der Fehler nicht mehr sinkt.",
            "Bezug: Stoudenmire/Schwab 2016 haben so Netze mit Tensorzügen trainiert."], "z_a4_sweep"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: weniger Rechenaufwand bis zur Zielgenauigkeit als Adam. Noch nicht gemessen.",
            "Stärkste Kontrolle: Adam mit sorgfältig getunter Lernrate.",
            "Risiko: Die lokale Lösung kann in schlechten Lösungen hängenbleiben; bei nichtlinearen Netzen ist sie nicht mehr exakt.",
            "Bekannt: Kleinste-Quadrate-Training einzelner Lagen (z. B. Extreme Learning, Layerwise Training)."]),
    ],
    "P6": [
        _f("Interferenz-Attention: das Problem", [
            "Attention mischt Werte mit positiven Gewichten (Softmax). Unwichtiges wird nur klein gemacht, nicht ausgelöscht.",
            "In der Quantenphysik können sich Wellen gegenseitig auslöschen: Interferenz.",
            "Frage: Kann ein Netz damit Störendes gezielt wegheben?"]),
        _f("So funktioniert es", [
            "Jeder Beitrag trägt eine Phase, also ein Vorzeichen oder einen Drehwinkel.",
            "Zuerst werden die Beiträge summiert, erst am Ende wird quadriert (Born-Regel).",
            "Beispiel: +1 und −1: Summe 0, Quadrat 0 (gelöscht). +1 und +1: Summe 2, Quadrat 4 (verstärkt).",
            "Ohne Phasen (erst quadrieren, dann summieren) wäre es immer 1 + 1 = 2.",
            "Nur die Reihenfolge Summe vor Quadrat erzeugt die Interferenz."], "z_a4_interferenz"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: bessere Genauigkeit als eine reelle Variante mit Vorzeichen und Quadrat danach. Noch nicht gemessen.",
            "Stärkste Kontrolle: reelle Variante mit Vorzeichen gleicher Parameterzahl.",
            "Ehrlich: Eine frühere Messung (r3) zeigte, dass Phase allein dem Quadrat gleichkommt.",
            "Neu ist nur die Summe vieler Phasen vor dem Quadrat; ob sie zählt, ist offen.",
            "Das ist eine klassische Rechnung mit Vorzeichen, kein Quantenvorteil."]),
    ],
    "P7": [
        _f("Lindblad-Rekurrenz: das Problem", [
            "Rekurrente Netze lesen Text Schritt für Schritt und tragen einen Zustand mit sich.",
            "Bei langen Folgen kann der Zustand explodieren oder verschwinden. Das Training wird instabil.",
            "Rein unitäre Rekurrenz (W12) verändert die Länge des Zustands nie, vergisst aber auch nie."]),
        _f("So funktioniert es", [
            "Offene Quantensysteme beschreibt die Lindblad-Gleichung: unitäre Drehung plus Dämpfung durch die Umgebung.",
            "Die Dämpfung wird bewusst eingebaut: Der Zustand wird bei jedem Schritt ein wenig verkleinert.",
            "Dadurch kann er nicht explodieren: jeder Schritt zieht ihn zusammen (kontraktiv).",
            "Alte Information klingt langsam ab, neue kommt hinzu. Das ist ein einstellbares Gedächtnis.",
            "Eine Zahl regelt, wie schnell vergessen wird."], "z_a4_lindblad"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: stabile Rekurrenz auch bei sehr langen Folgen. Noch nicht gemessen.",
            "Stärkste Kontrolle: LRU oder Mamba-artige Diagonal-Rekurrenz gleicher Zustandsgröße.",
            "Risiko: Dämpfung ähnelt dem, was LRU schon macht; der Unterschied könnte klein sein.",
            "Abgrenzung: W12 ist rein unitär, hier wird bewusst gedämpft. Die Wirkung ist klassisch."]),
    ],
    "P8": [
        _f("Dequantisierung: worum es geht", [
            "Quantencomputer sollen manche Rechnungen schneller können. Bei maschinellem Lernen wurde das oft versprochen.",
            "Ewin Tang (2018/19) zeigte: Für mehrere solche Algorithmen gibt es klassische Gegenstücke fast gleicher Geschwindigkeit.",
            "Dies nennt man Dequantisierung: Aus dem Quantenalgorithmus wird ein klassischer."]),
        _f("So nutzt QIRE den Gedanken", [
            "Die Quantenphysik liefert die Idee: z. B. Born-Regel, Hadamard-Mischung, Zufallsmessungen.",
            "Die Ausführung ist rein klassisch und läuft auf normalen Chips.",
            "Das ist ein quanten-inspirierter Vorteil, kein Quantenvorteil.",
            "Gerade die Dequantisierung zeigt: Solche Ideen können klassisch schnell sein.",
            "Das ist ein Rahmen der Arbeit, kein einzelner Versuch."], "z_a4_dequant"),
        _f("Wie der Rahmen geprüft wird", [
            "Jeder QIRE-Baustein wird gegen seine härteste klassische Kontrolle gemessen.",
            "Für jeden Baustein wird die Herkunft der Idee (Quelle) angegeben.",
            "Das verhindert, dass ein klassischer Effekt fälschlich als Quanteneffekt verkauft wird.",
            "Ehrlich: Findet eine Kontrolle dasselbe, ist der Baustein kein Gewinn."]),
    ],
    "F01": [
        _f("Lagen-Schranke: das Problem", [
            "Eine dichte Matrix mit n × n Einträgen hat n² frei lernbare Zahlen. Bei n = 8 sind das 64.",
            "Eine Lage aus Hadamard-Mischung und Diagonale hat nur n Zahlen (die Diagonale).",
            "Wie viele solcher Lagen braucht man, um eine beliebige Matrix gut zu treffen?",
            "Bekannt sind Fastfood (Le u. a. 2013) und ACDC (Moczulski u. a. 2016); eine saubere Schranke für feste Hadamard-Lagen mit z² dazwischen fehlt."]),
        _f("So funktioniert es", [
            "Zählen: k Lagen haben k · n lernbare Zahlen. Beispiel n = 8: k = 3 ergibt 24 statt 64.",
            "Bei k = n = 8 erreicht man wieder 64, also so viele Zahlen wie die dichte Matrix. Dort lohnt sich Sparen nicht mehr.",
            "Gesucht: Ab welchem k ist der Fehler klein genug, und wächst dieses k mit n?",
            "Test: Matrizen (n = 64 bis 1024) mit k = 1 bis 8 Lagen anpassen, Fehler gegen k auftragen.",
            "Vorbild Physik: Wie viele einfache Gatter braucht man für einen Zustand (Schaltkreistiefe)?"], "z_a4_lagen_zahl"),
        _f("Was dafür und was dagegen spricht", [
            "Hoffnung: wenige Lagen genügen, der Fehler fällt schnell mit k. Noch nicht gemessen.",
            "Stärkste Kontrolle: Parameterzählung gegen eine dichte Anpassung mit gleicher Parameterzahl (Low-Rank).",
            "Risiko: Zufällige dichte Matrizen sind schwer zu treffen; nur strukturierte werden gut gefunden.",
            "Ein beweisbares Ergebnis wäre neu, die Zählung selbst ist bekannt."]),
    ],
    "F02": [
        _f("Kernel-Sicht: das Problem", [
            "Man möchte verstehen, was der QIRE-Kopf mathematisch lernt, damit Theorie darauf anwendbar wird.",
            "Ein Kernel misst, wie ähnlich zwei Eingaben sind. Mit ihm lernt man, ohne die Merkmale zu sehen.",
            "Frage: Welcher Kernel steckt hinter Hadamard-Mischung plus z²?"]),
        _f("So funktioniert es", [
            "Zufällige Mischung, dann Quadrieren: Das Skalarprodukt der Merkmale ist im Mittel ein Kern vom Grad 2.",
            "Beispiel: a = (1, 2), b = (3, 1). a·b = 5, das Quadrat 25.",
            "Über Merkmale (a₁², √2·a₁a₂, a₂²) ergibt sich 9 + 12 + 4 = 25. Dieselbe Zahl.",
            "Dann ist der Kopf eine Kernel-Regression und deren Theorie gilt sofort.",
            "Grundlage: Rahimi/Recht 2007; der Fastfood-Kern bei Le 2013."], "z_a4_kernrechnung"),
        _f("Was dafür und was dagegen spricht", [
            "Test: Gram-Matrix der QIRE-Merkmale gegen den berechneten Grad-2-Kern; Abstand gegen Merkmalszahl.",
            "Stärkste Kontrolle: echte Kernel-Ridge-Regression mit demselben Kern.",
            "Risiko: Im tiefen Netz mit mehreren Lagen gilt die Gleichung nur für eine Lage.",
            "Das Ergebnis ist klassisch bekannt; neu wäre nur die Anwendung auf feste Hadamard-Mischung."]),
    ],
    "F03": [
        _f("Varianz-Garantie: das Problem", [
            "Man will ein Matrixprodukt A·B näherungsweise ausrechnen, ohne alle Summanden zu verarbeiten.",
            "Dafür zieht man nur s Summanden zufällig und rechnet daraus hoch (Stichprobe).",
            "Frage: Wie groß ist dabei der Fehler, abhängig von s?"]),
        _f("So funktioniert es", [
            "Gezogen wird mit Wahrscheinlichkeit ∝ z² (Born-Regel), mit Gewichten korrigiert. Das ergibt einen unverzerrten Schätzer.",
            "Unverzerrt heißt: Im Mittel stimmt das Ergebnis genau, nur zufällig streut es.",
            "Der Fehler fällt mit 1/√s: Vier Mal so viele Stichproben halbieren ihn.",
            "Schranke: ‖A‖·‖B‖/√s (Frieze/Kannan/Vempala 2004; Drineas u. a. 2006; Tang 2019).",
            "Gesucht: eine Schranke für unseren Fall mit Hadamard-Vormischung."], "z_a4_sampl_fehler"),
        _f("Was dafür und was dagegen spricht", [
            "Erwartung: Mit Vormischung ist die Verteilung flacher, die Schranke besser. Noch nicht gemessen.",
            "Test: Fehler gegen s, mit und ohne Vormischung, und mit Gleichverteilung als Kontrolle.",
            "Risiko: Die allgemeine Schranke ist schon bekannt; der Zugewinn durch Vormischung könnte klein sein.",
            "Schranken gelten im schlimmsten Fall; gemessene Fehler liegen oft deutlich darunter."]),
    ],
}
