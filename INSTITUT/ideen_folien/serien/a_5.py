"""Ausführliche Erklärfolien Gruppe 5: F04-F18, L01-L08. Format: dict(titel, punkte, bild)."""


def _f(titel, punkte, bild=None):
    return dict(titel=titel, punkte=punkte, bild=bild)


AUSFUEHRLICH = {
    "F04": [
        _f("F04 Das Problem: Wie wenige Bits genügen?", [
            "Ein Modell besteht aus Millionen Zahlen; jede braucht Speicher (16 Bit, 4 Bit, ...). Weniger Bits = kleineres Modell.",
            "Quantisieren heißt: jede Zahl auf das nächste Rasterwert runden. Dabei entsteht ein Rundungsfehler (Verzerrung D).",
            "Gibt es eine Mindestzahl Bits für einen vorgegebenen Fehler? Die Informationstheorie (Shannon) kennt diese Grenze.",
            "Nach zufälliger Hadamard-Drehung sehen Gewichte fast wie Gauß-Zufallszahlen aus (QuIP, QuaRot). Für sie ist die Grenze bekannt.",
        ]),
        _f("F04 So funktioniert es: Jedes Bit viertelt den Fehler", [
            "Beispiel: Zahl 0,37 im Bereich −1…+1. Mit 1 Bit gibt es 2 Rasterwerte, mit 2 Bit 4, mit 3 Bit 8.",
            "Mehr Rasterwerte = engeres Raster = kleinerer Abstand zum Orangen Punkt. Der Fehler sinkt mit jedem Bit.",
            "Shannon-Formel: D = σ²·2^(−2R). Ein Bit mehr (R+1) teilt den Fehler durch 4.",
            "Die Frage der Idee: Liegen unsere gedrehten Gewichte nahe an dieser Kurve, oder gibt es noch Luft?",
            "Quanten-Vorbild: Eine Messung liefert nur begrenzt Information pro Versuch (Kanalkapazität).",
        ], "z_a5_bits_schritt"),
        _f("F04 Was dagegen spricht", [
            "Die Grenze ist Lehrbuchwissen; neu ist nur der Test an unseren Köpfen.",
            "Reale Gewichte sind nur näherungsweise gaußsch; Ausreißer verschieben die Kurve.",
            "Praktische Quantisierer erreichen die Grenze meist nicht (Abstand je Bitzahl ist das Ergebnis).",
            "Status: Idee, keine Messung vorhanden.",
        ]),
    ],
    "F05": [
        _f("F05 Das Problem: Ab welcher Größe lohnt Struktur?", [
            "Bei dichten Netzen sinkt der Fehler (Verlust) mit der Parameterzahl wie ein Potenzgesetz (Kaplan 2020, Hoffmann 2022).",
            "Potenzgesetz heißt: doppelt so viele Parameter, Verlust sinkt um einen festen Faktor. Auf Log-Log-Papier ist das eine Gerade.",
            "Frage: Gilt das auch, wenn Schichten aus festen Hadamard-Blöcken bestehen? Ändert sich Steigung oder Höhe?",
            "Das wäre die Zahl, die sagt, ab welcher Modellgröße sich QIRE lohnt.",
        ]),
        _f("F05 So funktioniert es: Vier Größen, zwei Geraden", [
            "Man trainiert vier Modelle, jedes doppelt so groß wie das vorige, bei gleicher Datenmenge.",
            "Je Modell wird der Verlust notiert und im Log-Log-Bild aufgetragen; eine Gerade wird angepasst.",
            "Die Steigung ist der Exponent: wie schnell Größe sich auszahlt. Die Höhe ist der Vorfaktor.",
            "Dasselbe für dichte und Struktur-Netze; die beiden Geraden werden verglichen.",
            "Quanten-Vorbild: Energieniveaus lassen sich nach Rang ordnen; hier ordnen wir Modelle nach Größe.",
        ], "z_a5_potenz"),
        _f("F05 Warum es nützen könnte, was dagegen spricht", [
            "Nützlich: Parallele Geraden hießen, Struktur kostet nur einen festen Faktor. Gleiche Steigung wäre ein gutes Zeichen.",
            "Mit nur vier Größen ist die Gerade unsicher; Streuung über Zufallsstarts muss mitgemessen werden.",
            "Kontrolle: das dichte Netz mit gleicher Parameterzahl.",
            "Das Bild zeigt nur das Schema, keine Messwerte.",
        ]),
    ],
    "F06": [
        _f("F06 Das Problem: Nur ein Teil der Gewichte zählt", [
            "Lottery-Ticket-Idee (Frankle, Carbin 2019): In einem großen Netz steckt ein kleines Teilnetz, das allein gut trainiert.",
            "Man findet es durch Beschneiden (englisch Pruning): kleinste Gewichte werden auf null gesetzt.",
            "Frage hier: Wird das Teilnetz kleiner, wenn man vorher die Basis wechselt, also in der Hadamard-Basis beschneidet?",
            "Im neuen Raster ist die Energie gleichmäßiger verteilt, oder ungleichmäßiger. Beides wäre erlaubt, das Ergebnis entscheidet.",
        ]),
        _f("F06 So funktioniert es: Beschneiden, Zurückspulen, Wiederholen", [
            "Schritt 1: Netz trainieren. Schritt 2: Die betragsmäßig kleinsten Gewichte (z. B. ein Fünftel) streichen.",
            "Schritt 3: Die übrigen Gewichte auf ihre frühen Anfangswerte zurücksetzen und neu trainieren.",
            "Das wird mehrfach wiederholt; der Rest wird immer kleiner, bis die Genauigkeit einbricht.",
            "Test: dieselbe Schleife einmal in der Standard-Basis, einmal nach Hadamard-Drehung.",
            "Unterschied zu K06 und W14: Hier wird nach der Drehung per Größe beschnitten und neu gestartet.",
        ], "z_a5_lotto_kreis"),
        _f("F06 Erwartung und Risiken", [
            "Gewinn: Weniger gespeicherte Gewichte bei gleicher Genauigkeit.",
            "Risiko: Die Drehung verteilt Energie so gleichmäßig, dass nichts mehr \"klein\" ist; dann bleibt kaum etwas zum Streichen.",
            "Ehrliche Kontrolle: Beschneiden in der Standard-Basis ist bereits der starke Gegner.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "F07": [
        _f("F07 Das Problem: Dichte Matrix gegen Mischstufen", [
            "Eine dichte n×n-Matrix hat n² Zahlen. Billiger sind Butterfly-Matrizen: log n Stufen, jede mischt nur Paare von Zahlen.",
            "Bei Butterfly (Dao 2019) und Monarch (Dao 2022) werden die Paar-Drehwinkel gelernt und erreichen dichte Qualität.",
            "Hadamard ist derselbe Aufbau, nur mit festem Winkel 45° in jedem Paar.",
            "Quanten-Vorbild: Ein Schaltkreis aus Zwei-Qubit-Gattern; jedes Gatter wirkt nur auf ein Paar.",
        ]),
        _f("F07 So funktioniert es: Paare mischen, Stufe für Stufe", [
            "Vier Leitungen, zwei Stufen: Stufe 1 mischt (1,2) und (3,4), Stufe 2 mischt (1,3) und (2,4).",
            "Jedes Paar bekommt (a, b) → (a·cosθ − b·sinθ, a·sinθ + b·cosθ). Bei θ = 45° ist das Hadamard.",
            "Kosten: n·log n statt n² Zahlen; nur die Winkel θ sind Parameter, wenn sie lernbar sind.",
            "QIRE ist also ein Butterfly mit null freien Winkeln, plus Diagonale und z².",
        ], "z_a5_butterfly"),
        _f("F07 Die offene Frage", [
            "Wie viele Winkel müssen lernbar sein, damit die Qualität dichter Schichten erreicht wird? Test mit 0, 10, 50, 100 %.",
            "Wenn 0 % reicht, braucht QIRE keine Winkel-Parameter. Wenn nicht, zeigt die Kurve den Preis.",
            "Gegner: Butterfly/Monarch (bekannt, Dao) und die dichte Schicht.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "F08": [
        _f("F08 Das Problem: Warum kleine Modellklassen weniger auswendig lernen", [
            "Generalisierung heißt: gut auf neuen Daten, nicht nur auf den Trainingsdaten. Die Lücke Training–Test misst das.",
            "Je reicher die Modellklasse (je mehr Funktionen sie darstellen kann), desto leichter lernt sie Daten auswendig.",
            "Die Rademacher-Theorie (Bartlett, Mendelson 2002) misst diesen Reichtum als Kapazität; kleiner Reichtum = engere Lücke.",
            "Ein Struktur-Modell darf viele Funktionen nicht darstellen. Das ist ein Nachteil und ein Schutz zugleich.",
        ]),
        _f("F08 So funktioniert es und was erwartet wird", [
            "Wir messen für Modelle verschiedener Größe Trainings- und Testfehler; die Lücke wird gegen die Parameterzahl P aufgetragen.",
            "Theorie sagt grob: Lücke wächst mit √P. Im Log-Log-Bild ist die Steigung dann etwa ½.",
            "Frage: Liegt die Struktur-Linie unter der dichten bei gleichem P? Dann generalisiert sie besser.",
            "Mehrere Datensätze, mehrere Zufallsstarts, damit Zufall nicht täuscht.",
        ], "z_a5_luecke"),
        _f("F08 Was dagegen spricht", [
            "Eine enge Lücke hilft nichts, wenn schon der Trainingsfehler hoch ist (zu wenig Kapazität).",
            "Die √P-Aussage ist eine Obergrenze, kein genaues Gesetz.",
            "Das Bild zeigt nur die erhoffte Form, keine Messwerte.",
        ]),
    ],
    "F09": [
        _f("F09 Das Problem: z² macht nur Polynome", [
            "Ein Netz mit der Aktivierung z² berechnet nur Polynome der Eingabe (Leshno 1993): glatte Funktionen aus x, x², x³ ...",
            "Polynomgrad = höchste Potenz. Jede z²-Lage verdoppelt höchstens den Grad.",
            "Wie tief muss das Netz also sein, um eine Zielfunktion vom Grad 16 zu treffen? Das ist die Frage.",
            "Wichtig für Ehrlichkeit: Es zeigt, wo QIRE aufhört zu reichen.",
        ]),
        _f("F09 So funktioniert es: Gradzählung", [
            "Start x: Grad 1. Nach einer Lage z²: x² (Grad 2). Nach zwei: (x²)² = x⁴. Nach drei: x⁸.",
            "Allgemein höchstens Grad 2^L nach L Lagen: 4 Lagen genügen für Grad 16.",
            "Mischen vor dem Quadrieren ändert den Grad nicht, nur die Mischung der Terme.",
            "Test: Zielfunktionen Grad 2, 4, 8, 16 und Nicht-Polynome (|x|, tanh); kleinste Tiefe mit Fehler unter 1 %.",
            "Nicht-Polynome wie |x| gelingen nur näherungsweise, selbst mit vielen Lagen.",
        ], "z_a5_grad"),
        _f("F09 Was daraus folgt", [
            "Bekannter Gegner: ReLU-Netz, das Nicht-Polynome direkt darstellt.",
            "Wenn z² bei |x| oder tanh viel Tiefe braucht, hilft eine Born-Normierung (W09) als Nicht-Polynom-Schritt.",
            "Ehrliche Schranke, keine Konkurrenzzahl. Status: Idee, Theorie plus kleiner Test.",
        ]),
    ],
    "F10": [
        _f("F10 Das Problem: Auffälliges in Messreihen finden", [
            "Anomalie-Erkennung: In Sensordaten (Temperatur, Strom ...) sollen ungewöhnliche Abschnitte auffallen.",
            "Üblich: Ein Autoencoder lernt normale Fenster nachzubauen; große Nachbaufehler = Anomalie. Das braucht ein ganzes Netz.",
            "Datensätze zum Testen: NAB (Lavin, Ahmad 2015), SKAB.",
            "Auf kleinen Geräten zählt jede Rechenoperation je Fenster.",
        ]),
        _f("F10 So funktioniert es: Energie je Basismuster", [
            "Ein gleitendes Fenster (z. B. 16 Messwerte) wird mit Hadamard gemischt: Die Walsh-Muster sind Plus/Minus-Wellen.",
            "Jeder Koeffizient wird quadriert (z²): Das ist die Energie, die im Muster steckt.",
            "Normale Fenster haben ein typisches Energieprofil; es wird einmal gelernt.",
            "Passt das Profil nicht mehr (Abstand zu groß), ist es eine Anomalie. Quanten-Vorbild: Messung der Energie je Basiszustand.",
        ], "z_a5_anomalie"),
        _f("F10 Erwartung und Gegner", [
            "Vorteil: Nur Plus und Minus, keine Multiplikation, kein Rekonstruktionsnetz.",
            "Starker Gegner: Spektrum-Abstand mit FFT, gleiche Fensterlänge; er ist ähnlich billig.",
            "Bewertet wird mit F1 und AUC, Rechenschritte je Fenster werden mitgezählt.",
            "Status: Idee, keine Messung; das Bild ist ein Beispiel.",
        ]),
    ],
    "F11": [
        _f("F11 Das Problem: Die Vorverarbeitung ist teuer", [
            "Schlüsselwort-Erkennung (\"Hey ...\") läuft auf kleinen Geräten, z. B. Speech Commands mit 12 Klassen (Warden 2018).",
            "Der Ton wird zuerst in ein Spektrogramm umgerechnet (FFT, Mel-Skala, Logarithmus). Das kostet oft mehr als das Netz selbst.",
            "FFT braucht Sinus/Kosinus und Multiplikationen; auf Mikrocontrollern ist das spürbar.",
            "Frage: Reicht ein Ersatz nur aus Plus und Minus?",
        ]),
        _f("F11 So funktioniert es: Walsh statt Frequenz", [
            "Der Ton wird in kurze Blöcke geschnitten; jeder Block wird mit Hadamard gemischt.",
            "Danach wird jeder Wert quadriert (z²): Das ist die Energie je Walsh-Muster, ein Zeit-Frequenz-Bild ohne Multiplikation.",
            "Walsh-Muster sind Rechteckwellen, keine Sinuswellen. Sprache ist aber glatt: Das ist der Haken.",
            "Der Kopf dahinter bleibt gleich; verglichen wird nur das Frontend.",
            "Gegner: MFCC (Standard) und eine gelernte 1D-Faltung.",
        ], "z_a5_audio"),
        _f("F11 Erwartung und Risiken", [
            "Gemessen wird: Genauigkeit und Rechenoperationen je Sekunde Audio.",
            "Risiko: Walsh-Merkmale fassen Sprache schlechter als Frequenzen; dann sinkt die Genauigkeit.",
            "Selbst dann könnte der Preis bei sehr kleinen Geräten tragbar sein.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "F12": [
        _f("F12 Das Problem: Daten kleiner machen", [
            "Kompression verlustbehaftet: Bilder oder Sensordaten werden kleiner gespeichert, mit etwas Fehler.",
            "Transformcodierung: erst in eine andere Basis drehen, dann nur die großen Koeffizienten behalten (JPEG: DCT; Ahmed 1974).",
            "Hadamard geht schon lange, nur mit ±1; das braucht keine Multiplikation, ideal für Sensoren.",
            "Anders als W18 (Messbasis für Klassifikation) zählt hier die Rekonstruktion.",
        ]),
        _f("F12 So funktioniert es: Zahlenbeispiel zum Mitrechnen", [
            "Vier Werte: 8, 6, 2, 0. Hadamard-Zeilen: (+ + + +), (+ − + −), (+ + − −), (+ − − +).",
            "Koeffizienten: 16, 4, 12, 0. Zwei kleine (4 und 0) werden gestrichen.",
            "Zurückrechnen: Summe aus den Zeilen mal Koeffizient, geteilt durch 4: ergibt 7, 7, 1, 1.",
            "Statt vier Zahlen sind nur zwei gespeichert; der Fehler ist klein (Originalform bleibt erkennbar).",
        ], "z_a5_kompression"),
        _f("F12 Erwartung und Gegner", [
            "Gemessen wird PSNR (Bildqualität) gegen Bit pro Wert, ohne Entropiecodierung.",
            "Gegner: DCT (besser für glatte Bilder) und Haar-Wavelet.",
            "Erwartung ehrlich: Hadamard ist billiger zu rechnen, aber nicht besser komprimierend. Neu ist nur der Vergleich im selben Aufbau.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "F13": [
        _f("F13 Das Problem: Simulation durch gelernte Ersatzmodelle", [
            "PDEs (Differentialgleichungen) beschreiben Strömung, Wärme usw. Sie numerisch zu lösen ist teuer.",
            "Ein Surrogat ist ein Netz, das die Lösung direkt lernt. Fourier Neural Operators (Li 2021) mischen dafür per FFT.",
            "FFT rechnet mit komplexen Zahlen (cos/sin). Hadamard + z² wäre alles reell und billiger.",
            "Quanten-Vorbild: Zeitentwicklung als lineare Abbildung eines Zustands.",
        ]),
        _f("F13 So funktioniert es: Sprünge mögen Treppen", [
            "Strömungen haben oft scharfe Fronten (Stoß). Fourier-Wellen schwingen um einen Sprung herum (Gibbs-Effekt).",
            "Walsh-Funktionen sind selbst Treppen und können Sprünge auf dem Raster exakt abbilden.",
            "Die Schicht: Hadamard-Mischung, gelernte Gewichte je Walsh-Muster, zurückdrehen.",
            "Tests: Burgers (Stoß) und Darcy aus PDEBench (Takamoto 2022).",
        ], "z_a5_front"),
        _f("F13 Erwartung und Risiken", [
            "Gemessen: relativer L2-Fehler, FNO gegen QIRE-Operator bei gleichen Parametern.",
            "Hoffnung: Walsh gewinnt bei Stößen. Risiko: bei glatten Lösungen (Darcy) ist Fourier klar besser.",
            "Die Grafik ist ein Schema, kein Messergebnis. Status: Idee, keine Messung.",
        ]),
    ],
    "F14": [
        _f("F14 Das Problem: Einbettungstabellen fressen Speicher", [
            "Empfehlungssysteme (z. B. DLRM, Naumov 2019) geben jeder Nutzer- und Produkt-ID einen Vektor: die Einbettung.",
            "Alle Vektoren stehen in einer Tabelle; bei Millionen IDs ist sie größer als der ganze Rest des Modells.",
            "Bekannte Sparer: Hash-Trick (Weinberger 2009), Kronecker-Zerlegung (W13 für Wörter).",
            "Verwandt mit K03, aber hier für IDs und gemessen an der Klickgüte (AUC).",
        ]),
        _f("F14 So funktioniert es: Berechnen statt Speichern", [
            "Beispiel ID 5: Nimm Zeile 5 der Hadamard-Matrix, eine feste Folge aus + und −. Sie wird bei Bedarf berechnet.",
            "Multipliziere sie mit einem kleinen gelernten Vorzeichen-Muster; das ergibt den Vektor der ID.",
            "Gespeichert wird nur das kleine Muster, nicht eine Zeile je ID.",
            "Zwei IDs haben verschiedene Zeilen; Hadamard-Zeilen sind zueinander unabhängig (orthogonal).",
        ], "z_a5_id_zeile"),
        _f("F14 Erwartung und Gegner", [
            "Gemessen: AUC auf MovieLens bzw. Criteo-Stichprobe gegen Tabellenbytes.",
            "Gegner: volle Tabelle, Hash-Trick, Kronecker.",
            "Risiko: Alle Vektoren sind nur durch wenige Zahlen gesteuert; ähnliche Nutzer lassen sich schlecht darstellen.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "F15": [
        _f("F15 Das Problem: Graphen glätten", [
            "Ein Graph hat Knoten (Menschen, Atome) und Kanten (Beziehungen). Aufgaben: Knoten sortieren, Moleküle bewerten.",
            "Graph-Faltung (Kipf, Welling 2017) filtert Signale in der Eigenbasis des Graphen, z. B. glättet sie benachbarte Werte.",
            "Eigenbasis bestimmen ist teuer. Für den Hyperwürfel-Graphen ist sie genau die Hadamard-Basis.",
            "Anders als D5 (Quantenspaziergang als Ausbreitung) geht es um Filter.",
        ]),
        _f("F15 So funktioniert es: Filtern in drei Schritten", [
            "Beispiel Hyperwürfel: Knoten sind Bitfolgen (00, 01, 10, 11); Kanten verbinden Folgen, die sich in einem Bit unterscheiden.",
            "Schritt 1: Signal der Knoten mit Hadamard (schnelle Walsh-Transformation) in Muster zerlegen.",
            "Schritt 2: Je Muster einen Faktor lernen, z. B. tiefe behalten, hohe abschwächen.",
            "Schritt 3: Zurückdrehen. Das kostet n·log n statt n².",
            "Echte Graphen müssen erst in einen Hyperwürfel eingebettet werden.",
        ], "z_a5_wuerfel"),
        _f("F15 Erwartung und Risiken", [
            "Gemessen: Cora/Citeseer (Knoten) und ZINC (Moleküle) gegen GCN bei gleicher Parameterzahl.",
            "Risiko: Die Einbettung in den Würfel verzerrt echte Nachbarschaften; Erfolgsaussicht daher niedrig.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "F16": [
        _f("F16 Das Problem: Fehler in Nachrichten finden", [
            "Fehlerkorrektur: Beim Übertragen kippen Bits. Ein Code fügt Redundanz hinzu, damit man sie reparieren kann.",
            "Reed-Muller-Code erster Ordnung: Die Codewörter sind Zeilen der Hadamard-Matrix (mit ±). Er wird seit den 1960ern benutzt.",
            "Decodieren heißt: aus dem gestörten Empfang das gesendete Codewort raten.",
            "Quanten-Vorbild: Das Syndrom (Fehlermuster) messen und daraus den Fehler lesen.",
        ]),
        _f("F16 So funktioniert es: Das größte Hadamard-Signal gewinnt", [
            "Der empfangene Vektor wird mit der schnellen Hadamard-Transformation mit allen Codewörtern gleichzeitig verglichen.",
            "Jeder Koeffizient sagt, wie stark der Empfang einem Codewort ähnelt. Das Codewort mit dem größten Betrag gewinnt.",
            "Hart: nur das Maximum zählt. Weich: Wahrscheinlichkeit p ~ z² gibt zusätzlich eine Zuversicht.",
            "Diese Maschine (Green-Maschine) ist Stand der Technik; das QIRE-Lesen entspricht ihr fast eins zu eins.",
        ], "z_a5_decoder"),
        _f("F16 Weiche Entscheidung: Warum z² nützlich ist", [
            "Beispielwerte: Wird z² normiert, ergibt es eine Verteilung p mit Summe 1: Wie sicher ist das Maximum?",
            "Die Zuversicht kann an eine nächste Stufe weitergegeben werden; das kann Fehler senken.",
            "Bei Oberflächencode-Syndromen gibt es neuronale Decoder (Torlai, Melko 2017); Gegner PyMatching (Higgott 2022).",
            "Gemessen: Blockfehlerrate gegen Rauschen; Maximum-Likelihood ist die Messlatte.",
            "Status: Idee, keine Messung.",
        ], "z_a5_decoder_weich"),
    ],
    "F17": [
        _f("F17 Das Problem: Privat mitteln", [
            "Viele Geräte schicken Vektoren (z. B. Modellverbesserungen); der Server bildet den Mittelwert.",
            "Differential Privacy (Dwork 2006): Es wird Rauschen addiert, damit keine Einzelperson erkennbar ist. Der Parameter ε regelt die Stärke.",
            "Wie viel Rauschen nötig ist, hängt vom größten Wert im Vektor ab. Ausreißer zwingen zu viel Rauschen.",
            "Mehr Rauschen = ungenauer Mittelwert.",
        ]),
        _f("F17 So funktioniert es: Erst drehen, dann Rauschen", [
            "Eine zufällige Hadamard-Rotation verteilt eine Spitze auf alle Einträge: Der größte Wert sinkt, die Gesamtenergie bleibt.",
            "Das Rauschen richtet sich nach dem größten Wert (gestrichelte Linie): kleinerer Maximalwert, weniger Rauschen.",
            "Der Server dreht den Mittelwert zurück; die Rotation ist bekannt und ändert die Privatsphäre-Garantie nicht.",
            "Bekannt aus Suresh 2017 und Konečný 2016; hier wird der Gewinn gemessen.",
        ], "z_a5_ausreisser_dp"),
        _f("F17 Erwartung und Kontrolle", [
            "Gemessen: Mittelwertfehler gegen ε und gegen Bits je Wert, mit und ohne Rotation, Vektoren mit Ausreißern.",
            "Kontrolle: reines Gauß-Rauschen ohne Rotation. Bei gleichmäßigen Vektoren ist kein Gewinn zu erwarten.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "F18": [
        _f("F18 Das Problem: Ähnliches schnell finden", [
            "Ähnlichkeitssuche: Zu einem Bild oder Text sollen die ähnlichsten Einträge aus Millionen gefunden werden.",
            "Ein Eintrag ist ein langer Zahlenvektor; Vergleichen kostet viele Rechenschritte und Speicher.",
            "Trick: Jeden Vektor in eine kurze Bitfolge verwandeln (SimHash, Charikar 2002; Ailon, Chazelle 2006).",
            "Ähnliche Vektoren bekommen ähnliche Bitfolgen.",
        ]),
        _f("F18 So funktioniert es: Mischen, Vorzeichen, Zählen", [
            "Vektor mit Fastfood-Mischung und Zufallsvorzeichen durchmischen; dann zählt nur das Vorzeichen jedes Werts: + = 1, − = 0.",
            "Zwei Bitfolgen werden Stelle für Stelle verglichen; die Zahl der Unterschiede ist der Hamming-Abstand.",
            "Beispiel im Bild: Die Folgen unterscheiden sich an 2 von 8 Stellen: sehr ähnlich.",
            "Auf dem Rechner geht das mit einem einzigen Befehl (XOR plus Popcount).",
        ], "z_a5_popcount"),
        _f("F18 Erwartung und Gegner", [
            "Gemessen: Recall@10 (wie viele echte Nachbarn gefunden) gegen Bytes je Vektor, auf SIFT1M und GloVe.",
            "Vorteil: Fastfood-Mischung baut den Index schnell und ohne gespeicherte Matrix.",
            "Gegner: SimHash mit dichter Zufallsmatrix und Produktquantisierung (Jégou 2011).",
            "Verwandt mit K11 (Fliegen-Hash), hier ohne Klassifikation. Status: Idee, keine Messung.",
        ]),
    ],
    "L01": [
        _f("L01 Das Problem: Ausreißer verderben die 4-Bit-Rundung", [
            "Sprachmodelle rechnen mit Aktivierungen (Zwischenwerten). Weniger Bit = weniger Speicher und schnellere Rechnung.",
            "Bei 4 Bit gibt es nur 16 Stufen. Eine einzige große Zahl legt den Wertebereich fest; die vielen kleinen fallen auf dieselbe Stufe.",
            "Solche Ausreißer-Kanäle sind in Sprachmodellen bekannt.",
            "Bekannte Antwort: SmoothQuant (Xiao 2023) und Drehungen (QuaRot, SpinQuant).",
        ]),
        _f("L01 So funktioniert es: Spitze auf alle verteilen", [
            "Eine feste Hadamard-Drehung mischt alle Kanäle: Aus einer großen Zahl werden viele mittlere.",
            "Beispiel: Kanalwerte 0,4 0,3 0,5 0,3 6,0 ...: Nach der Drehung ist der Größte deutlich kleiner, die Energie bleibt gleich.",
            "Jetzt passt das 16-Stufen-Raster für alle; der Rundungsfehler sinkt.",
            "Die Drehung kann in die Gewichte eingerechnet werden, also fast kostenlos.",
            "Quanten-Vorbild: Vor der Messung in eine passende Basis drehen.",
        ], "z_a5_ausreisser_akt"),
        _f("L01 Messung und Gegner", [
            "Gemessen wird Perplexität (Verwirrung des Modells, kleiner ist besser) bei W4A4, gleiche Bytes.",
            "Gegner: SmoothQuant und ungedreht mit Pro-Token-Skala. Das Verfahren selbst ist aus QuaRot/SpinQuant bekannt.",
            "Neu wäre nur der byte-faire Vergleich im kleinen deutschen Modell.",
            "Status: Idee, keine eigene Messung. Das Bild ist ein Beispiel.",
        ]),
    ],
    "L02": [
        _f("L02 Das Problem: Wie wird das nächste Wort gewählt?", [
            "Das Modell gibt für jedes Wort eine Zahl (Logit). Daraus wird eine Wahrscheinlichkeit; dann wird gewürfelt.",
            "Üblich: Softmax, also exp(Logit), mit einer Temperatur zum Glätten. Dazu Top-p (Holtzman 2020), Typical Sampling (Meister 2023).",
            "Wahl der Form entscheidet, wie mutig oder wiederholend der Text wird.",
            "Quanten-Vorbild: Born-Regel, Wahrscheinlichkeit = Amplitude².",
        ]),
        _f("L02 So funktioniert es: Quadrat statt Exponential", [
            "Beispiel mit vier Wörtern, Werten 3, 2, 1 und ½: Quadrate 9, 4, 1, ¼, Summe 14,25.",
            "Wahrscheinlichkeiten: 63 %, 28 %, 7 %, 2 %. Softmax liefert andere Anteile; der Rand fällt anders ab.",
            "Quadrat wächst langsamer als exp: Der Rand wird nicht so stark abgeschnitten, zumindest bei kleinen Werten.",
            "Gewürfelt wird dann wie gewohnt aus dieser Verteilung.",
        ], "z_a5_born_ziehung"),
        _f("L02 Erwartung und Risiken", [
            "Gemessen: MAUVE und Wiederholungsrate bei gleicher Entropie.",
            "Gegner: Temperatur, Top-p, Typical Sampling. Es zählt, ob Born eine eigene Qualität gewinnt, nicht bloß eine andere Temperatur.",
            "Die Erwartung ist sehr niedrig; Quadrat ist nur eine weitere Form der Gewichtung.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "L03": [
        _f("L03 Das Problem: Ein Wort pro Schritt ist langsam", [
            "Sprachmodelle erzeugen Text Wort für Wort. Jeder Schritt lädt das ganze Modell aus dem Speicher; das ist das Nadelöhr.",
            "Medusa (Cai 2024): Zusatzköpfe raten die nächsten zwei bis vier Wörter im Voraus.",
            "Das Hauptmodell prüft alle Vorschläge in einem Schritt; richtige werden übernommen.",
            "Jeder Zusatzkopf ist bisher eine dichte Schicht und kostet Speicher.",
        ]),
        _f("L03 So funktioniert es: Strukturköpfe", [
            "Hier besteht jeder Kopf aus Fastfood-Mischung plus z²; er hat nur wenige Parameter.",
            "Beispiel im Bild: Nach „Der Hund“ rät Kopf 0 „läuft“ (normal), Kopf 1 bis 3 raten „schnell durch den“.",
            "Das Modell prüft die Kette; gilt „schnell“ noch, wird gekürzt weitergeprüft. Angenommen wird, was stimmt.",
            "Zusatzköpfe lassen sich schnell nachtrainieren, die Last des Hauptmodells bleibt.",
        ], "z_a5_medusa"),
        _f("L03 Erwartung und Gegner", [
            "Gemessen: Akzeptierte Wörter pro Schritt und Zusatzparameter.",
            "Gegner: dichte Medusa-Köpfe bei gleicher Parameterzahl.",
            "Risiko: Mit wenig Parametern raten die Köpfe schlechter; weniger Wörter pro Schritt.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "L04": [
        _f("L04 Das Problem: Die letzte Schicht ist riesig", [
            "Die Ausgabeschicht bildet d Zahlen auf alle V Wörter des Vokabulars ab: eine d×V-Matrix.",
            "Bei kleinen Modellen ist sie oft ein Viertel aller Gewichte.",
            "Bekannte Sparer: niedriger Rang, adaptives Softmax (Grave 2017), geteilte Matrix mit der Eingabe.",
            "Fastfood (Le 2013) ersetzt dichte Matrizen durch feste Mischung und Diagonalen.",
        ]),
        _f("L04 So funktioniert es: Diagonalen statt Fläche", [
            "Ein Fastfood-Block ist: Diagonale, Hadamard, Permutation, Diagonale, Hadamard. Gelernt werden nur die Diagonalen.",
            "Dichte Matrix: d·V Zahlen (Fläche). Fastfood: einige Diagonalen der Länge V (Linie).",
            "Mehrere Blöcke übereinander ergeben d Ausgaben für alle V Wörter.",
            "Gelernt wird nur der kleine Rest; die Mischung selbst kostet keinen Speicher.",
        ], "z_a5_ausgabe_flaeche"),
        _f("L04 Erwartung und Risiken", [
            "Gemessen: Perplexität gegen Ausgabe-Bytes.",
            "Gegner: niedriger Rang, adaptives Softmax, geteilte dichte Matrix.",
            "Risiko: Die Wortwahl ist fein; die dichte Matrix lernt Wort-Besonderheiten, die Diagonalen vielleicht nicht.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "L05": [
        _f("L05 Das Problem: Die Einbettungstabelle ist groß", [
            "Jedes Wort bekommt einen Vektor; alle zusammen bilden die Einbettungstabelle mit V Zeilen.",
            "Bei kleinen Modellen ist sie ein großer Teil des Speichers.",
            "Bekannte Sparer: Hash-Einbettungen (Svenstrup 2017), Bloom-Einbettungen (Serrà 2017), niedriger Rang.",
            "Verwandt mit F14, hier aber für Wörter im Sprachmodell.",
        ]),
        _f("L05 So funktioniert es: Zeile aus der Wortnummer berechnen", [
            "Wort Nr. 5 bekommt als Basisvektor die Hadamard-Zeile 5, eine feste Folge aus + und −. Sie wird berechnet, nicht gespeichert.",
            "Davor sitzt eine kleine gelernte Diagonale, die die Zeile anpasst.",
            "Verschiedene Wörter haben verschiedene Zeilen, die sich nicht stören (orthogonal).",
            "Quanten-Vorbild: Hadamard-Zeilen als Basiszustände, ein Zustand je Wort.",
        ], "z_a5_walsh_wort"),
        _f("L05 Erwartung und Risiken", [
            "Gemessen: Perplexität gegen Einbettungs-Bytes.",
            "Gegner: Hash-Einbettung, niedriger Rang, kleineres Vokabular.",
            "Risiko: Ähnliche Wörter haben keine ähnlichen Zeilen; das Modell muss das über die Diagonale lernen.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "L06": [
        _f("L06 Das Problem: Die Aufmerksamkeit hat eine eigene Ausgabematrix", [
            "Der Aufmerksamkeitsblock (Attention) hat mehrere Köpfe; jeder sucht eigene Zusammenhänge.",
            "Danach werden die Köpfe über eine dichte Ausgabematrix zusammengeführt.",
            "Sie macht etwa ein Viertel der Aufmerksamkeitsgewichte aus.",
            "Verwandt: strukturierte Schichten wie Monarch (Dao 2022) und Fastfood.",
        ]),
        _f("L06 So funktioniert es: Feste Mischung über die Köpfe", [
            "Statt der dichten Matrix mischt eine feste Hadamard-Matrix die Köpfe: Jeder Ausgang ist Summe/Differenz der Köpfe.",
            "Dahinter sitzt eine gelernte Diagonale (ein Faktor je Kanal).",
            "Quanten-Vorbild: Mischung der Teilsysteme (verschränkende Gatter).",
            "Die Hälfte der Kosten und eine Viertel der Aufmerksamkeitsgewichte fallen weg.",
        ], "z_a5_koepfe_mix"),
        _f("L06 Erwartung und Gegner", [
            "Gemessen: Perplexität gegen Parameter.",
            "Gegner: dichte Ausgabematrix, Monarch-Matrix, weniger Köpfe.",
            "Risiko: Wenige Köpfe (z. B. vier) ergeben nur kleine Mischblöcke; Mischkraft begrenzt.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "L07": [
        _f("L07 Das Problem: Zwei Tabellen für dasselbe", [
            "Ein Sprachmodell hat vorn eine Einbettung (Wort → Vektor) und hinten eine Ausgabe (Vektor → Wort).",
            "Press und Wolf (2017) teilen beide in einer Tabelle: halber Speicher.",
            "Doch Eingabe und Ausgabe haben verschiedene Aufgaben; Teilen zwingt sie zu gleichem Lesen.",
            "Quanten-Vorbild: Ein Zustand wird in zwei Messbasen gelesen.",
        ]),
        _f("L07 So funktioniert es: Schlüssel macht das Lesen verschieden", [
            "Die Eingabe liest die Tabelle direkt. Die Ausgabe liest sie nach einer festen Hadamard-Drehung mit eigener Vorzeichen-Diagonale.",
            "Der Schlüssel (H·D) kostet nur die Vorzeichen, keine Tabelle.",
            "So ist die gemeinsame Tabelle für Eingabe und Ausgabe aus anderem Blickwinkel zu sehen.",
            "Die Tabelle wird nur einmal gespeichert; der Schlüssel ist fest.",
        ], "z_a5_teilen_schluessel"),
        _f("L07 Erwartung und Kontrolle", [
            "Gemessen: Perplexität bei halbem Einbettungsspeicher.",
            "Vergleich: geteilt mit Schlüssel, geteilt ohne Schlüssel, getrennt (doppelter Speicher).",
            "Risiko: Die feste Drehung bringt nichts, wenn das Modell sich selbst anpasst; dann bleibt es beim einfachen Teilen.",
            "Status: Idee, keine Messung.",
        ]),
    ],
    "L08": [
        _f("L08 Das Problem: Schwierige Stellen brauchen mehr Rechenzeit", [
            "Ein Byte-Modell liest Text Buchstabe für Buchstabe; das ist lang. Tokens (Wortstücke) verkürzen den Text, brauchen aber eine feste Tabelle.",
            "Entropie-Patching (Byte Latent Transformer, Pagnoni 2024): Buchstaben werden zu Gruppen (Patches) zusammengefasst, Länge je nach Unsicherheit.",
            "Entropie ist hier das Maß, wie unsicher das nächste Byte ist.",
            "Deutsche Komposita (Donaudampfschiff) sind lang, aber vorhersagbar; Wortgrenzen sind unsicher.",
        ]),
        _f("L08 So funktioniert es: Schnitt bei Unsicherheit", [
            "Ein kleines Modell misst für jedes Byte die Unsicherheit des nächsten.",
            "Steigt sie über einen Schwellwert (rote Linie), beginnt ein neuer Patch (orange Schnitte).",
            "Das große Modell rechnet nur über Patches: weniger Schritte in vorhersagbaren Strecken, mehr an den Wortgrenzen.",
            "Quanten-Vorbild: Messung bricht ab, wo es unsicher wird.",
        ], "z_a5_patch_schnitt"),
        _f("L08 Erwartung und Gegner", [
            "Gemessen: Perplexität pro FLOP (Rechenaufwand), deutsche Texte.",
            "Gegner: feste Patch-Länge und BPE-Tokens.",
            "Neu wäre nur die Anpassung an deutsche Komposita; das Verfahren ist bekannt.",
            "Das Bild ist schematisch. Status: Idee, keine Messung.",
        ]),
    ],
}
