"""Einzige Quelle für den Sprechinhalt des AG-Vortrags (Stand 07.12.2026).

Wird von baue_folien.py (Sprechernotizen) und baue_handout.py (Handout) gelesen.
Zahlen stehen genau wie in den Bildern (bilder.py, KERNAUSSAGE_2026-11-15.md, LABORBUCH).
Kernaussage: quanten-inspirierter Vorteil bei Parametern und Speicher, kein Quantenvorteil.
"""

# (Abschnittsname, Minuten, [Bild-Dateinamen in Reihenfolge])
ABSCHNITTE: list[tuple[str, int, list[str]]] = [
    ("Idee", 5, ["f01_titel.png", "f02_problem.png", "f03_inspiration.png", "f04_idee.png"]),
    ("Stand", 7, ["f05_aequivalenz.png", "f06_struktur.png", "f07_fashion.png", "f08_zeit.png", "f09_sprache.png"]),
    ("Probleme", 5, ["f10_kein_quanten.png", "f11_cifar.png", "f12_frueh.png", "f13_arbeitsweise.png"]),
    ("Ziel bis Januar", 3, ["f14_offen.png", "f15_zeitstrahl.png", "f16_kernsatz.png"]),
]

STICHPUNKTE: dict[str, list[str]] = {
    "f01_titel.png": [
        "Ich heiße Malte; mein Projekt heißt QIRE.",
        "Ziel: eine KI, die mit viel weniger Speicher und Rechenzeit auskommt.",
        "Idee kommt aus der Quantenphysik, ist aber „quanten-inspiriert“: gerechnet wird ganz normal auf dem Computer.",
        "Das Muster rechts ist die feste Mischung, um die es geht; dazu gleich mehr.",
        "Ablauf: Idee (5 min), Stand (7 min), Probleme (5 min), Ziel bis Januar (3 min).",
    ],
    "f02_problem.png": [
        "Eine Schicht eines Netzes hat N × N gelernte Zahlen.",
        "N = 256: 65.536 Zahlen. N = 1.024: 1,05 Mio. N = 4.096: 16,8 Mio.",
        "Doppelt so breit heißt viermal so viele Zahlen: wächst sehr schnell.",
        "Mehr Zahlen heißt mehr Speicher, mehr Strom, mehr Training.",
        "Frage: Muss man wirklich jede Zahl lernen?",
    ],
    "f03_inspiration.png": [
        "Inspiration: ein Quantenschaltkreis mit Eingabe, Mischen, Messen.",
        "Das Gatter H mischt die Qubits; danach wird gemessen.",
        "Gemessen wird |z|², die Wahrscheinlichkeit (Born-Regel).",
        "Vorbild: Pérez-Salinas et al. 2020 (Daten wieder einspeisen).",
        "Wichtig: Ich baue keinen Quantencomputer, ich nutze nur das Muster mischen, dann quadrieren.",
    ],
    "f04_idee.png": [
        "Links: dichte Schicht, jede Zahl gelernt, N² Parameter.",
        "Rechts: festes Muster aus +1 und −1 (Hadamard-Matrix), nichts gelernt: 0 Parameter.",
        "Fastfood-Verfahren: rechnet die Mischung schnell, N log N statt N² Rechnungen.",
        "Idee: feste Mischung plus eine Nichtlinearität statt gelernter Schicht.",
        "Das Muster ist nicht neu (Fastfood, 2013); neu ist mein sauberer Vergleich.",
    ],
    "f05_aequivalenz.png": [
        "Erste Frage: Bringt Lernen der Mischung etwas? Antwort: nein.",
        "Gelernte QIRE-Zelle gegen feste Mischung: +0,18 pp (MNIST) und +0,10 pp (Fashion).",
        "Gelernte gegen zufällige Winkel: +0,22 und +0,07 pp. Fastfood gegen feste Mischung: +0,09 und +0,01 pp.",
        "Alle Punkte liegen im grauen Band ±0,5 pp: praktisch gleich gut.",
        "20 Seeds je Vergleich, Balken sind 90-%-KI (Lauf I-038).",
    ],
    "f06_struktur.png": [
        "Woher kommt der Gewinn? Aus Mischung plus Nichtlinearität.",
        "Ohne Mischung (Pixel direkt): 2,84 pp (MNIST) und 1,43 pp (Fashion) schlechter als Mischung + Quadrat.",
        "Nur Mischung ohne Nichtlinearität: 2,21 und 1,27 pp schlechter.",
        "Mit |z| statt Quadrat nur 0,35 pp (MNIST) und 0,00 pp (Fashion) schlechter; ReLU und tanh liegen dazwischen.",
        "Also: Das Quadrat der Quantenphysik ist nicht besonders, jede brauchbare Nichtlinearität geht fast genauso.",
    ],
    "f07_fashion.png": [
        "Auf Fashion-MNIST ersetzt die feste Mischung eine Schicht mit 16,8 Mio. gelernten Parametern.",
        "Gelernte Parameter: dicht 16,8 Mio., fest (Fastfood) 0.",
        "Genauigkeit: dicht 88,9 %, fest 89,2 %: Unterschied +0,23 pp, gleich gut.",
        "15 Seeds, 90-%-KI (Läufe I-042 und I-042-r).",
        "Das ist der Kern: gleiche Leistung bei null gelernten Mischparametern.",
    ],
    "f08_zeit.png": [
        "Wird es auch schneller? Erst ab einer Mindestbreite.",
        "Bei N = 16.384: 88× schneller bei einem Beispiel, 7,7× bei 64 Beispielen.",
        "Unten klein ist die dichte Schicht schneller; laut Bild dreht es bei etwa N = 1.024 (ein Beispiel) bis 2.048 (64 Beispiele); sicher ab N = 4.096.",
        "Gemessen auf der CPU mit einem Thread (Lauf I-041), nicht auf einer Grafikkarte.",
    ],
    "f09_sprache.png": [
        "Übertragung auf ein kleines Sprachmodell (Zeichen für Zeichen).",
        "Fehler in Bit je Zeichen: dicht 2,08, dicht mit gleichem Rechenaufwand 2,09, Fastfood 2,14.",
        "FFN-Parameter: dicht 8,40 Mio., dicht (gleicher Rechenaufwand) 2,38 Mio., Fastfood 43 k.",
        "Fastfood ist 0,065 Bit schlechter (2,144 gegen 2,079), braucht aber rund 200× weniger Parameter als das dichte Modell.",
        "Ehrlich: kompakter, nicht besser (Lauf I-045-v5, 8 Seeds).",
    ],
    "f10_kein_quanten.png": [
        "Problem 1: Ein Quantenschaltkreis ist hier nur Hadamard-Matrix mal Vektor.",
        "Das kann ein normaler Computer nachrechnen (klassisch erklärbar, Lauf I-038).",
        "Darum: kein Quantenvorteil belegt; ich sage „quanten-inspirierter Vorteil“.",
        "Gelernt: Eine schöne Idee muss man zuerst ehrlich auf den einfachsten Grund zurückführen.",
    ],
    "f11_cifar.png": [
        "Problem 2: Auf CIFAR-10 (Farbfotos) versagt die feste Mischung.",
        "Genauigkeit: dicht 55,3 %, Fastfood 49,0 %: −6,33 pp.",
        "Zum Vergleich Fashion-MNIST: +0,23 pp, gleichauf.",
        "Grund: Auf Rohpixeln fehlen gute Merkmale; die feste Mischung funktioniert nur hinter guten Merkmalen.",
        "Gelernt: Ein Ergebnis auf einem Datensatz gilt nicht automatisch für alle; ich muss die Grenze nennen.",
    ],
    "f12_frueh.png": [
        "Problem 3: Ein früher Vorsprung im Sprachmodell war eine Täuschung.",
        "Bei 1.000 Trainingsschritten liegt Fastfood vorn; bei 4.000 und 16.000 liegt das dichte Modell vorn.",
        "Der 1.000-Schritte-Punkt stammt aus einem anderen Lauf (I-045-v2, 10 Seeds); 4.000 und 16.000 aus I-045-v5 (8 Seeds).",
        "Bei 16.000 Schritten: dicht 2,07, Fastfood 2,18 Bit je Zeichen (I-045-v5: 2,070 gegen 2,176).",
        "Gelernt: Nicht zu früh freuen; erst bei vollem Training vergleichen und dem Vergleich nicht den Lauf wechseln lassen.",
    ],
    "f13_arbeitsweise.png": [
        "Problem 4: wenig Rechenzeit, deshalb strenge Regeln.",
        "Ablauf immer gleich: Vorregistrierung, Lauf, Auswertung, Laborbuch.",
        "Gerechnet wird auf 4 Kernen, auf meinem PC und auf Raven, dem Rechenzentrum.",
        "Auch Fehlschläge stehen im Laborbuch.",
        "59 Versuche abgeschlossen: das zählt alle erledigten Agenda-Punkte, nicht nur die erfolgreichen.",
        "Gelernt: Feste Regeln vor dem Rechnen schützen mich davor, mir Ergebnisse schönzureden.",
    ],
    "f14_offen.png": [
        "I-053 ist offen: Stimmt der frühere Vorsprung des Strukturkopfs im Bildnetz? Ergebnis steht aus.",
        "I-043-1B fertig: Fastfood-Adapter im 1-Mrd.-Sprachmodell knapp schlechter als LoRA (−0,002 nats).",
        "I-050 und I-051 fertig: Beim Komprimieren auf 2 Bit hilft die Mischung.",
        "Alle drei sind vorregistriert; was herauskommt, schreibe ich so auf, wie es ist.",
    ],
    "f15_zeitstrahl.png": [
        "Heute ist der 07.12.; gerechnet wird bis zum Rechenschluss am 03.01., auch über Weihnachten (Raven).",
        "Danach nur noch schreiben: Abgabe der Arbeit im Januar, Datum noch offen.",
        "Regionalwettbewerb im Februar, Landeswettbewerb im April (Termine noch offen).",
        "Bundesfinale 27.–30.05.",
    ],
    "f16_kernsatz.png": [
        "Kernsatz: 16,8 Mio. gelernte Zahlen gleich gut wie 0 Mischparameter.",
        "Das ist ein quanten-inspirierter Vorteil bei Parametern und Speicher, kein Quantenvorteil.",
        "Er gilt hinter guten Merkmalen (Fashion), nicht auf CIFAR-Rohpixeln.",
        "Im Sprachmodell ist die Struktur kompakter, aber nicht besser.",
        "Die Bausteine sind bekannt (Fastfood); mein Beitrag ist der ehrliche, vorregistrierte Vergleich.",
        "Fragen?",
    ],
}

# Begriffe, die auf dieser Folie zum ersten Mal vorkommen (Bild, Überschrift oder Stichpunkt).
BEGRIFFE: dict[str, list[tuple[str, str]]] = {
    "f01_titel.png": [
        ("KI", "Ein Computerprogramm, das aus vielen Beispielen lernt, statt dass man ihm jede Regel einzeln sagt. Zum Beispiel erkennt es Zahlen auf Fotos."),
        ("neuronales Netz", "Eine KI, die aus vielen Schichten kleiner Rechenschritte besteht, die hintereinander geschaltet sind. Beim Training stellt sie ihre Zahlen so ein, dass die Antworten besser werden."),
        ("Training (Lernen)", "Die KI bekommt Beispiele mit richtiger Antwort und verändert ihre Zahlen so lange, bis sie möglichst oft richtig liegt."),
        ("QIRE", "Der Name meines Projekts: ein Baustein für KI, der von Quantenschaltkreisen inspiriert ist. Er mischt die Zahlen mit einem festen Muster."),
        ("quanten-inspiriert", "Die Idee kommt aus der Quantenphysik, aber gerechnet wird auf einem normalen Computer. Es gibt keinen Quantencomputer und keinen Quanteneffekt."),
        ("Mischung", "Jede Ausgabezahl wird aus allen Eingabezahlen zusammengerechnet (addiert und subtrahiert). So verteilt sich die Information über alle Zahlen."),
    ],
    "f02_problem.png": [
        ("Parameter", "Die Zahlen, die eine KI beim Training lernt. Mehr Parameter heißt mehr Speicher und mehr Rechenarbeit."),
        ("Schicht / dichte Schicht", "Ein Rechenschritt des Netzes. In einer dichten Schicht ist jede Eingabe mit jeder Ausgabe über eine eigene gelernte Zahl verbunden."),
        ("Matrix", "Eine Zahlentabelle mit Zeilen und Spalten. Die Schicht rechnet, indem sie die Eingabezahlen mit dieser Tabelle verrechnet."),
        ("N", "Die Breite der Schicht, also wie viele Zahlen auf einmal hineingehen. Die Tabelle hat N × N Einträge, daher wächst sie sehr schnell."),
    ],
    "f03_inspiration.png": [
        ("Quantenschaltkreis", "Ein Rechenplan für einen Quantencomputer: Man schaltet Bausteine (Gatter) hintereinander und misst am Ende."),
        ("Qubit", "Das Quanten-Gegenstück zum Bit. Es kann gleichzeitig „an“ und „aus“ gemischt sein; jede Linie im Bild ist ein Qubit."),
        ("Gatter H", "Ein Baustein, der ein Qubit mischt (Hadamard-Gatter)."),
        ("Messung", "Am Ende schaut man nach, was herausgekommen ist. Dabei bekommt man nur ein Ergebnis, nach Wahrscheinlichkeiten."),
        ("|z|² / Born-Regel", "z ist eine (komplexe) Zahl vor der Messung. Die Born-Regel sagt: Die Wahrscheinlichkeit des Ergebnisses ist |z| hoch 2, also der Betrag zum Quadrat."),
        ("Wahrscheinlichkeit", "Eine Zahl zwischen 0 und 1, die sagt, wie oft etwas herauskommt (0,5 heißt: bei jedem zweiten Mal)."),
    ],
    "f04_idee.png": [
        ("Hadamard-Matrix", "Eine feste Tabelle nur aus +1 und −1 (im Bild orange = +1, weiß = −1). Sie ist die Rechenvorschrift des Gatters H, wenn man es auf viele Qubits anwendet."),
        ("Fastfood", "Ein bekanntes Verfahren von 2013, das die Mischung mit der Hadamard-Matrix sehr schnell ausrechnet, ohne die ganze Tabelle zu speichern."),
        ("N log N", "Die Rechenzeit der schnellen Mischung. Bei N = 1.000 sind das rund 10.000 Schritte statt 1.000.000 (N²) bei der dichten Schicht."),
        ("Rechenaufwand", "Wie viele Rechenschritte der Computer für eine Aufgabe braucht. Mehr Schritte heißt mehr Zeit und Strom."),
        ("Nichtlinearität", "Ein Rechenschritt, der nicht nur addiert und mit Zahlen malnimmt, sondern „knickt“ (zum Beispiel Quadrieren). Ohne sie könnte das ganze Netz nichts Kompliziertes lernen."),
    ],
    "f05_aequivalenz.png": [
        ("QIRE-Zelle", "Der kleine Baustein aus meinem Projekt: Mischen mit gelernten Drehwinkeln, danach Quadrat."),
        ("Winkel", "Die Zahlen, mit denen die QIRE-Zelle die Mischung dreht. Gelernt heißt: Sie werden im Training eingestellt; zufällig heißt: nur ausgewürfelt und dann festgehalten."),
        ("MNIST", "Eine bekannte Sammlung von 70.000 Bildern handgeschriebener Ziffern (0 bis 9). Standardtest für KI."),
        ("Fashion-MNIST", "Gleiche Bildgröße wie MNIST, aber Kleidungsstücke (T-Shirt, Schuh, Tasche …). Etwas schwerer als Ziffern."),
        ("Genauigkeit", "Anteil der Bilder, die die KI richtig erkennt. 89 % heißt: 89 von 100 richtig."),
        ("Prozentpunkt (pp)", "Der Abstand zwischen zwei Prozentwerten. Von 88,9 % auf 89,2 % sind das 0,3 pp (hier +0,23 pp, weil nicht gerundet gerechnet wurde)."),
        ("Seed", "Eine Startzahl für den Zufall. Jede Wiederholung des Versuchs bekommt einen anderen Seed, damit man sieht, wie stark das Ergebnis nur durch Zufall schwankt."),
        ("90-%-KI / Fehlerbalken", "Der Balken zeigt den Bereich, in dem der wahre Wert mit 90 % Sicherheit liegt. Kleiner Balken heißt: Das Ergebnis ist verlässlich."),
        ("Äquivalenzband", "Der graue Streifen (±0,5 pp). Liegt der Punkt samt Balken darin, nenne ich beide Verfahren gleich gut."),
    ],
    "f06_struktur.png": [
        ("ReLU", "Eine einfache Nichtlinearität: Negative Zahlen werden zu 0, positive bleiben."),
        ("tanh", "Eine Nichtlinearität, die jede Zahl sanft in den Bereich zwischen −1 und +1 drückt."),
        ("|z|", "Der Betrag von z: die Zahl ohne Vorzeichen. Quadrat |z|² ist die Quanten-Variante, |z| die einfache klassische."),
        ("Pixel", "Ein Bildpunkt. „Pixel direkt“ heißt: Die Bildpunkte gehen ohne vorherige Mischung in die KI."),
    ],
    "f07_fashion.png": [
        ("Mischparameter", "Die Zahlen, die in einer Mischung gelernt werden müssten. Bei der festen Mischung sind es 0."),
    ],
    "f08_zeit.png": [
        ("Batch / Beispiele", "Wie viele Bilder die KI gleichzeitig durchrechnet. „Ein Beispiel“ heißt eins nach dem anderen, „64 Beispiele“ 64 auf einmal."),
        ("CPU / Thread", "Die CPU ist der normale Prozessor im Computer, ein Thread ist ein Rechenstrang darauf. Hier rechnete nur einer, also ein ganz einfacher Test."),
        ("logarithmische Achse", "Eine Achse, auf der jeder Strich zehnmal mehr bedeutet als der vorige (0,1 – 1 – 10 – 100). So passen sehr kleine und sehr große Werte in ein Bild."),
    ],
    "f09_sprache.png": [
        ("Sprachmodell", "Eine KI, die Text vorhersagt. Meine rät immer das nächste Zeichen. Große Chatbots funktionieren nach demselben Prinzip."),
        ("FFN-Schicht", "Die große Schicht in jedem Sprachmodell (Feed-Forward-Netz), in der die meisten Parameter stecken. Genau die ersetze ich durch die feste Mischung."),
        ("Bit je Zeichen", "Wie überrascht das Modell vom echten nächsten Zeichen ist. Kleiner ist besser: Es hat besser geraten."),
    ],
    "f10_kein_quanten.png": [
        ("Quantenvorteil", "Wenn ein Quantencomputer etwas schafft, was kein normaler Computer in vernünftiger Zeit kann. Den habe ich nicht gefunden."),
        ("klassisch erklärbar / Dequantisierung", "Man kann die Quantenrechnung auch mit gewöhnlicher Mathematik nachrechnen. Dann steckt kein Quanteneffekt dahinter."),
        ("Vektor", "Eine Liste von Zahlen, zum Beispiel die Bildpunkte eines Bildes hintereinander."),
    ],
    "f11_cifar.png": [
        ("CIFAR-10", "60.000 kleine Farbfotos von 10 Dingen (Flugzeug, Auto, Katze …). Viel schwerer als Ziffern."),
        ("Rohpixel", "Die Bildpunkte so, wie sie sind, ohne dass vorher ein Teil der KI Kanten oder Formen herausgesucht hat."),
    ],
    "f12_frueh.png": [
        ("Trainingsschritt", "Ein Lernschritt: Die KI bekommt ein paar Beispiele und ändert ihre Parameter ein kleines Stück."),
        ("Frühregime-Effekt", "Am Anfang des Trainings sieht ein Verfahren oft besser aus, das später verliert. Der Vorsprung gilt dann nur, solange das Training noch kurz ist."),
    ],
    "f13_arbeitsweise.png": [
        ("Vorregistrierung", "Ich schreibe Frage, Maßstab und Auswertungsregel auf und speichere sie, bevor ich rechne. So kann ich später nichts zurechtbiegen."),
        ("Laborbuch", "Das Protokoll aller Läufe mit Zahlen, auch der misslungenen."),
        ("Raven", "Der Hochleistungsrechner (Rechenzentrum) der Max-Planck-Gesellschaft in Garching, auf dem ich rechnen darf."),
        ("Kerne", "Ein Prozessor besteht aus mehreren Rechenkernen. Mein Cloud-Rechner hat nur 4, daher läuft ein Versuch nach dem anderen."),
    ],
    "f14_offen.png": [
        ("Strukturkopf", "Der letzte Teil eines Bildnetzes, der entscheidet, welche Klasse es ist. Statt gelernter Schicht steckt dort die feste Mischung."),
        ("LoRA", "Ein bekanntes, sparsames Verfahren, ein großes Sprachmodell nachzutrainieren: Man lernt nur zwei kleine Zusatztabellen."),
        ("Adapter", "Ein kleiner Zusatzbaustein, den man an ein fertiges großes Modell hängt und allein trainiert; das Modell selbst bleibt unverändert."),
        ("nats", "Einheit für den Fehler eines Sprachmodells (wie Bit, aber mit anderer Basis). Kleiner ist besser. −0,002 nats ist fast nichts."),
        ("Komprimieren (2 Bit)", "Die Zahlen eines Modells mit weniger Speicher ablegen: nur 2 Bit je Zahl statt 16. Das Modell wird klein, soll aber fast gleich gut bleiben."),
    ],
    "f15_zeitstrahl.png": [
        ("Rechenschluss", "Der Tag, ab dem ich keine neuen Läufe mehr starte, damit genug Zeit zum Schreiben bleibt."),
        ("Jugend-forscht-Stufen", "Regionalwettbewerb, Landeswettbewerb und Bundesfinale sind die drei Runden des Wettbewerbs. Nur die Sieger kommen weiter."),
    ],
    "f16_kernsatz.png": [],
}

# Mögliche Fragen von Lehrern und Mitschülern, mit Kurzantwort in Stichpunkten.
FRAGEN: list[tuple[str, list[str]]] = [
    ("Ist das jetzt Quantencomputing?", [
        "Nein. Es ist quanten-inspiriert und läuft auf einem normalen Computer.",
        "Ein Quantenschaltkreis ist hier nur Hadamard-Matrix mal Vektor; das rechnet auch ein klassischer Computer (I-038).",
    ]),
    ("Was ist dann neu?", [
        "Die Bausteine (Fastfood, Quadrat) sind bekannt, Neuheit behaupte ich nicht.",
        "Mein Beitrag ist ein vorregistrierter, ehrlicher Vergleich mit Negativergebnissen.",
    ]),
    ("Woher weißt du, dass 89,2 % und 88,9 % wirklich gleich sind?", [
        "15 Seeds, 90-%-KI; der Unterschied liegt im Band ±0,5 pp.",
        "Gleichwertigkeit wurde mit einem eigenen Test gegen dieses Band geprüft, nicht nur „nicht signifikant“.",
    ]),
    ("Ist das im Sprachmodell nützlich?", [
        "Kompakter: 43 k statt 8,40 Mio. FFN-Parameter, aber 2,14 statt 2,08 Bit je Zeichen.",
        "Bei gleichem Rechenaufwand nicht besser; der frühe Vorsprung war ein Frühregime-Effekt.",
    ]),
    ("Bringt es Rechenzeit?", [
        "Erst bei großen Schichten: ab etwa N = 4.096 sicher, bei N = 16.384 88× (ein Beispiel) und 7,7× (64 Beispiele).",
        "Nur auf der CPU mit einem Thread gemessen, nicht auf einer Grafikkarte.",
    ]),
    ("Warum hast du Fehlschläge ins Laborbuch geschrieben?", [
        "Vorregistrierung und Laborbuch sollen verhindern, dass ich mir Ergebnisse schönrede.",
        "59 Versuche abgeschlossen, auch die negativen zählen.",
    ]),
    ("Was kommt bis Januar?", [
        "I-053 und neue Erkundungen laufen, Rechenschluss 03.01.; danach Schreiben, Abgabe im Januar, Regionalwettbewerb im Februar (Termine offen).",
    ]),
]
