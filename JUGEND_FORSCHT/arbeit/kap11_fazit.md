## 11 Diskussion, Grenzen und Fazit

### 11.1 Antworten auf die Teilfragen

**(1) Zelle = feste Mischung.** Die gelernte QIRE-Zelle ist von einer festen zufälligen Mischung und von Fastfood nicht zu unterscheiden (gleichwertig innerhalb $\pm 0{,}5$ pp). <!-- Q: I-038 H-A/H-B/H-C; befunde.md §6 Satz 1 --> Die gelernten Quantenwinkel tragen nichts Messbares bei. Die naheliegendste, „langweiligste“ Erklärung trifft also zu: Es kommt auf das Mischen an, nicht auf die Quantenschaltung.

**(2) Das Quadrat ist eine gute, aber keine besondere Wahl.** Gegen die beste klassische Nichtlinearität bleiben $+0{,}35$ pp auf MNIST und $0{,}00$ pp auf Fashion-MNIST; bei gleichem Bitbudget ist das Ergebnis gleichwertig. <!-- Q: I-038 H-G, I-039-v2; befunde.md §6 Satz 2 --> Nur im Tensornetz-Sprachmodell schlägt $z^2$ die GELU-Funktion ($+0{,}040$ bpc). <!-- Q: I-047; befunde.md §6 Satz 6 -->

**(3) Effizienz mit klarer Grenze.** 110 reelle Parameter reichen für $80{,}46\,\%$ auf MNIST 16×16 (mit Bit-Vorbehalt). <!-- Q: I-039 H1 --> Eine feste Schicht ersetzt auf Fashion-MNIST 32×32 eine dichte Schicht mit 16,8 Mio. Parametern ohne Verlust und ist ab $N \ge 4096$ mehrfach schneller. <!-- Q: I-042-r H1-Fashion, I-042 H4 --> Als Kopf hinter einem CNN hält sie bei vollem Training $+0{,}96$ pp gegen einen linearen Kopf. <!-- Q: I-044-v4 --> Auf Rohpixeln von CIFAR-10 versagt sie ($-6{,}33$ pp), und bei gleichen Bytes ist ein kleines dichtes Modell oft der stärkere Gegner. <!-- Q: I-042-r H1-CIFAR; I-048 -->

**(4) Messung kostet Information.** Dichte Mischung verbessert die exakte Auslese ($+3{,}5$ pp), liefert aber pro Schuss weniger Information. <!-- Q: I-040-v2 H1/H4 --> Echte Quantenhardware würde nach meiner Ressourcenrechnung nur lohnen, wenn die Daten schon als Quantenzustand vorliegen (Kapitel 9.4).

### 11.2 Was ich nicht zeigen konnte
Ehrlich festgehalten sind auch die Hypothesen, die nicht gehalten haben: Ein Quantenvorteil der Zelle (I-038), das Born-Quadrat als generell bessere Nichtlinearität (I-038, I-039-v2, I-041, I-042), Struktur auf CIFAR-Rohpixeln (I-042-r, I-044), Zeitgewinn im Sprachmodell bei gleichen Matmul-FLOPs (I-045-v4), Kompression, die die klassische Referenz schlägt (I-047, I-048, I-049), und der Holevo-Wirkungsgrad als Vorhersage des Schussbedarfs (I-040-v2). <!-- Q: befunde.md §6 „Nicht belegt / widerlegt“ --> Zweimal musste ich eine eigene Deutung zurücknehmen: Der frühe Vorsprung im Sprachmodell war ein Effekt kurzen Trainings (I-045-v3 bis v5), und umgekehrt war das scheinbare Ende des Strukturkopf-Vorsprungs ein Artefakt der Lernrate (I-044-v4). Genau dafür gibt es Vorregistrierung, mehrere Trainingslängen und Wiederholungen.

Eine Nebenlinie über „Magie“ (den Anteil nicht-Clifford-Gatter) lieferte eine Ressourcenaussage: Auf MNIST kamen nur 2,25 % der Hardware-T-Gatter zum Einsatz, auf Fashion-MNIST hat sich das nicht wiederholt. <!-- Q: I-034, I-034-fashion; befunde.md §3.6 --> Ich werte das deshalb nicht als Befund.

### 11.3 Grenzen
- **Kleine Modelle:** Alle Aussagen gelten für Bildklassifikation bis 32×32 und Sprachmodelle mit wenigen Millionen Parametern auf einem Datensatz. Ob sie für große Modelle gelten, ist offen.
- **Rechenzeit:** Zeiten sind auf der CPU gemessen (ein Thread), nicht auf Grafikkarten; Energie habe ich nicht direkt gemessen.
- **Literatur:** Die Neuheitsprüfung stützt sich auf fünf Volltexte und sonst auf Auszüge (Kapitel 3). <!-- Q: neuheit_volltext.md (3 engste Arbeiten + Primer und Jafari im Volltext); kap03_literatur.md Kopfkommentar „fünf“; KORREKTUR 15.11.: vorher „drei“ -->
- **Simulation:** Alle „Quanten“-Teile sind klassisch simuliert; Aussagen über echte Hardware sind Rechnungen, keine Messungen.

### 11.4 Fazit
Die Struktur, die ein Quantenchip „gratis“ mitbringt – feste Mischung und Quadrat am Ende – lässt sich schon heute klassisch nutzen. Sie spart in passenden Aufgaben sehr viele Parameter und ab mittleren Größen auch Rechenzeit. Ihre Wirkung ist aber vollständig klassisch erklärbar: Es ist ein quanten-inspirierter Ansatz, kein Quantenvorteil. Mein wichtigster Beitrag ist nicht ein neues Verfahren, sondern ein strenger, vorregistrierter und fairer Vergleich mit Kontrollen, der zeigt, wann die Struktur trägt und wann ein einfaches kleines Modell genauso gut ist.

[PLATZHALTER I-050/I-051: ein Satz zur byte-fairen Messreihe und zum Clifford-Orbit-Codebuch nach Push von Raven]

### 11.5 Ausblick
Offen sind der Fastfood-Lauf im großen Sprachmodell (I-043-1B), eine Wiederholung auf weiteren Datensätzen und eine direkte Energiemessung auf dem PC (W1).
