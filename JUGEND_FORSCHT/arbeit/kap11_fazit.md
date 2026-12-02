## 11 Diskussion, Grenzen und Fazit

### 11.1 Antworten auf die Leitfrage

| Ressource | Antwort | Ergebnis | Belege |
|---|---|---|---|
| Parameter | ja, aber nicht überall | Auf Fashion-MNIST 32×32 ersetzt eine feste Schicht eine dichte mit 16,8 Mio. Parametern ($+0{,}23$ pp) <!-- Q: I-042-r H1-Fashion --> und ist als CNN-Kopf gleich gut ($+0{,}59$ pp) <!-- Q: I-044-v4 H2 -->; auf CIFAR-10-Rohpixeln versagt sie ($-6{,}33$ pp) <!-- Q: I-042-r H1-CIFAR --> | I-042-r, I-044-v4 |
| Bytes | nein | Bei gleichen Bytes gewinnt meist ein kleines dichtes Modell (Fashion $-2{,}758$ pp, Sprachmodell $-1{,}686$ bpc; MNIST unentschieden) <!-- Q: I-048 H1; befunde.md §3 -->. Rotation hilft bei 2 Bit gegen rotationsfreies Runden, aber bei langem Training schlägt das kleinere 4-Bit-Modell das gerundete (I-051, 7.5) | I-048, I-051 |
| Rechenzeit | teils | Bilder: ab $N \ge 4096$ ja, 3,6- bis 19-mal schneller (CPU, ein Thread) <!-- Q: I-042 H4-Fashion -->; Sprachmodell: bei gleichen Rechenoperationen nein ($-0{,}0808$ bpc) <!-- Q: I-045-v4 H1 --> | I-042, I-045-v4 |
| Quanten-Anleihe | nein, nicht nötig | Zelle gleichwertig zur festen Mischung ($\pm 0{,}5$ pp) <!-- Q: I-038 H-A/H-B/H-C -->; gegen die beste klassische Nichtlinearität nur $+0{,}35$ pp (MNIST), $0{,}00$ pp (Fashion) <!-- Q: I-038 H-G, I-039-v2 --> | I-038, I-039-v2, I-041 |
| Messung | teils | Dichte Mischung verbessert die exakte Auslese ($+3{,}5$ pp), liefert aber pro Schuss weniger Information <!-- Q: I-040-v2 H1/H4 -->; echte Hardware lohnt nur bei Daten, die schon als Quantenzustand vorliegen (Kapitel 9.4) | I-040-v2 |

Die naheliegendste, „langweiligste“ Erklärung trifft zu: Es kommt auf das Mischen an, nicht auf die Quantenschaltung. Nur in einem Sprachmodell mit Tensorzerlegung schlägt $z^2$ die GELU-Funktion ($+0{,}040$ bpc). <!-- Q: I-047; befunde.md §6 Satz 6 -->

### 11.2 Was ich nicht zeigen konnte
Nicht gehalten haben: ein Quantenvorteil der Zelle (I-038), das Born-Quadrat als generell bessere Nichtlinearität (I-038, I-039-v2, I-041, I-042), Struktur auf CIFAR-Rohpixeln (I-042-r, I-044), Zeitgewinn im Sprachmodell bei gleichen Rechenoperationen (I-045-v4), Kompression, die die klassische Referenz schlägt (I-047, I-048, I-049), und die Vorhersage des Schussbedarfs aus der Information pro Schuss (I-040-v2). <!-- Q: befunde.md §6 „Nicht belegt / widerlegt“ --> Zweimal nahm ich eine eigene Deutung zurück: Der frühe Sprachmodell-Vorsprung war ein Effekt kurzen Trainings (I-045-v3 bis v5), das scheinbare Ende des Strukturkopf-Vorsprungs ein Artefakt der Lernrate (I-044-v4).

Eine Nebenlinie zur „Magie“ ergab auf MNIST, dass nur 2,25 % der Hardware-T-Gatter zum Einsatz kamen; auf Fashion-MNIST wiederholte sich das nicht. <!-- Q: I-034, I-034-fashion; befunde.md §3.6 --> Ich werte das deshalb nicht als Befund.

### 11.3 Grenzen
- **Kleine Modelle:** Alle Aussagen gelten für Bilder bis 32×32 und Sprachmodelle mit wenigen Millionen Parametern auf einem Datensatz; für große Modelle ist es offen.
- **Rechenzeit:** Gemessen auf der CPU (ein Thread), nicht auf Grafikkarten; Energie nicht direkt.
- **Literatur:** Die Neuheitsprüfung stützt sich auf fünf Volltexte und sonst auf Auszüge (Kapitel 3). <!-- Q: neuheit_volltext.md (3 engste Arbeiten + Primer und Jafari im Volltext); kap03_literatur.md Kopfkommentar „fünf“; KORREKTUR 15.11.: vorher „drei“ -->
- **Simulation:** Alle „Quanten“-Teile sind simuliert; Aussagen über echte Hardware sind Rechnungen.

### 11.4 Fazit
Die Struktur, die ein Quantenchip „gratis“ mitbringt – feste Mischung und Quadrat am Ende – lässt sich schon heute klassisch nutzen. Sie spart in passenden Aufgaben sehr viele Parameter. Rechenzeit spart sie nur bei großen Einzelschichten auf der CPU, Speicher bei gleicher Byte-Zahl gar nicht. Ihre Wirkung ist aber vollständig klassisch erklärbar: Es ist ein quanten-inspirierter Ansatz, kein Quantenvorteil. Mein wichtigster Beitrag ist kein neues Verfahren, sondern ein strenger, vorregistrierter, fairer Vergleich, der zeigt, wann die Struktur trägt und wann ein kleines Modell genauso gut ist.

Die byte-faire Messreihe zeigt: Rotation hilft bei 2 Bit klar gegen rotationsfreies Runden, doch bei langem Training gewinnt das kleinere 4-Bit-Modell (Kapitel 7.5). <!-- Q: I-051, E/I-051/auswertung.json H1; LABORBUCH 03.11.2026 I-051 ERGEBNIS (T = 16000: 2,251 gegen 2,702 bpc) --> Das Clifford-Orbit-Codebuch liegt etwa gleichauf mit E8, der Gewinn stammt wohl aus der 8D-Packung. <!-- Q: I-050, E/I-050/auswertung.json H1; LABORBUCH 03.11.2026 I-050 ERGEBNIS -->

### 11.5 Ausblick
Offen sind weitere Modelle und Datensätze und eine direkte Energiemessung (W1).
