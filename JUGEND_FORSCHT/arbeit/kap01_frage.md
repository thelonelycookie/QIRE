## 1 Fragestellung und Motivation

Große KI-Modelle brauchen viel Speicher, Rechenzeit und Energie, vor allem in dichten Schichten: Jede Eingabe wird mit jeder Ausgabe über ein eigenes, gelerntes Gewicht verbunden. Bei $N$ Eingängen sind das $N^2$ Zahlen und $N^2$ Rechenschritte.

Quantencomputer arbeiten anders. Ein Quantengatter wie das Hadamard-Gatter mischt alle Amplituden eines Zustands nach festem Muster, ohne gelernte Zahl. Am Ende liefert die Born-Regel eine Wahrscheinlichkeit als Betragsquadrat $|\psi|^2$. Mich interessierte, ob diese beiden Bausteine – **feste Mischung** und **Quadrat am Ende** – als Vorbild für sparsamere KI-Schichten auf normalen Computern taugen. Ich nenne den Ansatz QIRE (quanten-inspirierte, ressourceneffiziente Schicht).

Feste Mischungen dieser Art sind bekannt (Fastfood, Le u. a. 2013; Kapitel 3). Neu erfinden will ich sie nicht. Mein Ziel ist eine **ehrliche, faire Messung**: Was bringt die Quanten-Anleihe wirklich, und was ist klassisch erklärbar?

**Leitfrage:** Wie viel Ressourcen (Parameter, Bytes, Rechenzeit) spart eine feste, quanten-inspirierte Mischung gegenüber fair eingestellten klassischen Schichten, und welcher Teil der Quanten-Anleihe ist dafür nötig?

Meine Erwartung: Parameter sparen ja, Bytes und Rechenzeit vielleicht, die Quanten-Anleihe kaum. Kapitel 11.1 antwortet in einer Tabelle.

Daraus folgen vier Teilfragen, die ich in vorregistrierten Läufen geprüft habe (Kapitel 4):
1. Ist eine gelernte Quantenschaltung (QIRE-Zelle) mehr als eine feste Mischung? (Kapitel 5)
2. Trägt das Born-Quadrat etwas Eigenes bei, oder tut es jede Nichtlinearität? (Kapitel 6)
3. Wie viel sparen feste Mischungen an Parametern, Zeit und Bytes, und wo versagen sie? (Kapitel 7 und 8)
4. Was kostet die Mischung bei nur einzelnen Messungen („Schüssen“) wie auf echter Quantenhardware, und wann lohnt echte Hardware? (Kapitel 9)

Kapitel 10 überträgt die Idee auf kleine Sprachmodelle, Kapitel 11 fasst zusammen. Die Wirkung von QIRE ist klassisch; ich spreche deshalb von einem quanten-inspirierten Ansatz, nicht von einem Quantenvorteil.
