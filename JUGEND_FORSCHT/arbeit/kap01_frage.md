## 1 Fragestellung und Motivation

Große KI-Modelle brauchen viel Speicher, Rechenzeit und Energie. Ein großer Teil davon steckt in dichten Schichten: Jede Eingabe wird mit jeder Ausgabe über ein eigenes, gelerntes Gewicht verbunden. Bei $N$ Eingängen sind das $N^2$ Zahlen und $N^2$ Rechenschritte.

Quantencomputer arbeiten anders. Ein Quantengatter wie das Hadamard-Gatter mischt alle Amplituden eines Zustands nach einem festen Muster, ohne dass dafür eine einzige Zahl gelernt werden muss. Am Ende liefert die Born-Regel eine Wahrscheinlichkeit als Betragsquadrat $|\psi|^2$. Mich hat interessiert, ob man diese beiden Bausteine – **feste Mischung** und **Quadrat am Ende** – als Vorbild für sparsamere KI-Schichten auf ganz normalen Computern nutzen kann. Ich nenne den Ansatz QIRE (quanten-inspirierte, ressourceneffiziente Schicht).

Feste Mischungen dieser Art sind aus der Informatik bekannt (Fastfood, Le u. a. 2013; Hadamard-Rotationen bei der Quantisierung, Tseng u. a. 2024; Kapitel 3). Neu erfinden will ich sie nicht. Mein Ziel ist eine **ehrliche, faire Messung**: Was bringt die Quanten-Anleihe wirklich, und was davon ist klassisch erklärbar?

**Leitfrage:** Wie viel feste Struktur und wie viel „Quanten“-Anleihe braucht eine neuronale Schicht, um mit weniger Parametern, Bytes und Rechenschritten gleich gut zu sein – und hält das gegen einen fair eingestellten klassischen Gegner?

Daraus folgen vier Teilfragen, die ich in vorregistrierten Läufen geprüft habe (Kapitel 4):
1. Ist eine gelernte Quantenschaltung (QIRE-Zelle) mehr als eine feste Mischung? (Kapitel 5)
2. Trägt das Born-Quadrat etwas Eigenes bei, oder tut es jede Nichtlinearität? (Kapitel 6)
3. Wie viel sparen feste Mischungen an Parametern, Zeit und Bytes, und wo versagen sie? (Kapitel 7 und 8)
4. Was kostet die Mischung, wenn man wie auf echter Quantenhardware nur einzelne Messungen („Schüsse“) hat, und wann würde echte Hardware lohnen? (Kapitel 9)

Kapitel 10 überträgt die Idee auf kleine Sprachmodelle, Kapitel 11 fasst zusammen. Vorweg: Die Wirkung von QIRE ist klassisch. Ich spreche deshalb durchgehend von einem quanten-inspirierten Ansatz, nicht von einem Quantenvorteil.
