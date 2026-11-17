---
title: "Drei Mathe-Aufgaben zu meinem Projekt QIRE"
subtitle: "Jugend forscht 2027"
---

## Kurzfassung

Große KI-Modelle brauchen sehr viel Speicher, Rechenzeit und Strom, und ein großer Teil davon steckt in ihren dichten Schichten. Ein Quantencomputer mischt Werte dagegen mit festen Gattern und liest sie am Ende als Quadrat aus, ohne dass dafür etwas gelernt werden muss. In meinem Projekt QIRE prüfe ich, ob diese beiden Bausteine, feste Mischung und Quadrat, als Vorbild für sparsamere Schichten auf ganz normalen Computern taugen. Dafür habe ich viele Versuche an Bildern und kleinen Sprachmodellen gerechnet, jeweils vorher festgelegt, mit vielen Wiederholungen und gegen faire klassische Gegner. Eine feste Schicht kann auf Bildern eine gelernte Schicht mit 16,8 Millionen Parametern ersetzen und ist bei großen Schichten mehrfach schneller. Bei gleicher Speichergröße gewinnt aber meistens ein kleines normales Modell, und das Quadrat selbst ist nicht besser als andere Nichtlinearitäten. Die Wirkung ist also klassisch erklärbar: ein quanten-inspirierter Ansatz, kein Quantenvorteil.

## 1 Mein Ziel und mein Projekt

### Ziel

Ich möchte eine KI bauen, die mit weniger Ressourcen auskommt, also mit weniger Parametern, weniger Speicher und weniger Rechenschritten, und mir dabei Ideen aus der Quantenphysik zum Vorbild nehmen. Mir geht es nicht darum, etwas völlig Neues zu erfinden. Ich will ehrlich und fair messen, was diese Anleihe wirklich bringt und was davon man auch ohne Quantenphysik erklären kann.

### Die Idee

Eine normale Schicht in einem neuronalen Netz rechnet $Wx$ mit einer gelernten Matrix $W \in \mathbb{R}^{N\times N}$. Das sind $N^2$ Zahlen, die man speichern muss, und $N^2$ Rechenschritte.

Ich ersetze $W$ durch eine feste Mischung
$$V = H_N\, D_2\, H_N\, D_1 .$$
$H_N$ ist die normierte Walsh-Hadamard-Matrix ($N = 2^n$, alle Einträge $\pm 1/\sqrt{N}$), $D_1$ und $D_2$ sind Diagonalmatrizen mit zufälligen Vorzeichen $\pm 1$. Danach quadriere ich jeden Eintrag: $p_k = (Vx)_k^2$. Ein Quantencomputer macht im Prinzip dasselbe: Er mischt einen Zustand mit Hadamard- und Vorzeichen-Gattern und misst dann, wobei Ergebnis $k$ mit Wahrscheinlichkeit $|c_k|^2$ herauskommt. Gelernt wird bei mir nur noch eine kleine Schicht dahinter.

### Wie ich vorgehe

Jeden Versuch lege ich vorher schriftlich fest: Was erwarte ich, womit vergleiche ich, wann gilt die Vermutung als widerlegt. Dann rechne ich ihn mit 8 bis 20 unabhängigen Wiederholungen und werte ihn statistisch aus. Der Gegner bekommt möglichst genauso viele Parameter oder Bytes wie meine Schicht, sonst wäre der Vergleich unfair; wo das nicht ging, sage ich es dazu. Gerechnet habe ich auf meinem PC und auf einem Großrechner.

### Was bisher herausgekommen ist

- Eine gelernte Quantenschaltung ist nicht besser als die feste Mischung. Was hilft, ist das Mischen, nicht die Quantenschaltung.
- Mit nur 110 Parametern erreicht eine Schicht etwa 80 % auf handgeschriebenen Ziffern (MNIST, 16×16 Pixel).
- Auf Kleidungsbildern (Fashion-MNIST) ersetzt die feste Schicht eine Schicht mit 16,8 Millionen Parametern ohne Verlust und ist bei großen Schichten auf dem Prozessor 3,6- bis 19-mal schneller.
- Auf echten Farbfotos (CIFAR-10) klappt das nicht, dort fehlen etwa 6 Prozentpunkte.
- Bei gleich viel Speicher in Bytes gewinnt meistens ein kleines normales Modell.
- Das Quadrat ist eine gute Wahl, aber nicht besser als andere Nichtlinearitäten.

Mein Beitrag ist also der ehrliche, kontrollierte Vergleich, der zeigt, wann die feste Struktur trägt und wann nicht. Die schriftliche Arbeit gebe ich im Januar 2027 ab.

## 2 Worum ich dich bitte

An drei Stellen in meiner Arbeit bin ich mir mathematisch nicht ganz sicher, und da hätte ich gern, dass jemand drüberschaut, der das besser kann als ich:

- **A1:** eine Rechnung, ab wann echte Quantenhardware billiger wäre (ca. 2 Stunden)
- **A2:** mein Grundlagenkapitel mit den Formeln (ca. 1 Stunde)
- **A3:** eine kurze Herleitung, warum die feste Mischung so wenig Rechenaufwand braucht (ca. 1–2 Stunden)

Du musst nichts für die Arbeit schreiben. Die Texte schreibe ich selbst, du sollst prüfen, erklären und mir sagen, wo etwas falsch ist. Bei Jugend forscht wird die Eigenleistung bewertet, deshalb nenne ich dich in der Arbeit unter „Unterstützungsleistungen“.

## 3 Was man dafür braucht

- Matrizenrechnung (Transponieren, Orthogonalität, Kronecker-Produkt), Logarithmen, etwas Wahrscheinlichkeitsrechnung
- für A1 Teil 3 ein bisschen Informationstheorie (Entropie, gegenseitige Information); das Wichtigste steht unten
- Papier reicht. Python ist nur nötig, wenn du Zahlen nachrechnen willst; Qiskit brauchst du dafür nicht.

Kurz die Begriffe:

- $H = \tfrac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$ und $H_N = H^{\otimes n}$ (Kronecker-Produkt).
- Born-Regel: Ein Zustand $\psi \in \mathbb{C}^N$ mit $\lVert\psi\rVert = 1$ liefert bei einer Messung $k$ mit Wahrscheinlichkeit $|\psi_k|^2$. Eine einzelne Messung nenne ich **Schuss**. Mit $S$ Schüssen schätzt man die $p_k$ über Häufigkeiten.
- $I(Y;X)$ ist die gegenseitige Information zwischen Klasse $Y$ und Messergebnis $X$ (in Bit), $h_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ die binäre Entropie.
- Fano-Ungleichung: Bei $K$ Klassen und Fehlerwahrscheinlichkeit $P_e$ gilt $H(Y\mid X) \le h_2(P_e) + P_e \log_2(K-1)$.

## 4 Die Aufgaben

### A1: Ressourcenrechnung prüfen

In Kapitel 9.4 meiner Arbeit (Anhang C) schätze ich ab, wann so eine Mischung auf einem echten Quantenchip billiger wäre als auf dem PC. Die Rechnung steckt in meinem Skript `rechnung.py` (Anhang A), die Ergebnisse stehen als Tabellen in Anhang B. Die Formeln stehen alle auch hier, du musst den Code also nicht lesen.

**Teil 1: Schaltung und Formel sind gleich.** Das Skript prüft, dass die Schaltung $H^{\otimes n}\cdot \prod \mathrm{CZ}_{ij} \cdot H^{\otimes n}$ dasselbe ergibt wie $H_N D H_N$ mit
$$D_{kk} = (-1)^{\sum_{(i,j)} b_i(k)\, b_j(k)},$$
wobei $b_q(k)$ das $q$-te Bit von $k$ ist. Numerisch stimmt es (Abweichung $1{,}1\cdot 10^{-16}$).

*Frage 1.1:* Warum ist ein CZ-Gatter auf den Qubits $i,j$ genau die Diagonalmatrix mit Einträgen $(-1)^{b_i(k) b_j(k)}$? Stimmt meine Formel für $D$?

**Teil 2: Kostenmodell** ($N = 2^n$, $S = 100$ Schüsse):

| Größe | Formel | Bedeutung |
|---|---|---|
| dicht | $N^2$ | Matrix mal Vektor |
| klassisch (FWHT) | $N + 2Nn$ | Eingabe lesen und zweimal schnelle Hadamard-Transformation |
| Mischung je Schuss | $2n + n(n-1)/2$ | $2n$ Hadamard-Gatter, höchstens $n(n-1)/2$ CZ |
| Fall A: Daten laden | $S\,(2N + 2n + n(n-1)/2)$ | einen beliebigen Vektor laden kostet etwa $2N$ Gatter |
| Fall B: Quantendaten | $S\,(n + 2n + n(n-1)/2)$ | die Daten liegen schon als Zustand vor (etwa $n$ Gatter) |
| Gleichstand Fall A | $S^* = \dfrac{N + 2Nn}{2N + 2n + n(n-1)/2} \approx n + \tfrac12$ | ab so vielen Schüssen ist der Chip teurer |

*Frage 2.1:* Stimmt $N\log_2 N$ Additionen für eine schnelle Hadamard-Transformation (siehe auch A3)?

*Frage 2.2:* Stimmt die Näherung $S^* \approx n + \tfrac12$ für großes $N$?

*Frage 2.3:* Kann man „etwa $2N$ Gatter, um einen beliebigen Vektor zu laden“ als Größenordnung so sagen? Qiskit braucht bei $n = 4$ elf CNOT-Gatter.

*Frage 2.4:* Stimmen die Zahlen für $n = 20$: klassisch 42.991.616, Fall A 209.738.200, Fall B 25.000, also ungefähr 1.700-mal weniger?

**Teil 3: Wie viele Schüsse braucht man mindestens?** Hier bin ich mir am wenigsten sicher. Aus Fano folgt für $K = 10$ Klassen und $P_e = 0{,}1$:
$$I_{\text{nötig}} = \log_2 K - h_2(P_e) - P_e\log_2(K-1) \approx 2{,}536 \text{ Bit}.$$
Gemessen habe ich, wie viel Information **ein** Schuss liefert, zum Beispiel $0{,}360$ Bit (ohne Mischung) und $0{,}162$ Bit (zufällige Haar-Mischung). Dann rechne ich
$$S_{\min} = \left\lceil \frac{I_{\text{nötig}}}{I_{\text{ein Schuss}}} \right\rceil \quad(\text{also } 8 \text{ bzw. } 16).$$

*Frage 3.1:* Habe ich die Fano-Ungleichung richtig nach $I_{\text{nötig}}$ umgestellt?

*Frage 3.2:* Ist $S_{\min}$ wirklich eine untere Schranke? Dafür müsste $I(Y; X_1,\dots,X_S) \le S \cdot I(Y; X_1)$ gelten. Die Schüsse sind aber nur unabhängig, wenn das Bild $x$ feststeht, nicht wenn nur die Klasse $Y$ feststeht (alle Schüsse kommen vom selben Bild). Gilt die Ungleichung trotzdem, wegen der Kette $Y \to x \to X_i$? Wenn nicht: Gibt es ein Gegenbeispiel oder eine richtige Schranke?

Am meisten hilft mir eine Liste: Frage, stimmt oder stimmt nicht, kurze Begründung. Bei 3.2 gern eine kleine Rechnung oder ein Gegenbeispiel.

**Zum Nachlesen:**

- Fano, Kettenregel, Datenverarbeitungs-Ungleichung: T. M. Cover, J. A. Thomas, *Elements of Information Theory*, 2. Aufl., Wiley 2006, Kapitel 2 (Abschnitte 2.5, 2.8 und 2.10).
- CZ-Gatter und Schaltungen: M. A. Nielsen, I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press 2010, Kapitel 4.
- Kosten für das Laden beliebiger Zustände: V. V. Shende, S. S. Bullock, I. L. Markov, „Synthesis of quantum-logic circuits“, *IEEE Transactions on Computer-Aided Design* 25(6), 2006; M. Plesch, Č. Brukner, „Quantum-state preparation with universal gate decompositions“, *Physical Review A* 83, 032302 (2011).
- Warum das Laden der Daten oft der Haken ist: S. Aaronson, „Read the fine print“, *Nature Physics* 11, 291–293 (2015).

### A2: Grundlagenkapitel gegenlesen

Kapitel 2 (Anhang D) soll der Jury die Mathematik erklären: Born-Regel, Hadamard-Matrix, die Fastfood-Mischung und Bits pro Gewicht beim Quantisieren.

Bitte schau besonders auf:

1. Ist jede Formel richtig (Normierung, Indizes, Transponierte, $O$-Notation)?
2. Ist die Schreibweise einheitlich und üblich, zum Beispiel $H^{\otimes n}$ oder $\odot 2$ für das elementweise Quadrat?
3. Stimmt „$H_N$ ist orthogonal ($H_N^\top H_N = I$)“, und ist $Wx = (WR)(R^\top x)$ für orthogonales $R$ richtig begründet?
4. Stimmt $\text{Bits/Gewicht} = b + 16/g$ (eine 16-Bit-Skala für jede Gruppe aus $g$ Gewichten)?
5. Wo würde jemand ohne Vorwissen, zum Beispiel eine Lehrkraft aus einem anderen Fach, hängen bleiben?

Anmerkungen direkt in den Ausdruck reichen völlig.

**Zum Nachlesen:**

- Orthogonale Matrizen: G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4. Aufl., Johns Hopkins University Press 2013, Kapitel 2 und 5.
- Rotation vor dem Quantisieren: A. Tseng u. a., „QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks“, ICML 2024.

### A3: Herleitung „Warum ist die feste Mischung so billig?“

Bei einer Probe-Begutachtung kam heraus, dass meiner Arbeit ein richtiger mathematischer Teil fehlt. Eine kurze, saubere Herleitung (in der Arbeit etwa eine halbe Seite) wäre genau das. Ich will sie verstehen und dann selbst aufschreiben; dafür würde mir eine korrekte Beweisskizze sehr helfen.

Zu zeigen wäre:

(a) $H_N = H^{\otimes n}$ ist symmetrisch und orthogonal: $H_N^\top = H_N$ und $H_N H_N = I$.

(b) Es gilt $H_{2N} = \tfrac{1}{\sqrt2}\begin{pmatrix} H_N & H_N \\ H_N & -H_N\end{pmatrix}$. Daraus folgt, dass $H_N x$ mit $N\log_2 N$ Additionen bzw. Subtraktionen (und einer Skalierung) auskommt statt mit $N^2$ Multiplikationen.

(c) $V = H_N D_2 H_N D_1$ ist orthogonal, also $\sum_k (Vx)_k^2 = \lVert x\rVert^2$. Für $\lVert x\rVert = 1$ sind die Quadrate dann von selbst Wahrscheinlichkeiten, genau wie bei der Born-Regel.

(d) $V$ ist durch $2N$ Vorzeichen festgelegt, also $2N$ Bit. Eine dichte Matrix braucht $N^2$ Zahlen.

(e) Freiwillig: Wenn die Vorzeichen in $D_1$ zufällig und unabhängig sind, gilt $\mathbb{E}\big[(H_N D_1 x)_k^2\big] = \lVert x\rVert^2 / N$ für jedes $k$. Im Mittel wird die „Energie“ also gleichmäßig auf alle Ausgänge verteilt.

Eine handschriftliche Skizze reicht, gern knapp.

**Zum Nachlesen:**

- Rechenregeln für das Kronecker-Produkt, z. B. $(A\otimes B)(C\otimes D) = AC \otimes BD$: R. A. Horn, C. R. Johnson, *Topics in Matrix Analysis*, Cambridge University Press 1991, Kapitel 4.
- Schnelle Walsh-Hadamard-Transformation: B. J. Fino, V. R. Algazi, „Unified matrix treatment of the fast Walsh-Hadamard transform“, *IEEE Transactions on Computers* C-25(11), 1976; außerdem J. Arndt, *Matters Computational*, Springer 2011 (frei als PDF), Kapitel zur Walsh-Transformation.
- Fastfood, also die Idee hinter meiner Mischung: Q. Le, T. Sarlós, A. Smola, „Fastfood – Approximating Kernel Expansions in Loglinear Time“, ICML 2013.
- Zu (e), zufällige Vorzeichen und Hadamard verteilen die Energie: N. Ailon, B. Chazelle, „The Fast Johnson–Lindenstrauss Transform and Approximate Nearest Neighbors“, *SIAM Journal on Computing* 39(1), 2009.

## 5 Wie es weitergeht

- Am besten zuerst A3, das hilft auch bei A1. Danach A1 und zum Schluss A2.
- Ob auf Papier, als Foto oder als PDF, ist egal.
- Es gibt keinen festen Termin. Die Arbeit gebe ich im Januar 2027 ab.
- Wenn etwas unklar formuliert ist, sag einfach Bescheid, das hilft mir auch.

Danke dir!

## Anhang A: `rechnung.py` (vollständig)

```python
@@RECHNUNG_PY@@
```

## Anhang B: Ergebnisse aus `rechnung.json`

@@RECHNUNG_JSON@@

## Anhang C: Kapitel 9.4 der Arbeit (Entwurf)

@@KAP94@@

## Anhang D: Kapitel 2 der Arbeit (Entwurf)

@@KAP2@@
