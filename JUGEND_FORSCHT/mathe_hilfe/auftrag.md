---
title: "Mathe-Hilfe für QIRE"
subtitle: "Drei Aufgaben für dich"
---

## Kurz vorweg

Hey, danke schon mal, dass du dir das anschaust!

Ich mache dieses Jahr bei Jugend forscht mit. Mein Projekt heißt QIRE und dreht sich um eine Frage: Kann man KI sparsamer machen, wenn man sich Tricks von Quantencomputern abschaut? Gerechnet wird dabei alles ganz normal auf dem PC, einen Quantencomputer brauche ich nicht.

An drei Stellen bin ich mir mit der Mathe nicht sicher, und da wärst du echt eine große Hilfe. Ganz unten im Anhang findest du alles, was du brauchst: mein Rechenskript, die Ergebnisse und die zwei Kapitel aus meiner Arbeit, um die es geht.

## 1 Was ich eigentlich mache

Eine Schicht in einem neuronalen Netz ist im Kern eine riesige Matrix $W$, die mit dem Eingabevektor $x$ multipliziert wird. Bei $N$ Eingängen sind das $N^2$ Zahlen, die das Netz lernen und speichern muss. Bei einem Bild mit $32\times 32$ Pixeln, also $N = 1024$, ist das schon über eine Million.

Ein Quantencomputer macht etwas Ähnliches, nur ohne gelernte Zahlen: Er mischt seine Werte mit festen Gattern, vor allem dem Hadamard-Gatter. Am Ende misst er, und die Wahrscheinlichkeit für ein Ergebnis ist das Quadrat des Werts (Born-Regel). Gelernt wird dabei nichts.

Genau das baue ich nach. Statt $W$ nehme ich

$$V = H_N\, D_2\, H_N\, D_1$$

und quadriere danach jeden Eintrag: $p_k = (Vx)_k^2$. Dabei ist $H_N$ die Hadamard-Matrix (alle Einträge $\pm 1/\sqrt{N}$, $N = 2^n$), und $D_1, D_2$ sind Diagonalmatrizen mit zufälligen Vorzeichen $\pm 1$. Gelernt wird bei mir nur noch eine kleine Schicht dahinter.

**Was dabei rausgekommen ist:**

- Mit nur 110 Parametern schafft mein Netz etwa 80 % bei handgeschriebenen Ziffern.
- Bei Bildern von Kleidung ersetzt die feste Mischung eine Schicht mit 16,8 Millionen Parametern, ohne schlechter zu werden, und ist bei großen Schichten 3,6- bis 19-mal schneller.
- Bei echten Farbfotos klappt es nicht, da fehlen etwa 6 Prozentpunkte.
- Wenn man nicht Parameter, sondern Speicher in Bytes vergleicht, gewinnt meistens ein kleines normales Netz.
- Das Quadrat ist nichts Besonderes, andere Funktionen gehen genauso gut. Am Ende ist alles klassisch erklärbar, ein echter Quantenvorteil ist es also nicht.

Jeden Versuch habe ich vorher festgelegt und mit 8 bis 20 Wiederholungen gerechnet, damit kein Zufallstreffer dabei ist.

## 2 Was ich von dir bräuchte

- **A1:** Eine Rechnung checken, ab wann ein echter Quantencomputer billiger wäre (ca. 2 Stunden).
- **A2:** Mein Kapitel mit den Formeln gegenlesen (ca. 1 Stunde).
- **A3:** Mir helfen zu beweisen, warum die feste Mischung so billig ist (ca. 1–2 Stunden).

Schreiben musst du nichts für die Arbeit, das mache ich selbst. Bei Jugend forscht zählt, was ich selbst gemacht habe. Du sollst mir sagen, wo was falsch ist, und mir Sachen erklären. Natürlich schreibe ich in die Arbeit, dass du mir geholfen hast.

Am besten fängst du mit A3 an, das hilft auch bei A1. Es gibt keinen Zeitdruck, abgeben muss ich erst im Januar. Ob du auf Papier, als Foto oder als PDF antwortest, ist egal. Und wenn was komisch formuliert ist, sag einfach Bescheid.

## 3 Was du dafür brauchst

- Matrizen (Transponieren, Orthogonalität, Kronecker-Produkt), Logarithmen, ein bisschen Wahrscheinlichkeitsrechnung.
- Für A1 Teil 3 ein bisschen Informationstheorie. Das Nötigste steht hier:
  - $I(Y;X)$ ist die gegenseitige Information zwischen der richtigen Klasse $Y$ und dem Messergebnis $X$ (in Bit).
  - $h_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ ist die binäre Entropie.
  - Fano-Ungleichung: Bei $K$ Klassen und Fehlerwahrscheinlichkeit $P_e$ gilt $H(Y\mid X) \le h_2(P_e) + P_e \log_2(K-1)$.
- Eine einzelne Messung nenne ich **Schuss**. Mit $S$ Schüssen schätzt man die Wahrscheinlichkeiten über die Häufigkeiten.
- Papier reicht. Python brauchst du nur, wenn du Zahlen selbst nachrechnen willst.

## 4 Die Aufgaben

### A1: Lohnt sich ein echter Quantencomputer?

In Kapitel 9.4 (Anhang C) rechne ich aus, wann meine Mischung auf einem echten Quantenchip billiger wäre als auf dem PC. Die Rechnung steckt in `rechnung.py` (Anhang A), die Zahlen stehen in Anhang B. Den Code musst du nicht lesen, alle Formeln stehen hier.

**Teil 1: Schaltung und Formel.** Mein Skript prüft, dass die Quantenschaltung $H^{\otimes n}\cdot \prod \mathrm{CZ}_{ij} \cdot H^{\otimes n}$ dasselbe macht wie $H_N D H_N$ mit

$$D_{kk} = (-1)^{\sum_{(i,j)} b_i(k)\, b_j(k)}.$$

Dabei ist $b_q(k)$ das $q$-te Bit von $k$. Am Computer kommt dasselbe raus (Abweichung $10^{-16}$), aber ich will sicher sein, dass es auch theoretisch stimmt.

*Frage 1.1:* Warum ist ein CZ-Gatter auf den Qubits $i, j$ genau die Diagonalmatrix mit $(-1)^{b_i(k) b_j(k)}$? Und stimmt meine Formel für $D$?

**Teil 2: Was kostet wie viel?** ($N = 2^n$, $S = 100$ Schüsse)

| Was | Formel | Erklärung |
|---|---|---|
| normale Matrix | $N^2$ | Matrix mal Vektor |
| PC mit Trick (FWHT) | $N + 2Nn$ | Eingabe lesen, zweimal schnelle Hadamard-Transformation |
| Quantenchip, Mischen pro Schuss | $2n + n(n-1)/2$ | $2n$ Hadamard-Gatter, höchstens $n(n-1)/2$ CZ |
| Fall A: Daten erst laden | $S\,(2N + 2n + n(n-1)/2)$ | einen beliebigen Vektor laden kostet etwa $2N$ Gatter |
| Fall B: Daten schon im Chip | $S\,(n + 2n + n(n-1)/2)$ | etwa $n$ Gatter |
| Gleichstand Fall A | $S^* = \dfrac{N + 2Nn}{2N + 2n + n(n-1)/2} \approx n + \tfrac12$ | ab so vielen Schüssen ist der Chip teurer |

*Frage 2.1:* Braucht die schnelle Hadamard-Transformation wirklich $N\log_2 N$ Additionen (siehe A3)?

*Frage 2.2:* Stimmt $S^* \approx n + \tfrac12$, wenn $N$ groß ist?

*Frage 2.3:* Kann man sagen, dass man für einen beliebigen Vektor etwa $2N$ Gatter braucht? Qiskit braucht bei $n = 4$ elf CNOT-Gatter.

*Frage 2.4:* Stimmen die Zahlen für $n = 20$? Ich habe: PC 42.991.616, Fall A 209.738.200, Fall B 25.000, also etwa 1.700-mal weniger.

**Teil 3: Wie viele Schüsse braucht man mindestens?** Das ist die Stelle, bei der ich mir am unsichersten bin. Aus Fano folgt für $K = 10$ Klassen und $P_e = 0{,}1$:

$$I_{\text{nötig}} = \log_2 K - h_2(P_e) - P_e\log_2(K-1) \approx 2{,}536 \text{ Bit}.$$

Gemessen habe ich, wie viel Information **ein** Schuss bringt, zum Beispiel $0{,}360$ Bit ohne Mischung und $0{,}162$ Bit mit zufälliger Mischung. Dann rechne ich einfach

$$S_{\min} = \left\lceil \frac{I_{\text{nötig}}}{I_{\text{ein Schuss}}} \right\rceil \quad(\text{also } 8 \text{ bzw. } 16).$$

*Frage 3.1:* Habe ich Fano richtig umgestellt?

*Frage 3.2:* Darf ich das überhaupt so rechnen? Dafür müsste $I(Y; X_1,\dots,X_S) \le S \cdot I(Y; X_1)$ gelten. Die Schüsse sind aber nur unabhängig, wenn das Bild $x$ feststeht, nicht wenn nur die Klasse $Y$ feststeht, weil alle Schüsse vom selben Bild kommen. Gilt die Ungleichung trotzdem (Kette $Y \to x \to X_i$)? Wenn nicht: Gibt es ein Gegenbeispiel oder eine bessere Schranke?

Am meisten hilft mir eine kurze Liste: Frage, stimmt oder stimmt nicht, warum. Bei 3.2 gern mit kleiner Rechnung.

**Zum Nachlesen:**

- Fano, Kettenregel, Datenverarbeitungs-Ungleichung: Cover & Thomas, *Elements of Information Theory*, 2. Aufl., Wiley 2006, Kapitel 2 (2.5, 2.8, 2.10).
- CZ-Gatter und Schaltungen: Nielsen & Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press 2010, Kapitel 4.
- Was das Laden von Daten kostet: Shende, Bullock & Markov, „Synthesis of quantum-logic circuits“, *IEEE Trans. CAD* 25(6), 2006; Plesch & Brukner, „Quantum-state preparation with universal gate decompositions“, *Phys. Rev. A* 83, 032302 (2011).
- Warum das Laden oft der Haken ist: Aaronson, „Read the fine print“, *Nature Physics* 11, 291–293 (2015).

### A2: Mein Formel-Kapitel gegenlesen

Kapitel 2 (Anhang D) soll der Jury die Mathe hinter meinem Projekt erklären. Schau bitte vor allem:

1. Sind alle Formeln richtig (Normierung, Indizes, Transponierte, $O$-Notation)?
2. Schreibe ich Sachen so, wie man sie normalerweise schreibt, zum Beispiel $H^{\otimes n}$ oder $\odot 2$ für „jeden Eintrag quadrieren“?
3. Stimmt, dass $H_N$ orthogonal ist ($H_N^\top H_N = I$)? Und ist $Wx = (WR)(R^\top x)$ für orthogonales $R$ richtig erklärt?
4. Stimmt $\text{Bits pro Gewicht} = b + 16/g$, also eine 16-Bit-Zahl für jede Gruppe aus $g$ Gewichten?
5. Wo würde jemand ohne Vorwissen hängen bleiben, zum Beispiel ein Lehrer, der kein Mathe unterrichtet?

Anmerkungen direkt in den Ausdruck reichen völlig.

**Zum Nachlesen:**

- Orthogonale Matrizen: Golub & Van Loan, *Matrix Computations*, 4. Aufl., Johns Hopkins University Press 2013, Kapitel 2 und 5.
- Drehen vor dem Runden: Tseng u. a., „QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks“, ICML 2024.

### A3: Warum ist die Mischung so billig?

Bei einer Probe-Bewertung hieß es, meiner Arbeit fehle ein richtiger Mathe-Teil. Mit einer kurzen Herleitung, etwa eine halbe Seite, wäre das gelöst. Ich will sie verstehen und dann selbst aufschreiben, eine Beweisskizze von dir wäre super.

Zeigen müsste man:

(a) $H_N = H^{\otimes n}$ ist symmetrisch und orthogonal, also $H_N^\top = H_N$ und $H_N H_N = I$.

(b) $H_{2N} = \tfrac{1}{\sqrt2}\begin{pmatrix} H_N & H_N \\ H_N & -H_N\end{pmatrix}$. Daraus folgt, dass man $H_N x$ mit $N\log_2 N$ Additionen und Subtraktionen ausrechnen kann statt mit $N^2$ Multiplikationen.

(c) $V = H_N D_2 H_N D_1$ ist orthogonal, also $\sum_k (Vx)_k^2 = \lVert x\rVert^2$. Wenn $\lVert x\rVert = 1$ ist, sind die Quadrate also automatisch Wahrscheinlichkeiten, genau wie bei der Born-Regel.

(d) $V$ hängt nur von $2N$ Vorzeichen ab, also $2N$ Bit. Eine normale Matrix braucht $N^2$ Zahlen.

(e) Nur wenn du Lust hast: Wenn die Vorzeichen in $D_1$ zufällig und unabhängig sind, gilt $\mathbb{E}\big[(H_N D_1 x)_k^2\big] = \lVert x\rVert^2 / N$ für jedes $k$. Im Schnitt wird alles also gleichmäßig verteilt.

Eine Skizze auf Papier reicht völlig.

**Zum Nachlesen:**

- Rechenregeln für das Kronecker-Produkt, z. B. $(A\otimes B)(C\otimes D) = AC \otimes BD$: Horn & Johnson, *Topics in Matrix Analysis*, Cambridge University Press 1991, Kapitel 4.
- Schnelle Hadamard-Transformation: Fino & Algazi, „Unified matrix treatment of the fast Walsh-Hadamard transform“, *IEEE Trans. Computers* C-25(11), 1976; Arndt, *Matters Computational*, Springer 2011 (gibt es kostenlos als PDF), Kapitel zur Walsh-Transformation.
- Die Idee hinter meiner Mischung (Fastfood): Le, Sarlós & Smola, „Fastfood – Approximating Kernel Expansions in Loglinear Time“, ICML 2013.
- Zu (e): Ailon & Chazelle, „The Fast Johnson–Lindenstrauss Transform and Approximate Nearest Neighbors“, *SIAM J. Computing* 39(1), 2009.

Danke dir, echt!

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
