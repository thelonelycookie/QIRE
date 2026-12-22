---
title: "QIRE: Mathematische Prüfaufgaben"
subtitle: "Jugend forscht 2027, Fachgebiet Mathematik/Informatik"
---

## 1 Projekt QIRE

Dichte Schichten neuronaler Netze bestimmen einen großen Teil von Speicher- und Rechenbedarf: Eine Schicht $y = Wx$ mit $W \in \mathbb{R}^{N\times N}$ hat $N^2$ Parameter und kostet $N^2$ Multiplikationen; bei $N = 1024$ (Bild mit $32\times 32$ Pixeln) sind das rund $10^6$. QIRE (quanten-inspirierte, ressourceneffiziente Schicht) untersucht, ob sich zwei Bausteine eines Quantencomputers als Vorbild für sparsamere Schichten auf klassischer Hardware eignen: die feste Mischung durch Hadamard- und Vorzeichen-Gatter und die quadratische Auslese nach der Born-Regel.

Die gelernte Matrix $W$ wird ersetzt durch die feste, orthogonale Mischung

$$V = H_N\, D_2\, H_N\, D_1,$$

gefolgt von der elementweisen Quadrierung $p_k = (Vx)_k^2$. Dabei ist $H_N = H^{\otimes n}$ die normierte Walsh-Hadamard-Matrix ($N = 2^n$, Einträge $\pm 1/\sqrt{N}$), und $D_1, D_2$ sind Diagonalmatrizen mit zufälligen Vorzeichen $\pm 1$. Trainiert wird nur eine kleine Ausgabeschicht. Die Konstruktion entspricht der Fastfood-Mischung (Le u. a. 2013).

Alle Versuche sind vorregistriert (Hypothese, Gegner, Abbruchkriterium vor dem Lauf festgelegt), werden mit 8–20 unabhängigen Seeds gerechnet und gepaart ausgewertet (exakter Wilcoxon- bzw. gepaarter t-Test, Holm-Korrektur, TOST für Gleichwertigkeit). Gegner erhalten nach Möglichkeit dasselbe Parameter- bzw. Byte-Budget.

**Hauptergebnisse:**

- Eine gelernte Quantenschaltung ist von der festen Mischung nicht zu unterscheiden (gleichwertig innerhalb $\pm 0{,}5$ pp).
- 110 reelle Parameter erreichen $80{,}46 \pm 0{,}81\,\%$ auf MNIST $16\times 16$.
- Auf Fashion-MNIST $32\times 32$ ersetzt die feste Schicht eine dichte Schicht mit 16,8 Mio. Parametern ohne Verlust; ab $N \ge 4096$ ist sie auf der CPU 3,6- bis 19-mal schneller.
- Auf Rohpixeln von CIFAR-10 versagt sie ($-6{,}33$ pp).
- Bei gleichem Byte-Budget ist meist ein kleines dichtes Modell überlegen.
- Das Born-Quadrat ist gegenüber anderen Nichtlinearitäten nicht systematisch besser.

Die Wirkung ist damit vollständig klassisch erklärbar; es handelt sich um einen quanten-inspirierten Ansatz, nicht um einen Quantenvorteil. Die schriftliche Arbeit wird im Januar 2027 abgegeben.

## 2 Gegenstand der Prüfung

Drei Teile der Arbeit sollen mathematisch geprüft werden:

- **A1:** Ressourcenabschätzung für echte Quantenhardware (Kapitel 9.4, Skript `rechnung.py`), ca. 2 h.
- **A2:** Grundlagenkapitel mit den verwendeten Formeln (Kapitel 2), ca. 1 h.
- **A3:** Herleitung der Kosten und Eigenschaften der festen Mischung, ca. 1–2 h.

Erbeten sind Prüfung, Korrekturen und Beweisskizzen; die Texte der Arbeit verfasse ich selbst, die Unterstützung wird unter „Unterstützungsleistungen“ genannt. Empfohlene Reihenfolge: A3, A1, A2. Form der Rückmeldung beliebig (Papier, Foto, PDF); einen festen Termin gibt es nicht. Alle Unterlagen stehen im Anhang.

## 3 Voraussetzungen

- Lineare Algebra (Orthogonalität, Kronecker-Produkt), Logarithmen, elementare Wahrscheinlichkeitsrechnung.
- Für A1 Teil 3 Grundbegriffe der Informationstheorie:
  - $I(Y;X)$ ist die gegenseitige Information zwischen der richtigen Klasse $Y$ und dem Messergebnis $X$ (in Bit).
  - $h_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ ist die binäre Entropie.
  - Fano-Ungleichung: Bei $K$ Klassen und Fehlerwahrscheinlichkeit $P_e$ gilt $H(Y\mid X) \le h_2(P_e) + P_e \log_2(K-1)$.
- Eine einzelne Messung heißt **Schuss**; mit $S$ Schüssen werden die $p_k$ über relative Häufigkeiten geschätzt.
- Das Nachrechnen ist ohne Programmierung möglich; `rechnung.py` dient nur der Kontrolle.

## 4 Die Aufgaben

### A1: Ressourcenabschätzung für Quantenhardware

Kapitel 9.4 (Anhang C) schätzt ab, ab wann die Mischung auf einem Quantenprozessor billiger wäre als klassisch. Die Rechnung steht in `rechnung.py` (Anhang A), die Ergebnisse in Anhang B; alle Formeln sind hier wiedergegeben.

**Teil 1: Äquivalenz von Schaltung und Matrix.** Das Skript prüft, dass die Quantenschaltung $H^{\otimes n}\cdot \prod \mathrm{CZ}_{ij} \cdot H^{\otimes n}$ dasselbe macht wie $H_N D H_N$ mit

$$D_{kk} = (-1)^{\sum_{(i,j)} b_i(k)\, b_j(k)}.$$

Dabei ist $b_q(k)$ das $q$-te Bit von $k$. Numerisch stimmen beide überein (maximale Abweichung $1{,}1\cdot 10^{-16}$); ein analytischer Nachweis fehlt.

*Frage 1.1:* Ist $\mathrm{CZ}_{ij}$ in der Rechenbasis die Diagonalmatrix mit Einträgen $(-1)^{b_i(k) b_j(k)}$, und ist die Formel für $D$ damit korrekt?

**Teil 2: Kostenmodell** ($N = 2^n$, $S = 100$ Schüsse)

| Größe | Formel | Bedeutung |
|---|---|---|
| dicht | $N^2$ | Matrix-Vektor-Produkt |
| klassisch (FWHT) | $N + 2Nn$ | Eingabe lesen, zwei schnelle Hadamard-Transformationen |
| Quantenmischung je Schuss | $2n + n(n-1)/2$ | $2n$ Hadamard-Gatter, höchstens $n(n-1)/2$ CZ |
| Fall A: Laden klassischer Daten | $S\,(2N + 2n + n(n-1)/2)$ | Zustandspräparation eines beliebigen Vektors ca. $2N$ Gatter |
| Fall B: Daten liegen als Quantenzustand vor | $S\,(n + 2n + n(n-1)/2)$ | ca. $n$ Gatter |
| Gleichstand Fall A | $S^* = \dfrac{N + 2Nn}{2N + 2n + n(n-1)/2} \approx n + \tfrac12$ | Schusszahl, ab der Fall A teurer ist |

*Frage 2.1:* Ist der Aufwand der schnellen Walsh-Hadamard-Transformation mit $N\log_2 N$ Additionen korrekt angesetzt (vgl. A3)?

*Frage 2.2:* Gilt $S^* \to n + \tfrac12$ für $N \to \infty$?

*Frage 2.3:* Ist $\Theta(N)$ bzw. ca. $2N$ Gatter für die Präparation eines beliebigen Zustands als Größenordnung vertretbar? (Qiskit: 11 CNOT bei $n = 4$.)

*Frage 2.4:* Sind die Werte für $n = 20$ korrekt: klassisch 42.991.616, Fall A 209.738.200, Fall B 25.000 (Faktor ca. 1.700)?

**Teil 3: Untere Schranke für die Schusszahl.** Aus der Fano-Ungleichung folgt für $K = 10$ Klassen und $P_e = 0{,}1$:

$$I_{\text{nötig}} = \log_2 K - h_2(P_e) - P_e\log_2(K-1) \approx 2{,}536 \text{ Bit}.$$

Gemessen wurde die Information eines einzelnen Schusses, z. B. $0{,}360$ Bit (Identität) und $0{,}162$ Bit (Haar-Mischung). Daraus wird gesetzt:

$$S_{\min} = \left\lceil \frac{I_{\text{nötig}}}{I_{\text{ein Schuss}}} \right\rceil \quad(\text{also } 8 \text{ bzw. } 16).$$

*Frage 3.1:* Ist die Umformung der Fano-Ungleichung nach $I_{\text{nötig}}$ korrekt?

*Frage 3.2:* Ist $S_{\min}$ eine gültige untere Schranke? Dafür müsste $I(Y; X_1,\dots,X_S) \le S \cdot I(Y; X_1)$ gelten. Die Schüsse sind jedoch nur bedingt auf das Bild $x$ unabhängig, nicht bedingt auf die Klasse $Y$. Gilt die Ungleichung dennoch (Markov-Kette $Y \to x \to X_i$)? Falls nicht: Gegenbeispiel oder korrekte Schranke?

Erwartete Rückmeldung: je Frage „korrekt / fehlerhaft“ mit kurzer Begründung; zu 3.2 Beweis- oder Gegenbeispielskizze.

**Zum Nachlesen:**

- Fano, Kettenregel, Datenverarbeitungs-Ungleichung: Cover & Thomas, *Elements of Information Theory*, 2. Aufl., Wiley 2006, Kapitel 2 (2.5, 2.8, 2.10).
- CZ-Gatter und Schaltungen: Nielsen & Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press 2010, Kapitel 4.
- Kosten der Zustandspräparation: Shende, Bullock & Markov, „Synthesis of quantum-logic circuits“, *IEEE Trans. CAD* 25(6), 2006; Plesch & Brukner, „Quantum-state preparation with universal gate decompositions“, *Phys. Rev. A* 83, 032302 (2011).
- Datenladen als Engpass: Aaronson, „Read the fine print“, *Nature Physics* 11, 291–293 (2015).

### A2: Prüfung des Grundlagenkapitels

Kapitel 2 (Anhang D) führt die mathematischen Grundlagen ein. Zu prüfen:

1. Sind alle Formeln richtig (Normierung, Indizes, Transponierte, $O$-Notation)?
2. Ist die Notation einheitlich und üblich (z. B. $H^{\otimes n}$, $\odot 2$ für elementweises Quadrat)?
3. Sind die Aussagen $H_N^\top H_N = I$ und $Wx = (WR)(R^\top x)$ für orthogonales $R$ korrekt begründet?
4. Ist $\text{Bits/Gewicht} = b + 16/g$ (eine 16-Bit-Skala je Gruppe von $g$ Gewichten) korrekt?
5. Welche Stellen sind für Leser ohne Vorwissen nicht nachvollziehbar?

Rückmeldung als Anmerkungen im Ausdruck.

**Zum Nachlesen:**

- Orthogonale Matrizen: Golub & Van Loan, *Matrix Computations*, 4. Aufl., Johns Hopkins University Press 2013, Kapitel 2 und 5.
- Rotation vor der Quantisierung: Tseng u. a., „QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks“, ICML 2024.

### A3: Kosten und Eigenschaften der festen Mischung

Die Arbeit soll einen kurzen mathematischen Kern erhalten (ca. eine halbe Seite). Benötigt werden Beweisskizzen zu folgenden Aussagen:

(a) $H_N = H^{\otimes n}$ ist symmetrisch und orthogonal, also $H_N^\top = H_N$ und $H_N H_N = I$.

(b) $H_{2N} = \tfrac{1}{\sqrt2}\begin{pmatrix} H_N & H_N \\ H_N & -H_N\end{pmatrix}$; folglich lässt sich $H_N x$ mit $N\log_2 N$ Additionen/Subtraktionen und einer Skalierung berechnen statt mit $N^2$ Multiplikationen.

(c) $V = H_N D_2 H_N D_1$ ist orthogonal, also $\sum_k (Vx)_k^2 = \lVert x\rVert^2$; für $\lVert x\rVert = 1$ bilden die $p_k$ eine Wahrscheinlichkeitsverteilung (analog zur Born-Regel).

(d) $V$ ist durch $2N$ Vorzeichen ($2N$ Bit) bestimmt, eine dichte Matrix durch $N^2$ reelle Zahlen.

(e) Optional: Für unabhängige, gleichverteilte Vorzeichen in $D_1$ gilt $\mathbb{E}\big[(H_N D_1 x)_k^2\big] = \lVert x\rVert^2 / N$ für alle $k$, d. h. die Energie wird im Erwartungswert gleichmäßig verteilt.

Erwartete Rückmeldung: knappe Beweisskizzen.

**Zum Nachlesen:**

- Rechenregeln für das Kronecker-Produkt, z. B. $(A\otimes B)(C\otimes D) = AC \otimes BD$: Horn & Johnson, *Topics in Matrix Analysis*, Cambridge University Press 1991, Kapitel 4.
- Schnelle Hadamard-Transformation: Fino & Algazi, „Unified matrix treatment of the fast Walsh-Hadamard transform“, *IEEE Trans. Computers* C-25(11), 1976; Arndt, *Matters Computational*, Springer 2011 (frei verfügbar), Kapitel zur Walsh-Transformation.
- Fastfood-Mischung: Le, Sarlós & Smola, „Fastfood – Computing Hilbert Space Expansions in loglinear time“, ICML 2013, PMLR 28(3):244–252.
- Zu (e): Ailon & Chazelle, „The Fast Johnson–Lindenstrauss Transform and Approximate Nearest Neighbors“, *SIAM J. Computing* 39(1), 2009.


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
