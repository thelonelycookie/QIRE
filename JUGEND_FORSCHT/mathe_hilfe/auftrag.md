---
title: "Drei Mathe-Aufgaben zum Projekt QIRE"
subtitle: "Bitte um Prüfung und Mithilfe · Jugend forscht 2027 · Stand 17.11.2026"
---

## Zusammenfassung

Mein Jugend-forscht-Projekt QIRE untersucht, ob Bausteine aus der Quantenphysik (die Hadamard-Mischung und das Betragsquadrat der Born-Regel) neuronale Netze sparsamer machen können. Alles läuft auf normalen Computern. In der schriftlichen Arbeit gibt es drei Stellen, an denen ich mir eine zweite, mathematisch sichere Meinung wünsche: **(A1)** eine Ressourcenrechnung zu echter Quantenhardware, **(A2)** das Grundlagenkapitel mit den Formeln und **(A3)** eine kurze Herleitung, warum die feste Mischung so billig ist. Dieses Dokument erklärt den Kontext, beschreibt jede Aufgabe genau und enthält alle nötigen Unterlagen im Anhang. Gesamtaufwand etwa 4–5 Stunden.

**Wichtig:** Jugend forscht bewertet meine Eigenleistung. Du prüfst, erklärst und weist auf Fehler hin; den Text in der Arbeit schreibe ich selbst. Deine Hilfe nenne ich namentlich im Abschnitt „Unterstützungsleistungen“.

## 1 Einleitung: Worum geht es?

Eine normale Schicht eines neuronalen Netzes multipliziert einen Eingabevektor $x \in \mathbb{R}^N$ mit einer gelernten Matrix $W \in \mathbb{R}^{N\times N}$. Das kostet $N^2$ gespeicherte Zahlen und $N^2$ Rechenschritte.

Ich ersetze $W$ durch eine **feste Mischung**
$$V = H_N\, D_2\, H_N\, D_1,$$
wobei $H_N$ die normierte Walsh-Hadamard-Matrix ist ($N = 2^n$, Einträge $\pm 1/\sqrt{N}$) und $D_1, D_2$ Diagonalmatrizen mit zufälligen Vorzeichen $\pm 1$ sind. Danach wird elementweise quadriert: $p_k = (Vx)_k^2$. Das entspricht genau dem, was ein Quantencomputer tut: Zustand mischen (Hadamard-Gatter, Vorzeichen-Gatter) und dann messen (Born-Regel $p_k = |c_k|^2$).

Meine Messungen zeigen: Das funktioniert auf einfachen Bilddaten genauso gut wie gelernte Schichten, mit sehr viel weniger Parametern. Die Wirkung ist aber vollständig klassisch erklärbar, es ist also kein „Quantenvorteil“.

## 2 Benötigte Grundlagen (kurz)

- **Hadamard-Matrix:** $H = \tfrac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$, $\;H_N = H^{\otimes n}$ (Kronecker-Produkt).
- **Born-Regel:** Ein Zustand $\psi \in \mathbb{C}^N$ mit $\lVert\psi\rVert = 1$ liefert bei einer Messung das Ergebnis $k$ mit Wahrscheinlichkeit $|\psi_k|^2$. Eine Messung heißt **Schuss**; mit $S$ Schüssen schätzt man die $p_k$ über Häufigkeiten.
- **Information:** $I(Y;X)$ ist die gegenseitige Information (in Bit) zwischen Klasse $Y$ und Messergebnis $X$; $h_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ ist die binäre Entropie.
- **Fano-Ungleichung:** Für $K$ Klassen und Fehlerwahrscheinlichkeit $P_e$ gilt $H(Y\mid X) \le h_2(P_e) + P_e \log_2(K-1)$.

## 3 Die Aufgaben

### Aufgabe A1: Ressourcenrechnung nachprüfen (ca. 2 h)

**Kontext.** In Kapitel 9.4 der Arbeit (Anhang C) rechne ich aus, wann eine QIRE-Mischung auf einem echten Quantenchip billiger wäre als auf einem PC. Die Rechnung steht im Python-Skript `rechnung.py` (Anhang A), die Ergebnisse in `rechnung.json` (Anhang B, als Tabellen). Programmieren musst du nicht; die Formeln stehen alle im Skript und unten.

**Teil 1 – Schaltung = Formel.** Das Skript prüft mit Qiskit, dass die Schaltung $H^{\otimes n}\cdot \prod \mathrm{CZ}_{ij} \cdot H^{\otimes n}$ dasselbe tut wie $H_N D H_N$ mit
$$D_{kk} = (-1)^{\sum_{(i,j)} b_i(k)\, b_j(k)},$$
wobei $b_q(k)$ das $q$-te Bit von $k$ ist (gemessen: maximale Abweichung $1{,}1\cdot 10^{-16}$).

*Frage 1.1:* Warum ist ein CZ-Gatter auf den Qubits $i,j$ genau die Diagonalmatrix mit Einträgen $(-1)^{b_i(k) b_j(k)}$? Stimmt die Formel für $D$?

**Teil 2 – Kostenmodell** (für $N = 2^n$, $S = 100$ Schüsse):

| Größe | Formel im Skript | Bedeutung |
|---|---|---|
| dicht | $N^2$ | Matrix-Vektor-Produkt |
| klassisch (FWHT) | $N + 2Nn$ | Eingabe lesen + zwei schnelle Hadamard-Transformationen |
| Quanten-Mischung je Schuss | $2n + n(n-1)/2$ | $2n$ Hadamard-Gatter + höchstens $n(n-1)/2$ CZ |
| Fall A: Daten laden | $S\,(2N + 2n + n(n-1)/2)$ | beliebigen Vektor laden kostet ca. $2N$ Gatter |
| Fall B: Quantendaten | $S\,(n + 2n + n(n-1)/2)$ | Daten liegen schon als Zustand vor (ca. $n$ Gatter) |
| Gleichstand Fall A | $S^* = \dfrac{N + 2Nn}{2N + 2n + n(n-1)/2} \approx n + \tfrac12$ | ab so vielen Schüssen verliert der Chip |


*Frage 2.1:* Ist $N\log_2 N$ Additionen je schneller Hadamard-Transformation richtig gezählt (vgl. A3)?

*Frage 2.2:* Stimmt die Näherung $S^* \approx n + \tfrac12$ für großes $N$?

*Frage 2.3:* Ist „ca. $2N$ Gatter zum Laden eines beliebigen Vektors“ als Größenordnung vertretbar? (Bei $n = 4$ zählt Qiskit 11 CNOT-Gatter.)

*Frage 2.4:* Prüfe die Beispielzahlen für $n = 20$: klassisch 42.991.616, Fall A 209.738.200, Fall B 25.000, also etwa 1.700-mal weniger.

**Teil 3 – Mindestzahl an Schüssen (das mathematisch Spannendste).** Aus Fano folgt für $K = 10$ Klassen und $P_e = 0{,}1$:
$$I_{\text{nötig}} = \log_2 K - h_2(P_e) - P_e\log_2(K-1) \approx 2{,}536 \text{ Bit}.$$
Gemessen habe ich, wie viel Information **ein** Schuss liefert, z. B. $0{,}360$ Bit (Identität) und $0{,}162$ Bit (Haar-Mischung). Das Skript setzt dann
$$S_{\min} = \left\lceil \frac{I_{\text{nötig}}}{I_{\text{ein Schuss}}} \right\rceil \quad(\text{z. B. } 8 \text{ bzw. } 16).$$

*Frage 3.1:* Stimmt die Umformung der Fano-Ungleichung zu $I_{\text{nötig}}$?

*Frage 3.2:* **Ist $S_{\min}$ wirklich eine untere Schranke?** Dafür bräuchte man $I(Y; X_1,\dots,X_S) \le S \cdot I(Y; X_1)$. Die Schüsse sind unabhängig *gegeben das Bild* $x$, aber nicht unbedingt *gegeben die Klasse* $Y$ (alle hängen am selben Bild). Gilt die Ungleichung trotzdem (Kette $Y \to x \to X_i$)? Falls nein: Gegenbeispiel oder eine korrekte Schranke?

**Abgabe A1:** Liste „Frage – stimmt / stimmt nicht – Begründung in 1–3 Sätzen“. Bei 3.2 gern eine kurze Rechnung oder ein Gegenbeispiel.

### Aufgabe A2: Grundlagenkapitel gegenlesen (ca. 1 h)

**Kontext.** Kapitel 2 der Arbeit (Anhang D) erklärt die Mathematik für die Jury: Born-Regel, Hadamard-Matrix, Fastfood-Mischung, Bits pro Gewicht bei der Quantisierung.

**Was zu prüfen ist:**

1. Ist jede Formel korrekt (Normierung, Indizes, Transponierte, $O$-Notation)?
2. Ist die Notation einheitlich und üblich (z. B. $H^{\otimes n}$, $\odot 2$ für elementweises Quadrat)?
3. Stimmt die Aussage „$H_N$ ist orthogonal ($H_N^\top H_N = I$)“, und ist $Wx = (WR)(R^\top x)$ für orthogonales $R$ richtig begründet?
4. Stimmt $\text{Bits/Gewicht} = b + 16/g$ (eine 16-Bit-Skala je Gruppe von $g$ Gewichten)?
5. Wo würde eine Lehrkraft oder ein Jurymitglied ohne Vorwissen stolpern?

**Abgabe A2:** Markierungen im Ausdruck oder eine Liste „Stelle – Problem – Vorschlag“.

### Aufgabe A3: Herleitung „Warum ist die feste Mischung so billig?“ (ca. 1–2 h)

**Kontext.** Die Jury-Probelesung meinte, der Arbeit fehle ein mathematischer Kern. Eine saubere, kurze Herleitung (eine halbe Seite in der Arbeit) würde das ändern. Ich möchte sie verstehen und dann selbst aufschreiben; du hilfst mir mit einer korrekten Skizze.

**Zu zeigen:**

(a) $H_N = H^{\otimes n}$ ist symmetrisch und orthogonal: $H_N^\top = H_N$, $H_N H_N = I$.


(b) Rekursion $H_{2N} = \tfrac{1}{\sqrt2}\begin{pmatrix} H_N & H_N \\ H_N & -H_N\end{pmatrix}$. Folgere: $H_N x$ braucht $T(N) = N\log_2 N$ Additionen/Subtraktionen (plus eine Skalierung), statt $N^2$ Multiplikationen.


(c) $V = H_N D_2 H_N D_1$ ist orthogonal. Folgere $\sum_k (Vx)_k^2 = \lVert x\rVert^2$: Für $\lVert x\rVert = 1$ sind die Quadrate also automatisch Wahrscheinlichkeiten, genau wie bei der Born-Regel.


(d) Speicher: $V$ ist durch $2N$ Vorzeichen (also $2N$ Bit) bestimmt, eine dichte Matrix durch $N^2$ Zahlen.


(e) *Optional:* Für zufällige, unabhängige Vorzeichen in $D_1$ gilt $\mathbb{E}\big[(H_N D_1 x)_k^2\big] = \lVert x\rVert^2 / N$ für jedes $k$. Die Mischung verteilt die Energie also im Mittel gleichmäßig auf alle Ausgänge.

**Abgabe A3:** Handschriftliche oder getippte Skizze der Beweise (gern knapp). Ich formuliere daraus selbst den Abschnitt für die Arbeit.

## 4 Vorgehen und Rahmen

- **Unterlagen:** alles im Anhang dieses Dokuments; die Originaldateien liegen im Projekt unter `JUGEND_FORSCHT/spicker/` und `JUGEND_FORSCHT/arbeit/`.
- **Reihenfolge:** A3 zuerst (sie hilft beim Verständnis von A1), dann A1, dann A2.
- **Form:** Papier, Foto oder PDF, wie es dir am liebsten ist.
- **Zeitrahmen:** Wunschtermin [Malte trägt ein], spätestens vor Weihnachten. Die Arbeit wird im Januar 2027 abgegeben.
- **Fragen:** jederzeit an mich. Wenn etwas unklar formuliert ist, ist das auch ein Befund.

**Danke!**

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
