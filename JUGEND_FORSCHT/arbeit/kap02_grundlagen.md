# Kapitel 2: Grundlagen (Schreibvorlage, ca. 1 Seite)

*Vorlage für Malte. Formulierung, Beispiele und Reihenfolge selbst anpassen. Die Quellenangaben stehen in `kap03_literatur.md`. Mit „ergänzen“ markierte Quellen fehlen noch im Quellenverzeichnis.*

## 2.1 Born-Regel
Ein Quantenzustand mit $N$ möglichen Messergebnissen ist ein Vektor $|\psi\rangle=\sum_{k=1}^{N} c_k|k\rangle$ mit komplexen Zahlen $c_k$ und $\sum_k |c_k|^2=1$. Gemessen wird Ergebnis $k$ mit der Wahrscheinlichkeit
$$p_k=|c_k|^2 \quad\text{(Born-Regel)}.$$
Die Messung quadriert also die Amplituden. Für die Informatik ist das eine feste, nichtlineare Auslese: erst eine lineare Mischung, dann ein Quadrat. QIRE übernimmt nur diese Rechenvorschrift. Es wird nichts gemessen und kein Quantencomputer benutzt.

## 2.2 Hadamard-Transformation und Clifford-Gatter
Das Hadamard-Gatter ist die $2\times2$-Matrix $H=\tfrac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$. Auf $n$ Qubits wirkt $H^{\otimes n}$; das ist die Walsh-Hadamard-Matrix $H_N$ mit $N=2^n$. Ihre Einträge sind $\pm1/\sqrt N$, und sie ist orthogonal: $H_N^{\top}H_N=I$. Sie erhält also Längen und Winkel und mischt alle Eingabewerte gleichmäßig. Die schnelle Walsh-Hadamard-Transformation berechnet $H_N x$ in $O(N\log N)$ Schritten ohne Multiplikationen, statt $O(N^2)$ bei einer dichten Matrix.

Clifford-Gatter ($H$, Phasengatter $S$, CNOT) bilden die Pauli-Operatoren aufeinander ab. Schaltungen nur aus Clifford-Gattern lassen sich auf klassischen Rechnern effizient simulieren (Gottesman 1998, Aaronson und Gottesman 2004). Erst ein zusätzliches Nicht-Clifford-Gatter (T-Gatter) macht sie universell; wie viele davon nötig sind, nennt man „Magie“. In der Arbeit ist Magie eine Zählgröße für Aufwand, kein Quantenvorteil.

## 2.3 Feste Mischung nach Art von Fastfood
Eine dichte Matrix $W\in\mathbb R^{N\times N}$ hat $N^2$ Parameter. Fastfood ersetzt sie durch ein Produkt aus festen und wenigen lernbaren Teilen,
$$V=\tfrac{1}{\sigma\sqrt N}\,S\,H\,G\,\Pi\,H\,B,$$
mit Diagonalmatrizen $S,G,B$, einer Permutation $\Pi$ und zweimal $H$ (Le u. a. 2013). Das braucht $O(N)$ Speicher und $O(N\log N)$ Rechenzeit. Die QIRE-Strukturzelle verwendet in der Sprachmodell-Variante (I-045) die Form $y=D_3\,H\,D_2\,\bigl(H D_1 x\bigr)^{\odot 2}$ mit zufälligen Vorzeichen $D_1,D_2$ und trainierter Diagonale $D_3$: Mischen, elementweise quadrieren als „Born-artige“ Nichtlinearität, wieder mischen. Die Bildvarianten (I-038, I-041) unterscheiden sich im Detail; die genaue Form je Lauf in Kapitel 4 aus dem Laborbuch übernehmen. Welche Teile gelernt werden (nur die Diagonalen) und was dabei an Parametern gezählt wird, steht in Kapitel 4.

## 2.4 Quantisierung und Bits pro Gewicht
Bei der Quantisierung werden Gewichte auf wenige Stufen gerundet:
$$\hat w = s\cdot \operatorname{round}(w/s),\qquad \hat w\in\{s\cdot q\}\ \text{mit } 2^b \text{ Stufen}.$$
Der Speicher je Gewicht ist nicht nur $b$. Jede Gruppe von $g$ Gewichten braucht eine Skala $s$ (z. B. 16 Bit):
$$\text{Bits/Gewicht}=b+\frac{16}{g}.$$
Für $g=16$ sind das $+1$ Bit, für $g=64$ noch $+0{,}25$ Bit (Tseng u. a. 2024). Bei 2 Bit ist dieser Zuschlag groß und muss in jeden fairen Vergleich eingerechnet werden.

Rotation: Mit einer orthogonalen Matrix $R$ gilt $Wx=(WR)(R^{\top}x)$. Man quantisiert $WR$ statt $W$. Ist $R$ eine zufällige Hadamard-Matrix (Hadamard mal zufällige Vorzeichen), werden Ausreißer verteilt und die Einträge sehen näherungsweise gaußverteilt aus (Chee u. a. 2023, Tseng u. a. 2024). Für acht Gewichte gleichzeitig kann man als Rundungsgitter das E8-Gitter verwenden, das in 8 Dimensionen die dichteste Kugelpackung hat (Viazovska 2017, ergänzen).

*Platzhalter: ein Satz zum Clifford-Orbit-Codebuch und zu den Ergebnissen I-050/I-051, sobald die Raven-Ergebnisse im Repository liegen.*
