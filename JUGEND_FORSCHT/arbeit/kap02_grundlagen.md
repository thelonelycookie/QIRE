## 2 Grundlagen

<!-- Schreibvorlage: Formulierung selbst anpassen. Quellen siehe kap03 und zitierschluessel.md. Platzhalter: ein Satz zum Clifford-Orbit-Codebuch und zu I-050/I-051, sobald die Raven-Ergebnisse im Repository liegen. -->

> **Lesehilfe**
> - *Amplitudenkodierung:* Normiert man die 256 Pixel eines 16×16-Bildes, kann man sie als Amplituden eines 8-Qubit-Zustands lesen ($2^8=256$).
> - *pp:* Prozentpunkte, also Differenz zweier Prozentwerte.
> - *bpc, bpw:* Bit pro Zeichen (Sprachmodell, kleiner ist besser) und Bit pro Gewicht.
> - *Seed:* Startwert des Zufallsgenerators; ein Seed ist eine unabhängige Wiederholung.
> - *TOST:* Test auf Gleichwertigkeit: Der Unterschied liegt sicher innerhalb einer vorab festgelegten Grenze.

### 2.1 Born-Regel
Ein Quantenzustand mit $N$ möglichen Messergebnissen ist ein Vektor $|\psi\rangle=\sum_{k=1}^{N} c_k|k\rangle$ mit komplexen $c_k$ und $\sum_k |c_k|^2=1$. Ergebnis $k$ wird mit der Wahrscheinlichkeit
$$p_k=|c_k|^2 \quad\text{(Born-Regel)}$$
gemessen. Für die Informatik ist das eine feste, nichtlineare Auslese: erst Mischung, dann Quadrat. QIRE übernimmt nur diese Rechenvorschrift; es wird nichts gemessen und kein Quantencomputer benutzt.

### 2.2 Hadamard-Transformation und Clifford-Gatter
Das Hadamard-Gatter ist $H=\tfrac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$. Auf $n$ Qubits wirkt $H^{\otimes n}$, die Walsh-Hadamard-Matrix $H_N$ mit $N=2^n$. Sie hat Einträge $\pm1/\sqrt N$, ist orthogonal ($H_N^{\top}H_N=I$) und mischt alle Eingaben gleichmäßig. Die schnelle Transformation berechnet $H_N x$ in $O(N\log N)$ Schritten ohne Multiplikationen, dicht sind es $O(N^2)$.

Schaltungen nur aus Clifford-Gattern ($H$, Phasengatter $S$, CNOT) lassen sich klassisch effizient simulieren (Gottesman 1998, Aaronson und Gottesman 2004). Erst das T-Gatter macht sie universell; die nötige Zahl davon heißt „Magie“, hier nur eine Zählgröße.

### 2.3 Feste Mischung nach Art von Fastfood
Eine dichte Matrix $W\in\mathbb R^{N\times N}$ hat $N^2$ Parameter. Fastfood ersetzt sie durch
$$V=\tfrac{1}{\sigma\sqrt N}\,S\,H\,G\,\Pi\,H\,B$$
mit Diagonalmatrizen $S,G,B$, einer Permutation $\Pi$ und zweimal $H$ (Le u. a. 2013): $O(N)$ Speicher, $O(N\log N)$ Zeit. Die QIRE-Zelle der Sprachmodell-Variante (I-045) ist $y=D_3\,H\,D_2\,\bigl(H D_1 x\bigr)^{\odot 2}$ mit zufälligen Vorzeichen $D_1,D_2$ und trainierter Diagonale $D_3$: mischen, elementweise quadrieren, wieder mischen. Die Bildvarianten unterscheiden sich im Detail (Kapitel 4).

### 2.4 Quantisierung und Bits pro Gewicht
Quantisierung rundet Gewichte auf $2^b$ Stufen: $\hat w = s\cdot \operatorname{round}(w/s)$. Jede Gruppe von $g$ Gewichten braucht eine Skala $s$ (z. B. 16 Bit):
$$\text{Bits/Gewicht}=b+\frac{16}{g}.$$
Für $g=16$ sind das $+1$ Bit, für $g=64$ noch $+0{,}25$ Bit (Tseng u. a. 2024); bei 2 Bit muss dieser Zuschlag in jeden fairen Vergleich.

Mit orthogonalem $R$ gilt $Wx=(WR)(R^{\top}x)$; man quantisiert $WR$. Ist $R$ eine zufällige Hadamard-Matrix, werden Ausreißer verteilt (Chee u. a. 2023, Tseng u. a. 2024). Als Rundungsgitter für acht Gewichte dient das E8-Gitter, die dichteste Kugelpackung in 8 Dimensionen (Viazovska 2017).
