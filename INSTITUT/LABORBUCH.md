# Laborbuch des Instituts

Datiert, ehrlich, zurückgenommene Aussagen bleiben stehen.

---

## 24.09.2026 — Gründung, erste Linie, eine Idee auf Papier getötet

**Ausgangslage (aus Projekt A/B gelesen):** 16 Winkel liegen auf MNIST vor dem
2.048-Parameter-Quadratmodell; Verschränkung und Tiefe sind *nicht* belegt;
Struktur wird erst ab 16.384 Dimensionen schneller; die Kontrolle der alten
Kernaussage war zu schwach (Review 23.09.). Das Institut soll deshalb nicht
„noch einen Quantenbaustein“ bauen, sondern eine **Ressource** finden, die
wirklich an der Quantenstruktur hängt.

**Entscheidung des Direktors:** erste Linie = *Magie-Budget* (IDEEN Nr. 1).
Begründung: (a) es ist die Ressourcengröße, mit der die Quanteninformatik
selbst Kosten misst (T-Zahl); (b) es gibt eine harte, nachzählbare
Effizienzaussage (Multiplikationen → Additionen), die nicht an der
Faktor-64-Breitenfrage hängt; (c) ein Test dauert Minuten; (d) in der
Websuche nicht gefunden.

**Verifikation des Bausteins, vor jeder Zahl:**
- Schaltung als Matrix orthogonal: Abweichung 4,8·10⁻⁷.
- CNOT-Ring gegen Gatterdefinition: |100000⟩ → |011111⟩ (CNOT 0→1 … 4→5
  setzt alle Bits, CNOT 5→0 löscht Bit 0) — stimmt.
- Zufällige Clifford-Winkel: Matrixeinträge ∈ {−1, 0, 1}·c — die
  Schicht ist **tatsächlich multiplikationsfrei**.
- Vortest des Urteilsbaums: 3 Szenarien × 5 Ziehungen + fehlschlagende
  Auflösungsprüfung — bestanden.
- Laufzeit: Gatterform 0,1 s/Schritt → Matrixform 0,023 s/Schritt
  (mathematisch identisch; die Multiplikationszahl der *Inferenz* wird
  analytisch für die Gatterform gezählt).

**Vorregistrierung** (Code `abteilungen/clifford.py`, Folgefragen in
`agenda.json`, beides committet *bevor* das Ergebnis vorlag):
C-0 Schaltung > Identität; C-1 Rundung kostet ≤ 2 pp; C-2 gerundet > zufällige
Clifford **und** > feste Hadamard; C-3 M\* beschreibend. 10 Seeds (kleinster
exakter Wilcoxon-p 0,002), Lernrate je Arm auf Tuning-Seeds 900/901,
Gitter in beide Richtungen, 1.500 Schritte in Suche und Messung.

### Idee Z-1 auf Papier widerlegt (kein Rechenlauf nötig)

*Idee:* Zero-Noise-Extrapolation aus der Quanten-Fehlermitigation auf
Quantisierung übertragen — Logits mit b und b−1 Bit (verschachtelt: der
(b−1)-Code ist der gerundete halbe b-Code) auf „unendlich viele Bit“
extrapolieren. Neuheit laut Suche gegeben.

*Rechnung:* In einer linearen Schicht ist Extrapolation der Ausgaben
dasselbe wie Extrapolation der Gewichte. Sei c = round(W/s). Für gerade c ist
W_{b−1} = W_b, es passiert nichts. Für ungerade c ist W_b − W_{b−1} = ∓s, und
die lineare Extrapolation 2W_b − W_{b−1} = s(c ∓ 1) schiebt den Wert **auf
die andere Seite, weg vom Sollwert**. Mittlerer quadratischer Fehler:
s²/12 (gerade) bzw. s²/12 + s² (ungerade) → gesamt ≈ 7× schlechter als
b Bit. Quadratische Richardson-Variante: ≈ 1,7× schlechter.
*Nachgerechnet (200.000 Normalgewichte, b=4):* 7,21× bzw. 1,74×.

*Warum es scheitert:* ZNE setzt voraus, dass der Fehler eine **glatte
Funktion der Rauschstärke** ist (Erwartungswert über Zufall). Deterministisches
Runden ist das Gegenteil: sägezahnförmig. *Was übrig bleibt:* nur für
echtes, zufälliges Rauschen (analoge/photonische Rechenwerke) — dort ist aber
die Streuung eines Einzeldurchlaufs größer als der Bias, den ZNE entfernt.
Zurückgestellt als MPI-Frage.

*Lehre (→ FEHLERBUCH):* Eine Idee, die „aus der Quantenphysik kommt“, trägt
deren **Voraussetzungen** mit. Zuerst die Voraussetzung prüfen, dann bauen.
Hat 0 Rechenstunden gekostet.

## 24.09.2026, nachmittags — C-clifford v1: ein Artefakt, sauber gefangen

Lauf 15 min, 10 Seeds, Rohdaten `ergebnisse/C-clifford__20260924_160847.json`.

| Arm | Genauigkeit (Mittel ± SD) | Mult./Inferenz |
|---|---|---|
| voll (24 Winkel + Kopf) | 0,9664 ± 0,0067 | 3.776 |
| dicht_linear | 0,9584 ± 0,0092 | 640 |
| ohne_schaltung (Identität) | 0,9432 ± 0,0096 | – |
| hadamard_fest | 0,9429 ± 0,0098 | 704 |
| zufall_clifford | 0,9386 ± 0,0179 | 704 |
| voll_z (nur ⟨Z_q⟩) | 0,8566 ± 0,0209 | – |
| clifford_k0 (v1, geerbter Kopf) | 0,8696 ± 0,0419 | 704 |

- **C-0: H1** — die trainierte Schaltung schlägt die Identität (+2,3 pp,
  p = 0,002, 10/10 Seeds). *Erste belastbare Zahl des Instituts.*
- **C-1/C-2/C-3 (v1): nicht verwertbar** — siehe FEHLERBUCH. Die
  explorative Diagnose mit frischem Kopf gab k=0: 0,950; k=4: 0,962;
  k=8: 0,965 (Rate nach Testergebnis gewählt → nur Hinweis, kein Befund).
- **Winkel liegen nicht am Gitter:** mittlerer Abstand 0,390 rad — exakt
  der Wert für gleichverteilte Winkel (π/8 = 0,393). Das Training zieht die
  Winkel *nicht* von selbst zu Clifford-Punkten. → Begründet `C-bewusst`.
- **Ehrliche Effizienzeinordnung:** Auf 8×8-Ziffern ist ein rein linearer
  Klassifikator (640 Mult., 0,958) billiger als jede QIRE-Zelle. Das
  Magie-Budget misst die Kosten der *Mischschicht* (64×64 dicht: 4.096 Mult.;
  Clifford: 0 Mult.; volle Winkel: 3.072). Relevant wird das erst in der
  Mitte eines größeren Netzes — dieselbe Lage wie in Projekt A.
- **⟨Z_q⟩ allein (6 Zahlen) verliert 11 pp** gegenüber der vollen
  Born-Verteilung (64 Zahlen). Bestätigt den Engpass aus dem Review →
  stützt `B-paritaet`.

**Design v2 (vor jeder neuen Zahl festgelegt, committet):** Rundungsarme mit
frischem Kopf und eigener, auf Tuning-Seeds 902/903 gesuchter Rate
(an k=0); C-1 als Nichtunterlegenheit (einseitiges 95-%-KI ganz über −2 pp →
H1, ganz darunter → H0); frische Mess-Seeds 10–19. `C-mnist` war durch
C-2: H0 vorregistriert freigeschaltet und läuft ebenfalls mit v2 — die
Änderung liegt vor jeder MNIST-Zahl.

## 24.09.2026, 16:30 — C-clifford-v2 (frische Seeds 10–19, faires Design)

Rohdaten `ergebnisse/C-clifford-v2__20260924_162826.json`, 11,7 min.

| Arm | Genauigkeit | | Arm | Genauigkeit |
|---|---|---|---|---|
| voll | 0,9683 ± 0,0101 | | clifford_k0 | 0,9499 ± 0,0087 |
| dicht_linear | 0,9623 ± 0,0097 | | clifford_k1 | 0,9571 ± 0,0114 |
| ohne_schaltung | 0,9516 ± 0,0062 | | clifford_k2 | 0,9601 ± 0,0138 |
| hadamard_fest (entartet) | 0,9516 ± 0,0062 | | clifford_k4 | 0,9642 ± 0,0101 |
| zufall_clifford | 0,9495 ± 0,0218 | | clifford_k8 | 0,9660 ± 0,0075 |
| voll_z | 0,8410 ± 0,0211 | | clifford_k12 | 0,9686 ± 0,0054 |

**Vorregistrierte Urteile:** C-0 **H1** (repliziert: +1,7 pp, p = 0,002,
frische Seeds). C-1 **HU** (−1,84 pp, KI [−2,57; −1,11] überdeckt −2 pp).
C-2 **H0** (gerundet = zufällige Clifford = Identität). C-3 M\* = 0 — aber
nichtssagend, siehe FEHLERBUCH (Grenze > Effekt).

**Was das heißt:** Die Rundung auf das Clifford-Gitter vernichtet den
*ganzen* Gewinn der Schaltung — der Nutzen lebt vollständig in den
Nicht-Clifford-Winkeln, also in der „Magie“. Das ist die quantenphysikalisch
interessante Lesart: *Clifford allein bringt nichts, genau wie Clifford-
Schaltungen allein keinen Quantenvorteil bringen (Gottesman–Knill).*

**Nachträglich, beschreibend (nicht vorregistriert):** Gewinnanteil
G(k) = (acc_k − acc_Identität)/(acc_voll − acc_Identität):

| k (freie Winkel von 24) | 0 | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|---|
| G(k) | −0,10 | 0,33 | **0,51** | 0,76 | 0,87 | 1,02 |

**Die Hälfte des Nutzens steckt in 2 von 24 Winkeln, drei Viertel in 4.**
Die Magie ist *konzentriert*. Das ist die Hypothese, die jetzt zählt; G(k),
M50 und M90 sind für MNIST vorregistriert (Code-Änderung vor der ersten
MNIST-Zahl). Wenn sich das auf MNIST und Fashion hält, ist das die Größe,
die einen Namen verdient: **die Magie-Konzentration einer Aufgabe.**

**Verfolgt:** `C-bewusst` ist durch C-1: HU vorregistriert freigeschaltet
und als Modul gebaut (Vortest bestanden — erst nach Korrektur eines Fehlers
im eigenen synthetischen Grenzfall).

## 24.09.2026, 17:10 — V-kompass (MNIST 16×16, 8 Seeds, 34 min)

Relativer Fehler / Genauigkeit des Netzes mit komprimiertem ΔW der ersten
Schicht (dicht: 0,9562):

| Budget | MI-Fiedler | Zufall (Ø 8) | natürlich | verzahnt | Morton | **SVD** |
|---|---|---|---|---|---|---|
| 512 | 0,978 / 0,49 | 0,988 | 0,983 / 0,54 | 0,988 / 0,50 | 0,984 / 0,47 | **0,930** / 0,45 |
| 2.048 | 0,916 / 0,50 | 0,961 | 0,916 / 0,47 | 0,961 / 0,38 | 0,918 / 0,47 | **0,777** / 0,53 |
| 4.096 | 0,831 / 0,62 | 0,927 | 0,831 / 0,55 | 0,926 / 0,38 | 0,832 / 0,54 | **0,644** / 0,73 |

Urteile: V-1 **HU** (MI/Zufall = 0,954, p = 0,008, aber < 10 %). V-2 **HU**
(MI = natürlich, Δ = 0,0004, p = 0,84). Die MI-Ordnung legt in allen Seeds
die 8 Ausgangsbits und die 8 Eingangsbits je in eine Hälfte — sie
*entdeckt* die natürliche Ordnung, mehr nicht.

**Einordnung:** Negativ für die Tensornetz-Kompression gelernter Filter,
positiv für die Methode des Instituts: Das Rote Team (SVD) hat den Befund
gefunden, den keine der „quanteninspirierten“ Varianten zeigt. Linie
V-kompass ruht; Folgeidee „Rang außen, Tensornetz innen“ in FEHLERBUCH.

## 24.09.2026, 18:00 — Neue Abteilung: Ideenschmiede (auf Maltes Wunsch)

Aufbau siehe README. Erste Runde: fünf Karten aus dem Befund
„Magie-Konzentration“ abgeleitet, Neuheit von einem Recherche-Agenten geprüft
(11 Websuchen, nur Trefferlisten — „nicht gefunden“ heißt nicht „existiert
nicht“). Alle fünf durchs Tor an Abt. Clifford:

| Karte | Idee | Neuheit |
|---|---|---|
| I-001 | Magie-Pruning (Winkel nach Verlustanstieg statt Gitterabstand) | teilweise |
| I-002 | Stabilisator-Rényi-Entropie sagt M50 vorher, ohne Rundungsversuche | nicht gefunden |
| I-003 | Magie-Konzentration als Kennzahl einer *Aufgabe* (Kontrolle: Zufallsetiketten) | teilweise |
| I-004 | Clifford-Gerüst + k Winkel von Anfang an | teilweise (CAFQA, VQE) |
| I-005 | nur diskrete Clifford-Wahl, Magie allein aus den Daten | teilweise (Stabilizer Bootstrap) |

Reihenfolge-Empfehlung des Direktors: **I-002 zuerst** (kein Training,
Minuten, rechnet auf gespeicherten Winkeln), dann I-001, dann I-003 mit
Zufallsetiketten. I-005 hat nach C-2 (feste Clifford = Identität) die
schlechteste Papierprognose — bleibt trotzdem stehen, weil ein klares Nein
dort die C-2-Aussage verallgemeinern würde.

## 24.09.2026, 19:15 — C-mnist: die Magie-Konzentration hält (vorregistriert)

MNIST 16×16 (8 Qubits, 256 Amplituden, 4 Lagen = 32 Winkel), 6.000
Trainings-/5.000 Testbilder je Seed, 10 Seeds, Design v3 (Kontrolle
Hadamard korrigiert, G(k)/M50/M90 vor der ersten MNIST-Zahl im Code).
Rohdaten `ergebnisse/C-mnist__20260924_181325.json`, 71 min.

| Arm | Genauigkeit | Mult./Inferenz |
|---|---|---|
| voll (32 Winkel) | **0,9385 ± 0,0035** | 19.200 |
| dicht_linear | 0,9118 ± 0,0038 | 2.560 |
| ohne_schaltung (Identität) | 0,9006 ± 0,0037 | – |
| hadamard_fest (jetzt echt) | 0,8831 ± 0,0039 | 2.816 |
| zufall_clifford | 0,9054 ± 0,0100 | 2.816 |
| voll_z (nur 8 ⟨Z⟩) | 0,7637 ± 0,0109 | – |
| clifford_k0 | 0,9069 ± 0,0160 | 2.816 |
| clifford_k1 | 0,9192 ± 0,0092 | 3.328 |
| clifford_k2 | 0,9208 ± 0,0079 | 3.840 |
| clifford_k4 | 0,9264 ± 0,0072 | 4.864 |
| clifford_k8 | 0,9342 ± 0,0069 | 6.912 |
| clifford_k12 | 0,9353 ± 0,0054 | 8.960 |

**Urteile:** C-0 **H1** (+3,8 pp über der Identität, p = 0,002, 10/10).
C-1 **H0** (Rundung kostet 3,2 pp, KI [−3,95; −2,36] — Magie wird gebraucht).
C-2 **HU** (gerundet > echte Hadamard-Mischung, p = 0,010; ≈ zufällige
Clifford). C-3: **G(1) = 0,49, G(2) = 0,53, G(4) = 0,68, G(8) = 0,89,
G(12) = 0,92 → M50 = 2 (bereits k = 1 fast 0,5), M90 = 12 von 32.**

**Was das heißt:**
1. **Magie-Konzentration repliziert, jetzt vorregistriert:** Auf den Ziffern
   (explorativ) trugen 2 von 24 Winkeln die Hälfte des Nutzens, auf MNIST
   (vorregistriert) trägt **ein einziger von 32** fast die Hälfte. Die
   Kurve ist steil am Anfang und flach danach — der Nutzen der
   Quantenschaltung sitzt in sehr wenigen magischen Gattern.
2. **Clifford allein trägt nichts** — auch auf MNIST ist die gerundete
   Schaltung nicht besser als eine zufällige Clifford-Schaltung.
   Quantenphysikalisch sauber: Clifford = klassisch simulierbar
   (Gottesman–Knill) = kein Gewinn; der Gewinn kommt aus der Magie.
3. **Auf MNIST schlägt die Schaltung den linearen Klassifikator** (+2,7 pp,
   beschreibend, nicht vorregistriert) — auf den Ziffern war es nur +0,6 pp.
   Mit k = 2 Magiewinkeln: 0,921 bei 3.840 Mult. gegen linear 0,912 bei 2.560.
4. **Die Auslese bleibt der Engpass:** nur 8 ⟨Z⟩-Werte verlieren 17 pp.

**Freigeschaltet (vorregistriert):** C-fashion (C-1: H0). C-bewusst ist
schon offen. Beide mit Priorität 1 für Maltes PC (`institut.cmd alle`).

**Arbeitstitel für die Größe, falls Fashion es bestätigt:** *Magie-
Konzentration* M50/M90 einer Aufgabe — „wie viele magische Gatter braucht
eine Lernaufgabe für die Hälfte / 90 % ihres Quantennutzens?“

## 24.09.2026, 18:40 — Skalierung: 3 Rechenstränge + 3 Forscher-Agenten parallel

Auf Maltes Wunsch vergrößert. Parallel: C-fashion (2 Kerne), C-bewusst
(2 Kerne), I-008 (1 Kern); drei Agenten bauen I-002 (SRE-Vorhersage),
I-001 (Magie-Pruning) und C-hardware (Qiskit, Clifford+T). Regel für die
Agenten: nur neue Dateien, keine gemeinsamen Dateien anfassen, kein Commit —
der Direktor integriert. Ideenschmiede Runde 2: I-008 (Q3) und I-010 (Q2)
weitergeleitet, I-006/007/009/011 mit Begründung verworfen (I-009
nachgerechnet: 10× teurer; I-011: Quantenlauf auf dem Hyperwürfel *ist*
die QIRE-Lage).

### I-008 Schuss-Budget (Q3), Ziffern 8 Seeds + MNIST 3 Seeds beschreibend, 8 min

Rohdaten `ergebnisse/I-008__20260924_183851.json`. Genauigkeit bei S Messungen je Bild:

| Auslese | S=10 | 100 | 1.000 | 10.000 | exakt |
|---|---|---|---|---|---|
| born (64) | 0,444 | 0,877 | 0,959 | 0,967 | 0,967 |
| paritaet (22) | 0,328 | 0,704 | 0,884 | 0,906 | 0,907 |
| z (6) | 0,215 | 0,456 | 0,625 | 0,645 | 0,650 |
| MNIST born (256) | 0,327 | 0,769 | 0,924 | 0,935 | 0,938 |

A-1 **HU** (−0,81 pp bei S=1.000, KI [−1,14; −0,48]). A-2 **H0** (born
schlägt paritaet bei S=100 um 17 pp, p = 0,008) — Hypothese falsch, siehe
FEHLERBUCH. **Hardware-Einordnung:** Die Schaltung braucht auf echter
Hardware rund **1.000 Schüsse je Bild** (MNIST: 1.000 → −1,4 pp,
10.000 → −0,3 pp). Das ist die Zahl, die in jede ehrliche Aussage über
„Quantenhardware als KI-Beschleuniger“ gehört — und eine gute Frage fürs
MPI-Gespräch.

## 24.09.2026, 18:45 — C-hardware (Q3): Magie-Konzentration in T-Gattern

Forscher-Agent, Modul `abteilungen/hardware.py`, Rohdaten `ergebnisse/C-hardware__20260924_184246.json`.
Die QIRE-Zelle als Qiskit-Schaltung (Bitordnung: Modell-Qubit q =
Qiskit-Qubit n−1−q), Operatorfehler 5·10⁻¹⁶ (float64); vom Direktor mit
eigenen Zufallswinkeln nachgeprüft: 2,5·10⁻⁷ (float32-Modell). Negativ-
kontrolle ohne Umnummerierung: 0,4–0,7 (der Test *kann* die Bitordnung
erkennen). Clifford-Winkel exakt als h/x/z, magische Ry-Winkel mit
Ross–Selinger-gridsynth bzw. Solovay–Kitaev nach Clifford+T übersetzt.

| k magische Winkel (MNIST, 32 CNOT) | T-Gatter ε=10⁻² | ε=10⁻³ | ε=10⁻⁴ | Gewinnanteil G(k) |
|---|---|---|---|---|
| 0 | **0** | **0** | **0** | 0,17 |
| 1 | 11 | 30 | 42 | 0,49 |
| 2 | 28 | 62 | 84 | 0,53 |
| 4 | 69 | 123 | 168 | 0,68 |
| 8 | 152 | 247 | 337 | 0,89 |
| 12 | 236 | 371 | 503 | 0,92 |

H-1 **bestätigt** (k=0 → 0 T-Gatter, exakter Operator, alle Seeds).
T ≈ 30,9·k bei ε=10⁻³ (R² = 1,000). Born-Verteilung der Clifford+T-Schaltung
weicht bei ε=10⁻³ höchstens 1,3·10⁻⁵ vom Modell ab.

**Bedeutung:** Damit ist das Magie-Budget in die Kostenwährung eines
fehlertoleranten Quantencomputers übersetzt: *die Hälfte des Quantennutzens
für ~30–60 T-Gatter, 90 % für ~370.* Die volle Schaltung (32 magische
Winkel) bräuchte ~990 T-Gatter. Grenzen: nur rauschfrei simuliert; die Kosten
der Amplitudenkodierung (Zustandspräparation, selbst sehr T-teuer) sind nicht
mitgezählt — das ist die nächste ehrliche Frage.

## 24.09.2026, 19:10 — C-bewusst: Magie lässt sich nicht wegtrainieren

Ziffern, frische Seeds 20–29, λ auf Tuning-Seeds gesucht (0,3, innen),
Rohdaten `ergebnisse/C-bewusst__20260924_185324.json`, 27 min.

| | normal | Clifford-bewusst |
|---|---|---|
| volles Modell | 0,9609 ± 0,0133 | 0,9473 ± 0,0200 |
| Abstand zum Gitter (rad) | 0,396 | 0,229 |
| gerundet k=0 | 0,9477 | 0,9438 |
| k=2 | 0,9536 | 0,9514 |
| k=4 | 0,9623 | 0,9590 |

B-1 **H0** (−0,4 pp, p = 1,0). B-2 **HU**. Deutung im FEHLERBUCH: Der
Strafterm zieht *alle* Winkel in den Clifford-Bereich, der nachweislich
nichts bringt (C-2). Das Institut hat damit drei unabhängige Belege für
denselben Satz: **Der Nutzen der Schaltung sitzt in der Magie, und zwar in
wenigen Winkeln.** (C-2 auf zwei Datensätzen, C-3/G(k), jetzt C-bewusst.)

## 24.09.2026, 19:30 — C-kodierung (Q3): das Laden frisst die Einsparung

Forscher-Agent, Modul `abteilungen/kodierung.py`, Rohdaten `ergebnisse/C-kodierung__20260924_192627.json`,
MNIST 16×16, 1 Seed (Seed 10 exakt reproduziert), 20 Bilder, ε=10⁻³ je Rotation.

| Kodierung | T-Gatter | CNOT | Treue | Gen. direkt | Gen. Kopf neu |
|---|---|---|---|---|---|
| exakt (Möttönen, nur Ry) | 7.636 | 250 | 1,000 | 93,2 % | 93,3 % |
| MPS χ=4 | 6.329 (Untergrenze ~3.250) | 107 | 0,950 | 92,6 % | 93,2 % |
| MPS χ=2 | 1.176 | 38 | 0,736 | 70,8 % | 87,6 % |
| MPS χ=1 (Produkt) | 225 | 0 | 0,321 | 31,8 % | 64,4 % |
| Winkel auf π/2 (Clifford) | 0 | 250 | 0,102 | 13,3 % | 50,7 % |

K-1 **bestätigt**: Laden 7.636 T gegen 989 T für die ganze Schaltung (k=32)
und 62 T für den Halbnutzen-Punkt. K-2 **nein**: keine Kodierung unter 10 %
der T-Kosten ohne großen Verlust; χ=2 kostet 15 % und verliert 5,7 pp.

**Einordnung, ehrlich:** Das ist der aus der Quanten-KI bekannte
Datenlade-Flaschenhals (Aaronson, „Read the fine print“, Nature Physics 2015),
jetzt in T-Gattern für QIREs eigene Schaltung beziffert. Auf echter
fehlertoleranter Hardware dominiert die Kodierung die Kosten; die
Magie-Konzentration der *Schaltung* spart dort nur ~13 % der Gesamtkosten.
Im Simulator (Multiplikationen) gilt die Aussage weiter.

**Nicht aufgeben, vertiefen:** Die Kodierung ist selbst der größte
Magieverbraucher — also muss das Magie-Budget über **Kodierung + Schaltung
gemeinsam** gerechnet und optimiert werden (neue Karte I-020). Noch nicht
gemessen: dünn besetzte Präparation (71 % der Pixel sind null) und eine
Zelle, die direkt auf der billigen Kodierung trainiert wird.

## 24.09.2026, 19:45 — I-001 Magie-Pruning und I-002 Stabilisator-Entropie

**I-001** (Forscher-Agent, Ziffern, Seeds 30–39, eigene Rate je Arm):
G(k) für k = 0 / 1 / 2 / 4 —

| Rangfolge | k=1 | k=2 | k=4 |
|---|---|---|---|
| Abstand zum Gitter (bisher) | −0,04 | 0,60 | 0,69 |
| Verlustanstieg (neu) | 0,15 | **0,67** | 0,79 |
| gierig | 0,20 | 0,54 | **0,88** |
| Zufall | 0,15 | 0,38 | 0,80 |

P-0 H1 (Schaltung > Identität, p = 0,002). P-1 **HU** (+0,07 G gegenüber
Abstand, p = 0,375 — Auflösung auf den Ziffern zu klein). P-2 **H1**
(Wirkung schlägt Zufall bei k=2: +0,29 G, p = 0,027). → *Welche* Winkel
magisch bleiben, ist nicht egal; die Wahl nach Wirkung ist messbar besser als
Zufall. Wiederholung auf MNIST vorgemerkt.

**I-002** (Forscher-Agent, exakte Operator-SRE über alle 4²ⁿ Pauli-Strings,
Vortest gegen Brute Force n=1–3, π/4-Winkel → log₂(4/3)): S-1 **H0**
(ρ = 0,26, p = 0,26; innerhalb der Datensätze p = 0,58), S-2 HU.
**Einsicht:** gelernte Schaltungen tragen *so viel* Magie wie zufällige
(Ziffern 4,38 vs. 4,58; MNIST 6,26 vs. 6,28) — nutzen davon aber nur wenige
Winkel. **Vorhandene Magie ≠ genutzte Magie.** Ein Maß am Zustand oder
Operator allein sieht die Aufgabe nicht; G(k) tut es.

## 24.09.2026, 21:45 — C-fashion: Konzentration repliziert, Designfehler gefunden

Fashion-MNIST 16×16, 8 Qubits, 32 Winkel, Seeds 10–19, Design v3 wie C-mnist
(Rohdaten `ergebnisse/C-fashion__20260924_214236.json`, 68 min, 4 Kerne).

| Arm | Fashion | MNIST (C-mnist) |
|---|---|---|
| Identität (ohne Schaltung) | 0,796 | 0,901 |
| zufällige Clifford | 0,816 | 0,905 |
| k = 0 (gerundet) | 0,817 | 0,907 |
| k = 2 | 0,827 | 0,921 |
| k = 4 | 0,833 | 0,926 |
| k = 8 | **0,838** | 0,934 |
| voll | 0,833 | 0,939 |

- C-0 **H1**: Schaltung schlägt Identität, +3,6 pp, p = 0,002 (MNIST +3,8).
- C-1 HU (knapp: KI der Rundung [−2,05; −1,02] pp streift die 2-pp-Grenze).
- C-2: k0 = zufällige Clifford (+0,17 pp, p = 0,77) — wie auf beiden
  anderen Datensätzen. Anders als auf MNIST trägt auf Fashion aber schon
  *irgendeine* Clifford-Schaltung 2,1 pp (p = 0,002) über die Identität:
  G(0) = 0,58 statt 0,17. Das ist Clifford-Durchmischung, keine Magie.
- **Magie-Anteil** (Basis k0, Nachrechnung Direktor): k=1 0,24 · k=2 0,64 ·
  **k=4 1,01** · k=8 1,34. MNIST: 0,39 · 0,44 · 0,62 · 0,86. Die
  Konzentration ist auf Fashion *stärker*: M50 = 2, M90 = 4 von 32 Winkeln
  (vorregistriertes Maß mit Basis Identität: M50 = 0, M90 = 4).

**Warnsignal:** k=8 und k=12 *schlagen* den vollen Arm (+0,53 pp, p = 0,010;
+0,46 pp, p = 0,025). Ursache gefunden: `_gerundet` startet beim fertig
trainierten Modell und trainiert **noch einmal 1.500 Schritte** (Rate 0,32,
frischer Kopf) — der volle Arm bekommt diese zweite Phase nicht. Ob k8 > voll
Regularisierung durch Runden ist oder bloß mehr Training, ist so nicht
trennbar, und alle G(k) gegen „voll“ können aufgebläht sein (FEHLERBUCH).
**Konsequenz, vor jeder weiteren Zahl:** C-referenz (Arm *nachtrainiert* =
alle Winkel frei, identische zweite Phase; MNIST + Fashion, frische Seeds
30–39) vorregistriert; C-skala und I-024 bekommen denselben Arm als
Referenz. Der Name „Magie-Konzentration“ wartet auf C-referenz.

## 24.09.2026, 22:10 — I-003: Aufgabe oder Architektur? Positivkontrolle scheitert am Lernverfahren

Ziffern 8×8 (6 Qubits, 24 Winkel), Seeds 60–69, Forscher-Agent-Modul
`magie_aufgabe.py` (Rohdaten `ergebnisse/I-003__*.json`, 22 min).

| Aufgabe (Messgröße) | Identität | k0 | k1 | k2 | k4 | k8 | k12 | voll |
|---|---|---|---|---|---|---|---|---|
| echt (Test) | 0,945 | 0,941 | 0,953 | 0,957 | 0,962 | 0,958 | 0,963 | 0,959 |
| zufall (Training, Memorieren) | 0,240 | 0,252 | 0,250 | 0,254 | 0,251 | 0,278 | 0,285 | 0,272 |
| struktur (Test, Clifford-Lehrer) | 0,784 | 0,735 | 0,737 | 0,751 | 0,766 | 0,773 | **0,786** | **0,726** |

- T-1 **HU (Vorbedingung)**: Auf der Strukturaufgabe — per Konstruktion mit
  Magie 0 exakt lösbar, Kopf auf den Lehrer-Merkmalen 0,934 — landet die
  voll trainierte Zelle *unter* der Identität (−5,7 pp, p = 0,010).
  Gradientenabstieg aus Zufallswinkeln findet die diskrete Clifford-Lösung
  nicht. T-2 damit nicht auswertbar (vorregistriert).
- Zweiter Beleg für den Nachtrain-Fehler (C-fashion): k12 schlägt voll auf
  der Strukturaufgabe um **+6 pp**, allein durch die zweite Trainingsphase.
- Explorativ (T-3, beschreibend): echt M50 = 1, M90 = 4; zufall (Memorieren)
  M50 = 8. Die G-Kurve von echt liegt über zufall (+0,51 G, p = 0,002).
  Hinweis, dass Generalisieren weniger Magie braucht als Auswendiglernen —
  **nicht belastbar**, bis Referenz (C-referenz) und Positivkontrolle
  (I-003-v2) stehen.

Lehre: *exakt lösbar* ≠ *lernbar*. Eine Positivkontrolle muss mit dem
Verfahren feuern können, nicht nur mit der Architektur. I-005 (diskrete
Clifford-Suche) bekommt dadurch Gewicht; I-003-v2 als Idee eingetragen.

## 24.09.2026, 23:05 — I-020 Gesamtbudget (Q3): Laden halbiert, nicht geviertelt

MNIST 16×16, 3 Seeds, beschreibend (vorregistriert, kein Signifikanztest);
Rohdaten `ergebnisse/I-020__20260924_230045.json`, 56 min (Modul Forscher-Agent).
T-Zahl gesamt = Laden (Qiskit-Synthese, exakt) + Schaltung (≈ 31·k).

| Kodierung | k | T gesamt | Genauigkeit | Anteil Laden |
|---|---|---|---|---|
| dicht exakt (Referenz) | 32 | 8.776 | 0,940 | — |
| **dünn besetzt exakt** | 32 | **4.372** | **0,940** | 77 % |
| dünn besetzt exakt | 4 | 3.506 | 0,933 | 96 % |
| dünn besetzt exakt | 0 | 3.382 | 0,911 | 100 % |
| MPS χ=2 | 32 | 2.178 | 0,881 | 55 % |
| MPS χ=2 | 4 | 1.312 | 0,857 | 91 % |
| dünn, π/4-gerundet | 32 | 1.001 | 0,731 | 1 % |

- G-1 **H0** (Abbruchkriterium der Karte): keine Kombination ≤ 2.194 T (25 %)
  hält 2 pp an der Referenz. Aber: **dünn besetzte Präparation halbiert die
  T-Zahl ohne Verlust**, mit k=4 auf 40 % bei −0,7 pp.
- Kodierungs-Verluste (MPS, π/4) sind nicht durch Schaltungs-Magie
  aufzuholen: Die Zelle auf billiger Kodierung neu zu trainieren rettet 6–20
  pp nicht.
- Kernsatz wird schärfer: *Mit Magie-Konzentration (k=4) ist die Schaltung
  4 % der Rechnung; 96 % sind Datenladen.* Die nächste Front ist eindeutig
  die Kodierung selbst.
- Vorbehalt: Die Magie-Arme nutzen `_gerundet` (Nachtrain-Fehler, C-referenz).

## 24.09.2026, 23:50 — C-referenz: Verdacht widerlegt, Konzentration repliziert auf frischen Seeds

MNIST + Fashion 16×16, frische Seeds 30–39, Raten aus C-mnist/C-fashion,
Arm *nachtrainiert* = alle 32 Winkel frei mit derselben zweiten Phase wie die
Rundungsarme (Rohdaten `ergebnisse/C-referenz__20260924_234210.json`, 80 min).

| | Identität | k0 | k1 | k2 | k4 | k8 | nachtrainiert | voll |
|---|---|---|---|---|---|---|---|---|
| MNIST | 0,900 | 0,910 | 0,916 | 0,918 | 0,926 | 0,931 | 0,938 | 0,938 |
| Fashion | 0,798 | 0,816 | 0,822 | 0,827 | 0,831 | 0,834 | 0,804* | 0,832 |

\* 4 von 10 Seeds kollabieren (0,725–0,812) bei Rate 0,32.

- R-1 (vorregistriert) **HU** gesamt; **MNIST: keine Verzerrung** (d = −0,03 pp,
  KI [−0,24; +0,18] ganz in ±0,3 pp). Fashion: Referenz instabil, auf den 6
  stabilen Seeds d = +0,03 pp.
- R-2 **HU (Vorbedingung)** wegen der kaputten Fashion-Referenz. MNIST allein:
  Magieanteil Gm*(4) = 0,59, KI [0,30; 0,77], Magiegewinn +2,7 pp (p = 0,002).
- R-3 formal „H1“, aber **Artefakt** der instabilen Referenz — verworfen.
  k8 − voll auf Fashion: +0,24 pp, p = 0,08 (repliziert +0,53 pp nicht).
- **Replikation auf frischen Seeds** (G mit Basis Identität, gegen voll):

| k von 32 | 0 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| MNIST C-mnist (Seeds 10–19) | 0,17 | 0,49 | 0,53 | 0,68 | 0,89 |
| MNIST C-referenz (Seeds 30–39) | 0,27 | 0,43 | 0,49 | 0,70 | 0,83 |
| Fashion C-fashion (10–19) | 0,58 | 0,68 | 0,85 | 1,01 | 1,14 |
| Fashion C-referenz (30–39) | 0,52 | 0,73 | 0,85 | 0,99 | 1,07 |

**Ergebnis:** Die Magie-Konzentration ist auf zwei Datensätzen und je zwei
unabhängigen Seed-Sätzen stabil: **4 von 32 Winkeln tragen 70 % (MNIST) bzw.
~100 % (Fashion) des Schaltungsgewinns**. M50 = 2–4 (MNIST liegt bei k=2
genau an der Grenze), M90 ≈ 8–12 bzw. 4. Der Störfaktor war nicht das
Nachtraining, sondern eine für wenige Parameter getunte Lernrate (FEHLERBUCH).

## 24.09.2026, 23:55 — I-015 Magie-Kaskade (Q3): spart Schaltungs-T, das Laden frisst es — außer die Clifford-Stufe läuft klassisch

MNIST 16×16, Seeds 90–94 (5, beschreibend für K-2), Kaskade 0 → 2 → 8,
Schwelle τ auf Validierung (Rohdaten `ergebnisse/I-015__20260924_234941.json`, 7 min).

- K-1 **H1**: Kaskade erreicht die Testgenauigkeit von fest k=2 (+0,05 pp,
  KI [−0,45; +0,55]) mit **17 T = 28 %** der Schaltungs-T von k=2.
- K-2 B+: Konfidenz schlägt Zufallsweiterleitung in 5/5 Seeds (+1,2 pp;
  p = 0,0625 = kleinstmöglich bei 5 Seeds).
- K-3: **mit Ladekosten 114 %** von k=2 — 10–20 % der Bilder werden neu
  geladen (7.636 T je Lauf). Papierschranke der Karte bestätigt (lohnt erst
  unter 0,8 % Weiterleitung).
- **Nachträgliche Rechnung (Direktor, nicht vorregistriert):** Die Stufe k=0
  ist eine Clifford-Schaltung auf einem *klassischen* Vektor — klassisch
  exakt mit ≤ 8.192 Additionen, ohne Multiplikation und ohne Laden. Läuft sie
  klassisch und gehen nur die unsicheren ~10 % der Bilder auf den
  Quantenrechner, kostet die Kaskade **1.118 T = 14,5 % der Hardware-T von
  k=2** bei gleicher Genauigkeit (92,28 % gegen 92,24 %). 0 → 8 direkt: 9,4 %.
  → Als **I-015-hybrid** mit 10 frischen Seeds vorregistriert (H-1: ≤ 25 %
  und Nichtunterlegenheit 0,5 pp).

## 25.09.2026, 00:00 — I-004 Clifford-Gerüst von Anfang an (Ziffern): Auflösung reicht nicht

Ziffern 8×8, Seeds 80–89 (Rohdaten `ergebnisse/I-004__20260924_235757.json`, 8 min).
R-0 H1 (Gewinn +2,1 pp, p = 0,004); R-1 HU (zufälliges Gerüst + 4 Winkel:
G = 0,71, KI 0,47–0,96); R-2 HU (+0,28 G für nachträgliches Runden, Holm-p =
0,15); R-3 HU (Gerüst mit neu initialisierten Magiewinkeln vs. Nachtraining,
−0,06 G, KI −0,23…+0,10).

| G(k) | k=1 | k=2 | k=4 | Trainings |
|---|---|---|---|---|
| nachträglich runden | 0,41 | 0,71 | 0,77 | 2 |
| Gerüst aus vollem Modell, Winkel neu | 0,26 | 0,65 | 0,83 | 2 |
| **zufälliges Gerüst**, Winkel von Anfang an | 0,23 | 0,43 | 0,71 | **1** |

Beschreibend: Wenig-magische Schaltungen brauchen das volle Modell nicht —
zufälliges Clifford-Gerüst + 4 trainierte Winkel holt ~70 % des Gewinns mit
halbem Trainingsaufwand. Belastbar erst auf MNIST (I-004-mnist, Idee).

## 25.09.2026, 00:10 — I-015-hybrid (Q3, vorregistriert): **Hybrid-Magie-Kaskade spart 88 % der Hardware-T** ✔

MNIST 16×16, 10 frische Seeds 100–109, Kaskade 0 → 2 → 8, Stufe 0 (Clifford,
0 T) **klassisch** (≤ 8.192 Additionen, 0 Multiplikationen, kein Laden), jede
Quantenstufe = Laden 7.636 T + Schaltung; τ auf Validierung nach den
Hybrid-Kosten (Rohdaten `ergebnisse/I-015-hybrid__20260925_000945.json`, 12 min).

- **H-1 H1**: mittlere Hardware-T je Bild **902 = 11,7 % von k=2 auf
  Hardware** (7.698 T); Genauigkeit 91,74 % gegen 91,68 % (+0,06 pp,
  einseitiges KI [−0,20; +0,31], Grenze −0,5 pp). Nur **7,9 %** der Bilder
  erreichen den Quantenrechner.
- **H-2 H1**: Konfidenz schlägt Zufallsweiterleitung gleicher Quote
  (+1,06 pp, p = 0,031).
- H-3: zweistufig 0 → 2: 9,5 %; 0 → 8: 8,0 % (beide ≈ k2-Genauigkeit).
- **Robustheit (Direktor):** Auf 4/10 Seeds wählt die Validierung τ* = 0
  (die klassische Clifford-Stufe allein genügt dort; Test −0,2 … −0,7 pp).
  Ohne diese Seeds: 1.503 T = **19,5 %** — immer noch unter 25 %.
- Replikation des Post-hoc-Werts (I-015, Seeds 90–94: 14,5 %) auf frischen Seeds.

**Einordnung:** Das ist der erste Befund des Instituts, der eine echte
Hardware-Ersparnis *mit* Ladekosten zeigt. Er verbindet die beiden
Hauptbefunde: Magie-Konzentration (wenige Winkel reichen) und
Clifford = klassisch billig (die magiefreie Stufe braucht keinen
Quantenrechner). Ehrlich: Es ist ein **Hybrid**-Befund — die Ersparnis
entsteht, weil ein klassisches multiplikationsfreies Netz die meisten Bilder
selbst entscheidet und nur schwierige an die Quantenschaltung abgibt.

## 25.09.2026, 01:50 — I-024 Magie gegen Datenmenge: Gegenrichtung — Konzentration schärft sich mit Daten

MNIST 16×16, n_train ∈ {500, 2.000, 10.000} (geschachtelt), Seeds 100–109,
faire Referenz *nachtrainiert*, Rate je Arm und n eigen (Rohdaten
`ergebnisse/I-024__20260925_014438.json`, 95 min).

| n_train | Identität | k0 | k1 | k2 | k4 | k8 | nachtrainiert | voll | G(2) | G(8) |
|---|---|---|---|---|---|---|---|---|---|---|
| 500 | 0,835 | 0,831 | 0,842 | 0,847 | 0,855 | 0,867 | 0,873 | 0,872 | 0,34 | 0,86 |
| 2.000 | 0,883 | 0,882 | 0,892 | 0,898 | 0,898 | 0,910 | 0,919 | 0,917 | 0,43 | 0,75 |
| 10.000 | 0,908 | 0,914 | 0,921 | 0,929 | 0,932 | 0,941 | 0,943 | 0,942 | **0,61** | 0,96 |

- D-0 **H1** (+3,5 pp bei 10.000, p = 0,002).
- D-1 **H0 (Gegenrichtung)**: Der Magie-Abstand (nachtrainiert − k0) ist bei
  wenig Daten *größer* (4,18 gegen 2,91 pp, p = 0,019).
- D-2 **H0 (Gegenrichtung)**: 2 Magiewinkel tragen bei 500 Bildern *weniger*
  (G(2) −0,28, p = 0,042). Beide Gegenrichtungs-Tests einseitig ohne Holm:
  deutlicher Hinweis, kein Beweis.
- d_nach ≈ 0 bei allen n → dritter Beleg gegen den Nachtrain-Verdacht.

**Einordnung:** Der Gewinn der Schaltung ist von der Datenmenge fast
unabhängig (~3,5 pp), aber seine *Verteilung* nicht: Mit mehr Daten
konzentriert das Training die genutzte Magie auf weniger Winkel. Die
Magie-Konzentration ist also eine Eigenschaft des **gelernten** Modells, die
mit der Datenmenge wächst — nicht der Architektur allein (passt zum
explorativen I-003-Hinweis). Die Regularisierungsidee war falsch gestellt
(Runden danach ≠ Training im Clifford-Raum) → I-004-mnist mit n = 500.

## 25.09.2026, 02:00 — I-015-hybrid-fashion: Hybrid-Kaskade repliziert auf Fashion ✔

Fashion-MNIST 16×16, 10 frische Seeds 110–119, sonst identisch vorregistriert
(Rohdaten `ergebnisse/I-015-hybrid-fashion__20260925_015647.json`, 12 min).

- **H-1 H1**: 1.837 T = **23,9 % der Hardware-T von k=2**, Genauigkeit
  81,98 % gegen 81,67 % (**+0,31 pp**, KI [+0,04; +0,57] — sogar besser als
  k2 allein, weil unsichere Bilder bis k=8 durchgereicht werden). 14,2 % der
  Bilder gehen auf den Quantenrechner.
- **H-2 H1**: Konfidenz schlägt Zufall (+0,82 pp, p = 0,004).
- H-3: 0 → 8 direkt: 12,1 % bei 81,79 %.
- Robustheit: nur 1/10 Seeds mit τ* = 0; ohne ihn 26,5 % (knapp über der
  25-%-Marke) — die Ersparnis ist auf Fashion kleiner als auf MNIST (11,7 %),
  weil die Clifford-Stufe dort öfter unsicher ist.

**Zwischenfazit Hybrid-Magie-Kaskade (zwei Datensätze, 20 frische Seeds):**
Ein klassisches, multiplikationsfreies Clifford-Netz entscheidet 86–92 % der
Bilder selbst; nur der Rest geht auf die Quantenschaltung mit wenigen
Magiewinkeln. Hardware-Aufwand **12–24 %** von „alles auf den
Quantenrechner, k=2“, bei gleicher oder besserer Genauigkeit.

## 25.09.2026, 03:10 — I-033 (Q3, vorregistriert): **Magie-Konzentration gilt auch für das Laden** ✔

MNIST 16×16, Seeds 140–149, gerundet werden die Gatterwinkel φ der
Gray-Code-Zerlegung der dünn besetzten Präparation (Basis I-020: im Mittel
~110 von 255 φ ≠ 0, 3.260 T); faire Referenz = exakt geladen mit gleicher
zweiter Phase (Rohdaten `ergebnisse/I-033__20260925_030825.json`, 72 min).

| Laden | alle π/2 | Top-4 | Top-16 | Top-32 | **Top-48** | Ebene 6 | exakt |
|---|---|---|---|---|---|---|---|
| Lade-T je Bild | 0 | 123 | 495 | 988 | **1.479** | 1.211 | 3.260 |
| Anteil | 0 % | 4 % | 15 % | 30 % | **45 %** | 37 % | 100 % |
| Genauigkeit | 0,535 | 0,677 | 0,881 | 0,928 | **0,938** | 0,883 | 0,944 |

- L-0 H1 (+3,6 pp über Identität, p = 0,002).
- **L-1 H1**: Top-48 hält die Referenz per TOST innerhalb 1 pp (−0,57 pp,
  Holm-p = 0,002) bei **45 % der Lade-T** — in allen 10 Seeds −0,1 … −0,9 pp.
- **L-2 H1**: *welche* Winkel exakt bleiben, entscheidet: Top-16 schlägt 16
  zufällige um **+31 pp** (p = 0,002).
- L-3: grob-zu-fein (obere Baumebenen) ist schwächer als Top-m. Lade-M50 =
  16 Winkel (15 % der T), Lade-M90 = 32 Winkel (30 %).

**Einordnung:** Dieselbe Struktur wie in der Schaltung: Wenige Winkel tragen
den Nutzen, wenn man sie nach Wirkung (hier: Abstand zum Clifford-Gitter)
wählt. Damit gibt es die Magie-Konzentration jetzt auf **beiden** Seiten der
Q3-Rechnung — Modell (4 von 32 Winkeln) und Daten (32–48 von ~110).
Kombiniert mit der Hybrid-Kaskade (nur 8–14 % der Bilder auf Hardware) ist
eine Größenordnung von ~2 % der heutigen Hardware-T denkbar — **nicht
gemessen**, nur geschätzt → Karte I-034.

## 25.09.2026, 04:50 — C-skala: Hinweis auf sublineares Magie-Wachstum, saubere Kontrolle fällt der Lernrate zum Opfer

MNIST, n = 6/8/10 Qubits (8×8, 16×16, 32×32) + fest10 (8×8 hochskaliert ⊗
|+⟩⁴), L = 4, 2.500 Trainingsbilder, 500 Schritte, Seeds 120–129, faire
Referenz *nachtrainiert* mit eigener Rate (Rohdaten
`ergebnisse/C-skala__20260925_044543.json`, 97 min).

| Konfiguration | Winkel | S-0 (nachtrainiert > Identität) | instabil | M50 | M90 | G(1) |
|---|---|---|---|---|---|---|
| echt6 | 24 | H1 (+3,8 pp) | 0/10 | 2 | 12 | 0,45 |
| echt8 | 32 | H0 (−1,3 pp) | **2/10** | – | – | – |
| echt10 | 40 | H1 (+5,3 pp) | 0/10 | **1** | 10 | 0,63 |
| fest10 | 40 | H0 (−8,8 pp) | **5/10** | – | – | – |

- **S-1 H1**: bei gleichem Winkelanteil (1/8, 1/4) ist der Gewinnanteil für
  n = 10 höher als für n = 6 (+0,14 G, KI +0,05 … +0,23, p = 0,0098, Holm).
  Magiebedarf wächst langsamer als n·L — **aber** mit der Bildauflösung
  konfundiert.
- **S-3 HU (Vorbedingung)**: die saubere Trennung (fest10) fällt aus, weil
  *nachtrainiert* auf 5/10 Seeds kollabiert.
- Ursache: Die Ratensuche (2 Tuning-Seeds) wählt 0,32 direkt an der
  Stabilitätskante (1,28 kollabiert). → Lehre Stabilitätsabstand
  (FEHLERBUCH), Folge C-skala-v2 (Idee).

## 25.09.2026, 05:25 — I-034 (Q3, vorregistriert): **Gesamt-Magie-Budget kombiniert: 2,25 % der Hardware-T, ohne Verlust** ✔✔

MNIST 16×16, 10 frische Seeds 210–219. Kaskade: Stufe 0 = Clifford-Schaltung
**klassisch** (0 T, kein Laden) → k=2 → k=8 auf dem Quantenrechner mit
**Top-48-geladenen** Zuständen (Lade-T bildweise exakt gezählt), τ auf
Validierung nach Hardware-Kosten (Rohdaten `ergebnisse/I-034__20260925_052057.json`, 35 min).
Referenz „heute“: k=2 fest, dicht geladen = 7.698 T je Bild.

| Verfahren | Hardware-T je Bild | Anteil | Genauigkeit |
|---|---|---|---|
| k=2 dicht (heute) | 7.698 | 100 % | 91,63 % |
| k=8 dicht | 7.883 | 102 % | 92,88 % |
| Hybrid-Kaskade, dicht geladen (I-015-hybrid) | ~900 | ~12 % | ≈ k2 |
| k=8, Top-48-Laden, ohne Kaskade | 1.727 | 22 % | 92,19 % |
| **Kombi m=48** | **174** | **2,25 %** | **91,94 %** |
| Kombi m=32 | 113 | 1,47 % | 91,59 % |
| k0 klassisch allein | 0 | 0 % | 90,83 % |

- PK H1 (k2 exakt schlägt Identität, +2,2 pp, p = 0,002).
- **G-1 H1**: m=48: 2,25 % der Hardware-T, **+0,31 pp** (einseitiges KI
  [+0,12; +0,51]); m=32: 1,47 %, −0,04 pp (KI [−0,20; +0,12]). Beide
  nichtunterlegen (Holm-p < 0,001). Teuerster Seed 370 T (4,8 %); ohne den
  einen τ* = 0-Seed im Mittel 2,5 %.
- **G-2 H0 (TOST)**: genähertes Laden kostet *in der Kaskade* nichts
  (−0,03 pp gegen die Kaskade mit exaktem Laden, TOST p = 0,005) — obwohl es
  die feste Stufe k=2 −0,93 pp kostet. **Wechselwirkung +0,90 pp (p = 0,002)**:
  Die Kaskade schickt nur unsichere Bilder weiter und reicht sie bis k=8
  durch; dort gleicht die zusätzliche Magie den Ladefehler aus.
- Nur 7,8 % der Bilder erreichen den Quantenrechner.

**Das ist der Kernbefund des Instituts bisher:** Drei Magie-Einsparungen —
*welche Bilder* (klassische Clifford-Stufe), *wie viel Laden* (Top-m),
*wie viel Schaltung* (wenige Magiewinkel) — multiplizieren sich, statt sich
zu stören: **~44-mal weniger T-Gatter** je Bild als der naive Weg, bei
gleicher Genauigkeit. Einschränkung: MNIST, ein Datensatz, T-Zahl mit
ε = 10⁻³ je Rotation; Fashion-Replikation und echte Hardware stehen aus.

## 25.09.2026, 07:15 — C-skala-v2: Mit stabiler Referenz löst sich der Skalierungs-Hinweis auf

Gleiche Konfigurationen wie C-skala (echt6/echt10/fest10), aber Ratenwahl mit
Stabilitätsabstand (min über 3 Tuning-Seeds 930–932, Gitter Faktor 2, oberer
Nachbar darf nicht kollabieren), frische Mess-Seeds 220–229 (Rohdaten
`ergebnisse/C-skala-v2__20260925_071112.json`, 110 min).

| Konfiguration | Gewinn (nachtrainiert − Id.) | instabil | Kollaps | G(1) | M50 |
|---|---|---|---|---|---|
| echt6 (24 Winkel) | +3,2 pp (p=0,002) | 0/10 | keiner | 0,49 | 2 |
| echt10 (40 Winkel) | +5,1 pp (p=0,002) | 0/10 | keiner | 0,61 | 0 |
| fest10 (40 Winkel) | +4,9 pp (p=0,002) | 1/10 | keiner | 0,31 | 5 |

- S-0 dreimal **H1** — diesmal mit sauberer, stabiler Referenz (d_nach ≈ 0
  in allen drei Konfigurationen).
- **S-1 HU**: Der Hinweis aus C-skala v1 (+0,14 G für n=10 gegenüber n=6)
  **verschwindet** — mit stabiler Rate d = **−0,08 G** (n.s., KI
  [−0,16; 0,00], p_rechts = 0,93). Kein Beleg mehr für sublineares Wachstum.
- **S-3 HU**: Die saubere Trennung Breite/Auflösung (fest10 gegen echt6)
  bleibt unentschieden (+0,13 G, KI [−0,04; 0,29], n.s.) — diesmal aber mit
  **sauberer** Methode (fast keine Instabilität), nicht wegen eines
  Auflösungsproblems.

**Wichtige methodische Lehre (FEHLERBUCH):** Der v1-Befund (S-1 „H1“) war
ein **Artefakt der instabilen Lernrate**, kein echtes, nur ungenau
gemessenes Signal. Nach der Korrektur löst er sich auf, statt sich zu
bestätigen. **Die Magie-Skalierungsfrage bleibt offen** — weder bestätigt
noch widerlegt, mit jetzt solider Methode für einen künftigen, größer
angelegten Versuch (mehr Seeds, mehr Breiten).

## 25.09.2026, 07:55 — I-034-fashion: Kombination repliziert NICHT — wichtiges Gegenbeispiel

Fashion-MNIST, 10 frische Seeds 230–239, sonst identisch zu I-034 (Rohdaten
`ergebnisse/I-034-fashion__20260925_075400.json`, 43 min).

- PK H1 (k2 exakt schlägt Identität, +2,4 pp).
- **G-1 H0** (Abbruchkriterium erfüllt): kombi_m48 kostet **12,4 %** statt
  ≤5 % und ist **nachweislich schlechter** (−0,34 pp, KI [−0,65; −0,03]);
  kombi_m32 kostet 10,3 %, −0,64 pp. Beide über der 10-%-Schranke.
- G-2 **H1**: Genähertes Laden kostet in der Kaskade auf Fashion diesmal
  *doch* nachweisbar Genauigkeit (−0,34 pp, p = 0,008) — anders als auf
  MNIST, wo die Wechselwirkung den Verlust genau ausglich.
- Ursache (Einordnung, nicht Teil der Vorregistrierung): Top-48-Laden ist auf
  Fashion verlustreicher (I-033 war nur MNIST) und mehr Bilder brauchen
  überhaupt die Quantenstufe (31–36 % statt 8 %, weil Fashion mehr Magie
  braucht, siehe C-fashion). Ein einzelner Blick lohnt sich: `zwei_0_8_m48`
  (0→8 ohne k2-Zwischenstufe) erreicht 504 T = **6,5 %** bei 81,61 % (Referenz
  81,88 %) — nahe dran, in der Vorregistrierung aber nicht die Hauptkonfiguration.

**Einordnung: Das ist kein Rückschlag, sondern der Beleg, dass wir ehrlich
vorregistrieren.** Der MNIST-Befund (I-034, 2,25 %) gilt für MNIST, nicht
allgemein — die Kombination ist datensatzabhängig und muss je Aufgabe neu
kalibriert werden (Top-m-Größe, welche Stufen). Genau das relativiert auch
den "44-fach"-Satz im Kernsatz: er gilt nachgewiesen für MNIST, nicht per se.

## 25.09.2026, 08:10 — Werkzeug (kein Befund): GPU-Encoder/Decoder-Stapelung, Korrektheit geprüft

Auf Maltes Wunsch (Vorgabe 7): `labor/stapel.py`. Idee: viele kleine,
unabhängige Rechenaufträge (z. B. N Seeds derselben QireZelle) zu EINEM
großen Tensor-Batch zusammenfassen (Encoder), auf der GPU in einem Rutsch
rechnen, wieder auseinandernehmen (Decoder) — statt N kleiner CPU-Prozesse.

**Offen gesagt: Das ist Werkzeug/Infrastruktur, kein neuer physikalischer
Befund** — Batched-Statevector-Simulation ist etablierte HPC-Technik
(cuQuantum, PennyLane-Lightning-GPU, arXiv:2509.04955 u. a.).

- **Korrektheit**: batched (`torch.func.vmap`) gegen Python-Schleife exakt
  gleich (Unterschied 0,00, bitgleich, Datentyp float32).
- **Laufzeit auf CPU** (keine GPU in diesem Container, `torch.cuda.is_available()
  == False`): nur 1,0–1,4× schneller, kein durchschlagender Gewinn — CPU
  profitiert kaum vom Batching, weil sie ohnehin nicht massiv parallel ist.
- **Der eigentliche Test steht aus**: Der Sinn der Übung ist GPU-Durchsatz.
  Das braucht eine CUDA-fähige Maschine — offene Frage an Malte, ob sein PC
  eine NVIDIA-GPU hat, dann lässt sich das dort wirklich messen.

## 25.09.2026, 10:25 — I-035: Magiebedarf vs. Aufgaben-Schwierigkeit — HU, aber mit einer echten Überraschung

MNIST 16×16, 10 Rausch-Stufen (0–100 % vertauschte Trainingsetiketten),
6 frische Seeds je Stufe (250–255), K_STUFEN=(0,2,8) (Rohdaten
`ergebnisse/I-035__20260925_102309.json`, 56 min). **Flaggschiff-Experiment
für „echte Neuheit" (Vorgabe 7): nichts Vergleichbares in der Literatur
gefunden** (verwandt, aber andere Frage: arXiv 2403.00919, 2409.13008).

**Rohlauf hatte einen Fehler, robuste Nachrechnung nötig:** Seed 253 kollabierte
bei Rauschanteil 0 % (Rate 0,32 an der Stabilitätskante — drittes Mal in dieser
Nacht). Das kippte P-0 zu einem falschen H0 und ließ die populationsbasierte
M50-Rechnung die wichtigste Stufe (0 % Rauschen) als undefiniert fallen.
Nachgerechnet mit derselben `auswertung()`-Funktion, nur die beiden vom Modul
selbst erkannten Ausreißer (Seed 253 bei 0 %, Seed 252 bei 85 %) entfernt:

| | Rohlauf (verzerrt) | Robust (10/10 Stufen) |
|---|---|---|
| P-0 (voll vs. Identität, 0 % Rauschen) | H0: −2,2 pp (Artefakt) | **+3,9 pp**, p=0,0625 (n=5, kann α=0,05 nicht erreichen) |
| P-1 (M50 ~ Rauschanteil) | rho=−0,31, HU | **rho=−0,44**, KI [−0,70;−0,30] durchgehend negativ, Permutations-p=0,196 → **HU** |
| P-2 (Generalisierungslücke ~ M50) | rho=−0,36, HU | rho=−0,14 → **H0**: kein Zusammenhang |

- **P-2 ist ein sauberes, informatives Negativergebnis**: Die
  Generalisierungslücke ist **kein** billiger Ersatz für den teuren
  Rundungs-Sweep (nach SRE in I-002 der zweite gescheiterte Kandidat).
- **P-1 bleibt HU**, aber mit einem durchgehend negativen Konfidenzintervall
  — eher ein Hinweis auf *weniger* statt *mehr* Magiebedarf bei mehr Rauschen.
  Das läuft der explorativen I-003-Beobachtung (Memorieren M50=8, echt M50=1)
  entgegen. **Beide Ergebnisse sind einzeln nicht belastbar** (I-003 nur zwei
  Extrempunkte, I-035 mit breitem, das Nullband nicht ausschließendem KI) —
  aber der Widerspruch selbst ist interessant: die Beziehung zwischen
  Aufgaben-Schwierigkeit und Magiebedarf ist offenbar **nicht** die einfache
  Monotonie, die I-003 nahelegte.

**Wichtigere Lehre (FEHLERBUCH):** Das ist die DRITTE Instabilität dieser Art
in einer Nacht (C-referenz, I-003-Struktur, jetzt I-035) — immer dieselbe
Ursache: Ratensuche ohne Stabilitätsabstand aus Zeitgründen. Ab sofort
gehört eine automatische Ausreißer-Erkennung vor die Urteilsbildung, nicht
nur als deskriptiver Zähler danach.

## 25.09.2026, 17:22 (nachgetragen 28.09.) — I-004-mnist: **ein Training genügt** ✔

MNIST, n = 500 und n = 10.000. Rohdaten `ergebnisse/I-004-mnist__20260925_172251.json`.
Der Lauf wurde um 23:00 ein zweites Mal gestartet und lieferte **identische**
Urteile und Zahlen (`…_230020.json`). Das ist keine zweite Stichprobe, zeigt
aber, dass die Pipeline deterministisch reproduziert. Nachgetragen am 28.09.,
weil der Lauf nie ausgewertet und committet worden war.

| Test | Urteil | Zahl |
|---|---|---|
| R-0 (Nachtraining schlägt Identität, n = 10.000) | H1 | +3,98 pp, p = 0,002 |
| R-P (Gradient erreicht im bekannten Gerüst die Nachtrain-Lösung) | H1 | fest2 − nach2 = −0,12 G, KI −0,19 … −0,06 |
| **R-1 (zufälliges Clifford-Gerüst + 4 Magiewinkel, EIN Training)** | **H1** | **G = 0,69**, Holm-p = 0,0059 |
| R-2 (nachträgliches Runden schlägt das Gerüst um ≥ 0,15 G) | H0 | −0,11 G, KI oben +0,02 |
| R-3 (Gerüst regularisiert bei wenig Daten) | H0, Gegenrichtung | −0,22 G, p = 0,003 |

- **R-1 + R-2 zusammen sind praktisch wichtig.** Man braucht weder ein volles
  Training noch ein nachträgliches Runden. Ein **zufälliges** Clifford-Gerüst,
  in dem von Anfang an nur 4 Winkel magisch und trainierbar sind, holt mit
  **einem** Training 69 % des Nutzens. Das nachträgliche Runden (zwei
  Trainings) ist nachweislich nicht um 0,15 G besser. Für Hardware heißt das:
  Die Schaltung braucht höchstens 4 Nicht-Clifford-Winkel, und das steht
  schon *vor* dem Training fest.
- **R-3 repliziert I-024 in der Gegenrichtung:** Auch im Gerüst trägt die Magie
  bei wenig Daten **weniger** bei (G sinkt von n = 10.000 auf 500). Die Idee
  „Clifford-Gerüst als Regularisierer für Datenknappheit“ ist damit zweimal
  widerlegt.
- Beschreibend: Bei n = 10.000 liegt das volle Training 1,24 pp über gz4
  (p = 0,002). Der Rest des Nutzens sitzt also in mehr als 4 Winkeln. Der
  I-001-Vorblick zeigt eine hohe Übereinstimmung der Rangfolgen „nach
  Verlust“ und „nach Abstand“ (Spearman +0,97/+0,98).
- Offen, und der natürliche nächste Schritt: R-1 auf **Fashion** (I-034-fashion
  hat gezeigt, dass MNIST-Befunde dort nicht automatisch halten).

## 28.09.2026, 12:09 — I-005: **Diskrete Suche findet reine Clifford-Schaltungen auf dem Niveau des vollen Trainings** ✔✔

MNIST 16×16, 10 Mess-Seeds (190–199), Strukturaufgabe mit Seeds 200–209.
Simulated Annealing über 2^(nL) Clifford-Wahlen, 6.000 Schritte. Auswahl nur
nach Ridge-LOO auf Nicht-Testdaten, ein gemeinsamer L-BFGS-Kopf für alle Arme.
Rohdaten `ergebnisse/I-005__20260928_120905.json`, 49 min. Vorregistriert und
committet vor dem Lauf.

| Test | Urteil | Zahl |
|---|---|---|
| Q-0 Positivkontrolle (Lehrer-Lösung finden) | **H1** | G_L = 0,96, Lehrer-äquivalent in 8/10 Seeds (Zufallssuche gleichen Aufwands: 2/10) |
| Q-1 Suche gegen Median von 100 Zufalls-Cliffords | **H1** | +2,56 pp, KI [+2,25; +2,87], 10/10, Holm-p = 0,006 |
| Q-2 Suche gegen k0 (gerundetes Gradientenmodell) | **H1** | +3,38 pp, KI [+2,56; +4,19], 10/10, Holm-p = 0,006 |
| Q-4 Suche gegen Zufallssuche gleicher Bewertungszahl | **H1** | +1,09 pp, KI [+0,63; +1,55], 9/10, Holm-p = 0,006 |

**Beschreibend (Q-3), Test:**

| Arm | Genauigkeit |
|---|---|
| Suche (**0 Magiewinkel**) | **0,9352** |
| voll trainiert (alle Winkel frei) | 0,9344 |
| beste von 100 Zufalls-Cliffords | 0,9230 |
| k0 (gerundet) | 0,9014 |
| Identität | 0,8969 |

- G_voll der Suche ist **1,02**, der von k0 nur 0,12.
- Siegerfluch: Kriterium minus Test liegt bei +0,46 pp. Die Auswahl
  überschätzt sich leicht.
- Aufwand: 5.242 Bewertungen, also 544 s Suche gegen 133 s Gradiententraining
  je Seed.

**Was das heißt:**
1. **Die Positivkontrolle, an der I-003 gescheitert ist, feuert jetzt.** Das
   Lernverfahren war das Problem, nicht die Aufgabe. Eine diskrete Suche findet
   die Clifford-Lösung, der Gradient nicht.
2. **Das stellt die Magie-Linie auf den Kopf:** Auf MNIST braucht die Zelle
   **gar keine Magie**, wenn man sie nicht per Gradient, sondern diskret
   trainiert. Suche und volles Training liegen gleich auf (0,9352 gegen
   0,9344). Das ist nur beschreibend, ohne TOST, und gehört als nächste
   vorregistrierte Frage auf die Agenda. Die „Magie-Konzentration“ aus
   C-mnist/C-referenz misst also vermutlich vor allem, **wie viel Magie der
   Gradient braucht**, nicht wie viel die Aufgabe braucht.
3. **Ehrlich dazu gehört:** Reine Clifford-Schaltungen sind nach
   Gottesman-Knill klassisch effizient simulierbar. Eine gute Clifford-Zelle
   ist damit ein Befund über **Hardware-Kosten** (0 T-Gatter, kein
   Magic-State-Distilling), nicht über einen Quantenvorteil. Für
   Q3-Hardware ist sie ideal, für „Quantenvorteil“ ist sie das Gegenteil.
4. Kaskade: Die Suche ist bei 61,6 % der Bilder sehr sicher (Konfidenz > 0,9),
   k0 nur bei 48,2 %. Eine Clifford-Stufe 0 aus der Suche würde die
   Hybrid-Kaskade (I-015-hybrid) noch billiger machen.

**Folgefragen (Stand 12:09, beantwortet in I-005-v2, siehe unten):** Repliziert das auf Fashion (I-005-fashion)? Suche gegen voll
per TOST, vorregistriert. Braucht Fashion (G(4) ≈ 1,0 aus C-fashion) dann
ebenfalls keine Magie? Und: Suche plus k Magiewinkel, also ein diskretes
Gerüst mit Politur, statt eines zufälligen Gerüsts wie in I-004.

## 28.09.2026, 20:34 — I-005-v2: **MNIST braucht keine Magie, Fashion schon** ✔

MNIST und Fashion-MNIST 16×16, **je 20 Seeds** (300–309 + 330–339 bzw.
310–319 + 340–349). Strukturaufgabe 360–369. Die Lernrate von `voll` wurde je
Datensatz mit Stabilitätsabstand gesucht (Ergebnis 0,08 bzw. 0,16), die
Kopf-L2 je Datensatz auf eigenen Tuning-Seeds (beide 0,003).
Rohdaten `ergebnisse/I-005-v2__20260928_203403.json`, etwa 3,3 h. Vortest und
Rauchtest bestanden, committet vor dem Lauf.

| Test | Urteil | Zahl |
|---|---|---|
| Q-0 Positivkontrolle | H1 | G_L = 0,94, Lehrer-äquivalent 6/10 (Zufallssuche 1/10) |
| **V-1 MNIST: Suche gegen voll** | **GLEICHWERTIG** | d = −0,14 pp, KI [−0,39; +0,11], Holm-p_TOST = 0,032, Sensitivität voll − id +3,91 pp |
| **V-2 Fashion: Suche gegen voll** | **VOLL_BESSER** | d = **−1,31 pp**, KI [−1,40; −1,21], 0/20 Seeds positiv, Holm-p < 10⁻⁴ |
| V-3 Fashion: Suche gegen Median Zufall | H1 | +0,73 pp, 20/20 |

**Beschreibend:**

| | Suche | voll | k0 | Median Zufall | Identität | G_voll(Suche) |
|---|---|---|---|---|---|---|
| MNIST | 0,9391 | 0,9405 | 0,9094 | 0,9135 | 0,9013 | 0,96 |
| Fashion | 0,8238 | 0,8368 | 0,8161 | 0,8165 | 0,7995 | 0,65 |

**Was das heißt:**
1. **Auf MNIST ist „keine Magie nötig“ jetzt vorregistriert belegt**, gegen
   einen fair getunten Gegenarm: 0 T-Gatter bei gleicher Genauigkeit
   (±0,5 pp). Das erste GLEICHWERTIG der Magie-Linie.
2. **Auf Fashion trägt die Magie wirklich etwas bei:** Die beste Clifford-
   Schaltung holt nur 65 % des Schaltungsgewinns. Das passt zu C-fashion
   (dort brauchte es mehr Magiewinkel). Der Magiebedarf ist also eine
   **Eigenschaft der Aufgabe**, nicht nur des Gradienten. Das korrigiert die
   Deutung von I-005 (12:09): Dort war die Vermutung „misst nur den Gradienten“
   aus MNIST allein zu weit gegriffen.
3. **Zwei `voll`-Seeds sind auf Fashion kollabiert** (314, 315, eigener Kopf
   mehr als 5 pp unter dem Median). Der Kollaps macht `voll` schlechter,
   VOLL_BESSER ist also konservativ. Das Urteil hält auch ohne die beiden
   Seeds (0/20 positiv). Der Zweig VOLL_BESSER prüft den Kollaps nicht; das ist
   hier unschädlich, gehört aber in den nächsten Modulbau.
4. Ehrlich dazu: Clifford-Schaltungen sind klassisch effizient simulierbar.
   „Gleichwertig auf MNIST“ ist ein Befund über **Hardware-Kosten**
   (0 T-Gatter), kein Quantenvorteil. Der Quantenanteil liegt genau in den
   1,3 pp, die Fashion zusätzlich braucht.

**Nächste Frage (natürliche Folge):** Wie viele Magiewinkel **auf der
gesuchten Clifford-Schaltung** schließen die Fashion-Lücke? Das hieße
Suche + k polierte Nicht-Clifford-Winkel, k ∈ {1, 2, 4, 8}. Damit würde
„M50/M90 einer Aufgabe“ zum ersten Mal unabhängig vom Gradienten-Startpunkt
gemessen.

## 29.09.2026, 16:20 — I-005-v3: 4 Magiewinkel schließen die halbe Fashion-Lücke, 8 nicht die ganze ✔

Fashion-MNIST 16×16, 20 Seeds (420–439), Tuning 960–962. Rohdaten
`ergebnisse/I-005-v3__20260929_162054.json`. Vorregistriert und committet am
28.09. Der erste Lauf ging am 28.09. um 23:04 beim Herunterfahren des
Rechners verloren; er hatte keine Messzahl gesichert. Am 29.09. um 13:30 neu
gestartet, mit unverändertem Code.

| Test | Urteil | Zahl |
|---|---|---|
| **M-1** k8 (Verlust-Auswahl) gegen voll | **VOLL_BESSER** | −0,43 pp, KI [−0,63; −0,24], 3/20 positiv, Holm-p = 0,002 |
| **M-2** k2 nach Verlust gegen k2 zufällig | **H1** | +0,30 pp, KI [+0,10; +0,49], 15/20, Holm-p = 0,024 |
| **M-3** voll gegen suche (Replikation I-005-v2 V-2) | **H1** | +1,38 pp, 20/20 |

Kein Kollaps bei den Urteilsarmen. Nur `k32_alle` ist auf Seed 420
kollabiert (beschreibender Arm).

**Dosis-Wirkung (beschreibend):** G_S(k) ist der Anteil der Lücke
suche → voll, der geschlossen wird.

| k | 0 | 1 | 2 | 4 | 8 | 32 (alle ab Suche) |
|---|---|---|---|---|---|---|
| nach Verlust | 0 | 0,21 | 0,43 | **0,57** | 0,69 | 0,42 |
| zufällig | 0 | 0,13 | 0,22 | 0,36 | 0,51 | – |

→ **M50_S = 4 Magiewinkel (≈ 123 T-Gatter)**, M90_S > 8.

**Was das heißt:**
1. **Der Magiebedarf von Fashion ist jetzt unabhängig vom Gradienten-Start
   gemessen:** Auf der besten Clifford-Schaltung schließen 4 gezielt
   gewählte Nicht-Clifford-Winkel die halbe Lücke. Die volle Lücke schließen
   auch 8 nicht (Restlücke 0,43 pp).
2. **Die Auswahl nach Verlust trägt** (M-2), besonders bei kleinem k. Die
   Magie-Konzentration gibt es also auch über der Clifford-Suche.
3. **Die Überraschung: `k32_alle` (alle 32 Winkel ab der Suche-Schaltung
   nachtrainiert) erreicht nur 0,42**, also *weniger* als k = 8 und 0,80 pp
   hinter voll aus dem Zufallsstart. Die Suche liegt in einem anderen Becken
   der Verlustlandschaft als das Gradiententraining, und der Gradient kommt
   von dort nicht zur besseren Lösung. Das ist die in der Karte vorab
   genannte Folgefrage („sonst sitzt die Suche in einem anderen Becken“), jetzt
   beantwortet. Einschränkung: nur beschreibend, und ein Seed ist kollabiert.
4. **Einordnung:** Die Rz-Drehungen sind auf heutiger Hardware virtuell
   (Recherche 29.09. Hardware). Die T-Gatter-Zahl zählt erst bei
   fehlertoleranten Rechnern. Auf NISQ ist „0 bzw. 4 Magiewinkel“ vor allem ein
   Befund über klassische Simulierbarkeit.

**Folgen:**
- Gierige Auswahl oder k = 12/16, um die Restlücke zu schließen.
- Die Klassische Kontrolle aus der Recherche 29.09.: quadrierte
  Walsh-Hadamard-Merkmale ohne Suche. Erreichen sie die Suche, ist die
  Clifford-Zelle auf MNIST ein Walsh-Klassifikator, was Q-019W und die
  Institutslinie verbinden würde.
- Die Becken-Frage: Suche + k32 mit kleinerer Rate oder mehr Schritten.

## 05.10.2026, 16:42 — I-036: Die Clifford-Suche ist kein Walsh-Klassifikator — weder global noch als fester 2×2-Block ✔

`ergebnisse/I-036__20261005_164224.json`, vorregistriert und committet am
29.09. (`f1a669a`), gerechnet im Cloud-Container (4 Prozesse, zweiter
Anlauf; der erste ging mit einem Container-Neustart verloren, siehe
FEHLERBUCH). 20 Mess-Seeds je Datensatz, gleicher L-BFGS-Kopf (L2 0,003),
TOST ±0,5 pp, Holm über W-1…W-4.

| Arm (Testgenauigkeit, Mittel 20 Seeds) | MNIST | Fashion |
|---|---|---|
| Suche (0 Magiewinkel) | **0,9371** | **0,8268** |
| fester block2x2 (k=2) | 0,9278 | 0,8234 |
| fester block8x8 (k=6) | 0,9256 | 0,8148 |
| fester block4x4 (k=4) | 0,9107 | 0,8081 |
| Zufalls-Clifford, bestes von 100 | 0,9280 | 0,8233 |
| Zufalls-Clifford, Median | 0,9138 | 0,8180 |
| Identität (Pixelquadrate) | 0,9015 | 0,8001 |
| walsh_fest (global, k=8) | 0,8812 | 0,7968 |

**Urteile (vorregistriert):**
- Q-0 **H1**: Positivkontrolle — die Suche findet die Lehrer-Lösung
  (lehrer-äquivalent in 6/10, Zufallssuche gleichen Aufwands 0/10).
- W-1 **SUCHE_BESSER** (MNIST): Suche − walsh_fest = +5,59 pp,
  KI [+5,30; +5,89], 20/20 Seeds, Holm-p < 10⁻⁴.
- W-2 **SUCHE_BESSER** (Fashion): +3,00 pp, KI [+2,82; +3,18], 20/20.
- W-3 **H0 (Gegenrichtung)**, wie vorhergesagt: walsh_fest − Identität =
  −2,03 pp (MNIST), 0/20.
- W-4 **SUCHE_BESSER** (MNIST): Suche − block2x2 = +0,93 pp,
  KI [+0,67; +1,20], 19/20, Holm-p = 0,0001; TOST verfehlt (p = 0,99).
  block2x2 war nur auf den Rauchtest-Seeds 942–947 gewählt (kein Siegerfluch
  auf den Mess-Seeds).

**Beschreibend:** Alle 20 + 20 Suchergebnisse haben Bruhat-Form, alle
brauchen eine Vorzeichenmaske, keins ist Walsh-äquivalent. Blockdimension
k der Suche: MNIST Mittel 5,7 (4–7), Fashion 6,45 (5–8). Auf Fashion liegt
Suche − block2x2 nur bei +0,34 pp (14/20, außerhalb der Familie).

**Was das heißt:**
1. **„Die Clifford-Zelle ist ein verkappter Walsh-Klassifikator“ ist
   widerlegt** — global klar (−5,6 pp), als fester lokaler 2×2-Block knapp
   aber signifikant (−0,9 pp MNIST). Der 0-T-Befund aus I-005-v2 lässt sich
   also *nicht* auf eine feste klassische Transformation zurückführen; die
   gesuchte Maske/Blockwahl trägt.
2. **Ehrliche Relativierung:** Ein fester 2×2-Block-Walsh *ohne jede Suche*
   holt auf MNIST 72 % des Abstands Identität → Suche (0,9278 von 0,9371) und
   liegt gleichauf mit dem besten von 100 Zufalls-Clifford-Schaltungen. Auf
   Fashion ist der Rest-Vorsprung der Suche klein (+0,34 pp). Der größte Teil
   des Clifford-Nutzens ist *lokale* Hadamard-Mischung; die Suche liefert den
   letzten Prozentpunkt.
3. Die feste Dosis-Kurve ist nicht monoton in k: lokal schlägt global. Das
   passt zu Q-019W (Walsh trägt dort über Gewichtsteilung, nicht über
   Globalität) und ist eine Brücke zur Hauptlinie A.

**Folge (vorregistriert für W-4 SUCHE_BESSER):** Gesuchte Blockform mit
fester Maske vs. volle Suche → trägt die Maske oder die Blockwahl? In der
Agenda als **I-036-v2** (Status *idee*), vor dem Bauen Literatursuche
(Vorgabe 7).

## 05.10.2026, 18:24 — I-036-v2: Maske und Blöcke tragen nur **gemeinsam** — starke Wechselwirkung ✔

`ergebnisse/I-036-v2__20261005_182417.json`, vorregistriert und committet vor
dem Lauf (`2c669c9`), 66 min im Container (4 Prozesse, Wiederaufnahme je
Seed, Zwischenstände committet). Modul `abteilungen/maske_block.py`
(Forscher-Agent, Vortest vom Direktor wiederholt). Je Seed wird die gefundene
Suchschaltung in Bruhat-Form (V_s, m_s) zerlegt und in vier Varianten mit
demselben Kopf gemessen. 20/20 Seeds je Datensatz gültig.

| Testgenauigkeit (Mittel 20) | MNIST | Fashion |
|---|---|---|
| suche (V_s + Maske m_s) | **0,9396** | **0,8247** |
| block2x2 (fest, ohne Maske) | 0,9285 | 0,8226 |
| block2x2_maske (fester Block + m_s) | 0,9266 | 0,8192 |
| ohne_maske (V_s, Maske weg) | 0,9204 | 0,8012 |
| Identität | 0,9014 | 0,8004 |

**Urteile (vorregistriert):**
- Q-0 **H1** (Lehrer-Lösung in 8/10), **P-0 bestanden**: suche − block2x2 =
  +1,11 pp MNIST, 20/20 — I-036 W-4 repliziert auf frischen Seeds.
- P-0F (Fashion) **durchgefallen**, wie vorhergesagt: +0,21 pp (< 0,5 pp).
  → Keine Gleichwertigkeitsaussage aus dem Fashion-Teil (Regel 6); M-3 ist
  eine Richtungsaussage.
- **M-1 SUCHE_BESSER** (MNIST): suche − ohne_maske = +1,93 pp,
  KI [+1,28; +2,57], 17/20, p < 10⁻⁴.
- **M-3 SUCHE_BESSER** (Fashion): +2,36 pp, KI [+2,10; +2,62], 20/20.
- M-2/M-4 beschreibend: Die Maske der Suche ist auf 2×2-Blöcken nur in 4/20
  Seeds wirksam; dort *schadet* sie dem festen Block (−0,96 / −1,73 pp, 0/4).

**Der eigentliche Befund (beschreibend, 2×2-Zerlegung):**
Wechselwirkung **+2,12 pp** (MNIST, 17/20) und **+2,70 pp** (Fashion, 20/20).
Die gesuchten Blöcke *ohne* ihre Maske sind schlechter als der einfache
2×2-Block (MNIST −0,82 pp, Fashion −2,14 pp, 0/20), und die Maske *ohne* ihre
Blöcke hilft auch nicht. Erst das Paar (V_s, m_s) liegt vorn.

**Was das heißt:**
1. Die Suche findet weder „gute Blöcke“ noch „eine gute Maske“ getrennt,
   sondern **aufeinander abgestimmte Paare** aus Walsh-Unterraum und
   quadratischer Vorzeichenmaske. Für eine Clifford-Schaltung ist das
   natürlich: Die Bruhat-Form ist *eine* Gruppenoperation, deren Teile nur
   zusammen eine sinnvolle Basis bilden. Die quadratische Phase (S-/CZ-Anteil)
   ist also nicht schmückendes Beiwerk, sondern trägt die Hälfte des Nutzens.
2. Damit ist die naheliegende klassische Abkürzung („nimm feste Block-Walsh-
   Merkmale“) zweimal widerlegt (I-036 W-4, I-036-v2 M-1/M-3). Der 0-T-Befund
   ist eine Leistung der **Suche im Clifford-Raum**, nicht einer festen
   Transformation.
3. Einschränkung: Alles ist exakt klassisch simulierbar (Gottesman-Knill);
   die Aussage ist eine über die *Struktur* des Clifford-Raums als
   Modellklasse, nicht über Quantenvorteil.

**Folge (vorregistriert für M-1 SUCHE_BESSER):** Welche Maskeneigenschaft
trägt — Rang der quadratischen Form, Transfer einer Maske zwischen Seeds?
In der Agenda als **I-036-v3** (Idee).

## 05.10.2026, 20:05 — I-036-v3: Der **Rang** der Maske trägt gut die Hälfte, die **konkrete Form** den Rest — und gute Formen sind übertragbar ✔

`ergebnisse/I-036-v3__20261005_200505.json`, vorregistriert und committet vor
dem Lauf (`db0a336`), 73 min im Container (4 Prozesse, Wiederaufnahme,
Zwischenstände committet). Modul `abteilungen/maske_eigenschaft.py`
(Forscher-Agent, Vortest vom Direktor wiederholt). Je Seed: gefundene
Bruhat-Form (V_s, B_s); `zufall_gleicher_rang` = Median über 20 Formen
B_r = PᵀB_sP mit P gleichverteilt in GL(k,2) (gleicher Rang der
alternierenden Form, der vollen Invariante des merkmalswirksamen Teils).
20/20 Seeds je Datensatz analysierbar, kein Rang-0-Seed.

| Testgenauigkeit (Mittel 20) | MNIST | Fashion |
|---|---|---|
| suche (V_s, B_s) | **0,9359** | **0,8233** |
| zufall_gleicher_rang (V_s, B_r) | 0,9238 | 0,8184 |
| ohne_maske (V_s, 0) | 0,9105 | 0,8009 |
| Identität | 0,9017 | 0,7993 |

**Urteile (vorregistriert):**
- Q-0 **H1** (Lehrer-Lösung 7/10). **P-0 und P-0F bestanden**: suche −
  ohne_maske = +2,54 pp (MNIST, 20/20), +2,24 pp (Fashion, 20/20) — I-036-v2
  M-1/M-3 auf frischen Seeds repliziert.
- **R-1 SUCHE_BESSER** (MNIST): suche − zufall_gleicher_rang = +1,22 pp,
  KI [+1,01; +1,42], 20/20, Holm-p < 10⁻⁴.
- **R-2 ZUFALL_BESSER** (MNIST): zufall_gleicher_rang − ohne_maske = +1,32 pp,
  KI [+0,67; +1,98], 14/20, Holm-p = 0,008.
- **R-3 SUCHE_BESSER** (Fashion): +0,49 pp, KI [+0,37; +0,62], 19/20.
- **R-4 ZUFALL_BESSER** (Fashion): +1,75 pp, KI [+1,53; +1,96], 20/20.
- Zusammen (R-Z, beschreibend): **RANG_UND_FORM** auf beiden Datensätzen;
  Anteil des Rangs am Maskengewinn **52 %** (MNIST), **78 %** (Fashion).
  Genau die vor dem Lauf angesagte Vorhersage (RANG_UND_FORM, ~60 %).

**Beschreibend:**
- Rang ↔ Maskengewinn über Seeds: Spearman +0,79 (MNIST), +0,49 (Fashion);
  Rang ↔ Zufallsmasken-Gewinn +0,90 (MNIST). Höherer Rang = mehr Nutzen.
  Ränge MNIST {2: 4, 4: 6, 6: 10}, Fashion {2: 1, 4: 5, 6: 14}.
- **Fremde Maske** (Form eines anderen Seeds, wo V_s ⊆ V_t; 16/20 MNIST):
  fremde − ohne +2,19 pp, fremde − zufall +0,84 pp (16/16), suche − fremde nur
  +0,29 pp. → **Gute Formen sind zwischen Seeds übertragbar**: Die Form ist
  eher eine Eigenschaft der *Aufgabe* als des einzelnen Suchlaufs.
- Siegerfluch der Formwahl (Vorsprung im LOO-Kriterium minus im Test):
  +0,55 pp (MNIST), +0,99 pp (Fashion). Die Suche überschätzt ihren Vorsprung
  im eigenen Kriterium; die Urteile oben sind aber auf dem Testsatz gemessen.
  Auf Fashion ist der verbleibende Formvorteil (+0,49 pp) klein — knapp an der
  TOST-Grenze, aber 19/20 positiv.

**Was das heißt:**
1. Der CZ/S-Anteil der Clifford-Schaltung (die quadratische Phase) wirkt auf
   zwei Ebenen: Schon **wie viel** Verschränkungsphase (Rang der Form) zählt —
   eine zufällige Form gleichen Rangs holt gut die Hälfte (MNIST) bis drei
   Viertel (Fashion) des Gewinns. **Welche** Form, entscheidet den Rest.
2. Der Rang einer quadratischen Form über GF(2) ist eine echte
   Quanteneigenschaft der Schaltung (er bestimmt z. B. die Verschränkung des
   zugehörigen Graphzustands). „Mehr Verschränkungsphase → bessere Merkmale“
   ist damit über Seeds gemessen, nicht nur behauptet — innerhalb einer
   klassisch simulierbaren Modellklasse.
3. Übertragbarkeit legt eine billigere Methode nahe: eine gute Form einmal
   suchen und für neue Seeds bzw. Blöcke wiederverwenden.

**Folgen (vorregistriert):** R-1 SUCHE_BESSER → Form-Suche bei festem V_s und
Rang (nur CZ/S-Lage); R-2 ZUFALL_BESSER → Dosis-Kurve über den Rang 0…k.
Neu aus dem Beschreibenden: Übertragung einer festen „Aufgabenform“ auf neue
Seeds als eigene Karte (Methode statt Suche je Seed).

## 06.10.2026 — I-039 „MNIST mit ~100 Parametern“ vorregistriert (Modul `abteilungen/mnist100.py`)
Vorregistrierung steht im Modulkopf (Arme a–f, Zählregel reell/Strukturbit/Bit-pro-pp, Hypothesen H1–H3, Holm, Kriterien
und Urteilsstrings im Code). Seeds 2020–2039, Tuning-Seeds 2090–2092. Vortest (jeder Urteilszweig erzwungen) bestanden,
Rauchtest 1 Seed (2095) gelaufen. **Offenlegung:** ein früher Rauchtest sah die Testzeile von Seed 2020 (150 Schritte);
Kriterien blieben unverändert. Lauf nicht gestartet (wartet auf Freigabe E2).

## 06.10.2026 — I-038 „Struktur-Äquivalenz“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Modul `abteilungen/struktur_aequivalenz.py`, Plan `PLAN_2026-10-06_gesamt.md` §2 P1, Vorlage `recherche/2026-10-05_vertiefung/v3_kontrollen.md`. Vortest (alle Urteilszweige erzwungen) und Rauchtest (1 Seed, kleine Daten) bestanden; der Volllauf ist **nicht** gestartet.

- **Daten/Seeds:** MNIST und Fashion, 16×16, 6.000 Training / 5.000 Test je Seed; Seeds 2000–2019; Clifford-Suche gepaart nur auf 2000–2009; Tuning-Seed 2099 (Validierung 1.000 aus 6.000, nie Test).
- **Arme (gleicher Kopf, Softmax-Regression, L2 3e-3, 2.570 P.):** Pixel-Softmax, Identität², Haar², Haar linear, Fastfood-2 (H·D₂·H·D₁)², QIRE L=4 Zufallswinkel / gelernt / ohne CNOT gelernt, Clifford-Suche, Cayley gelernt; Erweiterung: Haar-Mischung mit ReLU, tanh(a·z) (a auf Tuning-Seed), |z|, z² ohne Normierung von x, ReLU-MLP 256→9→10; Negativkontrolle Zufallslabel (Haar², permutierte Trainingslabels).
- **Lernraten** (QIRE, QIRE ohne CNOT, Cayley, MLP) je Arm und Datensatz mit `gittersuche_stabil` auf Tuning-Seed 2099, 300 Adam-Schritte wie v3.
- **Hypothesen, Holm x7 je Datensatz:** H-A QIRE ≡ Haar² (TOST ±0,5 pp); H-B QIRE ≡ QIRE-Zufallswinkel (TOST); H-C Fastfood-2 ≡ Haar² (TOST); H-D Haar² − Pixel-Softmax > 0; H-E Haar² − Haar linear > 0; H-F Suche < Haar² (einseitig, 10 Seeds); H-G Haar² ≥ bester klassischer Nichtlinearitäts-Arm (auf Tuning-Seed bestimmt; Superiorität einseitig, TOST zusätzlich mit Bonferroni x2). Cayley − QIRE nur berichtet, mit Parameterzählung.
- **Kontrollen:** NK Zufallslabel-Mittel in [0,09; 0,115], sonst alle Urteile HU/UNKLAR. PK je Datensatz: H-D und H-E je Holm-signifikant mit ≥ 0,5 pp, sonst kein GLEICHWERTIG. Kollaps-Prüfung (Seed < Median − 5 pp) macht betroffene Urteile HU/UNKLAR.
- **Urteile (Strings):** GLEICHWERTIG / X_BESSER / HU (A–C), HAAR_BESSER / H0 / HU (D), QUADRAT_TRAEGT / H0 / HU (E), SUCHE_NICHT_BESSER / H0 / HU (F), BORN_BESSER / GLEICHWERTIG / KLASSISCH_BESSER / UNKLAR (G). Kriterien: `urteil()` im Modul.
- **Erwartung (v3):** H-A/B/C GLEICHWERTIG, H-D und H-E ja (+2,9/+1,6 bzw. +2,5/+1,2 pp), H-F SUCHE_NICHT_BESSER auf Fashion; H-G offen (Quadrat gegen |z| nur +0,5/+0,3 pp in v3, daher KLASSISCH_BESSER/GLEICHWERTIG möglich).
- **Start:** `INSTITUT_PROZESSE=4 python direktor.py lauf I-038` (Wiederaufnahme je Seed über `ergebnisse/_zwischen_I-038.json`). Laufzeit ≈ 40–55 min bei 4 Prozessen.

## 06.10.2026 — I-040 „Holevo-Wirkungsgrad“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Modul `abteilungen/holevo_wirkungsgrad.py`, Plan `PLAN_2026-10-06_gesamt.md` §2 P4, Vorlage `recherche/2026-10-05_vertiefung/v4_holevo_schuesse.md` (Erkundung, Seeds 960–969). Vortest (alle Urteilszweige auf synthetischen Daten erzwungen) bestanden; Rauchtest NUR auf dem Tuning-Seed 2098 (kleine Daten, Mini-Suche) gelaufen, **kein Mess-Seed 2050–2059 wurde berührt**. Volllauf **nicht** gestartet (wartet auf Freigabe E2).

- **Frage:** Wie viel der Holevo-Größe χ_C nutzt eine Born-Auslese pro Schuss, und was kostet das an Genauigkeit unter Schussrauschen?
- **Daten/Seeds:** MNIST 16×16 (6.000 Training / 5.000 offizielle Test), Mess-Seeds 2050–2059, Tuning-Seed 2098 (Validierung 1.200 der 6.000, nie Test). Fashion optional (`fashion=True`), nur beschreibend.
- **Arme:** Identität, Haar-Orthogonale, Fastfood-2, feste Bent-4×4 (Rang 4, Kreuzkopplung), Clifford-Suche **seed-eigen** (wie I-038); Negativkontrolle (Identität, permutierte Labels).
- **Köpfe** (Softmax-Regression, 2.570 P., L2 je Kopftyp auf Tuning-Seed 2098 aus {1e-3, 3e-3, 1e-2}, Gitter beidseitig verlängert): *exakt* (auf exakten Wahrscheinlichkeiten trainiert, auf Schusshäufigkeiten getestet) und *schussbewusst* (auf Häufigkeiten gleicher Schusszahl trainiert). S ∈ {10, 30, 100, 300, 1000}; 3 Schussrealisierungen je Testbild, beide Köpfe gepaart auf denselben Ziehungen.
- **Maße:** I(Klasse; 1 Schuss) aus Test-Klassenmitteln (Prior = Trainingsanteile), χ_C aus Trainings-Zustandsmatrizen, η = I/χ_C; Schussbedarf S90 = log-lineare Kreuzung von 0,90 auf der seedgemittelten schussbewussten Kurve, nicht erreicht → zensiert (S90 := 2000).
- **Hypothesen, Holm über 3:** H1 I(Identität) > I(Haar) und > I(Suche) (einseitiger exakter Wilcoxon, p = max beider, zusätzlich beide Mittel > 0). H2 schussbewusst − exakt > 0 bei S = 10, 30 und 100 (Mittel über die 5 Arme, je S einseitiger exakter Wilcoxon, p = max). H3 Spearman η ~ S90 über die 5 Arme, einseitig ρ < 0, exakter Permutationstest (5! Anordnungen, kleinster p = 1/120).
- **Kontrollen:** PK-1 Identität exakter Kopf, S→∞ ≥ 0,88; PK-2 exakter Kopf S = 10 mindestens 10 pp unter S = 1000; NK Information < 0,03 Bit und Genauigkeit ≤ 0,15. NK fällt → alle Urteile HU; PK fällt → H2/H3 HU. Instabilität (≥ 2 Seeds unter Median − 5 pp, bewusster Kopf S = 100) → H2/H3 HU INSTABIL.
- **Urteile (Strings):** H1 IDENTITAET_BESTE / H0 NICHT_UEBERLEGEN / HU NICHT_ENTSCHIEDEN; H2 SCHUSSBEWUSST_BESSER / H0 EXAKT_BESSER / H0 KEIN_VORTEIL / HU NICHT_ENTSCHIEDEN / HU INSTABIL / HU PK_VERSAGT; H3 ETA_SAGT_VORAUS / H0 ETA_NICHT_PROGNOSTISCH / HU ZENSIERT / HU NICHT_ENTSCHIEDEN / HU INSTABIL / HU PK_VERSAGT. Kriterien: `urteil()` im Modul.
- **Erwartung (v4):** H1 ja (≈ 0,36 gegen ≈ 0,16 Bit, praktisch deterministisch). H2 bei S = 10/30 ja, bei S = 100 knapp; der Schnitt-Vereinigungs-Test ist streng. **H3 eher nein oder unentschieden**: In v4 hat die Identität das höchste η, erreicht aber 90 % nicht (zensiert), Bent/Suche haben weniger η und erreichen 90 % — das wäre die Gegenrichtung.
- **Grenzen/Offenlegung:** Testbilder stammen aus denselben 10.000 offiziellen Bildern (sd über Seeds unterschätzt die Genauigkeitsunsicherheit); eine Schussziehung je Trainingsbild; Bent-Form fest; η-Neuheit nicht geprüft (Plan E4) — bis dahin nicht als neu formulieren. Beim Rauchtest wurden Zeitwerte gemessen (4 s je Kopf-Aufgabe, 0,06 s je Suchbewertung), keine Mess-Seed-Zahlen.
- **Start:** `INSTITUT_PROZESSE=4 python direktor.py lauf I-040` (Wiederaufnahme je (Seed, Arm) in `ergebnisse/_zwischen_I-040/`). Laufzeit ≈ 20–25 min bei 4 Prozessen (Suche ≈ 6 min je Seed dominiert; Fashion +≈ 20 min).

## 06.10.2026 – I-039 ERGEBNIS (MNIST mit ~100 Parametern, 20 Seeds 2020–2039, Container)
Rohdaten: `ergebnisse/I-039__20261006_051108.json`. Offenlegung (siehe Vorregistrierung): Rauchtest einmal auf Seed 2020 mit 150 Schritten; die Kriterien waren da schon fixiert.
- PK-1 OK (Voll-Kopf Haar² 92,1 %), PK-2 OK (klassisch d 74,8 %), NK OK (Zufallslabel 9,95 %).
- **H1 BESTÄTIGT:** b_ff (Fastfood-Mischung → Born-Quadrat → Gruppensummen + 10×10-Kopf) **80,46 ± 0,81 %** bei **110 reellen Parametern** (Strukturbits: 882 formal / 3.046 streng).
- **H2 ÜBERLEGEN:** b_ff − klassisch 5×5→3 tanh→10 (118 P.) = **+5,61 pp** (Holm-p < 10⁻⁴).
- **H3 MISCHUNG_TRÄGT:** b_ff − quadrierte Pixel ohne Mischung = **+2,74 pp**.
- Beschreibend: (a) nur 10 Bias 74,1/74,3 %; (e) Fisher-Top-9 63,4 %; (f) kopffreie Klassenregister-Auslese, 0 reelle Parameter: 71,7/72,7 %.
- Einordnung: Das ist besser als die v1-Erkundung (76,4 %), weil Fastfood statt Bent verwendet und die Lernrate je Arm stabil gesucht wurde. Ein Vorteil gegenüber der klassischen Referenz bei gleicher Zahl reeller Parameter, aber mit ~900 Strukturbits. Der faire Vergleich nach Bits steht in H2 nicht und ist eine Folgefrage (klassische Arme mit gleichem Bitbudget).

## 06.10.2026 – I-038 ERGEBNIS (Struktur-Äquivalenz, 20 Seeds 2000–2019, Suche gepaart 2000–2009, Container)
Rohdaten: `ergebnisse/I-038__20261006_065007.json`. Kontrollen: Die NK ist bestanden (Zufallslabel 10,0 / 10,2 %), die PK (H-D/H-E) auf beiden Datensätzen ebenfalls.

| Hypothese | MNIST | Fashion |
|---|---|---|
| H-A QIRE gelernt ≡ Haar² | GLEICHWERTIG (+0,18 pp) | GLEICHWERTIG (+0,10) |
| H-B QIRE gelernt ≡ Zufallswinkel | GLEICHWERTIG (+0,22) | GLEICHWERTIG (+0,07) |
| H-C Fastfood-2 ≡ Haar² | GLEICHWERTIG (+0,09) | GLEICHWERTIG (+0,01) |
| H-D Haar² − Pixel-Softmax | **+2,84 pp** | **+1,43 pp** |
| H-E Quadrat − linear | **+2,21 pp** | **+1,27 pp** |
| H-F Suche < Haar² | HU (−0,04) | SUCHE_NICHT_BESSER (−1,11) |
| **H-G Born² − beste klassische Nichtlinearität (|z|)** | **BORN_BESSER +0,35 pp** [0,27; 0,43] | GLEICHWERTIG (0,00) |

Beschreibend: Cayley − QIRE +1,61 / +1,35 pp bei 35.210 gegen 2.602 Parametern.

**Deutung:** v3 ist bestätigt. Die Zelle ist gleichwertig zu einer festen dichten Mischung (Haar oder Fastfood); gelernte Winkel tragen nichts Messbares. Die Born-Nichtlinearität (Quadrat) schlägt auf MNIST die beste klassische Alternative knapp (+0,35 pp), auf Fashion ist sie gleichwertig. Der Effekt ist klein, aber signifikant.

Technik: `direktor.py` brach nach dem Sichern ab, weil die Folgen-Schlüssel in agenda.json „H-A GLEICHWERTIG“ statt „H-A:GLEICHWERTIG“ lauteten. Ich habe den Eintrag von Hand nachgetragen und die Schlüssel korrigiert.

## 06.10.2026 – I-040 ERGEBNIS (Holevo-Wirkungsgrad, 10 Seeds 2050–2059, Container)
Rohdaten: `ergebnisse/I-040__20261006_070724.json`.
- **PK-1 VERSAGT:** Die Identität mit exaktem Kopf erreicht 0,868 < 0,88 (vorregistrierte Schwelle). Damit sind **H2 und H3 HU**, weil ihre Vorbedingung fehlt.
- PK-2 OK, NK OK (I 0,004 Bit, acc 0,099).
- **H1 IDENTITÄT_BESTE:** I(Klasse; 1 Schuss): Identität − Haar **+0,197 Bit**, Identität − Suche **+0,193 Bit** (Holm-p 0,003, 10/10 Seeds). **Dichte Mischung verschlechtert die Information pro Schuss**, obwohl sie die Genauigkeit bei exakter Auslese verbessert.
- Vermutung zu PK-1: Die Schwelle 0,88 wurde aus v4 (andere Kopfregularisierung) übernommen und lag zu knapp. Kein nachträgliches Umdeuten; eine Wiederholung braucht eine neue Vorregistrierung (I-040-v2).

## 06.10.2026 — I-040-v2 „Holevo-Wirkungsgrad, Wiederholung“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)

Modul `abteilungen/holevo_wirkungsgrad_v2.py` (Docstring enthält alle Kriterien), Folge von I-040 (PK-1 versagt: Identität exakt 0,868 < 0,88; H2/H3 HU; H1 bestätigt). Vortest (jeder Urteilszweig erzwungen, inkl. PK-1-Grenze, H4-Zweige, Wiederaufnahme) bestanden; Rauchtest nur auf dem Tuning-Seed 2198 (kleine Daten). **Volllauf nicht gestartet** (wartet auf Maltes Zustimmung).

- **Ursache der 0,868 (aus Dateien/Tuning-Seed, nicht aus Mess-Seeds):** I-038 hat Identität² = 0,9005 (MNIST) mit gleichem Datenumfang (6.000/5.000, 16×16), Kopf L2 = 3e-3, max_iter = 500. I-040 wählte L2 des exakten Kopfs auf Validierung **unter Schussrauschen** (0,09, 30× stärker) und max_iter = 200 → schlechtere Genauigkeit bei exakter Auslese. Bestätigung auf dem Tuning-Seed 2198 (Volldaten, nur Kopf): I-038-Kopf 0,904, I-040-Kopf 0,874, Pixel-Softmax 0,915 (Abstand −1,1 pp). Die absolute Schwelle 0,88 kam aus v4 ohne Bezug zu I-038.
- **Änderungen:** (i) Kopf „exakt“ = I-038-Kopf (L2 3e-3 fest, 500 Iterationen). (ii) **PK-1 relativ:** Identität exakt ≥ Pixel-Softmax − 2 pp (Mittel über Seeds; Pixel-Softmax = I-038-Kopf auf Rohpixeln, gleiche Seeds). Begründung der 2 pp: I-038-Abstand MNIST −0,9 pp (Fashion −2,3), Tuning-Seed −1,1 pp; 2 pp lässt gut 1 pp Luft, fängt aber einen kaputten oder überregularisierten Kopf. (iii) **H2 strenger:** Gegner je (Seed, Arm, S) der bessere von „exakt“ und „exakt_rob“ (exakt trainiert, L2 auf Tuning-Seed unter Schussrauschen gewählt wie I-040); schussbewusster Kopf L2 auf Tuning-Seed 2198 (Gitter {1e-3 … 1e-1}, beidseitig verlängerbar).
- **Seeds:** Mess 2150–2159, Tuning 2198 (disjunkt zu I-040 und allen früheren). MNIST 16×16, 6.000/5.000; Fashion optional, nur beschreibend.
- **Hypothesen, Holm über 4, α = 0,05:** H1 I(Identität) > I(Haar) und > I(Suche) (Wilcoxon einseitig exakt, p = max). H2 schussbewusst − bester exakter Kopf > 0 bei S = 10, 30, 100 (Mittel über 5 Arme, p = max). H3 Spearman η ~ S90 über 5 Arme, ρ < 0, exakter Permutationstest. **H4 Zielkonflikt:** Haar² exakt > Identität exakt (acc_inf) UND I(Identität) > I(Haar), beide gepaart einseitig, Schnitt-Vereinigungs-Test (p = max, beide Mittel > 0). Der Informationsteil von H4 ist dieselbe Differenz wie H1-Haar (offengelegt; Holm bleibt gültig, nur konservativ).
- **Kontrollen:** PK-1 relativ (s. o.), PK-2 (id, exakter Kopf, S=10 mind. 10 pp unter S=1000), NK (I < 0,03 Bit, Genauigkeit ≤ 0,15). NK fällt: alle HU. PK-1/PK-2 fällt: H2, H3 HU; H4 HU bei NK- oder PK-1-Versagen. Instabilität (≥ 2 Seeds < Median − 5 pp, bewusst S=100): H2/H3 HU.
- **Urteile (Strings):** H1 IDENTITAET_BESTE / H0 NICHT_UEBERLEGEN / HU NICHT_ENTSCHIEDEN; H2 SCHUSSBEWUSST_BESSER / H0 EXAKT_BESSER / H0 KEIN_VORTEIL / HU NICHT_ENTSCHIEDEN / INSTABIL / PK_VERSAGT; H3 ETA_SAGT_VORAUS / H0 ETA_NICHT_PROGNOSTISCH / HU ZENSIERT / NICHT_ENTSCHIEDEN / INSTABIL / PK_VERSAGT; H4 ZIELKONFLIKT / H0 KEIN_KONFLIKT_GENAUIGKEIT / H0 KEIN_KONFLIKT_INFORMATION / HU NICHT_ENTSCHIEDEN / PK_VERSAGT. Kriterien: `urteil()`.
- **Erwartung:** PK-1 besteht (≈ 0,90 gegen ≈ 0,91). H1 ja, H4 ja (Haar² ≈ +3,7 pp nach I-038, I ≈ −0,2 Bit nach I-040). H2 bei S = 10/30 wahrscheinlich, bei S = 100 knapp, gegen den stärkeren Gegner schwerer als in I-040. H3 offen bis eher nein.
- **Grenzen:** wie I-040; η-Neuheit ungeprüft (E4); die 2-pp-Schwelle ist eine begründete Setzung.
- **Start:** `INSTITUT_PROZESSE=4 python direktor.py lauf I-040-v2` (Wiederaufnahme je (Seed, Arm) in `ergebnisse/_zwischen_I-040-v2/`). Laufzeit ≈ 25 min bei 4 Prozessen.

## 06.10.2026 — I-039-v2 „fairer Bit-Vergleich“ vorregistriert (Modul `abteilungen/mnist100_fair.py`)
- **Frage:** Bleibt der Vorsprung von b_ff (80,46 %, 110 reelle Parameter + 882 Strukturbits formal) gegenüber klassischen Modellen mit **demselben Strukturbit-Budget** (≤ 900 Bit formal)? In I-039 hatte der klassische Arm (d, 74,84 %) 0 Bit.
- **Arme (alle Kopf 10×10 + 10 Bias = 110 reell):** b_ff (exakt I-039, Code wiederverwendet); k1_lin (Pixel in 10 datengewählte Gruppen, 850 Bit), k1_quad (= Arm c, 850 Bit), k1_fisher (Fisher-Top-79 + Gruppen, 894 Bit); k2_relu/k2_abs (±1-Projektion, Seed 32 Bit, ReLU bzw. |z|, Gruppierung 850 Bit); k3_relu/k3_abs (gleiche Fastfood-Mischung und gleiche Gruppierung wie b_ff, aber ohne Quadrat); d (klassisch 118 reell, 0 Bit). Mutual Information wird nicht verwendet.
- **Kontrollen:** PK-1 Voll-Kopf Haar ≥ 85 %, PK-2 d ≥ 70 %, NK Zufallslabel (b_ff) ≤ 15 %. Instabilität: > 1 Seed unter Median − 5 pp → HU.
- **H1:** b_ff − bester klassischer Arm > 0 (einseitiger exakter Wilcoxon, Mittel > 0). **H2:** b_ff − bester k3-Arm > 0. Holm über {H1, H2}, α = 0,05. TOST ±1 pp für beide berichtet; Urteil „GLEICHWERTIG“, wenn TOST gilt und kein Vorsprung gezeigt ist. Der beste klassische Arm und der beste k3-Arm werden nach der Validierung der Tuning-Seeds festgelegt (Gleichstand: weniger reell, weniger Bit, Name), nie auf Test.
- **Bitzählung:** reell, Bit formal und Bit streng getrennt (Zufallsmatrix formal nur Seed; streng Informationsgehalt: Fastfood ~2.196, Rademacher 65.536).
- **Seeds:** Mess 2100–2119, Tuning 2190–2192 (Lernrate je Arm, Validierung 1.200 der 6.000, wie I-039).
- **Erwartung vorab:** k3 (|z|) lag in I-038 nur ~0,35 pp unter dem Quadrat, H2 ist daher knapp bis gleichwertig zu erwarten; der Vorsprung kann gegen k1/k2 verschwinden. Das ist ausdrücklich ein möglicher Ausgang.
- **Offenlegung:** Rauchtest einmal auf Tuning-Seed 2190 (150 Schritte, 1 Prozess); kein Mess-Seed berührt, Kriterien davor fixiert. Beim Rauchtest sahen wir auf diesem Tuning-Seed, dass einzelne klassische Arme nahe an b_ff liegen; die Hypothesen blieben unverändert.
- **Status:** Modul gebaut, Vortest bestanden (erzwingt jeden Urteilszweig, Budget-, Zähl- und Gruppierungsgleichheit k3 = b_ff). Lauf (~8–12 min, `INSTITUT_PROZESSE=4`) wartet auf Freigabe.

## 06.10.2026 — I-041 „Skalierung n = 8 → 10“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Modul `abteilungen/skalierung_n10.py`, Plan `PLAN_2026-10-06_gesamt.md` §2 P5. Vortest (jeder Urteilszweig auf synthetischen Daten erzwungen, Bausteine, Wiederaufnahme) bestanden. Rauchtest NUR auf dem Tuning-Seed 2097 (kleine Daten); Zeitnahme eines vollen Seeds ebenfalls nur auf 2097. **Kein Mess-Seed 2060–2069 berührt, Volllauf nicht gestartet** (wartet auf Freigabe E2).

- **Frage:** Bleibt „Haar² > Pixel“ bei 32×32 (n = 10, 1.024 Merkmale) bestehen, wächst der Vorsprung gegenüber 16×16 (n = 8), wächst der Born-Vorsprung gegen |z|, und ist Fastfood² noch gleichwertig zu Haar²?
- **Daten (festgeschrieben):** MNIST und Fashion, 6.000 Training / 5.000 offizielle Test je Seed, je Seed dieselben Bilder bei beiden Auflösungen (gepaart). 16×16: Flächenmittel aus 28×28 (`labor.gemeinsam.bilder`, wie I-038). 32×32: bilineares Hochskalieren aus 28×28 (`interpolate`, bilinear, `align_corners=False`), auf [0,1] geklemmt. **Ehrlich:** 32×32 ist Resampling ohne neuen Bildinhalt; skaliert wird die Merkmalszahl, nicht die Information.
- **Arme je Auflösung:** Pixel-Softmax, Haar², Fastfood-2² ((H D2 H D1)²), Haar|z| (bester klassischer Gegner aus I-038, fest), Identität²; Negativkontrolle Haar² mit Zufallslabeln. Gleicher Kopf (Softmax-Regression, standardisierte Merkmale, L-BFGS); L2 je (Datensatz, Auflösung, Arm) auf Tuning-Seed 2097 aus {1e-4 … 3e-2}, Gitter bei Randoptimum verlängert, Validierung 1/6 der Trainingsbilder, nie Test.
- **Seeds:** 2060–2069 (10, gepaart), Tuning 2097.
- **Hypothesen je Datensatz, einseitiger exakter Wilcoxon, Holm über H1–H3:** H1 Haar² − Pixel bei 32×32 > 0. H2 (Haar² − Pixel)₃₂ − (Haar² − Pixel)₁₆ > 0. H3 (Haar² − |z|)₃₂ − (Haar² − |z|)₁₆ > 0. **H4** Fastfood² ≡ Haar² bei 32×32 (TOST ±0,5 pp, eigene Familie, nicht in Holm).
- **Kontrollen:** NK Zufallslabel-Mittel (16 und 32) in (0,09; 0,115), sonst alles HU. PK: Haar² − Pixel bei 16×16 einseitig p < 0,05 und ≥ 0,5 pp (Replikation I-038 H-D), sonst H4 HU. Kollaps (Arm-Seed < Median − 5 pp in einem beteiligten Arm) → HU.
- **Urteile (Strings):** H1 HAAR_BESSER / H0 (Gegenrichtung) / HU; H2 VORSPRUNG_WAECHST / H0 (Vorsprung schrumpft) / HU; H3 BORN_VORSPRUNG_WAECHST / H0 (Born-Vorsprung schrumpft) / HU; H4 GLEICHWERTIG / FASTFOOD_BESSER / HAAR_BESSER / HU. Kriterien: `urteil()` im Modul.
- **Beschreibend (kein Urteil):** Zeitmessung numpy float32, 1 BLAS-Thread (frischer Prozess), FWHT-Fastfood (H D2 H D1) gegen dichte Matmul, N = 256 … 16.384, Batch 1 und 64, Minimum über 7 Wiederholungen; Zählmodell je Vektor: dicht 2N² − N, Fastfood 2N·log₂N + 3N; Parameter N² gegen 2N Bits. Berichtet wird das kleinste N, ab dem FWHT durchgehend schneller ist.
- **Erwartung:** H1 ja (I-038: +2,8 / +1,4 pp bei 16×16). H2/H3 offen; Resampling kann den Vorsprung auch schmälern. H4 ja. Zeit: laut Plan kein Gewinn unter N ≈ 4k bei Batch 64; Batch 1 früher. Pilotwerte auf dem Tuning-Seed (kein Befund): Haar² 0,938 → 0,955, Pixel 0,910 → 0,910.
- **Start:** `INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python direktor.py lauf I-041` (Wiederaufnahme je (Datensatz, Seed) in `ergebnisse/_zwischen_I-041.json`). **Laufzeit ≈ 6–10 min** bei 4 Prozessen (Tuning ≈ 2–3 min seriell, 20 Seed-Aufgaben je ≈ 15–30 s, Zeitmessung ≈ 1–2 min).

## 06.10.2026 – I-040-v2 ERGEBNIS (Holevo-Wirkungsgrad, Seeds 2150–2159)
Rohdaten `ergebnisse/I-040-v2__20261006_095500.json`. PK-1 OK (Identität 0,904, Pixel 0,910, Schwelle 0,890), PK-2 OK, NK OK.
- **H1 IDENTITÄT_BESTE:** I(Klasse; 1 Schuss) Identität − Haar +0,201 Bit, − Suche +0,195 Bit (10/10 Seeds).
- **H2 SCHUSSBEWUSST_BESSER:** Ein auf Schüssen trainierter Kopf schlägt den besten exakten Kopf bei S = 10/30/100 um +1,5 / +1,2 / +0,3 pp.
- **H3 H0:** η = I/χ sagt den Schussbedarf nicht voraus (ρ 0,7, p 0,93; nur 5 Arme).
- **H4 ZIELKONFLIKT bestätigt:** Haar-Mischung +3,5 pp Genauigkeit bei exakter Auslese, aber −0,20 Bit Information pro Schuss (10/10 Seeds).
**Deutung:** Die dichte Mischung verbessert die Rechnung mit exakten Wahrscheinlichkeiten und verschlechtert die einzelne Messung. Auf echter Hardware entscheidet die Schusszahl, welche Auslese gewinnt. Training mit Schussrauschen hilft bei wenigen Schüssen.

## 06.10.2026 – I-039-v2 ERGEBNIS (fairer Bit-Vergleich, Seeds 2100–2119)
Rohdaten `ergebnisse/I-039-v2__20261006_100331.json`. PK-1, PK-2 und NK OK.
- **H1/H2 GLEICHWERTIG:** Born b_ff 80,26 % gegen die klassische Variante mit gleicher Fastfood-Mischung und Gruppierung, aber |z| statt Quadrat (k3_abs): 80,65 %. Differenz −0,39 pp, TOST ±1 pp bestanden; ein Vorsprung ist nicht gezeigt.
- Beschreibend: k2_relu (±1-Projektion + ReLU, 32 Bit) 79,8; k1_lin 79,4; k1_fisher 77,9; k3_relu 75,3; d 75,0.
**Deutung:** Der Vorsprung von I-039 (+5,6 pp gegen d) kommt aus **Mischung + Gruppierung (Struktur)**, nicht aus dem Born-Quadrat. Mit gleichem Bitbudget und |z| erreicht ein klassisches Modell dasselbe. Das passt zu I-038 (Fashion: Born ≡ |z|; MNIST nur +0,35 pp).

## 06.10.2026 – I-041 ERGEBNIS (Skalierung 16×16 → 32×32, Seeds 2060–2069)
Rohdaten `ergebnisse/I-041__20261006_100927.json`. NK und PK bestanden.
| | MNIST | Fashion |
|---|---|---|
| H1 Haar² − Pixel @32 | **+4,33 pp** | **+1,93 pp** |
| H2 Vorsprung wächst (32 vs. 16) | **+1,64 pp, wächst** | +0,44 pp, HU |
| H3 Born-Vorsprung gegen \|z\| wächst | HU (−0,07) | H0, schrumpft (−0,57) |
| H4 Fastfood² ≡ Haar² @32 | GLEICHWERTIG | GLEICHWERTIG |
Zeit (beschreibend): FWHT-Fastfood ist schneller als eine dichte Matrixmultiplikation ab N = 1.024 (Batch 1) bzw. 2.048 (Batch 64); Operationsverhältnis bei N = 1.024: 89×.
**Deutung:** Der **Struktur**-Vorsprung (Mischung + Nichtlinearität gegen Pixel) wächst mit der Größe, auf MNIST signifikant. Der Born-Quadrat-Vorsprung gegen \|z\| wächst **nicht** (auf Fashion schrumpft er). Fastfood (O(N log N), 0 trainierte Mischparameter) ersetzt Haar vollständig und ist ab N ≈ 1–2k auch messbar schneller.

## 06.10.2026 — I-042 „Strukturschicht in groß“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Modul `abteilungen/struktur_gross.py`. Vortest (Bausteine, Wiederaufnahme, jeder Urteilszweig erzwungen) bestanden. Rauchtest nur auf dem Tuning-Seed 2299 (kleine Daten, N = 1024). **Kein Messseed gerechnet. Volllauf wartet auf Maltes Freigabe.**

- **Frage:** Ersetzt eine strukturierte Mischung + Nichtlinearität die dichte erste Schicht eines 2-Schicht-MLP auf Rohpixeln, wenn die Breite wächst? Die Wirkung ist klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil.
- **Daten:** CIFAR-10 (50.000/10.000, 3.072 Eingänge, kanalweise standardisiert; Quelle: fast.ai-Spiegel `cifar10.tgz`, weil der Originalserver gesperrt war; PNG-Ordner einmal fest gemischt) und Fashion-MNIST 32×32 (60.000/10.000, bilinear aus 28×28 wie I-041). Keine Augmentierung. Test nur am Ende (letzte Epoche).
- **Modell:** Schicht(Arm) → Nichtlinearität → LayerNorm ohne Parameter → linearer Kopf N→10 (bei allen Armen gleich). N ∈ {1024, 4096, 16384}. Strukturierte Arme arbeiten auf D = Eingang auf Zweierpotenz aufgefüllt (CIFAR 4096, Fashion 1024); N > D: N/D unabhängige Blöcke, N < D: feste Zufallsauswahl.
- **Arme:** A dicht (ReLU, Standardbaseline) · B Fastfood-2 fest + z² (0 trainierte Mischparameter) · C Fastfood-2 fest + |z| · D Fastfood-2 fest + ReLU · E Fastfood, Diagonalen trainiert + z² (2·N Parameter) · F Monarch (g = √D) + z² · G niedriger Rang mit Parameterzahl ≈ F + z² · **K** (Zusatz) niedriger Rang mit Budget ≥ E (aufgerundet) + z², Budgetkontrolle für H3, weil Rang 1 bei G-Budget nicht E-Budget trifft.
- **Training:** Adam, Batch 256, Kosinus-Abfall, **5 Epochen** (festgelegt). Lernrate je (Datensatz, N, Arm) auf Tuning-Seed 2299 (`gittersuche_stabil`, Gitter 3e-4…1e-2, Faktor 3, beidseitig verlängerbar; Validierung = letzte 10 % der Trainingsbilder, nie Test). Seeds 2200–2204 (5).
- **Laufzeitregel (vorab, aus Messung):** Volles Protokoll (8 Epochen, alle Arme bei 16384) ≈ 3 h bei 4 Prozessen, also zu lang. Festgelegt: Profil „gekuerzt“ = 5 Epochen; bei N = 16384 laufen nur A, B, C, D, E, K (F und G sind nur beschreibend/Pareto und entfallen dort). Abweichung von „nur A, B, E“: C, D, K bleiben, sonst wären H2/H3 nicht prüfbar. Geschätzt ≈ 1,6 h.
- **Hypothesen je Datensatz bei N = 16384, gepaart, Holm über 5 Tests (H1B, H1E, H2B-C, H2B-D, H3):** Konfirmatorisch gepaarter t-Test (n = 5; exakter Wilcoxon käme nie unter p = 1/32 und Holm würde alles verwerfen; Wilcoxon steht beschreibend daneben). **H1** B oder E ≥ A − 1 pp (einseitig, Versatz 1 pp) UND ≥ 100× weniger Schichtparameter: NICHT_UNTERLEGEN / H0 (beide unterlegen) / HU. **H2** B − C und B − D zweiseitig: BORN_BESSER / KLASSISCH_BESSER / HU. **H3** E − K einseitig (K hat mindestens E's Budget): E_DOMINIERT / H0 / HU. **H4** beschreibend: Inferenzzeit B gegen A bei N ≥ 4096 (1 Thread, Batch 1 und 64, Median 7 Wiederholungen, ganzes Netz): B_SCHNELLER / A_SCHNELLER / GEMISCHT. FLOPs (Vorwärts je Bild, algorithmisch und wie implementiert) und Parameter beschreibend.
- **Kontrollen:** NK: A und B mit permutierten Trainingslabels (N = 1024, je Arm eigene Permutation), je Datensatz über Arme und Seeds gepoolt Mittel in (0,05; 0,15), sonst alles HU. Band breit, weil ein Netz auf permutierten Labels Cluster auf feste Labels abbildet: Testgenauigkeit = Fixpunkte/10, Einzelläufe 0,05–0,20 (auf Tuning-Seeds gemessen), Mittel ≈ 0,10; ein Testleck (> 0,15) wird weiter gefangen. Kollaps (Arm-Seed < Median − 5 pp in einem beteiligten Arm) → HU.
- **Erwartung vorab (Pilot auf Tuning-Seed 2299, N = 1024, 5 Epochen, Validierung, kein Befund):** CIFAR A 54,5 %, B 39,5 %, E 41,4 %; Fashion A 89,3 %, B 87,7 %, E 88,1 %. H1 ist daher auf CIFAR unwahrscheinlich (feste Mischung verliert ~15 pp bei N = 1024; ob Breite das schließt, ist die Frage), auf Fashion knapp. H2 offen, nach I-041 eher gleichwertig. H3 offen. H4: Fastfood schneller bei N ≥ 4096 laut I-041.
- **Start:** `cd INSTITUT; INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python3 direktor.py lauf I-042` (Wiederaufnahme je (Datensatz, N, Seed) in `ergebnisse/_zwischen_I-042.json`; Tuning je (Datensatz, N) ebenfalls dort).

## 06.10.2026 – I-042 ERGEBNIS (Strukturschicht in groß, N bis 16.384, Seeds 2200–2204)
Rohdaten `ergebnisse/I-042__20261006_133726.json`. NK bestanden. Der Lauf brach einmal an einem Zeitlimit des Containers ab und wurde per Wiederaufnahme fortgesetzt; die Ergebnisse sind davon nicht betroffen.
| | CIFAR-10 | Fashion 32×32 |
|---|---|---|
| H1 Struktur (B fest/E Diagonalen) ≥ dicht − 1 pp bei N=16k | **H0: −6,3 pp** (A 55,3 / B 49,1 / E 49,2) | **NICHT_UNTERLEGEN: +0,1 pp** (A 89,0 / B 89,1 / E 89,1), dichte Schicht 16,8 Mio Parameter |
| H2 Born z² gegen \|z\| | BORN_BESSER +0,34 | KLASSISCH_BESSER −0,36 |
| H2 Born z² gegen ReLU | KLASSISCH_BESSER −3,18 | BORN_BESSER +0,57 |
| H3 E dominiert niedrigen Rang (gleiches Budget) | +29,7 pp | +21,6 pp |
| H4 Struktur schneller (N ≥ 4096) | 7–54× | 4–19× |
**Deutung:** Auf leichteren Aufgaben (Fashion) ersetzt eine feste Strukturschicht eine dichte 16,8-Mio-Parameter-Schicht ohne Verlust und ist 4–19× schneller. Auf CIFAR-10 kostet sie 6 pp. Im Vergleich der Nichtlinearitäten gibt es keinen Gewinner (z², \|z\| und ReLU wechseln je nach Aufgabe). Struktur mit trainierten Diagonalen schlägt niedrigen Rang bei gleichem Budget deutlich.

## 06.10.2026 — I-044 „Strukturschicht auf CIFAR-10: tiefer und im CNN“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Modul `abteilungen/struktur_tief.py`. Vortest (Bausteine, Parameterzählung, Wiederaufnahme, jeder Urteilszweig erzwungen) bestanden. Rauchtest nur auf dem Tuning-Seed 2399 (kleine Daten, 1 Epoche, ganze Pipeline bis Urteil). **Kein Messseed gerechnet. Volllauf wartet auf Maltes Freigabe.**

- **Frage:** Die Lücke aus I-042 (CIFAR-10, N=16k: dicht 55,3 gegen Struktur 49,1, −6 pp) — schließen (a) mehrere Strukturschichten hintereinander oder (b) Struktur in einem kleinen CNN? Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil.
- **Daten:** CIFAR-10 wie I-042 (`struktur_gross.daten`, 50.000/10.000, kanalweise standardisiert, keine Augmentierung, Test nur am Ende).
- **Teil 1 (MLP, Rohpixel, N=4096):** A dicht 1 Schicht (ReLU) · A2 dicht 2 Schichten (Referenz, nur beschreibend) · S1/S2/S3 = 1/2/3 Fastfood-Schichten (H D2 H D1, Diagonalen trainiert, 2·4096 Parameter je Schicht), je Nichtlinearität + LayerNorm ohne Parameter, linearer Kopf. Nichtlinearität je Schicht aus {z², |z|, ReLU} **greedy auf dem Tuning-Seed** (Schicht k mit Schichten 1…k−1 aus der Vorstufe fest, feste Rate 3e-3, 2 Epochen, Validierung = letzte 10 % Training, Gleichstand: z² vor |z| vor ReLU).
- **Teil 2 (CNN):** 3 Conv-Blöcke 3×3 (16/32/64 Kanäle, BatchNorm, ReLU, Pooling) → 1.024 Merkmale. **Kd** Kopf = dichte Schicht 1024→4096 (ReLU) · **Ks** Kopf = Fastfood-Strukturschicht 1024→4096 (4 Blöcke, trainierte Diagonalen, 8.192 Parameter; Nichtlinearität aus {z², |z|, ReLU} auf dem Tuning-Seed gewählt), je + LayerNorm + Klassifikator 4096→10. **Kcd / Kcs** Kanalmischung hinter Block 3 (64 Kanäle, 8×8): dicht = 1×1-Conv 64→64, strukturiert = Hadamard·Diagonal über Kanäle als Fastfood-2 (H D2 H D1, 128 Parameter; zwei Hadamard·Diagonal-Stufen statt einer, weil eine einzelne H·D fast nichts mischt), je + ReLU, Kopf direkt linear 1024→10.
- **Training:** Adam, Batch 256, Kosinus-Abfall. **Epochen vorab fest: Profil „standard“ = 4 Epochen (beide Teile), Auswahl der Nichtlinearität 2 Epochen, Negativkontrolle 2 Epochen.** **Fallback-Profil (vorab festgelegt, nur bei Zeitnot, Umgebung `I044_PROFIL=fallback`): 3 Epochen, Auswahl 1, NK 1;** die Profil-Kennung steht in der Zwischendatei (kein Mischen). Lernrate je Arm auf Tuning-Seed 2399 (`gittersuche_stabil`, Gitter 1e-3/3e-3/1e-2, Faktor 3, beidseitig verlängerbar). Seeds 2300–2304 (5).
- **Hypothesen (gepaarter t-Test n=5 wie I-042, Wilcoxon beschreibend; Holm je Teil):** Teil 1: **H1** S3 ≥ A − 1 pp (Nichtunterlegenheit, einseitig mit Versatz 1 pp): NICHT_UNTERLEGEN / H0 / HU · **H2** S3 − S1 > 0 (einseitig): TIEFE_HILFT / H0 (sicher schlechter) / HU. Teil 2: **H3** Ks ≥ Kd − 1 pp UND ≥ 10× weniger Kopfparameter (breite Schicht + Klassifikator): NICHT_UNTERLEGEN / H0 / HU · **H4** Kcs ≥ Kcd − 1 pp: NICHT_UNTERLEGEN / H0 / HU. Kollaps (Seed < Median − 5 pp in einem beteiligten Arm) → HU.
- **Messung beschreibend:** Genauigkeit, trainierte Parameter (Schicht, Kopf, gesamt), Inferenzzeit (1 Thread, Batch 1 und 64, Median 7 Wdh., ganzes Netz), gewählte Nichtlinearitäten, S3−A2, A2−A, S2−S1, S3−S2.
- **Negativkontrolle:** S1 und Ks auf permutierten Trainingslabels (je Arm eigene Permutation), über Arme und Seeds gepoolt Mittel in (0,05; 0,15), sonst alles HU.
- **Erwartung vorab (Rauchtest nur Pipeline, keine Befunde):** Nach I-042 ist H1 unsicher (feste/trainierte Mischung verlor 6 pp bei einer Schicht); Tiefe könnte helfen, weil ReLU/LayerNorm zwischen Hadamard-Stufen Nichtlinearität nachlegt. H3/H4 offen; im CNN trägt die Faltung die Merkmale, daher ist Gleichstand eher plausibel als auf Rohpixeln.
- **Laufzeit (gemessen, 4 Prozesse parallel, 1 Thread je Prozess; 1 Epoche je Arm: A 49 s, A2 140 s, S1 6 s, S2 14 s, S3 16 s, Kd 51 s, Ks 44 s, Kcd 41 s, Kcs 48 s):** Mess-Läufe ≈ 8.200 + 440 (NK) Kernsekunden, Tuning ≈ 5.200, Auswahl ≈ 500, also ≈ 14.300 Kernsekunden / 4 ≈ **1,0–1,3 h** (Standard); Fallback ≈ 0,8 h.
- **Start:** `cd INSTITUT; INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python3 direktor.py lauf I-044` (Wiederaufnahme je (Teil, Arm, Seed) in `ergebnisse/_zwischen_I-044.json`; Auswahl und Tuning ebenfalls dort).

## 06.10.2026 – I-044 ERGEBNIS (Struktur auf CIFAR-10: Tiefe und CNN, Seeds 2300–2304)
Rohdaten `ergebnisse/I-044__20261006_155444.json`. NK bestanden.
- **H1 H0:** MLP mit 3 Strukturschichten (S3) 48,4 % gegen dicht (A) 54,0 %, also −5,6 pp.
- **H2 H0:** Mehr Strukturschichten helfen nicht; S3 ist 1,5 pp schlechter als S1.
- **H3 NICHT_UNTERLEGEN:** Im CNN ist der **strukturierte Kopf (Ks) 73,9 % gegen den dichten Kopf (Kd) 72,1 %**, also **+1,8 pp**. Kopfparameter ≈ 49 k gegen 4,2 Mio (≈ 85× weniger), dazu 3× schneller bei Batch 1.
- **H4 HU:** strukturierte Kanalmischung 72,6 gegen dicht 73,3 (−0,7 pp), unentschieden.
**Deutung:** Die Struktur ersetzt rohe Pixel-Schichten auf CIFAR nicht; sie ersetzt aber die **große dichte Schicht hinter gelernten Merkmalen** (CNN-Kopf) mit 85× weniger Parametern und leichtem Gewinn. Muster mit I-042: Struktur trägt dort, wo die Eingabe schon gute Merkmale hat. Für Sprachmodelle (FFN hinter Attention) ist das der relevante Fall.

## 07.10.2026 — I-045 „Strukturschicht im kleinen Sprachmodell (Container)“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Modul `abteilungen/struktur_sprache.py`. Vortest (Bausteine inkl. Kausalitätsprüfung und Parameterzählung, Wiederaufnahme, jeder Urteilszweig erzwungen) bestanden. Rauchtest nur auf dem Tuning-Seed 2499 (kleine Daten, 20 Schritte, ganze Pipeline bis Urteil; dabei nur Pipeline geprüft, keine Befunde gelesen). **Kein Messseed gerechnet. Volllauf wartet auf Maltes Freigabe.**

- **Frage:** Ersetzt eine Fastfood-Strukturschicht (trainierte Diagonalen, O(N)) die dichten FFN-Matrizen eines kleinen Decoder-Transformers, also die Schicht „hinter gelernten Merkmalen“ (I-044: CNN-Kopf +1,8 pp mit 85× weniger Parametern)? Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil.
- **Daten:** Im Repo liegt kein deutscher Text (gesucht: `UEBERARBEITUNG_2026-09-23/A`, Korpus laut `DATEN_EXTERN.md` nur im Archivordner auf Maltes PC, 2,9 GB). Verwendet: UD_German-GSD (Universal Dependencies, CC BY-SA 4.0; Sätze der Zeilen `# text =`, Download ≈ 22 MB von raw.githubusercontent.com nach `INSTITUT/daten/de_gsd_{train,dev,test}.conllu`, gitignored). **Fester Split der Treebank:** train 1,61 Mio Bytes / dev 74 k (nur Tuning) / test 99 k (nur am Ende). Byte-Ebene (UTF-8, Vokabular 256), Sätze mit `\n` getrennt. Klein (rund 1,7 MB Text): Verlust ist damit Verlust auf **Nachrichten-/Rezensionssätzen**, kein Allgemeintext. Unigramm-Entropie des Tests: 4,74 bpc.
- **Modell:** Pre-LN-Decoder, 4 Lagen, d = 256, 4 Köpfe, Kontext 128, gelernte Positionen, gebundene Ausgabematrix.
- **Arme (nur FFN verschieden, alle mit Bias):** **D** dicht 256→1024→256, GELU · **S** Fastfood 256→1024 (4 Blöcke) und 1024→256 (1 Block, 256 von 1024 Ausgängen), je H D2 H D1, trainierte Diagonalen, GELU, 4.096 Gewichte je Lage · **Sb** wie S mit Breite 4096 (16 Blöcke), 16.384 Gewichte je Lage · **L** niedriger Rang r = 2 je Matrix (5.120 Gewichte je Lage, also 25 % **mehr** als S, großzügig zu L) · **Sz** Nebenarm: S mit z² (nur beschreibend, nicht in Holm).
- **Training:** Adam, Batch 8 × 128 Tokens, 5 % Aufwärmen, Kosinus, Gradientenbegrenzung 1,0, **Profil „standard“ = 1000 Schritte (≈ 1 Mio Tokens), NK 300 Schritte; Fallback (nur Zeitnot, `I045_PROFIL=fallback`): 600 / 200** (Kennung in der Zwischendatei, kein Mischen). Lernrate je Arm auf Tuning-Seed 2499, Validierung = erste 64 kB dev (`gittersuche_stabil`, Gitter 5e-4/1,5e-3/4,5e-3, Faktor 3, beidseitig verlängerbar, Score 1 − bpc/8). Seeds 2400–2404. Batch klein, weil Sb bei Batch ≥ 16 aus dem Cache fällt (Messung: Batch 32 → 8 s/Schritt, Batch 8 → 0,86 s).
- **Hypothesen (gepaarter t-Test n = 5, einseitig, Holm über H1–H3; Wilcoxon beschreibend):** **H1** Sb ≤ D + 0,02 bpc UND weniger FFN-Parameter als D: NICHT_UNTERLEGEN / H0 / HU · **H2** S < L (kleinerer bpc): S_BESSER / H0 (L sicher besser) / HU · **H3** Sb schneller als D (Inferenzzeit/Token, 1 Thread, je Seed im Arbeiter gemessen, gepaart über ln-Verhältnis): SCHNELLER / H0 (sicher langsamer) / HU. Kollaps (Seed > Median + 0,2 bpc in einem beteiligten Arm) → HU.
- **Negativkontrolle:** D und Sb mit permutierten Trainingsbytes (Seeds 2400, 2401), Test auf echtem Test; bestanden, wenn mittlerer bpc ≥ 0,9 × Unigramm-Entropie; sonst alles HU.
- **Messung beschreibend:** bpc je Arm, FFN-/Gesamtparameter, Zeit/Token (Seed-gepaart und saubere Einzelmessung), Trainingszeit, Lernraten, Sb−D, S−D, Sz−S.
- **Erwartung vorab (keine Befunde):** H1 unsicher: FFN speichert Wissen, dichte Matrizen haben 30–130× mehr Parameter; mit nur 1 Mio Tokens ist das Modell datenarm, Struktur könnte dadurch weniger verlieren als bei langem Training. H2 plausibel (I-042: Struktur schlägt niedrigen Rang). **H3 vermutlich H0:** im Rauchtest war Fastfood bei d = 256 auf der CPU nicht schneller (Inferenz je Token, Einzelprozess: S 1,6× und Sb ≈ 6× langsamer als D, L 2× schneller; Speicherbandbreite statt Rechenaufwand). Zeitgewinn erst bei großem d erwartbar; die Hypothese bleibt trotzdem angemeldet, weil sie ehrlich zu prüfen ist.
- **Laufzeit (gemessen, 1 Thread, Schritt 8×128): D 0,22 s, S 0,23 s, Sb 0,86 s, L 0,12 s, Sz ≈ 0,22 s; alle Arme zusammen 1,65 s je Schritt.** Mess-Läufe 5 Seeds × 1000 Schritte ≈ 8.300, Tuning (≈ 4 Raten je Arm) ≈ 6.600, NK ≈ 700, Auswertung/Zeit/Daten ≈ 300 Kernsekunden, ≈ 16.000 / 4 = **≈ 1,1 h**, mit Parallel-Aufschlag **1,2–1,5 h**; Fallback ≈ 0,8 h.
- **Start:** `cd INSTITUT; INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python3 direktor.py lauf I-045` (Wiederaufnahme je (Teil, Arm, Seed) in `ergebnisse/_zwischen_I-045.json`; Tuning ebenfalls dort; Zwischenstände committen).

## 07.10.2026 — I-042-r und I-044-r: Replikationen mit mehr Seeds: VORREGISTRIERUNG (vor jeder Zahl der Volläufe)

Anlass: Die Befunde aus I-042 und I-044 beruhen auf n = 5. Beide Replikationen sind **Profile der bestehenden Module** (`struktur_gross.lauf_r`, `struktur_tief.lauf_r`, Agenda-Kennungen `I-042-r`, `I-044-r`, Status „offen“), keine Kopien. Vortest (zusätzlich `_vortest_r`: Seeds frisch, Tuning stimmt mit dem Original überein, jeder Urteilszweig erzwungen, gemeinsames Holm, gepoolte Auswertung) bestanden. Rauchtest nur auf den Tuning-Seeds 2299 bzw. 2399 (kleine Daten, 1 Epoche, 1 Prozess, `nice -n 19`). **Kein Messseed gerechnet. Volläufe warten auf Maltes Zustimmung.** Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil.

**I-042-r**
- **Übernommen (nur tragende Vergleiche, N = 16384):** Fashion32 **H1** (B oder E ≥ A − 1 pp UND ≥ 100× weniger Schichtparameter) und **H3** (E − K einseitig, K mit mindestens E's Budget); CIFAR-10 **H1**. Wortlaut, Kriterien, Urteilsvokabular, Kollaps (< Median − 5 pp), 1-pp-Versatz, gepaarter einseitiger t-Test (Wilcoxon beschreibend) **unverändert aus I-042**. H2 und H4 entfallen.
- **Arme:** A, B, E; K nur auf Fashion (H3). **Seeds 2210–2224 (15 neue)**, frisch gegen alle früheren Seeds und Tuning-Seed 2299. 5 Epochen, Batch 256, Kosinus, Daten wie I-042.
- **Tuning wird ÜBERNOMMEN, keine neue Suche** (vorab festgeschrieben; Werte aus `_zwischen_I-042.json`, Tuning-Seed 2299, im Code fest): CIFAR N=16384 A 1e-4, B 3e-4, E 3e-4; Fashion N=16384 A 1e-4, B 1e-3, E 1e-3, K 1e-3; NK bei N=1024: CIFAR A 1e-3, B 1e-3; Fashion A 1e-3, B 1e-2.
- **Holm gemeinsam über die 5 übernommenen Tests** (Fashion H1B, H1E, H3; CIFAR H1B, H1E), α = 0,05. (Im Original lief Holm je Datensatz über 5 Tests inkl. H2; die gemeinsame Familie ist strenger.) **Negativkontrolle** wie im Original (A, B permutiert, N = 1024, je Datensatz gepoolt Mittel in (0,05; 0,15), sonst alles HU).
- **Gepoolt (Original 2200–2204 + Replikation, n = 20), nur beschreibend:** Mittel und 90-%-KI der Differenzen B−A, E−A (E−K auf Fashion), ohne p-Werte und ohne Urteil; das Urteil kommt ausschließlich aus den 15 Replikationsseeds.
- **Laufzeit (aus I-042-Messung und Armverhältnissen, 4 Prozesse):** je Seed ≈ 1.065 s (CIFAR A,B,E bei 16384) + 575 s (Fashion A,B,E,K) + NK ≈ 85 s ≈ 1.725 Kernsekunden; × 15 / 4 ≈ **1,8 h**. **Fallback nur bei Zeitnot, vorab festgelegt:** `I042R_PROFIL=zehn` (Seeds 2210–2219, ≈ 1,2 h). Kennung steht in der Zwischendatei (kein Mischen).
- **Start:** `cd INSTITUT; INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python3 direktor.py lauf I-042-r` (Wiederaufnahme je (Datensatz, N, Seed) in `ergebnisse/_zwischen_I-042-r.json`).

**I-044-r**
- **Übernommen (nur Teil 2, CIFAR-10-CNN):** **H3** (Ks ≥ Kd − 1 pp UND ≥ 10× weniger Kopfparameter) und **H4** (Kcs ≥ Kcd − 1 pp), Kriterien und Vokabular **unverändert aus I-044**. Teil 1 (H1, H2) entfällt.
- **Arme Kd, Ks, Kcd, Kcs; Seeds 2310–2324 (15 neue)**, 4 Epochen (Profil „standard“ von I-044), Batch 256.
- **Tuning und Auswahl ÜBERNOMMEN, keine neue Suche, keine neue Auswahl:** Lernrate 3e-3 für alle vier Arme; Nichtlinearität von Ks = z² (aus I-044, im Code fest).
- **Holm über H3 und H4** (wie im Original die Teil-2-Familie). **Negativkontrolle** nur mit Ks (S1 gehört zu Teil 1), Ks auf permutierten Labels, 2 Epochen, über Seeds gepoolt Mittel in (0,05; 0,15), sonst alles HU. Das ist die einzige Abweichung vom Original (Wegfall von S1).
- **Gepoolt (2300–2304 + Replikation, n = 20), nur beschreibend:** Ks−Kd, Kcs−Kcd mit Mittel und 90-%-KI, ohne p und Urteil.
- **Laufzeit (aus I-044-Messung, 4 Prozesse):** je Seed Kd 168 + Ks 118 + Kcd 109 + Kcs 120 + NK 60 ≈ 575 s; × 15 / 4 ≈ **0,6 h**. Fallback nur bei Zeitnot: `I044R_PROFIL=zehn` (Seeds 2310–2319).
- **Start:** `cd INSTITUT; INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python3 direktor.py lauf I-044-r` (Wiederaufnahme je (Teil, Arm, Seed) in `ergebnisse/_zwischen_I-044-r.json`).

## 07.10.2026 – I-045 ERGEBNIS (Strukturschicht im kleinen Sprachmodell, Seeds 2400–2404)
Rohdaten `ergebnisse/I-045__20261007_070706.json`. NK bestanden.
- **H1 H0:** Sb (Fastfood-FFN, 4× breit, GELU) 3,597 gegen dicht D 3,516 bpc, also +0,081 bpc schlechter.
- **H2 H0:** Niedriger Rang L (3,558) ist besser als S (3,597).
- **H3 H0:** Sb ist bei d = 256 auf der CPU langsamer (Zeitverhältnis D/Sb 0,17).
- **Auffällig, nur beschreibend (Nebenarm, nicht konfirmatorisch):** **Sz = Fastfood-FFN mit z² statt GELU: 3,410 bpc, also 0,106 bpc besser als dicht D**, dazu etwas schneller (1,2×). Das ist ein unerwarteter Hinweis. Mögliche Erklärung: Das Quadrat als Aktivierung wirkt allgemein (vgl. Primer/„squared ReLU“), nicht die Struktur. Nötige Kontrolle: dichte FFN mit z² (D_z²). Folgelauf I-045-v2 vorregistrieren, bevor das als Befund gilt.

## 07.10.2026 — I-045-v2 „Sz-Bestätigung: Struktur- oder Aktivierungseffekt?“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Anlass: Nebenbefund aus I-045 (nicht konfirmatorisch): Sz (Fastfood-FFN mit z²) 3,410 bpc gegen dicht D (GELU) 3,516 bpc. Dieser Lauf ist ein **Profil/eine Erweiterung von `abteilungen/struktur_sprache.py`** (`lauf_v2`, Agenda-Kennung `I-045-v2`, Status „offen“), keine Kopie: gleiches Modell, gleiche Daten (UD_German-GSD, Byte-Ebene), gleiches Training (1000 Schritte, Batch 8 × 128, Adam, Kosinus), gleiche Bausteine. Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil. Vortest (alle Arme: Form, Kausalität, Parameterzählung, Aktivierungen, Trainierbarkeit, Divergenz-Pfad, jeder Urteilszweig erzwungen, Wiederaufnahme) bestanden. Rauchtest nur Tuning-Seed 2498 (kleine Daten, 20 Schritte, 1 Prozess, `nice -n 19`; nur Pipeline geprüft). **Kein Messseed gerechnet. Volllauf wartet auf Maltes Zustimmung.**

- **Arme (alle FFN-Breite 1024, nur FFN verschieden):** **D_gelu** dicht, GELU (= D aus I-045) · **D_z2** dicht, z² · **Sz** Fastfood, z² (= Sz aus I-045) · **S_gelu** Fastfood, GELU (= S aus I-045) · **L_z2** niedriger Rang 2, z² · **D_relu2** dicht, squared ReLU relu(z)² (Primer-Referenz).
- **Seeds 2410–2419 (10, frisch), Tuning-Seed 2498 (neu).** Lernrate je Arm per `gittersuche_stabil` (Gitter 5e-4/1,5e-3/4,5e-3, Faktor 3, beidseitig verlängerbar, Score 1 − bpc/8, Kollaps-Score 0,01), Validierung = erste 64 kB dev. Instabil (nicht endlicher Verlust) zählt dort als Kollaps. Kein Tuning auf Mess-Seeds.
- **Hypothesen (gepaarter t-Test n = 10 über bpc, Holm über H1–H3, α = 0,05; Wilcoxon beschreibend):**
  - **H1** Sz < D_gelu (einseitig): SZ_BESSER / H0 (D_gelu sicher besser) / HU.
  - **H2** Sz gegen D_z2, trennt Struktur- von Aktivierungseffekt: **TOST ±0,02 bpc** (p_TOST = Maximum der zwei einseitigen Tests) **und zweiseitiger** t-Test. In Holm geht p_H2 = min(1, 2·min(p_TOST, p_zweiseitig)) (Bonferroni innerhalb H2). AEQUIVALENT (p_H2 Holm < α und p_TOST ≤ p_zweiseitig; kein Struktureffekt jenseits ±0,02 bpc) / UNTERSCHIED (p_H2 Holm < α, sonst; Richtung im Text) / HU.
  - **H3** D_z2 < D_gelu (einseitig, Aktivierungseffekt): AKTIVIERUNG / H0 (D_gelu sicher besser) / HU.
  - Deutung (nur Lesehilfe, kein Urteil): H1 und H3 positiv und H2 AEQUIVALENT → Aktivierungseffekt, nicht Struktur. H1 positiv, H3 nicht, H2 UNTERSCHIED (Sz besser) → Struktur+z² wirkt zusammen. Etc. Beschreibend bleibt: Das gilt nur für diesen Aufbau (kleines Byte-Modell, 1000 Schritte, Gesamt-Verlust auf Satzdaten).
- **Divergenz (vorab):** Seed divergiert, wenn der Trainingsverlust nicht endlich wird (bpc := 8, `instabil`) **oder** der End-Test-bpc ≥ Unigramm-Entropie des Tests. Divergierte Seeds bleiben in allen Zahlen (kein Verwerfen); jede Hypothese mit einem Arm, der in mindestens einem Seed divergiert oder kollabiert (Median + 0,2 bpc), ist **HU**. Divergenzrate je Arm und bpc ohne divergierte Seeds werden beschreibend berichtet.
- **Negativkontrolle wie I-045:** D_gelu und Sz mit permutierten Trainingsbytes (Seeds 2410, 2411, 300 Schritte); bestanden, wenn mittlerer bpc ≥ 0,9 × Unigramm-Entropie, sonst alles HU.
- **Beschreibend (ohne Urteil):** Sz vs L_z2, Sz vs D_relu2, D_z2 vs D_relu2, S_gelu vs Sz, bpc je Arm, FFN-/Gesamtparameter, Trainingszeit, Inferenzzeit je Token (Einzelprozess, 1 Thread), Divergenzrate, Lernraten.
- **Erwartung vorab (keine Befunde):** Aktivierungseffekt plausibel (Primer: squared ReLU), also H3 und H1 eher positiv, H2 eher AEQUIVALENT; z² ist unbeschränkt und kann bei hoher Lernrate divergieren (daher Divergenzregel und Tuning mit Stabilitätsabstand).
- **Laufzeit (Messwerte I-045, 1 Thread, Schritt 8×128): D-Arme 0,22 s, Fastfood 0,23 s, L 0,12 s; sechs Arme zusammen ≈ 1,2 s je Schritt.** Mess-Läufe 10 Seeds × 1000 × 1,2 ≈ 12.300, Tuning (≈ 4–5 Raten je Arm) ≈ 5.000–6.200, NK ≈ 300, Zeit/Daten/Auswertung ≈ 300 Kernsekunden, ≈ 18.000–19.000 / 4 ≈ **1,3 h**, mit Parallel-Aufschlag (I-045: 1,2–1,5×) **1,6–2,0 h, also ≤ 2,5 h: 10 Seeds bleiben.** Fallback nur bei Zeitnot (vorab): `I045V2_PROFIL=acht` (Seeds 2410–2417, ≈ 1,4–1,7 h); Kennung steht in der Zwischendatei, kein Mischen.
- **Start:** `cd INSTITUT; INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python3 direktor.py lauf I-045-v2` (Wiederaufnahme je (Teil, Arm, Seed) in `ergebnisse/_zwischen_I-045-v2.json`; Tuning ebenfalls dort; Zwischenstände committen).

## 07.10.2026 – I-044-r ERGEBNIS (Replikation CNN-Kopf, 15 neue Seeds 2310–2324)
Rohdaten `ergebnisse/I-044-r__20261007_075727.json`. NK bestanden.
- **H3 repliziert:** strukturierter Kopf Ks 74,33 % gegen dichten Kopf Kd 72,44 %, **+1,89 pp** [1,69; 2,09], n = 15. Das bestätigt I-044 (+1,8 pp, n = 5), mit ≈ 85× weniger Kopfparametern.
- **H4 jetzt NICHT_UNTERLEGEN:** strukturierte Kanalmischung −0,63 pp [−0,85; −0,41] gegen dicht. Das liegt innerhalb der 1-pp-Grenze, ist aber ein kleiner Verlust.

## 07.10.2026 – I-042-r ERGEBNIS (Replikation Strukturschicht in groß, 15 neue Seeds 2210–2224)
Rohdaten `ergebnisse/I-042-r__20261007_095606.json`. NK bestanden. **Alle Befunde repliziert:**
- Fashion H1: feste Struktur B 89,16 % / E 89,18 % gegen dicht A 88,93 % (16,8 Mio Parameter), also **+0,23 / +0,26 pp, nicht unterlegen** (n = 15).
- Fashion H3: E gegen niedrigen Rang K, **+22,8 pp**.
- CIFAR H1: −6,3 pp (H0, wie im Original).

## 07.10.2026 – I-045-v2 ERGEBNIS (Struktur × Quadrat im Sprachmodell, 10 Seeds 2410–2419)
Rohdaten `ergebnisse/I-045-v2__20261007_112736.json`. NK bestanden, keine Divergenz.
| Arm | Test-bpc |
|---|---|
| D_gelu (dicht, Standard) | 3,520 |
| D_relu2 (squared ReLU, Primer) | 3,485 |
| D_z2 (dicht + z²) | 3,478 |
| **Sz (Fastfood-Struktur + z²)** | **3,403** |
| L_z2 (niedriger Rang + z²) | 3,563 |
| S_gelu (Struktur + GELU) | 3,599 |
- **H1 SZ_BESSER:** Sz besser als D_gelu um **0,118 bpc** (Holm-p ≈ 10⁻⁴).
- **H3 AKTIVIERUNG:** z² hilft schon dicht (D_z2 besser als D_gelu um 0,043 bpc); das ist der bekannte Primer-Effekt.
- **H2 UNTERSCHIED:** **Sz ist besser als D_z2 um 0,075 bpc** [0,043; 0,107]. Die Struktur trägt also **zusätzlich** zum Quadrat bei.
**Deutung:** Es gibt eine **Wechselwirkung Struktur × Quadrat**. Mit GELU schadet die Struktur (S_gelu schlechter als D_gelu um 0,08 bpc), mit z² nützt sie (Sz besser als D_z2 um 0,075 bpc), bei viel weniger FFN-Parametern. Die Kombination „unitäre/Hadamard-Mischung → Born-Quadrat“ ist genau die QIRE-Born-Auslese. **Das ist der erste Befund, in dem die quanten-inspirierte Kombination mehr bringt als ihre Teile.** Grenzen: kleines Modell (4 Lagen, d = 256), ein Datensatz, Byte-Ebene. Replikation in größerem Modell (T-007/PC, MPI) und eine Literaturprüfung („structured FFN squared activation“) sind nötig.
## 07.10.2026 — I-044-v2 „Strukturkopf gegen faire Köpfe“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)
Anlass (`recherche/2026-10-07_durchsicht_kernaussage.md`): In I-044-r schlug Ks (74,33 %) den dichten Kopf Kd (72,44 %). Kd war aber unregularisiert, und schon ein linearer Kopf hinter einer 1×1-Conv (Kcd) erreichte 73,70 %. Die Idee selbst ist bekannt (Deep Fried Convnets 2015). Modul `abteilungen/struktur_kopf_fair.py`, Wirkung klassisch (I-038).
- **Arme:** Ks (Fastfood 1024→4096 + z², wie I-044) · Kd (wie I-044, Brücke) · **Klin** (kein breiter Kopf, LayerNorm + linear, ≈ 10 k) · **Kreg** (Kd + Dropout 0,5 + AdamW-WD 5e-4) · **Kklein** (dicht 1024→48→10, ≈ 49,7 k = Kopfbudget von Ks). CNN-Rumpf identisch, gleicher Startzustand je Seed (im Vortest geprüft).
- **Hypothesen (Holm über H1a, H1b, H1c, H2; gepaarter einseitiger t, n = 15):** H1a/b/c Ks ≥ Klin/Kreg/Kklein − 0,5 pp (NICHT_UNTERLEGEN | H0 | HU); **H2 Ks − Klin > 0** (STRUKTUR_HILFT | H0 | HU). NK: Ks mit permutierten Labels, Band (0,05; 0,15). Kollaps → HU. Beschreibend: Ks − Kd, alle Arme gegen Klin, Kopfparameter.
- **Seeds 2330–2344 (15, frisch), Tuning 2399.** Raten Ks/Kd aus I-044 übernommen (3e-3); Klin/Kreg/Kklein neu mit demselben Verfahren (gittersuche_stabil, Gitter 1e-3/3e-3/1e-2, Faktor 3). 4 Epochen, Batch 256, Kosinus.
- **Ehrliche Erwartung vorab:** H1a/H1c eher NICHT_UNTERLEGEN, H2 klein oder HU. Der Vorsprung gegen faire Köpfe liegt eher bei 0–1 pp als bei 1,9 pp.
- Vortest bestanden (jeder Urteilszweig erzwungen). Rauchtest nur auf Tuning-Seed 2399 (kleine Daten, 1 Epoche), verworfen. **Freigabe Malte 07.10.**
- **Start:** `cd INSTITUT; INSTITUT_PROZESSE=4 OMP_NUM_THREADS=1 python3 direktor.py lauf I-044-v2` (Wiederaufnahme in `ergebnisse/_zwischen_I-044-v2.json`).

## 07.10.2026 – I-044-v2 ERGEBNIS (Strukturkopf gegen faire Köpfe, Seeds 2330–2344)
Rohdaten `ergebnisse/I-044-v2__20261007_112259.json`. NK bestanden (0,099). Raten: Ks/Kd/Klin/Kreg 3e-3, Kklein 3e-2 (keine am Gitterrand).
| Arm | Genauigkeit | Kopfparameter |
|---|---|---|
| Ks Fastfood + z² | **74,27 %** | 49 k |
| Klin linear | 73,44 % | 10 k |
| Kklein dicht 1024→48→10 | 72,60 % | 50 k |
| Kd dicht 1024→4096 | 72,26 % | 4,2 Mio |
| Kreg Kd + Dropout + WD | 71,55 % | 4,2 Mio |
- **H1a–c NICHT_UNTERLEGEN, H2 STRUKTUR_HILFT:** Ks schlägt alle fairen Köpfe: Klin **+0,83 pp** [0,60; 1,06], Kklein +1,66, Kreg +2,72 (n = 15, Holm p < 10⁻⁵).
- **Deutung:** Der ehrliche Vorsprung ist **+0,8 pp gegen den linearen Kopf**, nicht +1,9 pp. Jede dichte versteckte Schicht ist bei 4 Epochen *schlechter* als gar keine (Kd −1,2, Kklein −0,8 gegen Klin), und Regularisierung verschlechtert weiter. Der Engpass ist also Untertraining, nicht Überanpassung. Nur die Fastfood-Schicht verbessert den linearen Kopf.
- **Vorbehalt:** nur 4 Epochen. Ob der Vorsprung bei längerem Training hält, ist offen (Folgefrage: Epochenreihe 4/16/32 für Ks, Klin, Kklein).
- **Literatur** (`recherche/2026-10-07_volltext_arxiv.md`): Deep Fried Convnets verglichen nur gegen den vollen dichten Kopf. Der Vergleich gegen linearen und budgetgleichen Kopf ist dort nicht gemacht.

## 07.10.2026 — I-044-v3 „Epochenreihe Strukturkopf“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)
Anlass: I-044-v2 (Ks − Klin +0,83 pp) lief nur 4 Epochen. Die Literatur (`recherche/2026-10-07_volltext_2.md`, Teil A: Qiu 2024/2025, Ba 2022) lässt erwarten, dass der Abstand mit längerem Training schrumpft. Hält er, ist das ein Kapazitätseffekt (Grad-2-Merkmale), kein reiner Trainingsvorteil. Profil `lauf_v3` in `abteilungen/struktur_kopf_fair.py`.
- **Arme:** Ks, Klin, Kklein (wie I-044-v2). **Epochen 4, 12, 24.** Lernraten fest aus I-044-v2 (Ks/Klin 3e-3, Kklein 3e-2). **Vorbehalt:** keine neue Ratensuche je Epochenzahl; der Kosinus-Abfall skaliert mit.
- **Hypothesen (Holm über H1, H2; gepaarter einseitiger t, n = 8):** H1 Ks − Klin > 0 bei 24 Epochen; H2 Ks − Kklein > 0 bei 24 Epochen (STRUKTUR_HAELT | H0 | HU). H3 (nicht in Holm, zweiseitig): Trend (Ks − Klin)₂₄ − (Ks − Klin)₄ (SCHRUMPFT | WAECHST | HU). NK: Ks permutiert, 4 Epochen, Band (0,05; 0,15).
- **Seeds 2350–2357 (8, frisch).** Erwartung vorab: H3 SCHRUMPFT, H1 offen.
- Vortest bestanden, Rauchtest nur auf Tuning-Seed 2399 (kleine Daten). **Freigabe Malte 07.10.**

## 07.10.2026 — I-046 „Pareto-Front Genauigkeit × Information pro Schuss“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)
Anlass: I-040-v2 H4 (feste Mischung: Genauigkeit gegen Information pro Schuss) und `recherche/2026-10-07_volltext_2.md` Teil B. Sbaiz u. a. 2021 trainieren nur auf ein Ziel, Hu u. a. 2023 trainieren die Schaltung nicht. Eine Pareto-Front mit λ-Reihe wurde nicht gefunden (Urteil: neue Verbindung). Modul `abteilungen/pareto_schuss.py`, Quantenstufe Q2, Wirkung klassisch erklärbar.
- **Arme:** id, haar (fest) · L0, L25, L50, L75, L90, L100: gelernte Orthogonale U = exp(A − Aᵀ), Start Identität, Verlust (1 − λ)·CE(Kopf) − λ·I_C/log₂10, 400 Adam-Schritte Vollbatch. Lernrate je λ auf Tuning-Seed 2479 (gittersuche_stabil, Kriterium (1 − λ)·acc + λ·I_C/log₂10 auf Validierung).
- **Messung:** acc_inf mit dem I-038-Kopf (L2 3e-3, L-BFGS 500), I_C aus Test-Klassenmitteln (wie I-040-v2), beschreibend acc bei S = 30/100.
- **Hypothesen (Holm über H1, H2a, H2b; exakter Wilcoxon einseitig, 10 Seeds):** H1 I_C(L100) > I_C(L0) UND acc(L0) > acc(L100) (ZIELKONFLIKT_TRAINIERBAR) · H2a I_C(L100) > I_C(id) (INFO_UEBER_FEST) · H2b acc(L0) > acc(haar) (GENAUIGKEIT_UEBER_FEST). Je Ja | H0 | HU. Beschreibend: Front, Anteil Seeds, in denen ein gelernter Arm BEIDE festen dominiert.
- **Kontrollen:** PK acc(id) ≥ 0,85 (sonst H2b HU). NK: L50 mit permutierten Labels in Training, Kopf und I_C-Messung: I_C < 0,03 Bit und acc ≤ 0,15 (sonst alles HU). Die NK war in der ersten Fassung falsch gebaut: I_C wurde mit echten Testlabels gemessen und ist dann auch für eine nutzlose U > 0. Korrigiert vor jeder Messzahl.
- **Seeds 2460–2469, Tuning 2479.**
- **Offenlegung Rauchtest (nur Tuning-Seed 2479, 1.500 Bilder):** Alle gelernten Arme lagen bei 92–94 % mit I_C 0,21–0,62 Bit, L100 sogar am genauesten. Ein Zielkonflikt zwischen den gelernten Armen war dort nicht zu sehen, alle λ > 0 dominierten beide festen. Daher die ehrliche Erwartung: **H1 eher H0 oder HU, H2a/H2b eher ja.** Der mögliche Befund wäre dann „der Zielkonflikt der festen Mischungen ist durch Lernen auflösbar“. Kriterien bleiben unverändert.
- **Freigabe Malte 07.10.** Start nach I-044-v3.

## 07.10.2026 – I-044-v3 ERGEBNIS (Epochenreihe Strukturkopf, Seeds 2350–2357)
Rohdaten `ergebnisse/I-044-v3__20261007_153149.json`. NK bestanden (0,102).
| Epochen | Ks | Klin | Kklein | Ks − Klin |
|---|---|---|---|---|
| 4 | 74,29 | 73,92 | 72,64 | +0,37 |
| 12 | 74,74 | **75,52** | **75,52** | −0,77 |
| 24 | 74,01 | 74,52 | 74,21 | −0,51 |
- **H1 H0:** Bei 24 Epochen ist der Strukturkopf dem linearen Kopf **unterlegen** (−0,51 pp [−0,78; −0,23]). **H2 HU** (−0,20 pp gegen Kklein). **H3 SCHRUMPFT** (−0,87 pp, p = 0,0003).
- **Deutung:** Der Vorsprung aus I-044/I-044-r/I-044-v2 ist ein **Effekt des knappen Trainingsbudgets**, kein Kapazitätseffekt. Mit genug Training holen lineare und kleine dichte Köpfe auf und überholen. Die Vorhersage aus der Literatur (`recherche/2026-10-07_volltext_2.md`, Teil A) hat sich bestätigt.
- **Folge für die Kernaussage:** „Strukturkopf schlägt dichten Kopf“ nur noch als „bei sehr knappem Trainingsbudget (4 Epochen) besser, sonst gleichwertig bis leicht schlechter, mit 85× weniger Parametern als der große dichte Kopf“. Ehrlich ist: **gleich gut wie ein linearer Kopf**. Die Parameterersparnis gilt nur gegen den unnötig großen dichten Kopf.
- Vorbehalt: Die Raten wurden aus I-044-v2 übernommen und nicht je Epochenzahl neu gesucht. Die Abnahme aller Arme von 12 auf 24 Epochen deutet auf beginnende Überanpassung (ohne Augmentierung).

## 07.10.2026 – I-046 ERGEBNIS (Pareto-Front Genauigkeit × Information pro Schuss, Seeds 2460–2469)
Rohdaten `ergebnisse/I-046__20261007_155333.json`. NK bestanden (I_C 0,002 Bit, acc 0,104), PK bestanden (id 90,11 %). Raten am Gitter innen.
| Arm | acc_inf % | I_C Bit | dominiert id UND haar (Anteil Seeds) |
|---|---|---|---|
| id (fest) | 90,11 | 0,361 | — |
| haar (fest) | 93,80 | 0,161 | — |
| L0 | **96,28** | 0,202 | 0,0 |
| L25 | 95,19 | 0,568 | 1,0 |
| L50 | 94,94 | 0,486 | 0,7 |
| L75 | 95,06 | 0,560 | 0,9 |
| L90 | 95,34 | 0,588 | 1,0 |
| L100 | 95,10 | **0,614** | 1,0 |
- **H1 ZIELKONFLIKT_TRAINIERBAR:** L100 gegen L0: +0,41 Bit, −1,18 pp (p_Holm 0,003). **H2a INFO_UEBER_FEST:** L100 +0,25 Bit über id. **H2b GENAUIGKEIT_UEBER_FEST:** L0 +2,48 pp über haar (alle 10/10 Seeds, p_Holm 0,003).
- **Deutung:** Der Zielkonflikt existiert, ist aber **flach**. Schon λ = 0,25 holt 92 % der maximalen Information (0,568 von 0,614 Bit) für nur −1,1 pp Genauigkeit. Alle gelernten Arme mit λ ≥ 0,25 schlagen **beide** festen Mischungen gleichzeitig: genauer als Haar UND informativer pro Schuss als die Identität. Der in I-040-v2 gemessene Zielkonflikt fester Mischungen ist also **kein Naturgesetz, sondern eine Folge der festen Wahl**.
- **Ehrliche Einordnung:** Die gelernte U hat 32.640 freie Parameter (Haar/id: 0). Ein Teil des Vorteils ist schlicht „mehr Parameter“. Auf welchen Anteil die Information pro Schuss bei gleichem Budget (z. B. Fastfood mit trainierten Diagonalen) kommt, ist offen. Die Rauchtest-Beobachtung vor dem Lauf (kein Konflikt zwischen den gelernten Armen) hat sich teilweise bestätigt: Die Front ist flach, aber messbar.
- **Neuheit** (`recherche/2026-10-07_volltext_2.md`, B): Eine λ-Front gegen feste Arme wurde in der Literatur nicht gefunden. Nächste Verwandte sind Sbaiz 2021 (nur Einzelschuss-Ziel) und Hu 2023 (Schaltung nicht trainiert). **Kandidat für den eigenen Befund der Arbeit.** Folgefragen: (1) budgetgleiche Front mit Fastfood-Diagonalen (512 Parameter); (2) Fashion; (3) Schussgenauigkeit S = 30/100 als Hauptgröße.
## 07.10.2026 — T-ternaer ausgewertet (Opus)

Gerechnet in der Cloud (4 Kerne), Seeds 310–319. Vorbedingungen V-1/V-2 H1.
- **T-1 H0, T-2 H0:** Clifford-Zelle (cliff0) 4,4 pp, mit 4 Magiewinkeln (cliff4) 2,6 pp unter der ternären 256x256-Schicht (ternaer_quad). Erwartung war genau das.
- **Ternärisierung ist praktisch kostenlos:** ternaer_quad − dicht_quad = +0,07 pp. BitNet-Gewichte verlieren hier nichts gegen Gleitkomma.
- **Die Quadrierung trägt:** ternaer_quad − ternaer = +6,2 pp. Gleiche Richtung wie die Born-Frage P4 in Q-020.
- **Pareto (eigentlicher Befund):** cliff0 (64 Bit Mitte) schlägt ternaer8_quad (3.278 Bit) um +6,5 pp und ternaer ohne Quadrat (103.904 Bit) um +1,8 pp. Im Bereich *sehr kleiner Speicher* ist die quantenabgeleitete Zelle die beste gemessene Option; bei viel Speicher gewinnt die ternäre Matrix.
- Die volle Zelle liegt 1,7 pp unter dicht_quad: die 32 Winkel begrenzen die Genauigkeit, nicht die Quantisierung.
Nächste Frage (freigeschaltet): T-ternaer-butterfly — ternäre Einträge in derselben Butterfly-Struktur, um Geometrie von Parameterzahl zu trennen.

## 22.10.2026 — I-045-v3 „Skalierung Struktur × Quadrat im Sprachmodell“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

Anlass: I-045-v2 fand eine Wechselwirkung Struktur × Quadrat (Sz besser als D_z2 um 0,075 bpc, bei viel weniger FFN-Parametern), aber nur bei d = 256 und 1000 Schritten. Offen ist, ob der Vorsprung mit mehr Training und breiterem Modell hält oder schrumpft (vgl. I-044-v3: dort war der Kopfvorsprung ein Effekt des knappen Trainingsbudgets). Dieser Lauf ist ein **Profil/eine Erweiterung von `abteilungen/struktur_sprache.py`** (`lauf_v3`, Agenda-Kennung `I-045-v3`), keine Kopie: gleiche Daten (UD_German-GSD, Byte-Ebene, gleicher Split), gleiche Bausteine, gleiche Messung (Test-bpc). Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil. **Freigabe Malte 22.10.** Gerechnet wird auf dem MPCDF-Cluster Raven. **Kein Messseed gerechnet.**

- **Arme (FFN-Breite 4·d, nur die FFN verschieden):** **Sz** Fastfood + z² · **D_z2** dicht + z² · **D_gelu** dicht, GELU · **D_relu2** dicht, squared ReLU (Primer-Referenz).
- **Faktoren:** Trainingsschritte **T ∈ {1000, 4000, 16000}** (jeder T ist ein eigener Lauf mit eigenem Kosinus-Plan, 5 % Aufwärmen), Modellbreite **d ∈ {256, 512}** (Köpfe d/64, sonst wie v2: 4 Lagen, Kontext 128, Batch 8 × 128, Adam, Gradientenbegrenzung 1,0). Bei d = 256 sind alle Arme identisch zu I-045-v2 (FFN-Breite 1024).
- **Seeds:** **8 frische Mess-Seeds 2600–2607**, **2 eigene NK-Seeds 2608–2609**, **Tuning-Seed 2698** (mit `werkzeuge/seeds_pruefen.py --neu` geprüft, in `seeds.json` eingetragen).
- **Lernrate** je (Arm, d) auf dem Tuning-Seed bei **T = 4000** (`gittersuche_stabil`, Gitter 5e-4/1,5e-3/4,5e-3, Faktor 3, beidseitig verlängerbar, Score 1 − bpc/8, Kollaps-Score 0,01, Validierung = erste 64 kB dev); **diese Rate gilt für alle T. Vorbehalt:** keine Neusuche bei T = 1000 und T = 16000; ob die 4000-Schritt-Rate bei 16000 Schritten optimal ist, bleibt offen (eher zu hoch als zu niedrig). Die Divergenzregel fängt Instabilität ab, aber keine bloße Unteroptimierung.
- **Hypothesen (gepaarter einseitiger t-Test, n = 8, Differenz D_z2 − Sz je Seed in bpc, Holm über H1a, H1b, α = 0,05; Wilcoxon beschreibend):**
  - **H1a** Sz < D_z2 bei T = 16000, d = 256: SZ_BESSER | H0 (D_z2 sicher besser) | HU.
  - **H1b** dasselbe bei d = 512: SZ_BESSER | H0 | HU.
  - **H2** (zweiseitig, **nicht** in Holm, α = 0,05): Trend des Vorsprungs V = D_z2 − Sz von T = 1000 nach T = 16000. Je Seed Δ = Mittel über beide d von [V(16000, d) − V(1000, d)]; gepaarter zweiseitiger t-Test auf Δ. SCHRUMPFT (Δ < 0, p < α) | WAECHST (Δ > 0, p < α) | HU. Beschreibend zusätzlich der Trend je d einzeln.
  - **Beschreibend (ohne Urteil):** alle Arme × T × d (bpc, Differenzen D_z2/D_gelu/D_relu2 gegen Sz), FFN- und Gesamtparameter, Inferenzzeit je Token (Einzelprozess, 1 Thread), Trainingszeit, Divergenzrate, Lernraten.
- **Divergenz (vorab, wie v2, je Zelle Arm × T × d):** Seed divergiert bei nicht endlichem Verlust (bpc := 8, `instabil`) **oder** End-bpc ≥ Unigramm-Entropie; Kollaps = Median + 0,2 bpc. Divergierte Seeds bleiben in allen Zahlen (kein Verwerfen); jede Hypothese mit einer beteiligten Zelle mit Divergenz oder Kollaps ist **HU**.
- **Negativkontrolle wie v2:** D_z2 und Sz mit permutierten Trainingsbytes, d = 256, 1000 Schritte, Seeds 2608 und 2609 (Lernraten der jeweiligen Arme bei d = 256); bestanden, wenn der mittlere Test-bpc ≥ 0,9 × Unigramm-Entropie, sonst alles HU.
- **Ehrliche Erwartung vorab (keine Befunde):** Der Vorsprung **schrumpft** mit mehr Training (H2 eher SCHRUMPFT; Primer-Effekt und Fastfood-Struktur werden vom knappen Budget begünstigt). **Sz bleibt mindestens gleichwertig** zu D_z2 (H1a/H1b eher SZ_BESSER oder HU, nicht H0). Beim breiteren Modell (d = 512) ist der Vorsprung eher kleiner als bei d = 256, weil die Fastfood-Mischung relativ weniger Kapazität hat.
- **Wiederaufnahme (Pflicht):** je Aufgabe (Arm, d, T, Seed) in `ergebnisse/_zwischen_I-045-v3.json` (inklusive Tuning-Aufgaben `lr|…`, jede einzeln); zusätzlich **Checkpoint innerhalb einer Aufgabe alle 2000 Schritte** (Modell, Optimierer, Lernraten-Plan, Schritt, Zufallszustände) in `ergebnisse/_ckpt_I-045-v3/`, nach Ende der Aufgabe gelöscht. Ein Checkpoint wird nur verwendet, wenn Arm, d, Lernrate, Seed und Schrittzahl passen. Vortest: Fortsetzung nach simuliertem Abbruch ergibt exakt denselben bpc wie der ungestörte Lauf. Aufgaben sind so geordnet, dass die langen (d = 512, T = 16000) zuerst starten. Prozesspool über `INSTITUT_PROZESSE` (Vorgabe 72, je 1 Thread).
- **Aufgabenzahl:** 4 Arme × 3 T × 2 d × 8 Seeds = **192** Messaufgaben + **4** NK = **196**; Tuning: mindestens 4 Arme × 2 d × 3 Raten = 24 Aufgaben à 4000 Schritte (plus Gitter-Erweiterungen).
- **Laufzeit (Messung im Container, 22.10., 1 Thread, Schritt 8 × 128, Vorwärts + Rückwärts + Clip + Adam, Median, Maximum zweier Messungen):**

| Arm | d = 256 s/Schritt | d = 512 s/Schritt |
|---|---|---|
| Sz | 0,32 | 0,79 |
| D_z2 | 0,32 | 1,03 |
| D_gelu | 0,30 | 0,99 |
| D_relu2 | 0,32 | 0,97 |

  Schätzung mit `kosten_schaetzung()` (LPT-Planung auf 72 Prozessen; Tuning im Mittel 4,5 Raten je (Arm, d) in 2 Runden; Parallel-Aufschlag auf vollem Knoten, I-045 beobachtete 1,2–1,5):

| Aufschlag | Kernstunden gesamt (Mess + Tuning) | längste Einzelaufgabe (d = 512, T = 16000, D_z2) | Wandzeit bei 72 Prozessen (Tuning + Messung) |
|---|---|---|---|
| 1,0 | 263 (237 + 26) | 4,6 h | 6,9 h (2,3 + 4,6) |
| **1,3** | **341 (308 + 33)** | **6,0 h** | **9,0 h (3,0 + 6,0)** |
| 1,5 | 393 (355 + 38) | 6,9 h | 10,3 h (3,5 + 6,9) |

  Das passt in ein 24-h-Joblimit (Wandzeit ≤ 11 h, jede Aufgabe < 7 h); der Checkpoint schützt trotzdem gegen Abbruch. Nicht eingerechnet: Warten auf Rechenknoten, Datenladen je Prozess (~10 s), Auswertung der Testdaten (je Aufgabe < 1 min). Die Tuning-Phase nutzt nur ~24–32 der 72 Kerne; das ist bewusst so, weil die Messaufgaben die getunte Rate brauchen.
- **Vortest bestanden** (Form, Kausalität, Köpfe d/64, FFN-Parameter dicht 4·(8d² + 5d) und Sz 4·21d bei beiden d, Aktivierungen, Trainierbarkeit, Divergenz-Pfad, Aufgabenzahl/Reihenfolge, Wiederaufnahme je Aufgabe, Checkpoint-in-Aufgabe mit exakt gleichem Ergebnis, fremder Checkpoint wird ignoriert, Tuning-Wiederaufnahme, **jeder Urteilszweig erzwungen**: H1a/H1b SZ_BESSER, H0, HU; H2 SCHRUMPFT, WAECHST, HU; NK, Divergenz, Kollaps, fehlende Zellen). **Rauchtest nur auf Tuning-Seed 2698** (kleine Daten, T = 10/20/40, Checkpoint alle 15 Schritte, 1 Prozess, `nice -n 19`; nur Pipeline geprüft), Ergebnis verworfen.
- **Status:** `agenda.json` „offen, wartet auf Lauf (MPCDF Raven)“.
- **Start (auf Raven):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-045-v3` (bei Abbruch dasselbe Kommando erneut; `ergebnisse/` samt `_zwischen_*` und `_ckpt_*` vorher per `MPI/uebertragen.sh hin` hochladen). Zwischenstände committen.

## 26.10.2026 – I-045-v3 ERGEBNIS (Skalierung Struktur × Quadrat im Sprachmodell, Seeds 2600–2607)
Gerechnet auf MPCDF Raven (Job 31514726, 1 Knoten, 8 h 29 min, 52 GB). Rohdaten `ergebnisse/I-045-v3__20261026_052958.json`. NK bestanden (4,745 bpc, Unigramm 4,743).
| d | T | Sz | D_z2 | D_gelu | D_relu2 |
|---|---|---|---|---|---|
| 256 | 1000 | **3,404** | 3,471 | 3,516 | 3,482 |
| 256 | 4000 | 2,558 | **2,507** | 2,625 | 2,541 |
| 256 | 16000 | 2,209 | 2,103 | 2,116 | **2,096** |
| 512 | 1000 | 3,482 | **3,140** | 3,328 | 3,175 |
| 512 | 4000 | 2,593 | **2,217** | 2,298 | 2,239 |
| 512 | 16000 | 2,177 | 2,153 | **2,106** | 2,113 |
- **H1a H0:** bei d=256, T=16000 ist D_z2 sicher besser als Sz (−0,106 bpc [−0,111; −0,101]). **H1b H0:** bei d=512 ebenso (−0,024 bpc [−0,030; −0,018]).
- **H2 WAECHST** (zweiseitig, p = 8e-05): Der Vorsprung von D_z2 gegenüber Sz wächst von T=1000 zu T=16000 um +0,073 bpc. Die vorab notierte Erwartung (Vorsprung schrumpft, Sz bleibt gleichwertig) trat nicht ein; Sz wurde überholt.
- **Deutung:** Der I-045-v2-Befund (Sz besser als dicht) ist wie bei I-044-v3 ein **Effekt des knappen Trainingsbudgets** (1000 Schritte, d=256). Mit genug Training gewinnen die dichten Arme. Schon bei d=512 und nur 1000 Schritten ist Sz am schlechtesten. Bei d=512, T=16000 liegt Sz nur 0,07 bpc hinter dem besten Arm (D_gelu) bei deutlich weniger FFN-Parametern: Effizienz bleibt als beschreibende Aussage, ein Genauigkeitsvorteil nicht.
- **Folge für die Kernaussage:** „Struktur + Born-Quadrat schlägt dicht im Sprachmodell“ gilt nur bei sehr knappem Training. Ehrlich: kompakter, aber nicht besser. Konsistent mit I-044-v3. Wirkung klassisch (I-038).
- Vorbehalt: Lernrate je (Arm, d) nur bei T=4000 gesucht und für alle T übernommen.

## 26.10.2026 — I-045-v4 „Budgetgleich: Struktur gegen kleine dichte FFN“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)

> **ÜBERHOLT (26.10., vor dem Start, keine Messzahl existiert):** Arme, Hypothesen, Aufgabenzahl, Laufzeit und Erwartung dieses Abschnitts werden durch den Abschnitt „I-045-v4 ÄNDERUNG“ am Ende des Laborbuchs ersetzt. Grund: Dk mit h = 10 ist ein Strohmann; H1 gegen ihn wäre wertlos. Der ursprüngliche Text bleibt zur Nachvollziehbarkeit stehen.

Anlass: I-045-v3 zeigte, dass Sz (Fastfood + z²) bei langem Training schlechter ist als die dichte FFN gleicher Breite (d = 512, T = 16000: Sz 2,177, D_z2 2,153, D_gelu 2,106 bpc), aber nur etwa 0,5 % der FFN-Parameter hat (43.008 gegen 8.398.848). Fair ist der Vergleich bei **gleichem Budget**: Ist Sz besser als eine dichte (oder niedrigrangige) FFN, die auf dieselbe Parameterzahl verkleinert ist? Dieser Lauf ist ein **Profil/eine Erweiterung von `abteilungen/struktur_sprache.py`** (`lauf_v4`, Agenda-Kennung `I-045-v4`), keine Kopie: gleiche Daten (UD_German-GSD, Byte-Ebene, gleicher Split), gleiches Modell, gleiche Messung (Test-bpc), gleiche Checkpoint-/Wiederaufnahme-Mechanik wie v3. Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil. Gerechnet wird auf dem MPCDF-Cluster Raven. **Kein Messseed gerechnet. Der Lauf wartet auf Maltes Freigabe.**

- **Modell:** d = 512 (8 Köpfe), 4 Lagen, Kontext 128, Batch 8 × 128, Adam, Kosinus, 5 % Aufwärmen, Gradientenbegrenzung 1,0. **T = 16000 (Hauptpunkt, konfirmatorisch)** und **T = 4000 (beschreibend)**; jedes T ein eigener Lauf mit eigenem Plan.
- **Arme (nur die FFN verschieden; alle FFN-Matrizen mit Bias):**
  - **Sz** Fastfood + z², Breite 4d = 2048 (wie v3).
  - **Dk_z2** dichte FFN + z², Breite **h = 10**.
  - **Dk_gelu** dasselbe mit GELU (h = 10).
  - **Lk_z2** Niedrigrang-FFN + z², Rang 2 (wie L in v2), Breite **h = 1638**.
  - **D_z2** dicht + z², volle Breite 4d (beschreibend, Obergrenze).
- **Budget (Parameterzählung, `breite_budget()`, ganzzahliges h mit kleinster Abweichung; im Vortest gegen die echte Zählung geprüft, Toleranz ±2 %):** FFN-Parameter je Lage Sz = 21·d = 10.752. Dicht: 2·d·h + h + d (h = 10: 10.762, +0,09 %). Niedriger Rang: 2·r·(d+h) + h + d (r = 2, h = 1638: 10.750, −0,02 %). Über 4 Lagen:

| Arm | Breite h | FFN-Parameter | gegen Sz | Gesamtparameter |
|---|---|---|---|---|
| Sz | 2048 | 43.008 | – | 4.451.328 |
| Dk_z2 / Dk_gelu | 10 | 43.048 | +0,09 % | 4.451.368 |
| Lk_z2 | 1638 | 43.000 | −0,02 % | 4.451.320 |
| D_z2 (Referenz) | 2048 | 8.398.848 | +19.428 % | 12.807.168 |

  Vorbehalt (ehrlich): Bei diesem Budget ist die dichte FFN mit h = 10 extrem schmal (ein Flaschenhals aus 10 Einheiten). Der Vergleich ist budgetgleich, aber die Kapazitätsverteilung ist grundverschieden (Sz: breit und strukturiert, Dk: schmal und dicht). Bei Lk wird der Rang bewusst bei 2 gehalten (wie v2) und die Breite aus dem Budget gelöst; ein anderes (r, h)-Paar mit gleichem Budget (z. B. r = 4, h = 683) ist nicht Teil dieses Laufs.
- **Rechenaufwand (beschreibend, kein Urteil):** FLOPs/Token der Inferenz as implemented (`flops_je_token`; Fastfood = zwei kleine Matmuls je Walsh-Transformation, also **nicht** die theoretische O(n·log n)-Zahl): FFN Sz 4,75 Mio., Dk 0,082 Mio., Lk 0,069 Mio., D_z2 16,78 Mio.; Modell gesamt Sz 13,9 Mio., Dk 9,26 Mio., Lk 9,24 Mio., D_z2 25,95 Mio. **Sz hat also bei gleicher Parameterzahl etwa 58-mal mehr FFN-FLOPs als Dk**; ein „gleiche FLOPs“-Vergleich wäre ein anderes Budget und gehört nicht zu diesem Lauf. Zusätzlich gemessene Inferenzzeit je Token je Arm (Einzelprozess, 1 Thread, Batch 8 × 128, Median) und Trainingszeit.
- **Seeds:** **8 frische Mess-Seeds 2620–2627**, **2 eigene NK-Seeds 2628–2629**, **Tuning-Seed 2699** (mit `werkzeuge/seeds_pruefen.py --neu` geprüft, in `seeds.json` eingetragen; `seeds_pruefen.py --still` OK).
- **Lernrate** je Arm auf dem Tuning-Seed bei **T = 4000**, d = 512 (`gittersuche_stabil`, Gitter 5e-4/1,5e-3/4,5e-3, Faktor 3, beidseitig verlängerbar, Score 1 − bpc/8, Kollaps-Score 0,01, Validierung = erste 64 kB dev); die Rate gilt für beide T. Vorbehalt wie v3: keine Neusuche bei T = 16000 (Rate eher zu hoch als zu niedrig). Die kleinen Dk-Arme brauchen womöglich höhere Raten; das Gitter wird nach oben verlängert.
- **Hypothesen (gepaarter einseitiger t-Test, n = 8, Differenz Referenz − Sz je Seed in bpc bei T = 16000, d = 512, Holm über H1, H2, α = 0,05; Wilcoxon beschreibend):**
  - **H1** Sz < Dk_z2: STRUKTUR_BESSER | H0 (Dk_z2 sicher besser) | HU.
  - **H2** Sz < Lk_z2: STRUKTUR_BESSER | H0 (Lk_z2 sicher besser) | HU.
  - **Beschreibend (ohne Urteil):** Abstand jedes Arms zu D_z2 (bpc, T = 4000 und 16000), Vorsprung von Sz gegen alle Arme (auch Dk_gelu, D_z2), Pareto bpc × FFN-Parameter × Zeit/Token (nicht dominierte Arme bei T = 16000), FLOPs/Token, Inferenzzeit/Token, Trainingszeit, Divergenzrate, Lernraten.
- **Divergenz (vorab, wie v3, je Zelle Arm × T):** Seed divergiert bei nicht endlichem Verlust (bpc := 8, `instabil`) oder End-bpc ≥ Unigramm-Entropie; Kollaps = Median + 0,2 bpc. Divergierte Seeds bleiben in allen Zahlen; jede Hypothese mit einer beteiligten Zelle mit Divergenz oder Kollaps ist **HU**.
- **Negativkontrolle wie v3:** Sz und Dk_z2 mit permutierten Trainingsbytes, d = 512, 1000 Schritte, Seeds 2628, 2629 (Lernraten der Arme bei d = 512); bestanden, wenn der mittlere Test-bpc ≥ 0,9 × Unigramm-Entropie, sonst alles HU.
- **Ehrliche Erwartung vorab (keine Befunde):** Nach v3 ist Sz bei viel Training nicht besser als dicht gleicher Breite; ob die Struktur bei **gleichem Budget** gewinnt, ist offen. Da Dk mit h = 10 sehr schmal ist, erwarte ich eher **H1 STRUKTUR_BESSER** (Sz hat 2048 Einheiten gegen 10) als H0; **H2 ist offen** (Lk hat Breite 1638, aber nur Rang 2; Sz könnte hier gleichwertig oder besser sein, HU wahrscheinlich). Falls H1 STRUKTUR_BESSER ausfällt, ist das vor allem ein Hinweis, dass bei winzigem Budget eine breite strukturierte FFN besser ist als eine schmale dichte, kein Beleg für einen Vorteil gegenüber dichten Netzen gleicher Breite (v3: dort verliert Sz). Der Rechenaufwand (FLOPs) von Sz liegt weit über dem von Dk; das wird beschreibend berichtet und nicht verschwiegen.
- **Wiederaufnahme (Pflicht):** je Aufgabe (Arm, d, T, Seed) in `ergebnisse/_zwischen_I-045-v4.json` (inklusive Tuning-Aufgaben `lr|…`, jede einzeln); Checkpoint innerhalb einer Aufgabe alle 2000 Schritte in `ergebnisse/_ckpt_I-045-v4/` (Modell, Optimierer, Plan, Schritt, Zufallszustände; nur bei passenden Metadaten verwendet, nach Ende gelöscht). Lange Aufgaben (T = 16000) zuerst. Prozesspool über `INSTITUT_PROZESSE` (bis 72, je 1 Thread).
- **Aufgabenzahl:** 5 Arme × 2 T × 8 Seeds = **80** Messaufgaben + **4** NK = **84**; Tuning: mindestens 5 Arme × 3 Raten = 15 Aufgaben à 4000 Schritte (plus Gitter-Erweiterungen).
- **Laufzeit (Messung im Container, 26.10., 1 Thread, Schritt 8 × 128, Vorwärts + Rückwärts + Clip + Adam, Median über 25 Schritte, zwei Messungen):** Sz 0,67/0,64, Dk_z2 0,36/0,37, Dk_gelu 0,36/0,36, Lk_z2 0,42/0,41, D_z2 0,88/0,89 s je Schritt. Für die Schätzung konservativ: Sz 0,79 und D_z2 1,03 (Werte aus v3), Dk 0,37, Lk 0,42. Schätzung mit `kosten_schaetzung_v4()` (LPT auf 72 Prozessen; Tuning im Mittel 4,5 Raten je Arm in 2 Runden; ~30 s Überhang je Aufgabe):

| Aufschlag | Kernstunden gesamt (Mess + Tuning) | längste Einzelaufgabe (T = 16000, D_z2) | Wandzeit bei 72 Prozessen (Tuning + Messung) |
|---|---|---|---|
| 1,0 | 149 (134 + 15) | 4,6 h | 6,9 h (2,3 + 4,6) |
| **1,3** | **193 (174 + 20)** | **6,0 h** | **9,0 h (3,0 + 6,0)** |
| 1,5 | 223 (200 + 23) | 6,9 h | 10,3 h (3,5 + 6,9) |

  Das passt in ein 24-h-Joblimit (Wandzeit ≤ 11 h, jede Aufgabe < 7 h); der Checkpoint schützt trotzdem. Nicht eingerechnet: Warten auf Knoten, Datenladen je Prozess (~10 s).
- **Vortest bestanden** (`_vortest_v4`, läuft in `vortest()` mit): Form und Kausalität aller 5 Arme, Köpfe d/64, Parameterzählung gegen Formel (Sz 4·21·d, Dk, Lk), **Budgetgleichheit innerhalb ±2 %**, Breiten (h = 10 und 1638 exakt aus der Zählung), Aktivierungen, FLOPs-Zählung, Trainierbarkeit, Seeds frisch, Aufgabenzahl/Reihenfolge, Divergenz-Pfad, Checkpoint-Wiederaufnahme mit exakt gleichem Ergebnis (Lk_z2), fremder Checkpoint wird ignoriert, Wiederaufnahme je Aufgabe, Tuning-Wiederaufnahme, Pareto-Hilfsfunktion, **jeder Urteilszweig erzwungen** (H1/H2: STRUKTUR_BESSER, H0, HU; NK durchgefallen; Divergenz, Kollaps, fehlende Zelle; Divergenz bei T = 4000 stört nicht; Holm nur über H1, H2). **Rauchtest nur auf Tuning-Seed 2699** (kleine Daten, T = 20/40, 1 Prozess, `nice -n 19`; nur Pipeline geprüft), Ergebnis verworfen.
- **Status:** `agenda.json` „offen, wartet auf Maltes Freigabe (MPCDF Raven)“.
- **Start (auf Raven, erst nach Freigabe):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-045-v4` (bei Abbruch dasselbe Kommando erneut; `ergebnisse/` samt `_zwischen_*` und `_ckpt_*` vorher per `MPI/uebertragen.sh hin` hochladen). Zwischenstände committen.

## 26.10.2026 — I-045-v4 ÄNDERUNG vor dem Start (ersetzt die Vorregistrierung oben; keine Messzahl existiert)

Grund: Eine dichte FFN mit h = 10 (parametergleich zu Sz) ist ein Strohmann. Hauptgegner ist deshalb eine dichte FFN mit **gleichem Rechenaufwand** (FFN-FLOPs/Token as implemented, `flops_je_token`, Fastfood = zwei kleine Matmuls je Walsh-Transformation). Alles andere (Daten, Modell d = 512, 4 Lagen, T = 16000 Haupt / 4000 beschreibend, Seeds 2620–2627, NK-Seeds 2628–2629, Tuning-Seed 2699, Lernrate bei T = 4000, Divergenzregel, Checkpoint alle 2000 Schritte, 72 Prozesse) bleibt. **Kein Messseed gerechnet, Lauf nicht gestartet, wartet auf Maltes Freigabe.**

- **Arme (nur die FFN verschieden):**

| Arm | Form | FFN-FLOPs/Token (4 Lagen) | FFN-Parameter | Rolle |
|---|---|---|---|---|
| Sz | Fastfood + z², Breite 2048 | 4.751.360 | 43.008 | geprüfter Arm |
| **Df_z2** | dicht + z², **h = 580** | 4.751.360 (±0 %) | 2.380.048 | **Hauptgegner (H1)** |
| Df_gelu | dicht + GELU, h = 580 | 4.751.360 | 2.380.048 | beschreibend |
| **Lk_z2** | Niedrigrang + z², Breite 2048, **Rang 116** | 4.751.360 (±0 %) | 2.385.920 | **Gegner H2** |
| Dk_z2 | dicht + z², h = 10 (parametergleich) | 81.920 | 43.048 (+0,09 %) | nur beschreibend |
| D_z2 | dicht + z², Breite 2048 | 16.777.216 | 8.398.848 | Referenz, Obergrenze |

  h und Rang aus `form_v4()` gelöst: dicht 4·d·h = FLOPs von Sz je Lage (1.187.840), also h = 580 genau; Niedrigrang 4·r·(d + 4d) = 1.187.840, also r = 116 genau (Rang 116 < 512 passt, daher bleibt Lk Hauptgegner von H2, kein Rückfall auf Df_gelu). Toleranz ±3 % im Vortest. **Dk_gelu gestrichen.**
- **Wichtiger Vorbehalt:** Df und Lk haben bei gleichen FLOPs etwa 55-mal mehr Parameter als Sz. Der Lauf beantwortet „gleicher Rechenaufwand“, nicht „gleicher Speicher“. Der parametergleiche Vergleich (Dk, h = 10) bleibt als beschreibender Punkt der Pareto-Auswertung (bpc × FFN-Parameter × FLOPs × Zeit).
- **Hypothesen (gepaarter einseitiger t-Test, n = 8, T = 16000, d = 512, Differenz Referenz − Sz je Seed in bpc, Holm über H1, H2, α = 0,05):**
  - **H1** Sz < Df_z2 (gleiche FFN-FLOPs): STRUKTUR_BESSER | H0 (Df_z2 sicher besser) | HU.
  - **H2** Sz < Lk_z2 (gleiche FFN-FLOPs): STRUKTUR_BESSER | H0 (Lk_z2 sicher besser) | HU.
  - Beschreibend: Abstand jedes Arms zu D_z2, Vorsprung von Sz gegen alle Arme bei T = 4000 und 16000, Pareto, FLOPs, Inferenzzeit, Trainingszeit, Divergenzrate, Lernraten.
- **Negativkontrolle:** Sz und Df_z2 (permutierte Bytes, d = 512, 1000 Schritte, Seeds 2628/2629), Schwelle 0,9 × Unigramm.
- **Ehrliche Erwartung vorab (neu, keine Befunde):** Offen. I-045-v3 spricht eher gegen Sz (dort verlor Sz bei d = 512, T = 16000 gegen dichte Arme gleicher Breite), und bei gleichen FLOPs hat Df_z2 etwa 55-mal mehr Parameter, also eher **H1 H0 oder HU**. Dagegen ist Df mit h = 580 schmaler als D_z2, so dass ein Abstand zu Sz kleiner sein könnte als in v3. H2 ist offen; der Rang 116 ist ein echter Flaschenhals, daher ist Lk nicht klar stärker als Sz. Ein STRUKTUR_BESSER wäre ein Effekt bei gleichem Rechenaufwand, nicht bei gleichem Speicher, und kein Beleg gegen volle dichte FFN.
- **Aufgabenzahl:** 6 Arme × 2 T × 8 Seeds = **96** Messaufgaben + **4** NK = **100**; Tuning mindestens 6 Arme × 3 Raten = 18 Aufgaben à 4000 Schritte (plus Erweiterungen).
- **Laufzeit (Container, 1 Thread, s je Schritt, Median über 25 Schritte, zwei Messungen):** Df_z2 0,48/0,49, Lk_z2 0,63/0,63 (neu); Sz 0,64–0,67, Dk_z2 0,36–0,37, D_z2 0,88–0,89 (Messung vom selben Tag). Für die Schätzung konservativ: Sz 0,79, D_z2 1,03 (v3), Df 0,49, Lk 0,63, Dk 0,37. `kosten_schaetzung_v4()` (LPT auf 72 Prozessen, Tuning 4,5 Raten je Arm in 2 Runden):

| Aufschlag | Kernstunden gesamt (Mess + Tuning) | längste Aufgabe (D_z2, T = 16000) | Wandzeit bei 72 Prozessen |
|---|---|---|---|
| 1,0 | 190 (170 + 19) | 4,6 h | 6,9 h |
| **1,3** | **246 (221 + 25)** | **6,0 h** | **9,0 h** |
| 1,5 | 284 (255 + 29) | 6,9 h | 10,3 h |

  Passt in das 24-h-Limit; der Checkpoint schützt trotzdem.
- **Vortest bestanden (`_vortest_v4`, neu gefasst):** Form, Kausalität, Köpfe; h = 10/580 und Rang 116 exakt aus der Zählung; Parameterformeln gleich echter Zählung; **FLOP-Gleichheit ±3 % (Df_z2, Df_gelu, Lk_z2 jeweils exakt gleich Sz)**; FLOP-Formeln gleich Zählung; Dk parametergleich ±2 %; Aktivierungen; Trainierbarkeit aller 6 Arme; Seeds frisch; Aufgabenzahl 100 und Reihenfolge; Laufzeitplan; Divergenz-Pfad; Checkpoint-Fortsetzung (Lk_z2) mit exakt gleichem bpc, fremder Checkpoint ignoriert, Wiederaufnahme je Aufgabe und im Tuning; **alle Urteilszweige von H1 und H2 neu erzwungen** (STRUKTUR_BESSER, H0, HU; NK durchgefallen, Divergenz, Kollaps, fehlende Zelle). Der Rauchtest der ersten Fassung (Tuning-Seed 2699) hat die Pipeline geprüft; die Änderung betrifft nur Armdefinition und Auswertung (vom Vortest abgedeckt), ein zweiter Rauchtest wurde nicht gerechnet.
- **Status:** `agenda.json` „offen, wartet auf Maltes Freigabe (MPCDF Raven)“. Start: `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-045-v4`.

## 27.10.2026 – I-045-v4 ERGEBNIS (FLOP-gleich: Struktur gegen schmale dichte und Niedrigrang-FFN, Seeds 2620–2627)
Gerechnet auf MPCDF Raven (Job 31551007, 8 h 04 min). Rohdaten `ergebnisse/I-045-v4__20261027_033627.json`. NK bestanden (4,744 bpc, Unigramm 4,743).
| Arm | FFN-Param. | FFN-FLOPs | T=4000 | T=16000 |
|---|---|---|---|---|
| Sz (Fastfood + z²) | 43 k | 4,75 M | 2,595 | 2,178 |
| Df_z2 (dicht, h=580) | 2,38 M | 4,75 M | 2,299 | 2,097 |
| Df_gelu (dicht, h=580) | 2,38 M | 4,75 M | 2,393 | **2,086** |
| Lk_z2 (Rang 116) | 2,39 M | 4,75 M | 2,382 | 2,090 |
| Dk_z2 (dicht, h=10, parametergleich) | 43 k | 0,08 M | 2,838 | 2,270 |
| D_z2 (volle Breite) | 8,40 M | 16,78 M | **2,222** | 2,163 |
- **H1 H0:** Df_z2 sicher besser als Sz (−0,081 bpc [−0,087; −0,075]). **H2 H0:** Lk_z2 sicher besser als Sz (−0,088 bpc [−0,093; −0,082]).
- **Deutung:** Bei gleichem Rechenaufwand verliert die Fastfood-Struktur klar gegen gewöhnliche dichte und Niedrigrang-FFNs. Ihr einziger Vorteil ist Speicher: Bei gleicher Parameterzahl (Dk_z2, 43 k) ist Sz um 0,09 bpc besser, kostet dafür aber 58× mehr FLOPs. Sz tauscht also Rechenzeit gegen Speicher.
- **Nebenbefund:** Bei T=16000 schlagen die schmalen dichten FFNs (h=580) die volle Breite (h=2048, 2,163). Vermutlich Überanpassung oder eine für T=16000 unpassende Lernrate (bei T=4000 gesucht) – nur beschreibend.
- **Folge für die Kernaussage:** Die Linie „Fastfood + Born-Quadrat im Sprachmodell“ liefert keinen Effizienzvorteil bei gleichem Rechenaufwand. Was bleibt: parameter-/speicherarm. Linie I-045 damit abgeschlossen. Wirkung klassisch (I-038).

## 27.10.2026 — I-046-v2 „Pareto Genauigkeit × Information pro Schuss bei gleichem Parameterbudget“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)
Modul `abteilungen/pareto_schuss_v2.py` (Docstring enthält alle Kriterien; Erweiterung von `pareto_schuss.py`), Folge von I-046. Quantenstufe Q2, Wirkung klassisch erklärbar („quanten-inspiriert“).
- **Anlass:** In I-046 hatte die gelernte Orthogonale U 32.640 freie Parameter, die festen Arme id/haar 0. Ein Teil des Vorteils kann schlicht „mehr Parameter“ sein. **Frage:** Hält die Front, wenn die gelernte Mischung nur ein kleines, strukturiertes Budget hat?
- **Gleich wie I-046:** Daten (MNIST 16×16, 6.000/5.000), Messung (acc_inf mit I-038-Kopf L2 3e-3/L-BFGS 500; I_C aus Test-Klassenmitteln; beschreibend acc bei S = 30/100), Kopf (linear 256→10 auf standardisierten p, gemeinsam trainiert), Verlust L = (1−λ)·CE − λ·I_C/log₂10, 400 Adam-Schritte Vollbatch, Lernrate je Arm auf dem Tuning-Seed (gittersuche_stabil, Kriterium (1−λ)·acc + λ·I_C/log₂10 auf Validierung).
- **Arme (11):** fest `id`, `haar`; gelernt je λ ∈ {0, 0,25, 1} (λ = 0,25 war der Knick der Front in I-046):

| Typ | Arme | Mischung | freie Parameter |
|---|---|---|---|
| U_voll | voll0, voll25, voll100 | U = exp(A − Aᵀ), Start Identität (Referenz = I-046) | 256·255/2 = **32.640** |
| U_ff | ff0, ff25, ff100 | U = H·R3·H·R2·H·R1; H = normierte Walsh-Hadamard (fest), R_l = 128 trainierte 2×2-Drehungen auf festen seed-eigenen Koordinatenpaaren; Start Winkel gleichverteilt [0, 2π) | 3·128 = **384** |
| U_givens | gi0, gi25, gi100 | U = G3·G2·G1, k = 384 Givens-Rotationen (3 Schichten × 128 disjunkte Paare, gleiche Paarordnung wie die R_l, aber ohne Hadamard); Start Winkel 0 (Identität) | **384** (= U_ff, Abweichung 0 %, Vorgabe ±5 %) |
| id, haar | fest | — | 0 |
- **Zur Struktur von U_ff:** Eine reelle trainierte Diagonale wäre nicht orthogonal. Orthogonal-trainierbar ist die Drehung (die reelle Form der unitären Phasen-Diagonale e^{iθ}); ±1-Diagonalen (klassisches Fastfood) sind der Sonderfall θ ∈ {0, π}. U_ff kann die Identität nicht darstellen (Start Haar-ähnlich, I_C ≈ 0,16 Bit); das ist Eigenschaft der Struktur und wird nicht korrigiert. Der Kopf (2.570 Parameter) ist in allen Armen gleich und zählt nicht zum Mischungsbudget.
- **Lernraten:** Gitter voll (3e-3, 1e-2, 3e-2) wie I-046; ff/givens (1e-2, 3e-2, 1e-1); jeweils Faktor 3 in beide Richtungen verlängerbar. Tuning-Seed 2697, ein Seed.
- **Orthogonalität:** Jede Messung speichert max|UUᵀ − I| (float32). Toleranz 1e-3 (gemessen im Vortest und Zeitmessung ≤ 3e-5). Überschreitung: Hypothesen mit dem Arm HU.
- **Hypothesen (Holm über H1–H3; gepaarter exakter Wilcoxon einseitig, n = 10, kleinster p = 2⁻¹⁰):**
  - **H1 FF_DOMINIERT_FEST:** acc_inf(ff25) > acc_inf(haar) UND I_C(ff25) > I_C(id) (p = max der beiden). H0: eine Gegenrichtung signifikant.
  - **H2 FF_NICHT_UNTERLEGEN:** ff25 − voll25 bei I_C > −0,05 Bit UND bei acc_inf > −0,5 pp (Nichtunterlegenheit: Wilcoxon auf Differenz + Grenze, p = max). H0: Unterlegenheit jenseits der Grenze in einem Teil signifikant.
  - **H3 FF_BESSER_GIVENS:** I_C(ff25) > I_C(givens25) (gleiches Budget). H0: Gegenrichtung signifikant.
  - Je: Ja-Name | H0 | HU. Beschreibend (B): ganze Front je Arm, Parameterzahl, Anteil Seeds, in denen ein gelernter Arm BEIDE festen dominiert (acc_inf ≥ haar UND I_C ≥ id), sowie die beiden Einzelanteile.
- **Kontrollen:** PK: acc_inf(id) ≥ 0,85, sonst H1 HU (I-046: 0,901). **NK:** voll25, ff25, gi25 mit permutierten Labels (Training, Kopf, I_C-Messung) auf allen 10 Seeds: je Arm I_C < 0,03 Bit und acc_inf ≤ 0,15, sonst alles HU. Kollaps (acc_inf < Median − 5 pp in einem beteiligten gelernten Arm): dessen Hypothesen HU.
- **Seeds:** Messung **2640–2649** (frisch, `seeds_pruefen.py --neu 2640 2649`; NK auf denselben Seeds wie in I-046), Tuning **2697** (2698/2699 sind durch I-045-v3/v4 belegt). Eingetragen in `seeds.json`.
- **Ehrliche Erwartung (vor jeder Messzahl):** Der Vorteil aus I-046 ist zu einem guten Teil „mehr Parameter“. U_ff startet Haar-ähnlich und kann die Identität nicht darstellen; 384 Winkel dürften I_C weit weniger heben als 32.640 Parameter. **H1 eher H0/HU** (I_C(ff25) unter id, Genauigkeit vermutlich über haar), **H2 H0** (voll25 ≈ 0,57 Bit; ff25 deutlich darunter), **H3 eher H0** (Givens startet bei der Identität mit 0,36 Bit und passt zu Pixelmerkmalen). Wahrscheinlichster Befund: „Die Front hält bei Genauigkeit, nicht bei Information pro Schuss; der I-046-Vorteil bei der Information braucht viele Parameter.“ Möglich, aber nicht erwartet: Struktur schlägt Parameterzahl.
- **Grenzen:** Ein Tuning-Seed; eine Struktur je Familie (Schichtzahl 3 fest, nicht gesucht); U_ff und U_givens haben verschiedene Startpunkte (Haar-ähnlich vs. Identität), weil die Struktur es erzwingt; Wirkung klassisch (I-038).
- **Vortest (bestanden, Container):** Seeds frisch, Budget ff = givens = 384 und voll = 32.640, Orthogonalität aller drei Typen für λ ∈ {0, 0,5, 1}, Startzustände (givens = Identität, ff orthogonal und ≠ Identität), U-Wirkung = Matrixprodukt, Paare disjunkt, Verlust endlich und Gradient ≠ 0 auf allen Parametern, λ = 1 erhöht I_C, alle Urteilszweige erzwungen (Ja | H0 | HU je H1–H3, NK, PK, Kollaps, Orthogonalität, Arm fehlt, H2 Info-/Genauigkeits-Unterlegenheit und knapp), Wiederaufnahme je Aufgabe. Tuning-Aufgaben werden einzeln in `ergebnisse/_zwischen_I-046-v2.json` abgelegt. Rauchtest nur auf dem Tuning-Seed 2697 (kleine Daten), Ergebnis verworfen.
- **Aufgaben und Rechenaufwand:** 11 Arme × 10 Seeds = 110 + NK 3 × 10 = 30 → **140 Aufgaben** plus Tuning (9 gelernte Arme × 3 Raten = 27 Aufgaben in Runde 1, Verlängerung bei Randtreffer). Lange Aufgaben zuerst. Zeit je Aufgabe im Container (1 Kern, Volldaten, Tuning-Seed): voll ≈ 71 s, ff ≈ 141 s, givens ≈ 106 s, fest ≈ 2 s. Summe ≈ **4,8 Kernstunden** (Mess ≈ 3,6 h, Tuning ≈ 1,2 h), **Wandzeit bei 72 Prozessen ≈ 10–20 min** (zwei Wellen Messung + 3 × 1–3 Tuningrunden; die längste Einzelaufgabe ≈ 2,5 min). Bei 4 Kernen ≈ 1,3 h.
- **Start (nach Maltes Freigabe, MPCDF Raven):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-046-v2` (oder `MPI/slurm/starte.sh cpu I-046-v2`). Wiederaufnahme je Aufgabe in `ergebnisse/_zwischen_I-046-v2.json`. **Lauf nicht gestartet, wartet auf Maltes Zustimmung.**

## 27.10.2026 — T-ternaer-butterfly: VORREGISTRIERUNG (vor jeder Messzahl)

Anlass: T-ternaer (07.10.) fand cliff0 4,4 pp und voll 1,7 pp unter der ternären 256×256-Schicht (ternaer_quad bzw. dicht_quad). Offen: liegt das an der Clifford-/Rotationsgeometrie oder an der Parameterzahl/dichten Struktur? Dieser Lauf ist ein **neues Modul `abteilungen/ternaer_butterfly.py`** (Funktion `lauf_butterfly`), das auf `ternaer.py` aufbaut; `ternaer.py` bleibt unverändert, weil T-ternaer festgeschrieben ist (der alte `ternaer`-Vortest ist wegen belegter Seeds xfail, ein eigener Vortest ist daher nötig). Gleiche Daten (MNIST 16×16, 6.000 Trainings-/5.000 Testbilder), gleiches Training (1.500 Vollbatch-Adam-Schritte), gleicher Kopf 256→10 mit je Seed identischem Startzustand, gleiche Kontrollen V-1/V-2. Wirkung klassisch (I-038): „quanten-inspirierter Vorteil“, kein Quantenvorteil. **Kein Messseed gerechnet. Freigabe von Malte steht aus.**

- **Zelle:** dieselbe Butterfly-Struktur wie die QIRE-Zelle (8 Qubits × 4 Lagen = 32 Blöcke, je Block eine 2×2-Matrix auf einer Qubit-Achse, danach CNOT-Ring), Blockeinträge statt Ry-Winkel ternär {−1,0,+1}·γ (BitNet b1.58: γ = mean|W| über alle 128 Einträge, Straight-Through-Estimator). Start der Latentgewichte = Ry-Blöcke der Start-Winkel von `voll` (kein Nullblock). Ausgangsnormierung ψ′/‖ψ′‖ (bei der Zelle durch Unitarität erfüllt; kürzt γ) und Merkmalsskala D·ψ′² (linear √D·ψ′), eine globale Konstante, die in den Kopf gefaltet wird. **Die ternäre Butterfly enthält die Clifford-Zelle als Spezialfall** (Ry(k·π/2) ist bis auf einen Skalar ein ternärer Block; im Vortest numerisch bestätigt).
- **Arme (Parameter der Mittelschicht ohne Kopf; Kopf überall 2.570; Bit der Mittelschicht):**

| Arm | Parameter | davon diskret | Bit Mitte | Mult. Mitte | Add. Mitte |
|---|---|---|---|---|---|
| voll (Ry, 32 Winkel, Born) | 32 | 0 | 1.024 | 16.640 | 8.192 |
| cliff0 (gerundet, Kopf neu) | 32 | 32 (je 2 Bit) | 64 | 256 | 8.192 |
| identitaet (Born auf x) | 0 | 0 | 0 | 256 | 0 |
| ternaer_quad (256×256 ternär + Quadrat) | 65.536 | 65.536 | 103.904 | 256 | 65.280 |
| dicht_quad (256×256 Float + Quadrat) | 65.536 | 0 | 2.097.152 | 65.792 | 65.280 |
| **bfly_tern_quad** (128 ternäre Einträge + Quadrat) | 128 | 128 | 234,9 | 523 | 8.192 |
| bfly_tern (ohne Quadrat) | 128 | 128 | 234,9 | 267 | 8.192 |
| bfly_real_quad (128 reelle Einträge, kein Orthogonalitätszwang, Obergrenze der Struktur) | 128 | 0 | 4.096 | 16.907 | 8.192 |
| bfly_real (ohne Quadrat) | 128 | 0 | 4.096 | 16.651 | 8.192 |
  Mult. Mitte der Butterfly-Arme enthält die Ausgangsnormierung (267, obere Schranke), die cliff0 nicht braucht. Gleich ist die **Blockzahl (32)**, nicht die Zahl der Einträge (128 gegen 32 Winkel); die Parameterzahlen sind im Vortest gegen die gebauten Modelle gezählt.
- **Hypothesen (gepaarte Differenz je Seed; einseitiges 95-%-KI der t-Verteilung; Nichtunterlegenheitsgrenze Δ = 1 pp; Holm über {B-1, B-2}, je Richtung eigene Familie, α = 0,05; H1/H0 nur wenn der Holm-korrigierte Test verwirft, sonst HU):**
  - **B-1 (primär)** bfly_tern_quad − cliff0 > −1 pp. Gewählt wurde **bfly_tern_quad** (nicht bfly_tern) als primärer Arm, weil cliff0 die Born-Auslese (Quadrat) hat: gleiche Auslese, gleiche Frage. H1: KI-Untergrenze > −Δ; H0: KI-Obergrenze < −Δ; sonst HU.
  - **B-2** bfly_tern_quad − voll > −1 pp (gleiche Logik): kostet die Ternärisierung der Einträge gegen freie Ry-Winkel mehr als 1 pp?
  - **B-3** beschreibend: Pareto-Front Genauigkeit × (Multiplikationen, Bit) aller Arme (Mitte und mit Kopf); Kontraste bfly_real_quad − bfly_tern_quad (Kosten der Ternärisierung in der Struktur), bfly_real_quad − voll, ternaer_quad − bfly_real_quad (Wert der dichten Struktur), bfly_tern_quad − bfly_tern (Quadrat); Lückenanteile **G_tern = (bfly_tern_quad − cliff0)/(ternaer_quad − cliff0)** und **G_struktur = (ternaer_quad − bfly_real_quad)/(ternaer_quad − cliff0)**. Lesart ohne Urteil: G_tern klein und G_struktur groß → die Lücke liegt an Parameterzahl/dichter Struktur, nicht an der Clifford-Geometrie; G_tern groß → Geometrie/Rotationszwang.
  - **V-1** voll > identitaet (exakter Wilcoxon p < 0,05); **V-2** dicht_quad trennt sich von identitaet (exakter Wilcoxon zweiseitig p < 0,05). Sonst B-1/B-2 = HU.
- **Ehrliche Erwartung vorab (keine Befunde):** bfly_tern_quad liegt zwischen cliff0 und ternaer_quad, am ehesten bei voll oder leicht darüber (die Klasse enthält cliff0 und hat 4× so viele Einträge); **B-1 eher H1, B-2 eher HU oder H1.** bfly_real_quad ≥ bfly_tern_quad. ternaer_quad bleibt vermutlich am genauesten; der Hauptteil der T-ternaer-Lücke liegt dann an Parameterzahl und dichter Struktur (G_struktur groß), nicht an der Clifford-Geometrie. Speicher: bfly_tern_quad ≈ 235 Bit gegen cliff0 64 Bit und ternaer_quad ≈ 103.900 Bit; der eigentliche Befund wäre die Pareto-Lage. Möglich ist auch, dass die STE-Ternärisierung in der Butterfly schwer zu trainieren ist (viele Nullen, kippende Blöcke); dann wäre B-1 H0 oder HU.
- **Seeds:** **10 frische Mess-Seeds 2660–2669**, **3 Tuning-Seeds 2694–2696** (mit `werkzeuge/seeds_pruefen.py --neu` geprüft, in `seeds.json` als messung/tuning/rauchtest eingetragen). Alle Referenzarme (voll, cliff0, identitaet, ternaer_quad, dicht_quad) werden mit demselben Protokoll **neu** auf diesen Seeds gemessen; die T-ternaer-Zahlen werden nicht wiederverwendet.
- **Lernrate:** je Arm über `gittersuche_stabil` (Gitter 0,02–0,32, Faktor 2, beidseitig verlängerbar, Stabilitätsabstand, Kollaps 0,05) auf den Tuning-Seeds, Validierung = erstes Viertel des Trainingsteils; cliff0 auf den Voll-Modellen der Tuning-Seeds (Phase 2).
- **Offenlegung Rauchtest (nur Tuning-Seed 2694, Ergebnis verworfen, nicht Teil der Messung):** (1) 40-Schritt-Lauf über `ternaer_butterfly --schnell` prüft nur den Durchlauf. (2) Ohne die Merkmalsskala lernte bfly_tern_quad auf 2.000 Bildern in 300 Schritten bei allen Raten nicht (12–37 %; zu kleine Rate: Kopf lernt nicht, zu große: Blöcke kippen); mit der Skala D·ψ′² erreichte es bei lr 0,005 83 %, bfly_real_quad 82–86 %, voll 91 %. Die Skala wurde daraufhin für alle vier Butterfly-Arme festgelegt (nicht für die Zellenarme, die unverändert aus T-ternaer stammen; ihre Rate wird je Arm getunt). Das ist ein offener Vorbehalt: ein Restvorteil der Butterfly-Arme durch die Skala ist nicht auszuschließen.
- **Bedenken:** (1) 128 Einträge gegen 32 Winkel: Blockzahl gleich, Zahl der Zahlen nicht. (2) Skala/Normierung nur bei den Butterfly-Armen. (3) Ternäre Arme lernen STE-bewusst von Anfang an, cliff0 durch nachtrainiertes Runden (wie T-ternaer). (4) Nur Gewichts-, keine Aktivierungsquantisierung.
- **Wiederaufnahme (Pflicht):** jede Tuning-Aufgabe und jede Mess-Aufgabe (Arm × Seed; die Zelle voll+cliff0+identitaet je Seed als eine Aufgabe) geht sofort atomar in `ergebnisse/_zwischen_T-ternaer-butterfly.json`; Neustart überspringt Fertiges, eine Zwischendatei mit anderen Einstellungen führt zum Abbruch. Prozesse über `INSTITUT_PROZESSE` (bis 72).
- **Vortest (`direktor.py vortest`, Modul `abteilungen.ternaer_butterfly`):** Form und Start (bfly_real_quad = Zelle bis auf die Kopfskala, Start orthogonal, Kopf identisch), Ternärisierung (nur {−γ,0,γ}, Gradient auf den Latentgewichten), Clifford-Zelle als Spezialfall der ternären Butterfly, Parameter- und Bitzählung gegen die gebauten Modelle, **alle Urteilszweige erzwungen** (H1/H1, H0/H0, H1/H0, H0/H1, Grenzfall HU, HU durch Streuung, V-1 HU, V-2 HU, beide V HU, Holm-Fälle in beiden Richtungen), Lückenanteile, Wiederaufnahme (simulierter Abbruch, vollständige Datei, fremde Kennung), Seeds frisch gegen `seeds.json` und alle Ergebnisdateien, Seeds im Register eingetragen, unzulässige Seeds → Fehler, Rauchtest nur auf Tuning-Seeds.
- **Laufzeit (Messung im Container, 27.10., 1 Thread, 15 Schritte hochgerechnet auf 1.500 Schritte, 6.000 Bilder):** voll ≈ 231 s, identitaet ≈ 97 s, ternaer_quad ≈ 56 s, dicht_quad ≈ 61 s, bfly_tern_quad ≈ 129 s, bfly_tern ≈ 118 s, bfly_real_quad ≈ 140 s, bfly_real ≈ 128 s. Messung ≈ 11.900 Kernsekunden (3,3 Kernstunden), Tuning ≈ 14.700 (4,1 Kernstunden, Annahme 5–7 Raten je Arm) → **≈ 7,4 Kernstunden, bei 4 Prozessen ≈ 1,9 h (Schätzung, grenzwertig zu 2 h), bei 72 Prozessen ≈ 30 min.** Er kann also auch im Container laufen, besser auf Raven.
- **Start (nach Maltes Freigabe, Raven oder Container):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf T-ternaer-butterfly` (Container: `INSTITUT_PROZESSE=4`). **Lauf nicht gestartet, wartet auf Maltes Zustimmung.**
- **Offenlegung Rauchtest (nur Tuning-Seed 2697, 1.500 Bilder, Ergebnis verworfen, kein Mess-Seed):** Alle Läufe numerisch stabil, Orthogonalität und NK in Ordnung. Grob: voll25 I_C ≈ 0,60 Bit, ff25 ≈ 0,29, gi25 ≈ 0,33, id ≈ 0,37, haar ≈ 0,16. Das deckt sich mit der oben festgehaltenen Erwartung (H1/H2/H3 eher H0); Kriterien bleiben unverändert.

## 27.10.2026 — I-044-v4 „Epochenreihe Strukturkopf mit Lernratensuche je Epochenzahl und Augmentierung“: VORREGISTRIERUNG (vor jeder Zahl des Volllaufs)
Anlass: I-044-v3 (Ks − Klin bei 24 Epochen −0,51 pp, H1 H0) hatte zwei Vorbehalte: (1) Lernraten aus I-044-v2 (4 Epochen) übernommen, nicht je Epochenzahl gesucht; (2) Abfall aller Arme von 12 auf 24 Epochen (Überanpassung, keine Augmentierung). Beide werden hier geschlossen. Profil `lauf_v4` in `abteilungen/struktur_kopf_fair.py` (kein neues Modul). Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil. Gerechnet wird auf MPCDF Raven. **Kein Mess-Seed gerechnet.** Freigabe Malte 27.10. nach Ermessen.
- **Arme:** Ks, Klin, Kklein (Aufbau wie I-044-v2/-v3, gleicher Rumpf und Startzustand je Seed). **Epochen 4, 12, 24, 48**, Batch 256, Adam, Kosinus.
- **Augmentierung (neu, für alle Arme gleich):** Standard-CIFAR, zufälliger Ausschnitt 32×32 nach Auffüllen mit 4 Pixeln (Null im standardisierten Raum, also Mittelwertfarbe) + horizontales Spiegeln (p = 0,5), nur im Training (auch im Tuning); Validierung und Test unverändert. Der Zufall kommt aus einem eigenen Generator (Seed + 9): derselbe Augmentierungsstrom je Seed und Epochenzahl für alle Arme und Raten, deterministisch.
- **Lernratensuche je (Arm, Epochenzahl):** Tuning-Seed 2399, `gittersuche_stabil` (Gitter 1e-3/3e-3/1e-2, Faktor 3, beidseitig verlängerbar, Validierung = letzte 10 % des Trainings, Stabilitätsabstand wie in I-044-v2). 12 Suchen, jede Einzelrechnung steht in der Zwischendatei.
- **Auswahl der Epochenzahl je Arm:** höchste Validierungsgenauigkeit bei der gewählten Rate (Tuning-Seed), Gleichstand → kleinere Epochenzahl. Sie fällt im Tuning vor jeder Test-Messung und wird in `_zwischen_I-044-v4.json` festgeschrieben. Vorbehalt: ein einzelner Validierungslauf (5.000 Bilder, Standardfehler ≈ 0,6 pp) wählt zwischen eng beieinander liegenden Epochenzahlen verrauscht; deshalb werden Ks − Klin und Ks − Kklein zusätzlich bei jeder festen Epochenzahl beschreibend berichtet (kein Urteil daraus).
- **Seeds 2710–2719 (10, frisch), Tuning 2399** (gemeinsamer CIFAR-Tuning-Seed der I-044-Kette). Erster Block 2700–2709 wurde verworfen, siehe Offenlegung.
- **Hypothesen (Holm über H1, H2; gepaarter einseitiger t-Test, n = 10, α = 0,05; Urteile STRUKTUR_HAELT | H0 | HU):**
  - **H1** Ks − Klin > 0, jeder Arm bei seiner gewählten Epochenzahl (Test-Genauigkeit am Ende).
  - **H2** Ks − Kklein > 0, ebenso.
  - **H3** (zweiseitig, nicht in Holm, α = 0,05) Trend (Ks − Klin)@48 − (Ks − Klin)@4: SCHRUMPFT | WAECHST | HU.
  - Urteilslogik wie I-044-v3: STRUKTUR_HAELT, wenn p_Holm < 0,05; H0, wenn einseitig sicher in Gegenrichtung (p < 0,025); sonst HU.
  - **NK:** Ks mit permutierten Trainingslabels, 4 Epochen, mit Augmentierung, Rate Ks@4; Mittel in (0,05; 0,15), sonst alles HU. Kollaps (> 5 pp unter Median) in einem beteiligten (Arm, Epochenzahl) → dessen Hypothesen HU.
  - **B (beschreibend):** alle Mittel je (Arm, Epochenzahl), gewählte Epochenzahlen und Raten, Differenzen je Epochenzahl, Kopfparameter wie v2.
- **Ehrliche Erwartung vorab (nach v3):** Alle Arme gewinnen durch Augmentierung und längeres Training; der Vorsprung von Ks bleibt klein oder kippt. **H1 eher H0 oder HU, H2 eher HU, H3 eher SCHRUMPFT.** Hält Ks mit Augmentierung und passender Rate bei 24–48 Epochen doch vor Klin, wäre der v3-Befund ein Rate-/Überanpassungsartefakt gewesen. Jeder Ausgang ist berichtbar.
- **Laufzeit (Messung im Container, 27.10., 1 Prozess, 3 Prozesse parallel auf 4 Kernen, 50.000 Bilder, mit Augmentierung):** Ks ≈ 55 s, Klin ≈ 58 s, Kklein ≈ 51 s je Epoche. Messung: 10 Seeds × 3 Arme × (4+12+24+48 = 88 Epochen) ≈ 40 Kernstunden, NK ≈ 0,6; Tuning: 3 Arme × 88 Epochen × 3 Raten × 0,9 ≈ 11 Kernstunden plus Verlängerungsrunden des Gitters (Schätzung +30 %, ≈ 3) → **≈ 55 Kernstunden gesamt**. Längste Einzelaufgabe: 48 Epochen ≈ 45 min. **Bei 72 Prozessen: Tuning 2–3 Runden (je ≤ 45 min), danach Messung ≈ 45–60 min, insgesamt Wandzeit ≈ 3–4 h, weit unter 24 h je Aufgabe** (jede Einzelrechnung < 1 h). Im Container (4 Prozesse) wären es ≈ 14 h, daher Raven. Speicher je Prozess ≈ 1,5 GB (72 Prozesse ≈ 110 GB, Knoten reicht). Aufgaben: 36 Tuning-Rechnungen in Runde 1 (danach Verlängerungen des Gitters), 120 Mess-Rechnungen und 10 NK-Rechnungen.
- **Vortest (zusätzlich `_vortest_v4`, bestanden):** Seeds frisch gegen alle Register und Ketten; Augmentierung (Identität bei Versatz 4 ohne Spiegeln, Spiegeln, Null-Auffüllung nach Versatz, deterministisch je Seed, anderer Seed anderer Strom, unabhängig von Arm und Rate); Tuning je (Arm, Epochenzahl) mit synthetischem Arbeiter (Raten wandern mit der Epochenzahl, Gitter wächst nach unten), je Arm eigene Epochenauswahl, Gleichstand → kleinere Epochenzahl; Wiederaufnahme (zweiter Tuning-Lauf rechnet nichts neu, halbe Zwischendatei rechnet nur die offenen Aufgaben); jeder Urteilszweig erzwungen (STRUKTUR_HAELT, H0, HU für H1/H2; SCHRUMPFT, WAECHST, HU für H3; NK fällt; Arm fehlt; Kollaps im gewählten Arm → HU, Kollaps in nicht gewählter Epochenzahl ohne Wirkung; H1 folgt wirklich der Auswahl).
- **Offenlegung (1) Rauchtest:** nur auf Tuning-Seed 2399, kleine Daten (2.560 Bilder), Epochen 1–4, eigene Zwischendatei, Ergebnis verworfen, nicht über `direktor.py lauf --schnell`. Er prüfte nur den Ablauf (alle Rechnungen endlich, Auswahl und Zwischendatei, NK im Band). Keine Zahl daraus fließt in Kriterien ein.
- **Offenlegung (2) Zeitmessung:** Für die Laufzeit wurde je Arm eine Epoche (Rate 3e-3, mit Test-Auswertung) auf Seed 2700 gerechnet, einem damals vorgesehenen Mess-Seed. Die Genauigkeiten (≈ 56–62 %, 1 Epoche) wurden nicht verwendet und beeinflussen kein Kriterium. Zur Sauberkeit wurde der Seed-Block deshalb auf 2710–2719 verlegt (2700–2709 bleiben ungenutzt).
- **Start (nach Maltes Freigabe, Raven):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-044-v4` (Wiederaufnahme je Aufgabe, auch im Tuning, in `ergebnisse/_zwischen_I-044-v4.json`; Zwischenstände committen). **Lauf nicht gestartet.**

## 27.10.2026 — I-043-1B „Strukturadapter auf LLäMmlein-1B gegen LoRA“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)

Modul `abteilungen/struktur_adapter_1b.py` (Docstring enthält alle Kriterien), Agenda-Kennung `I-043-1B`, Status „offen“, Ort MPCDF Raven GPU. Freigabe Malte 27.10. „nach Ermessen“; gestartet wird auf Raven von Malte. Quantenstufe Q2, Wirkung klassisch (I-038): „quanten-inspirierter Vorteil“, kein Quantenvorteil. **Kein Messseed gerechnet, kein GPU-Lauf gemacht** (der Container hat keine GPU). Vortest (CPU, winziges Llama mit 2 Lagen) bestanden. Der GPU-Rauchtest (nur Tuning-Seed 2692, Befehl unten) steht aus; Änderungen danach werden hier vor dem Volllauf nachgetragen.

- **Frage:** Ist ein Strukturadapter (Fastfood/Hadamard-Mischung mit trainierten Diagonalen + Born-Quadrat z²) bei GLEICHER Zahl trainierbarer Parameter besser als LoRA beim Feinabstimmen eines 1-Mrd.-Modells auf deutschen Text? Anlass: I-044/I-045: Struktur hilft am ehesten hinter gelernten Merkmalen; hier sitzt sie im vortrainierten Modell. Anschluss an T-007 (Projekt A, 120M-Modell: `chatbot_fastfood.py`, Born-Zweig) und I-045-v4 (Struktur ist speicher-, nicht rechenarm).
- **Modell:** `LSX-UniWue/LLaMmlein_1B` (Llama, 22 Lagen, hidden 2048, 32 Köpfe, 4 KV-Köpfe, FFN 5632, Vokabular 32064, 1,1 Mrd. Parameter), alle Basisgewichte eingefroren, bf16, offline aus `HF_HOME=/ptmp/$USER/hf`. Adapter parallel zu `q_proj` (2048→2048) und `v_proj` (2048→256) jeder Lage (44 Matrizen), Adapterparameter und -rechnung fp32. GPU-Test 27.10. (A100-40GB, torch 2.14.1+cu126): LoRA r=16 auf q/v = 2,25 Mio trainierbar, 13.400 Tokens/s, 10,6 GB. Die Formel `param_lora(16)` gibt 2.252.800 und wird im Vortest gegen diese Zahl geprüft.
- **Arme (Parameter aus den Abmessungen, im Vortest gegen die gebauten Modelle gezählt):**

| Arm | Aufbau | trainierbar | Adapter-FLOPs/Token (vorwärts) |
|---|---|---|---|
| basis | kein Training (Bezug) | 0 | 0 |
| **L16** | LoRA r=16, α=32 (Referenz, wie `gpu_test`) | 2.252.800 | 4,56 M |
| **L_budget** | LoRA r=4, α=8 (α/r=2 wie L16): Rang, dessen Parameterzahl der von FF am nächsten kommt (`rang_budget`) | 563.200 | 1,18 M |
| **FF** | dW x = c · Σ_k D3_k ⊙ H(D2_k ⊙ fold((H(D1_k ⊙ x))²)), 3 Zweige (k=3), H = normierte Walsh-Hadamard (zwei kleine Matmuls, 2048 = 32×64, 256 = 16×16), c=2 fest, D3=0 am Start (Start = Basismodell), D1/D2 Zufallsvorzeichen; v_proj: 8 Blöcke nach dem Quadrat summiert (÷√8) | 574.464 (**+2,0 %** gegen L_budget) | 80,3 M |
| **FF_gelu** | wie FF mit GELU statt z² (Kontrolle) | 574.464 | 80,3 M |
  Je Matrix und Zweig d_in + 2·d_aus Parameter (q: 6.144, v: 2.560, zusammen 8.704 je Zweig und Lage; × 3 Zweige × 22 Lagen). **Budgetgleichheit FF gegen L_budget: +2,0 %, Toleranz ±5 %** (im Vortest und zur Laufzeit an den gezählten Parametern geprüft; sonst H1 = HU). k=3 und r=4 wurden gewählt, weil der Rang ganzzahlig sein muss (k=1 passt zu keinem Rang, r=1: 140.800, r=2: 281.600 gegen 191.488); FF hat damit leicht MEHR Parameter, also kein Nachteil für FF. FLOPs: Der Strukturadapter kostet bei gleichem Budget etwa 68× mehr Adapter-FLOPs als LoRA (80,3 M gegen 1,18 M je Token, das Basismodell braucht 2,07 G, also +3,9 % gegen +0,06 %), nur beschreibend; die Tokens/s werden gemessen. Konsistent mit I-045-v4: Struktur spart Parameter, nicht Rechenzeit.
- **Nicht portiert: QIRE-Adapter aus Projekt A** (Drehungen, T-004–T-006). Begründung: festes, winziges Budget (L10 = 1.920 Parameter auf dem 120M-Modell), gesättigt (T-006, b=0,08), an 256er-Blöcke/8 Qubits gebunden; bei LoRA-Budget ließe er sich nur durch Umbau vergleichen und wäre dann nicht mehr „der Adapter aus Projekt A“. Der Fastfood-/Born-Adapter ist sein Nachfolger (T-007).
- **Daten:** deutsche Wikipedia, HF-Datensatz `wikimedia/wikipedia`, Ausgabe `20231101.de`, **Lizenz CC BY-SA 3.0 und GFDL** (Datensatzkarte; in der Arbeit mit Quellenangabe, es werden nur Messwerte veröffentlicht, keine Texte). Gründe: frei lizenziert, kein Konto/Token nötig, groß genug für 25 Mio Tokens ohne Wiederholung, Split nach Artikel möglich, allgemeiner Text statt einer 0,4-Mio-Token-Treebank. Vorab laden auf dem Login-Knoten: `bash MPI/daten_i043.sh` (Skript `MPI/daten_i043.py`; getestet im Container mit der kleinsten Parquet-Datei und mit GSD) → `/ptmp/$USER/i043/{train,val,test}.npy` (uint16, Tokenizer des Modells), `meta.json` (Quelle, Lizenz, Tokenzahlen, Zeichenzahlen, SHA-256). **Fester Split nach Artikel:** SHA-1(Artikel-ID) mod 100: <6 Test, 6–8 Validierung, sonst Training; zusätzlich werden nur 40 % der Artikel verwendet (zweiter Hash), damit die Auswahl über die ganze Datei streut (Artikel liegen nach Seiten-ID). Ziel: 31 Mio Train-, 1,05 Mio Val-, 2,1 Mio Test-Tokens; je Artikel höchstens 4096 Tokens, Artikel unter 200 Zeichen entfallen, Artikel durch `</s>` getrennt, Fenster zu 512 Tokens. Test wird nur am Ende gelesen (die Messaufgabe berechnet den Test-Verlust nach dem Training und speichert ihn; Tuning und Zwischenkurven nur auf Val). **Fallback** `--quelle gsd`: UD_German-GSD (CC BY-SA 4.0, wie I-045; 0,36 Mio Train-Tokens), nur mit Profil `gsd` (600 Schritte, Batch 4).
  **Grenze, offen genannt:** LLäMmlein wurde auf deutschem Web-Text (RedPajama-V2 deutsch) vortrainiert; Wikipedia-Inhalte können darin vorkommen. Deshalb gilt der Verlust des unveränderten Modells als Pflichtbezug (Arm `basis`), und gemessen wird der **Gewinn der Feinabstimmung bei gleicher Parameterzahl**, nicht der absolute Verlust.
- **Training:** AdamW (Gewichtszerfall 0), Kosinus mit 100 Schritten linearem Aufwärmen, Gradientenbegrenzung 1,0, Batch 8 × 512 = 4.096 Tokens/Schritt (Speicher: LoRA 10,6 GB gemessen; FF nicht gemessen, erwartet im Rahmen von 40 GB, weil der Adapterzweig im Rückwärtsschritt neu gerechnet statt gespeichert wird; Rückfall bei Speichermangel `I043_MIKRO=4`, gleicher Batch durch Akkumulation). **Tokenbudget je Lauf: 6.000 Schritte = 24,58 Mio Tokens** (rund 30 min je LoRA-Lauf bei 13.400 Tokens/s). Begründung: (1) lang genug, um den Befund „Vorteil nur bei knappem Training“ (I-044-v3, I-045-v3) nicht noch einmal zu erzeugen, kurz genug für 5 Seeds × 4 Arme + Tuning in unter 6 h Wandzeit auf einem Knoten; (2) Feinabstimmung mit wenigen 100 k Parametern konvergiert typischerweise in dieser Größenordnung. Kein Rückgriff auf mehr Tokens nach dem Blick auf Ergebnisse. Gleiche Datenreihenfolge (Funktion von Seed und Schritt) und gleiche Initialisierungs-Zufallszahlen für alle Arme je Seed (gepaart). Fallback nur bei Zeitnot (vorab, `I043_PROFIL=fallback`): 3.000 Schritte. TF32 für die fp32-Adaptermatmuls, gleich für alle Arme.
- **Lernraten:** je Arm auf EINEM Tuning-Seed (2692) bei 1.500 Schritten (¼ des Budgets, 6,1 Mio Tokens), Score = −Validierungsverlust (erste 512 Fenster = 0,26 Mio Tokens), `gittersuche_stabil` (Gitter 1e-4/3e-4/1e-3/3e-3, Faktor 3 in beide Richtungen verlängerbar, Kollaps 0,05 nats); jede Tuning-Aufgabe einzeln wiederaufnehmbar. **Vorbehalt (wie I-045-v3):** die Rate wird bei ¼ der Schritte gesucht und für die vollen 6.000 Schritte übernommen.
- **Hypothesen (gepaarter einseitiger t-Test, n = 5, Differenz je Seed in nats/Token auf dem Test, α = 0,05, Holm über H1, H2; Wilcoxon bei n = 5 hat nur p ≥ 1/32 einseitig und ist nicht primär):**
  - **H1** FF < L_budget (Test-Verlust): STRUKTUR_BESSER | H0 (L_budget sicher besser) | HU.
  - **H2** FF < FF_gelu (Born-Quadrat trägt): BORN_TRAEGT | H0 (FF_gelu sicher besser) | HU.
  - **H3** beschreibend, ohne Urteil und ohne Holm: FF gegen L16 (L16 hat 4× mehr Parameter): Differenz, 90-%-KI.
  - Beschreibend außerdem: Test-Verlust und bpc (aus dem Zeichen/Token-Verhältnis des Tests) je Arm, Gewinn gegen `basis`, Tokens/s, Speicher, Zwischenkurven (Val bei 25/50/75 %), Adapter-FLOPs.
- **Kontrollen:** **PK:** L16 verbessert den Test-Verlust gegen `basis` im Mittel um ≥ 0,02 nats, sonst H1/H2 = HU (die Aufgabe trägt nicht). **NK:** L_budget und FF mit im Fenster PERMUTIERTEN Trainingstokens (Seeds 2670, 2671; 1.500 Schritte; Test auf echtem Text); bestanden, wenn der mittlere Test-Verlust ≥ 0,9 × Basis-Verlust, sonst alles HU (ein Label-/Split-Fehler würde weit darunter liegen). **Budget:** |FF/L_budget − 1| ≤ 5 % an den gezählten Laufparametern, sonst H1 = HU. **Divergenz** (nicht endlicher Verlust) oder **Kollaps** (Seed > Median + 0,1 nats) in einem beteiligten Arm: dessen Hypothesen HU; H1/H2 werden nicht mit Seeds anderer Arme verrechnet (gepaart nur über gemeinsame endliche Seeds).
- **Seeds:** Messung **2670–2674** (5 frisch, `werkzeuge/seeds_pruefen.py --neu 2670 2674`; die ersten zwei zugleich NK), Tuning und Rauchtest **2692**; in `seeds.json` eingetragen (die zuerst gewählten Blöcke 2680–2684 und 2693 gehören inzwischen I-047).
- **Ehrliche Erwartung vorab (keine Befunde, eher skeptisch nach I-045-v3/v4 und I-044-v3):** **H1 eher H0 oder HU** (Wahrscheinlichkeit für STRUKTUR_BESSER ≈ 20 %): LoRA mit r=4 ist ein starker, kein Strohmann-Gegner; I-045-v4 fand Struktur nur im parametergleichen Vergleich gegen eine winzige dichte FFN (h=10) besser, nicht gegen Niedrigrang bei gleichen FLOPs, und FF hat hier 68× mehr Adapter-FLOPs. Für Struktur spricht: voller Rang (alle Richtungen mischbar) und Nichtlinearität in den Aufmerksamkeitsprojektionen. **H2 unsicher** (z² half in I-045-v2 bei langem Training nicht mehr; hier ist die Eingabe ungenormt, z² kann groß werden; die Rate fängt das teilweise ab, c ist fest). **H3:** L16 (4× Parameter) vermutlich besser als FF. Wahrscheinlichster Befund: „Bei gleichem Budget ist LoRA mindestens gleichwertig; Struktur nur als Parametersparer, nicht als Qualitäts- oder Rechenvorteil.“ Ein positiver H1 wäre ein Effekt bei gleicher Parameterzahl, nicht bei gleichem Rechenaufwand.
- **Grenzen, vorab offen:** (1) ein Modell, ein Datensatz, ein Tuning-Seed; (2) nur q/v als Ziel; (3) Rate bei ¼ der Schritte; (4) c (Skala) und k fest, nicht gesucht; (5) FF hat 2,0 % mehr Parameter; (6) Wikipedia teils im Vortraining (siehe Daten); (7) der Durchsatz von FF ist eine **Annahme** (60 % von LoRA: fp32-Elementweise-Rechnung, Neurechnen im Rückwärtsschritt), wird im Rauchtest gemessen; (8) Wirkung klassisch (I-038).
- **Vortest (`direktor.py vortest`, ≈ 1 min, CPU):** Parameterformeln gegen die echten Abmessungen (L16 = 2.252.800 = GPU-Test; L_budget r=4 minimal; FF = 574.464, +2,0 %) und gegen die gebauten Modelle; FF-Zweig gegen **explizite Hadamard-Referenz** (scipy, q- und v-artig, z² und GELU, 3 Größen); Start = 0 (LoRA und FF), Gradientenfluss (am Start nur D3 bzw. B); Matmul-FLOPs der Formel = `FlopCounterMode`; Einbau in ein 2-Lagen-Llama (Basis eingefroren, 2 × Lagen Adapter, Start-Logits = Basis für alle 4 Arme, Seed-Reproduzierbarkeit der Initialisierung, Neurechnen des Adapterzweigs ändert den Gradienten nicht); Training (alle 4 Arme lernen auf einer verschobenen Markov-Quelle), **Wiederaufnahme** (simulierter Abbruch mitten in der Aufgabe, danach identischer Verlust wie ungestört; fremder Checkpoint wird ignoriert; Checkpoint nach Ende gelöscht), Datenreihenfolge und Permutation der NK, **NK trennt** echtes von permutiertem Training, Divergenzpfad; **alle Urteilszweige** (STRUKTUR_BESSER, H0, HU je H1/H2; Holm; NK, PK, Budget (knapp ok / verletzt), Divergenz eigener/fremder Arm, Kollaps, fehlender Arm, n=1, Vorzeichenkonvention); Kostenschätzung und Seeds (frisch gegen `seeds.json`, Blockregeln, eingetragen); **ganze Pipeline** (Tuning mit Gitterverlängerung, Messung, NK, Basis, Auswertung, Urteil) auf dem winzigen Modell, Wiederaufnahme aus der Zwischendatei, fremde Zwischendatei wird abgelehnt, Pool mit 2 Arbeitern (spawn) liefert dasselbe wie der Hauptprozess. Braucht `transformers` (fehlt es, wird der Vortest wie bei fehlenden Daten übersprungen). Nicht testbar im Container: CUDA-Pfad (je GPU ein Arbeiter, bf16, Checkpoint-Neurechnen), Laufzeit.
- **Aufgaben:** Tuning mindestens 4 Arme × 4 Raten = 16 Aufgaben à 1.500 Schritte (plus Verlängerungsrunden), Messung 4 Arme × 5 Seeds = 20 Aufgaben à 6.000 Schritte, NK 2 Arme × 2 Seeds = 4 Aufgaben à 1.500 Schritte, 1 Basis-Auswertung. 1 Aufgabe je GPU (4 je Knoten), längste zuerst.
- **Laufzeit und GPU-Stunden (`kosten_schaetzung()`, LPT auf 4 GPUs, +15 % Aufschlag für Laden/Bewertung; LoRA 13.400 Tokens/s gemessen, FF-Durchsatz Annahme):**

| Annahme FF/LoRA-Durchsatz | GPU-Stunden gesamt (Mess + NK + Tuning) | Wandzeit 4 A100 | längste Aufgabe |
|---|---|---|---|
| 1,0 | 16,4 (12,2 + 0,7 + 3,4) | 4,1 h | 0,6 h |
| **0,6 (Planwert)** | **21,5 (16,1 + 0,9 + 4,4)** | **5,4 h** | 1,0 h |
| 0,45 | 25,7 (19,4 + 1,0 + 5,2) | 6,5 h | 1,3 h |

  Passt in ein 24-h-Limit; ein Knoten (4 GPUs) genügt. Checkpoint alle 500 Schritte (≈ 3–4 min Verlust bei Abbruch), je Checkpoint wenige MB.
- **Start (auf Raven, durch Malte):**
  1. `cd ~/qire && git pull --no-rebase origin main`; `bash MPI/daten_i043.sh` (Login-Knoten, einmalig, ca. 5–15 min, Download 0,8–1,5 GB).
  2. Rauchtest (nur Tuning-Seed 2692, echte Daten/Modell, wenige Schritte; misst Tokens/s je Arm): `QIRE_ZEIT=01:00:00 MPI/slurm/starte.sh gpulauf I-043-1B --schnell`; Ergebnis `ergebnisse/I-043-1B-schnell__*.json` ansehen (nur Pipeline und Durchsatz, keine Befunde lesen).
  3. Volllauf: `MPI/slurm/starte.sh gpulauf I-043-1B --kette 3` (`gpu_lauf.sbatch`: Partition gpu, Account msp_gpu, `gpu:a100:4`, venv `~/venvs/qire-gpu`, `LD_PRELOAD` libgomp, HF offline; Requeue + Wiederaufnahme wie `cpu_lauf.sbatch`). Zwischenstände (`_zwischen_I-043-1B.json`) per `MPI/uebertragen.sh zurueck` holen und committen.
  **Rauchtest 29.10.2026 (Raven, Job 31588776, 5 min 32 s, nur Tuning-Seed, keine Befunde gelesen):** Vortest auf der GPU bestanden, alle Arme trainierbar und endlich. Gemessen (A100 40 GB, Batch 8 × 512): L16 ≈ 19.200 Tokens/s, L_budget ≈ 21.100, FF ≈ 10.500, FF_gelu ≈ 10.800 (FF ≈ 55 % von LoRA; Annahme war 60 % von 13.400, die Kostenschätzung von 21,5 GPU-h / 5,4 h Wandzeit ist damit konservativ). Höchster Speicher 8,9 GB je GPU in allen Armen, Rückfall `I043_MIKRO` nicht nötig. Keine Änderung an Modul oder Vorregistrierung.
  **Volllauf gestartet 29.10.2026 (Freigabe Malte 28.10.):** `MPI/slurm/starte.sh gpulauf I-043-1B --kette 3`, Jobs 31632289–31632291; am 30.10. nach 26 h Wartezeit storniert und mit 8 h je Glied neu eingereicht (`QIRE_ZEIT=08:00:00 … --kette 3`), Jobs 31678690–31678692.

## 27.10.2026 — I-047 „Tensornetz-FFN (MPS/Tensor-Train) im Sprachmodell bei gleichen FLOPs“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)

Anlass: I-045-v4 zeigte, dass Fastfood + z² bei gleichem Rechenaufwand klar gegen dichte (h = 580) und Niedrigrang-FFN (Rang 116) verliert; Fastfood spart nur Speicher. Hier: ein **Tensornetz aus der Quanten-Vielteilchenphysik** (Matrix-Produkt-Operator, MPO = Tensor-Train-Matrix mit Bonddimension χ), das Parameter **und** FLOPs spart. Neues **Modul `abteilungen/struktur_tt.py`** (Funktion `lauf`, Agenda-Kennung `I-047`), das die Bausteine von `struktur_sprache.py` importiert (Daten, Modell, Training, Checkpoint, Auswertung); `struktur_sprache.py` bleibt unverändert (die TT-Arme werden beim Import über `baue_ffn` angebunden, die Arbeiter liegen im neuen Modul). Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil. **Freigabe Malte 27.10. nach Ermessen. Kein Messseed gerechnet, Lauf nicht gestartet.** Gerechnet wird auf MPCDF Raven.

- **Literatur (geprüft):** Oseledets 2011, „Tensor-Train Decomposition“, SIAM J. Sci. Comput. 33(5); Novikov, Podoprikhin, Osokin, Vetrov 2015, „Tensorizing Neural Networks“, arXiv:1509.06569 (TT-Layer statt voll verbundener Schicht); Schollwöck 2011, DMRG im Matrix-Produkt-Zustands-Bild, Ann. Phys. 326 (aus dem Gedächtnis, vor Verwendung in der Arbeit prüfen); verwandt: Ma et al. 2019, „A Tensorized Transformer for Language Modeling“, NeurIPS 2019, arXiv:1906.09777 (Block-Term-Zerlegung, nicht reines TT; Zahlen nicht übernommen). Neuheit ist nicht das Ziel (CLAUDE.md, 07.10.).
- **Faktorisierung (d = 512):** 512 = 8·8·8; verdeckte Breite 2048 = 16·16·8. W1: Moden (8,8,8) → (16,16,8); W2: (16,16,8) → (8,8,8). Kerne G_k[r_{k−1}, n_k, m_k, r_k], Ränge (1, χ, χ, 1), dichter Bias je Matrix. Kontraktion von links nach rechts, ein Matmul je Kern; FLOPs je Token = Σ_k 2·(m_1…m_{k−1})·(m_k r_k)·(r_{k−1} n_k)·(n_{k+1}…n_K), im Vortest gegen `torch.utils.flop_counter` bestätigt. Die Reihenfolge (16,16,8) statt (8,16,16) hat dieselben FLOPs und Parameter, war aber im Messtest etwa 30 % schneller. Initialisierung: Kerne normalverteilt, so dass die Gesamtmatrix die Varianz 1/(3·N_ein) hat (wie nn.Linear).
- **χ-Wahl:** Suche über 2-, 3- und 4-Kern-Zerlegungen: Beim FLOP-Budget von Sz/Df (1.187.840 je Lage) landet jede vernünftige Zerlegung bei **χ = 4–5**. Mit 8·8·8 / 16·16·8 gibt χ = 4 genau −3,4 %, χ = 5 wären +41 %. Daher **χ = 4**; das ist ein kleiner Rang (ehrlich: die FLOP-Gleichheit erzwingt hier eine sehr stark komprimierte Matrix).
- **Arme (nur die FFN verschieden; d = 512, 4 Lagen; Parameter/FLOPs exakt gezählt):**

| Arm | Form | FFN-Param. | FFN-FLOPs/Token | rel. zu Sz | Rolle |
|---|---|---|---|---|---|
| **TT_z2** | TT χ=4 + z² | 32.768 | 4.587.520 | 0,966 | geprüfter Arm (H1, H2, H3) |
| TT_gelu | TT χ=4 + GELU | 32.768 | 4.587.520 | 0,966 | H3 (trägt das Quadrat?) |
| TT_z2_klein | TT χ=2 + z² | 17.408 | 1.507.328 | 0,317 | beschreibend (kein ganzzahliges χ trifft ¼; χ=2 ≈ ⅓) |
| Df_z2 | dicht h=580 + z² | 2.380.048 | 4.751.360 | 1,000 | beschreibend (v4) |
| **Df_gelu** | dicht h=580 + GELU | 2.380.048 | 4.751.360 | 1,000 | **bester v4-Gegner (H1)** |
| **Lk_z2** | Rang 116, Breite 2048 + z² | 2.385.920 | 4.751.360 | 1,000 | Gegner H2 (v4) |
| Sz | Fastfood + z² | 43.008 | 4.751.360 | 1,000 | Bezug zu v4, beschreibend |

  TT_z2 liegt mit −3,4 % innerhalb der Vorgabe ±5 % gegen Sz, Df und Lk (im Vortest einzeln geprüft) und hat 73-mal weniger FFN-Parameter als Df/Lk und weniger als Sz.
- **Hypothesen (gepaarter einseitiger t-Test, n = 8, T = 16000, d = 512, Differenz Referenz − TT_z2 je Seed in bpc; Holm über H1, H2; α = 0,05; Wilcoxon beschreibend):**
  - **H1** TT_z2 < Df_gelu: TT_BESSER | H0 (Df_gelu sicher besser) | HU.
  - **H2** TT_z2 < Lk_z2: TT_BESSER | H0 (Lk_z2 sicher besser) | HU.
  - **H3** (beschreibend, zweiseitig, **nicht** in Holm, α = 0,05) TT_gelu − TT_z2 bei T = 16000: QUADRAT_TRAEGT | GELU_BESSER | HU.
  - Beschreibend: alle Arme × T, Abstände zu Df_gelu und Sz, Pareto (bpc × FFN-Parameter × Zeit/Token), FLOPs, **gemessene Inferenzzeit je Token** (Einzelprozess, 1 Thread), Trainingszeit, Divergenzrate, Lernraten.
- **Divergenz/Kollaps/NK wie v4:** Seed divergiert bei nicht endlichem Verlust oder End-bpc ≥ Unigramm; Kollaps = Median + 0,2 bpc; Seeds bleiben in allen Zahlen; beteiligte Hypothese = HU. NK: TT_z2 und Df_gelu, 1000 Schritte, permutierte Trainingsbytes, Seeds 2688/2689, bestanden bei mittlerem Test-bpc ≥ 0,9 × Unigramm (4,743), sonst alles HU.
- **Seeds:** Messung **2680–2687**, NK **2688–2689**, Tuning **2693** (`seeds_pruefen.py --neu` geprüft, in `seeds.json` eingetragen).
- **Lernrate:** je Arm auf dem Tuning-Seed bei **T = 4000** (`gittersuche_stabil`, Gitter 5e-4/1,5e-3/4,5e-3, Faktor 3, beidseitig verlängerbar, Score 1 − bpc/8). **Vorbehalt (wie v4):** die Rate wird nur bei T = 4000 gesucht und für T = 16000 übernommen; v4 zeigte bei T = 16000 Auffälligkeiten (schmale dichte FFN besser als volle Breite), eine zu hohe Rate bei 16000 Schritten ist möglich. Eine Rate, die für TT bei 16000 nicht passt, würde TT benachteiligen. Beschreibend vermerkt, nicht korrigiert.
- **Ehrliche Erwartung vorab (keine Befunde):** **H1 und H2 eher H0.** Mit χ = 4 ist die FFN stark komprimiert (32.768 statt 2,4 Mio. Parameter); in v4 verlor schon Sz (43 k) um 0,08–0,09 bpc, und TT_z2 hat noch weniger Parameter, aber eine andere Struktur. Möglich ist, dass die TT-Struktur besser ist als Fastfood (Parameter im Kern lernbar statt fester Mischung), aber ein Sieg über dichte h = 580 bei gleichen FLOPs ist unwahrscheinlich. H3 offen (z² half in v2/v3 bei Struktur-FFN bei knappem Training). **Zeit:** Die TT-Kontraktion besteht aus kleinen Matmuls und ist auf der CPU deutlich langsamer als FLOP-gleiche dichte Matmuls (Messung unten: etwa 2,4-fache Trainingszeit); „FLOP-gleich“ heißt hier nicht „zeit-gleich“. Wahrscheinlichster Befund: TT spart Parameter, aber nicht Genauigkeit oder Zeit bei gleichem Rechenaufwand.
- **Aufgabenzahl:** 7 Arme × 2 T × 8 Seeds = 112 Messaufgaben + 4 NK = **116**; Tuning 7 Arme × mindestens 3 Raten à 4000 Schritte.
- **Laufzeit (Container, 27.10., 1 Thread, Median über 15 Schritte, Maximum zweier Messungen, Rechner zeitweise durch andere Prozesse belastet = konservativ), s je Schritt:** TT_z2 1,41, TT_gelu 1,23, TT_z2_klein 0,81, Df_z2 0,59, Df_gelu 0,59, Lk_z2 0,74, Sz 0,90. `kosten_schaetzung_tt()` (LPT auf 72 Prozessen, Tuning 4,5 Raten je Arm in 2 Runden, Überhang 30 s je Aufgabe):

| Aufschlag | Kernstunden (Mess + Tuning) | längste Aufgabe (TT_z2, T = 16000) | Wandzeit bei 72 Prozessen |
|---|---|---|---|
| 1,0 | 312 (281 + 32) | 6,3 h | 9,4 h |
| **1,3** | **406 (365 + 41)** | **8,2 h** | **12,2 h** |
| 1,5 | 468 (421 + 47) | 9,4 h | 14,1 h |

  Passt in das 24-h-Limit; Checkpoint alle 2000 Schritte, lange Aufgaben (T = 16000, TT_z2 zuerst) starten zuerst.
- **Vortest bestanden (`struktur_tt.vortest`, ca. 150 s):** TT-Rekonstruktion (TT-SVD mit vollem Rang == dichte Matrix, W1 und W2 in Originalgröße, Forward == nn.Linear; χ = 4 abgeschnitten: Forward == x·dense()); Index-Konvention gegen die explizite Summe Σ_ab G1·G2·G3; Form, Kausalität, Köpfe aller 7 Arme; Faktorisierung und Ränge; Parameter exakt (Formel = Zählung = Handrechnung 32.768); FLOPs (Formel = Modulzählung = PyTorch-FlopCounter; Df/Lk exakt gleich Sz; TT_z2 und TT_gelu ±5 % gegen Sz, Df_gelu und Lk_z2; χ = 5 würde ±5 % überschreiten); Initialisierungsvarianz; Gradient auf allen Kernen; Trainierbarkeit aller Arme; Seeds frisch; Aufgabenzahl 116 und Reihenfolge; Laufzeitplan < 24 h (auch Aufschlag 1,5); Divergenz-Pfad; Checkpoint-Fortsetzung (TT_z2) mit exakt gleichem bpc, fremder Checkpoint ignoriert; Wiederaufnahme je Aufgabe und im Tuning; Prozesspool (spawn) kennt die TT-Arme; **alle Urteilszweige erzwungen** (H1/H2 TT_BESSER, H0, HU; H3 QUADRAT_TRAEGT, GELU_BESSER, HU; NK durchgefallen, Divergenz, Kollaps, fehlende Zellen). Registriert in `tests/test_vortests.py` als langsam.
- **Rauchtest (nur Tuning-Seed 2693, kleine Daten, 20/40 Schritte, 1 Prozess, `nice -n 19`, direkt über `struktur_tt.lauf(schnell=True)`, nicht über `direktor.py lauf --schnell`):** nur Pipeline geprüft, Ergebnis verworfen.
- **Status:** `agenda.json` „offen, Lauf auf MPCDF Raven“. **Start (auf Raven):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-047` (bei Abbruch dasselbe Kommando erneut; Wiederaufnahme in `ergebnisse/_zwischen_I-047.json`, Checkpoints in `ergebnisse/_ckpt_I-047/`; Zwischenstände committen).

## 27.10.2026 — I-049 „Multiskala (Hourglass) und diagonale komplexe Rekurrenz (LRU) im Byte-Sprachmodell bei gleichen FLOPs“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)

Anlass: Ideenwelle 27.10. (SYNTHESE, Rang 2 und 7; Berichte `r2_bericht.md`, `w10_bericht.md`, Skript `r2/hourglass_lru.py`). Rauchtest r2 (nur 190 Schritte, Tuning-Seeds 975–977, Lernrate nicht getunt): Hourglass+LRU 3,372 ± 0,008 bpc gegen flach FLOP-gleich 3,703 ± 0,010, bei weniger FLOPs. Die Berichte selbst halten den Frühregime-Effekt für die wahrscheinlichste Erklärung (I-044/I-045-Lehre). Dieser Lauf prüft das mit vollem Training. Neues **Modul `abteilungen/multiskala_lru.py`** (Funktion `lauf`, Agenda-Kennung `I-049`); es importiert Daten, Split, bpc, Unigramm-Entropie, Statistik und Checkpoint-Bausteine aus `struktur_sprache.py` (unverändert) und hat ein eigenes Modell (Kontext 256, d = 128). Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil. **Freigabe Malte 27.10. („mach alle“). Kein Messseed gerechnet, Lauf nicht gestartet.** Gerechnet wird auf MPCDF Raven.

- **Literatur (nur Bekanntes, Neuheit ist nicht das Ziel; aus dem Gedächtnis, vor Verwendung in der Arbeit am Original prüfen):** Nawrot et al. 2022, „Hierarchical Transformers Are More Efficient Language Models“ (Findings of NAACL; Hourglass mit kausal verschobenem Pooling); Dai et al. 2020, Funnel-Transformer (NeurIPS); Yu et al. 2023, MegaByte (NeurIPS); Orvieto et al. 2023, „Resurrecting Recurrent Neural Networks for Long Sequences“ (ICML; LRU: λ = exp(−exp ν + i·exp θ), Normierung γ = √(1−|λ|²)); Gu et al. 2022, S4D (NeurIPS). Quanten-/Vielteilchenbezug nur als **Analogie**: Coarse-Graining/Renormierungsgruppe (Mehta/Schwab 2014, arXiv:1410.3831) für das Pooling, Lindblad-Dynamik (Rotation + Dämpfung) für den Betrag/Phase-Aufbau von λ. Kein Beweis, nur Motivation.
- **Modell (alle Arme):** Decoder-Transformer, Pre-LayerNorm, FFN 4d mit GELU, 4 Köpfe, **Kontext 256**, gelernte Positionen, Ausgabematrix = Einbettung (gebunden). Daten, fester Split und Test-bpc wie `struktur_sprache.py` (UD_German-GSD, Byte-Ebene; train 1.614.280 / dev 73.794 / test 99.487 Bytes; Test-bpc über alle nicht überlappenden 256er-Fenster des gesamten Testsatzes; Unigramm-Entropie 4,743). Training: Batch 8 × 256 = 2048 Bytes je Schritt, Adam, 5 % Aufwärmen, Kosinus, Clip 1,0. **T ∈ {2000, 8000, 16000} = 2,5 / 10,1 / 20,3 Epochen** (T = 16000 wiederholt jedes Trainingsbyte etwa 20-mal: Überanpassung möglich, daher wird der Train-bpc (erste 65.536 Trainingsbytes, Eval-Modus) je Lauf mitgemessen).
- **Hourglass (HG):** Vorlage (voll, Kontext 256) → Pooling ×4 → 4 Mittellagen auf T/4 = 64 Positionen → Upsampling (Linear + Wiederholen) + Skip → Nachlage. **Kausal:** 3 Nullen links, dann Mittel über Gruppen von 4 (Kurz-Token j deckt die Positionen 4j−3…4j); Position t nutzt Kurz-Token ⌊t/4⌋, das nur Positionen ≤ t sieht. Im Vortest an den Stellen t = 60, 100, 101, 102, 103, 255 geprüft (Änderung an Byte t ändert Ausgaben < t um < 1e-5, ab t > 1e-6).
- **LRU:** diagonale komplexe Rekurrenz h_t = λ⊙h_{t−1} + γ⊙(B x_t), Zustand N = d = 128, Ausgabe Re(C h); λ = exp(−exp ν + i·exp θ), Init |λ| ∈ [0,9; 0,999], θ ∈ [0, 2π/10]; parallel per FFT-Faltung (Länge 2T). Im Vortest gegen die naive Schleife bestätigt. Statt der Attention in Lage 0 (Vorlage bei HGLRU); alle Parameter, auch ν und θ, haben dieselbe Lernrate (wie r2; ehrlicher Vorbehalt: ν/θ sind empfindlich, die Rate wird je Arm gesucht).
- **Arme (7; Parameter und FLOPs exakt gezählt, FLOPs = Vorwärts je Token, 1 Flop = 1 Multiplikation oder Addition, Attention-Scores kausal gemittelt (T+1)/2, LRU-Rekurrenz ideal O(N); Einbettung, LayerNorm, Aktivierung, Pooling ungezählt):**

| Arm | Form | Parameter | MFLOPs/Token | rel. zu HGLRU | Rolle |
|---|---|---|---|---|---|
| F4 | flach, 4 Lagen, d = 128 | 858.880 | 1,902 | +42,2 % | Referenz |
| **FF** | flach, **3 Lagen, d = 124** | 622.108 | 1,362 | **+1,9 %** | **FLOP-gleich, Gegner H1** (flach hat leicht MEHR FLOPs: konservativ für H1) |
| FF4 | flach, 4 Lagen, d = 104 | 578.032 | 1,305 | −2,4 % | zweites FLOP-gleiches Flachmodell (andere Tiefe/Breite-Aufteilung), beschreibend |
| FP | flach, 6 Lagen, d = 128 | 1.255.424 | 2,820 | +110,9 % | **parametergleich** zu HGLRU (−1,3 %), beschreibend |
| HG | Hourglass (Pool ×4) | 1.272.192 | 1,402 | +4,8 % | Komponente |
| LRU | flach wie F4, LRU in Lage 0 | 858.624 | 1,837 | +37,4 % | Komponente |
| **HGLRU** | Hourglass + LRU in der Vorlage | 1.271.936 | 1,337 | 0 | **geprüfter Arm** |

  FLOP-Gleichheit FF/FF4 gegen HGLRU: ±3 % (Vortest). Die Wahl **FF = 3 Lagen, d = 124** (nicht 4 Lagen) beruht darauf, dass keine 4-Lagen-Breite mit durch 4 teilbarem d innerhalb von ±2,4 % liegt und 3 Lagen in r2 als FLOP-gleicher Gegner dienten; weil die Tiefe/Breite-Aufteilung eine Freiheit des Gegners ist, läuft FF4 (4 Lagen) mit und wird beschreibend gemeldet. Die reale FFT-Faltung kostet gegenüber der idealen Zählung +1,7 % (`mit_fft`, im Ergebnis ausgewiesen); die Matmul-Zählung stimmt exakt mit `torch.utils.flop_counter` überein (der Zähler erfasst die Attention-Scores nicht, diese werden analytisch ergänzt und im Vortest nachgerechnet).
- **Hypothesen (gepaarter einseitiger t-Test, n = 10, T = 16000; V = bpc(FF) − bpc(HGLRU) je Seed, positiv = HGLRU besser; α = 0,05; Holm über die Familie {H1}, d. h. unverändert):**
  - **H1** V ≥ 0,03 bpc: **HGLRU_BESSER** (Mittel von V − 0,03 > 0 gesichert) | **H0** (V < 0,03 bpc gesichert; auch wenn HGLRU im Mittel besser ist) | **HU**.
  - **H2** (beschreibend, Frühregime-Prüfung, zweiseitig, **nicht** in Holm, α = 0,05): Δ = V(T = 16000) − V(T = 2000) je Seed (gepaart, dieselben Seeds): **SCHRUMPFT** (Δ < 0, p < α) | **WAECHST** (Δ > 0, p < α) | **HU**.
  - Beschreibend: alle Arme × T (bpc), V auch bei T = 8000 und gegen FF4, F4, FP; Trend V(16000) − V(8000); Komponenten (LRU gegen F4, HG gegen FF/FF4/F4, HGLRU gegen HG und LRU); FLOPs/Token (ideal und mit FFT), Parameter, **gemessene Inferenzzeit µs/Token** (Einzelprozess, 1 Thread), Trainingszeit, Train-bpc, Divergenzrate, Lernraten; Pareto bpc × FLOPs × µs/Token bei T = 16000.
  - Pooling-Paarung: Alle Arme sehen bei gleichem Seed dieselbe Folge von Trainingsfenstern (Generator hängt nur vom Seed ab), die Differenzen sind daher je Seed gepaart; Modellinitialisierung hängt vom Seed ab.
- **Divergenz/Kollaps/NK wie I-045-v4:** Seed divergiert bei nicht endlichem Verlust (bpc := 8) oder End-bpc ≥ Unigramm-Entropie; Kollaps = Median + 0,2 bpc (je Zelle Arm × T); Seeds bleiben in allen Zahlen; jede beteiligte Hypothese = HU (H1: FF und HGLRU bei 16000; H2: beide bei 2000 und 16000). **NK:** HGLRU und F4, 1000 Schritte, **permutierte Trainingsbytes**, Seeds 2910/2911, Lernrate des jeweiligen Arms bei T = 2000, bestanden bei mittlerem Test-bpc ≥ 0,9 × Unigramm-Entropie (4,743), sonst alles HU. HGLRU enthält beide Leckquellen (Pooling-Verschiebung und FFT-Faltung); ein Zukunftsleck würde die Schwelle unterschreiten.
- **Seeds:** Messung **2900–2909** (10), NK **2910–2911**, Tuning und Rauchtest **2990** (`werkzeuge/seeds_pruefen.py --neu` geprüft: frei; in `seeds.json` eintragen).
- **Lernrate:** **je (Arm, T)** auf dem Tuning-Seed 2990 bei der **vollen Schrittzahl T** auf der Validierung (erste 65.536 Bytes von dev), `gittersuche_stabil` (Stabilitätsabstand), Gitter 1e-3 / 3e-3 / 9e-3, Faktor 3, in beide Richtungen automatisch verlängerbar, höchstens 3 Runden (danach Notfallregel von `waehle_rate`, am Rand vermerkt), Score 1 − bpc/8. Jede Tuning-Aufgabe ist einzeln wiederaufnehmbar. Vorbehalt: eine einzige Tuning-Seed (wie v4); die Rate gilt für alle Mess-Seeds der Zelle. Ehrlich: Die Lernrate wird je (Arm, T) gewählt, also hat jeder Arm in jeder Trainingslänge die Chance auf seine eigene Rate; dadurch wird das r2-Defizit (nicht getunt) behoben.
- **Ehrliche Erwartung vorab (keine Befunde):** **H1 eher H0 oder HU** (Wahrscheinlichkeit für HGLRU_BESSER ≈ 35 %): Der LRU-Vorsprung von −0,29 bpc in r2 war ein Optimierungsvorteil im Frühregime; bei 8000–16000 Schritten dürfte flach aufholen. Für HGLRU spricht, dass Hourglass die gesparten FLOPs strukturell einsetzt (nur 4 von 6 Lagen arbeiten auf T/4) und lokale Rekurrenz bei kleinem Modell/Korpus ein sinnvoller Prior bleibt. **H2 eher SCHRUMPFT** (≈ 70 %), das wäre die Frühregime-Erklärung; WAECHST wäre überraschend. Mit n = 10 und einer Streuung gepaarter Differenzen von etwa 0,02 bpc (r2: 0,016–0,058 für HG gegen F3) wird eine Marge von 0,03 bei einem mittleren Vorsprung ab etwa 0,042 bpc gesichert. Wahrscheinlichster Befund: „Hourglass+LRU ist bei kurzem Training (T = 2000) klar besser, der Vorsprung schrumpft mit T und liegt bei T = 16000 nahe der Marge.“ **Zeit:** HGLRU spart FLOPs, aber nicht unbedingt Zeit: Container-Messung 27.10. (Inferenz, 1 Thread, Batch 8 × 256): FF 21–22, FF4 25–26, HG 23–25, **HGLRU 27–29**, F4 30–31, LRU 36, FP 46–48 µs/Token; „FLOP-gleich“ heißt hier nicht „zeit-gleich“ (kleine Matmuls, FFT, Pooling).
- **Aufgabenzahl:** 7 Arme × 3 T × 10 Seeds = 210 Messaufgaben + 4 NK = **214**; Tuning: 21 Schlüssel (Arm, T) × mindestens 3 Raten, Verlängerung nach Bedarf (Erwartung 4,5 Raten je Schlüssel, höchstens 3 Runden).
- **Laufzeit (Container, 27.10., 1 Thread, Median über 15 Schritte, Maximum dreier Messungen), s je Schritt:** F4 0,21, FF 0,17, FF4 0,19, FP 0,33, HG 0,16, LRU 0,24, HGLRU 0,17. `kosten_schaetzung_ml()` (LPT auf 72 Prozessen, Tuning 4,5 Raten je Schlüssel, Wandzeit des Tunings = erste Runde in LPT + 2 weitere Runden à längste Aufgabe, Überhang 30 s je Aufgabe):

| Aufschlag | Kernstunden (Mess + Tuning) | längste Aufgabe (FP, T = 16000) | Wandzeit bei 72 Prozessen (Tuning + Messung) |
|---|---|---|---|
| 1,0 | 157 (108 + 49) | 1,5 h | 6,0 h |
| **1,3** | **203 (140 + 63)** | **1,9 h** | **7,8 h** (Tuning 5,7 + Messung 2,1) |
| 1,5 | 234 (161 + 72) | 2,2 h | 9,0 h |

  Passt mit großem Abstand in das 24-h-Limit; Checkpoint alle 2000 Schritte, teuerste Aufgaben zuerst. Das Tuning ist der längere Teil, weil jede Runde so lang wie die längste Aufgabe ist; bei Abbruch bleibt nichts verloren (Wiederaufnahme auch im Tuning).
- **Wiederaufnahme (Pflicht):** je Aufgabe (Arm, T, Seed) in `ergebnisse/_zwischen_I-049.json` (inklusive Tuning-Aufgaben `lr|…`, jede einzeln); Checkpoint innerhalb einer Aufgabe alle 2000 Schritte in `ergebnisse/_ckpt_I-049/` (Modell, Optimierer, Plan, Schritt, Zufallszustände; nur bei passenden Metadaten verwendet, nach Ende gelöscht).
- **Vortest bestanden (`multiskala_lru.vortest`, ca. 60 s):** Form und Kausalität aller 7 Arme an 6 Stellen (auch innerhalb einer Pooling-Gruppe); LRU-FFT-Faltung == naive Rekurrenz, |λ|-Ring, Gradienten auf ν, θ, B, C; Pooling-Gruppen und Verschiebung; Parameter exakt (Zählung = Handrechnung, F4 = 858.880 wie r2), Parametergleichheit FP ±2 %; FLOP-Gleichheit FF/FF4 ±3 %, FF ≥ HGLRU (konservativ), HG/HGLRU < F4; Matmul-Zählung == `torch.utils.flop_counter` (exakt) und Formel == Matmul + Attention-Scores + Rekurrenz; Trainierbarkeit aller 7 Arme; Seeds frisch; Aufgabenzahl 214, Reihenfolge teuerste zuerst; Laufzeitplan < 24 h (auch Aufschlag 1,5); Divergenz-Pfad; Checkpoint-Fortsetzung (HGLRU) mit exakt gleichem bpc, Checkpoint mit anderer Lernrate wird ignoriert; Wiederaufnahme je Aufgabe und im Tuning; Prozesspool (spawn) rechnet HGLRU; **alle Urteilszweige erzwungen** (H1 HGLRU_BESSER, H0, HU; H2 SCHRUMPFT, WAECHST, HU; NK durchgefallen, Divergenz, Kollaps, fehlende Zellen; Marge 0,03 getrennt von 0,02).
- **Rauchtest (nur Tuning-Seed 2990, kleine Daten, Schritte 8/16/24, 1 Prozess, `nice -n 19`, direkt über `multiskala_lru.lauf(schnell=True, prozesse=1)`, ca. 7 min, nicht über `direktor.py lauf --schnell`):** Pipeline durchgelaufen (Tuning für alle 21 Schlüssel, 21 + 2 Aufgaben, Zeitmessung, Auswertung, Urteil), Ergebnis verworfen (zu wenige Schritte, n = 1).
- **Status:** `agenda.json` „offen, Lauf auf MPCDF Raven“. **Start (auf Raven):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-049` (bei Abbruch dasselbe Kommando erneut; Zwischenstände committen).

---


## 27.10.2026 — I-048 „Kompressionsstudie bei gleichen Bytes der Linearschichten (Hadamard + 2/3 Bit gegen kleines dichtes fp16, Niedrigrang, Entropie-Rang)“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)

Anlass: Synthese der Ideenwelle 27.10. (L1; Rang 1, 4, 5; Berichte `r1_bericht.md`, `w4_bericht.md`, `w5_bericht.md`, `r3_bericht.md`, Skripte r1/, w4/, w5/ auf dem Welle-Branch). Erkundung auf Tuning-Seeds: r1 (MNIST, 3 Seeds): großes Modell + Hadamard + 2 Bit 98,30 ± 0,11 % gegen klein dicht fp16 gleicher Bytes 97,90 ± 0,11 % (+0,40 pp), Zufalls-Orthogonale gleich gut wie Hadamard (98,21), Niedrigrang fp16 ≈ klein dicht; w4 (Byte-LM, nur 1200 Schritte): 8–3 Bit verlustfrei, 2 Bit mit Rotation + Clip 3,572 gegen roh + Clip 3,584 (Ausreißer-Mechanismus nicht nachgewiesen, Modell zu schwach trainiert); w5: Entropie-Rangverteilung 95,09 gegen gleichmäßig 94,52 %, aber globale Singulärwert-Schwelle ebenso gut; r3: Phasen-/Born-Idee gestrichen (reell + z² schlägt Nur-Phase bei gleichen FLOPs), daher **kein Phasen-Arm**. Neues **Modul `abteilungen/kompression_bytes.py`** (Funktion `lauf`, Agenda-Kennung `I-048`); es importiert Daten, Split, bpc, Unigramm-Entropie und Statistik aus `struktur_sprache.py` (unverändert), `_rechne`/Zwischendatei aus `struktur_gross.py`, `gittersuche_stabil` aus `labor/gemeinsam.py`; die Quantisierer (Hadamard, Zeilen-Skala per MSE-Suche) sind aus `w4_hadamard_quant.py`/`r1_gleiche_bytes.py` übernommen. Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“ (Hadamard-Gatter als Basiswechsel, Schmidt-Spektrum als Rangbudget), kein Quantenvorteil. **Das ist eine reine Speicher-/Byte-Aussage, keine FLOP-Aussage** (r1: 2,5–6× mehr MACs); Bytes und MACs werden beide ausgewiesen. **Freigabe Malte 27.10. („mach alle“). Kein Messseed gerechnet, Lauf nicht gestartet.** Gerechnet wird auf MPCDF Raven.

- **Literatur:** QuIP (Chee et al. 2023), QuIP# (Tseng et al. 2024), QuaRot (Ashkboos et al. 2024), SpinQuant (Liu et al. 2024) (Rotation vor Niedrigbit-Quantisierung; Zufalls-Orthogonale sind bei QuIP schon eine Variante); Eckart–Young; Zhang et al. 2023, AdaLoRA (Rangverteilung nach Wichtigkeit); Roy & Vetterli 2007 (effektiver Rang); alle aus dem Gedächtnis, vor Verwendung in der Arbeit prüfen. Neuheit ist nicht das Ziel (CLAUDE.md, 07.10.): Das Verfahren ist bekannt, die Studie liefert die saubere Gleiche-Bytes-Messung.
- **Datensätze und Modelle (volles Training):** **MNIST** und **Fashion-MNIST**: MLP 784-512-512-10 (ReLU), 55 000 Train / 5 000 Val / 10 000 offizieller Test (fester Split, Seeds wirken auf Initialisierung und Batchreihenfolge), **30 Epochen**, Adam, 5 % Aufwärmen + Kosinus, Batch 128, Eingang 0..1. **Byte-LM** (UD_German-GSD, Bytes, fester Split aus `struktur_sprache.py`): Decoder-Transformer **d = 128**, 4 Lagen, 2 Köpfe, FFN 4d, Kontext 128, Batch 8×128, **T = 16 000 Schritte** (≥ 8000; ≈ 10 Epochen über die Trainingsbytes, wie I-045-v4/I-047), Adam, Kosinus, 5 % Aufwärmen, Clip 1,0; Test-bpc über den ganzen Testsatz (99 487 Bytes). „Linearschichten“ = alle `nn.Linear` der Blocklagen (LM: qkv, proj, FFN a/b = 786 432 Gewichte; Bild: alle drei = 668 672 Gewichte). Einbettung, Positionen, LayerNorm bleiben in allen Armen fp und zählen nicht ins Budget; **Gesamt-Bytes** (inkl. dieser Teile, LM 102 912 B fp16 beim großen Modell) werden zusätzlich ausgewiesen.
- **Byte-Budget (je Datensatz, Bitzahl b ∈ {3, 2} Haupt; LM zusätzlich b = 4 beschreibend):** Ziel(b) = Bytes des **großen Modells mit Hadamard-Rotation** bei b Bit: b/8 B je Gewicht + 2 B Skala je Zeile + 2 B Bias je Zeile + n/8 B Vorzeichenvektor je Schicht; MNIST-Eingang 784 wird für die Rotation auf 1024 aufgefüllt (zählt mit). Ziel in Bytes: **Bild 3 Bit 301 224, 2 Bit 202 280** (4 Bit 400 168); **LM 3 Bit 313 792, 2 Bit 215 488, 4 Bit 412 096**. Alle Arme dürfen höchstens Ziel(b) haben (fp16 = 2 B je Gewicht und Bias); der rohe Quantisierer ohne Rotation und ohne Padding liegt knapp darunter (Bild 2 Bit 171 304, LM 215 040). Orth-Kontrolle mit denselben Bytes angesetzt (Q aus dem Seed erzeugbar), hat aber n² statt n·log₂n Zusatzoperationen (ausgewiesen: Bild 1 572 864 Zusatz-MACs gegen 19 456 Additionen, LM 1 245 184 gegen 29 184).
- **Arme je Budget:** **roh** (groß, nachträglich roh quantisiert + Clip: Skala je Zeile per MSE-Gittersuche 13 Werte 0,4–1,0 × max), **had** (groß, Hadamard H·D/√n, D zufällige Vorzeichen je Schicht und Seed, + Clip; Hauptarm), **orth** (groß, Haar-Zufalls-Orthogonale per QR + Clip; Kontrolle), **klein** (dichtes fp16-Modell von Grund auf, **Form/Breite getunt**: Bild flach 1 verdeckte Schicht / zwei (h,h) / Trichter (h, h/2); LM d = 64 mit angepasster FFN-Breite / d = 48 mit angepasster FFN-Breite / d = 64 mit 2 Lagen; jeweils die größte Breite ≤ Ziel; Bsp. Bild 2 Bit: flach h = 127, zwei h = 111, Trichter 119/59; LM 2 Bit: d64 f = 72, d48 f = 176, d64L2 f = 288), **nr** (Niedrigrang fp16 W = U V von Grund auf, gleicher Rang in allen Linearschichten, größter Rang ≤ Ziel, Rest +1 nach Kosten; Bild: letzte Schicht 512×10 dicht; LM 2 Bit Rang ≈ 12–14, 3 Bit ≈ 18–20), **svd_gleich** und **svd_entropie** (Nachkompression des fertig trainierten großen fp32-Modells: Truncated-SVD, fp16, dann Nachtraining; gleich = gleicher Rang je Matrix (+Rest); entropie = Rang je Matrix ∝ exp(S) mit S = −Σ p ln p, p = s²/Σs² (Schmidt-Spektrum), Wasserfüllen mit Obergrenze min(o,i), Rest nach größtem Bruchteil; gleiche Parameter auf 1 % geprüft). Beschreibend: **fp** (großes fp32, Bezug), **ref64** (LM d = 64, FFN 4d, fp16, 397 824 B: nicht budgetgleich für 2/3 Bit, aber gleich-Byte-Gegner für 4 Bit), LM 4 Bit roh/had/orth. Kein Phasen-/Born-Arm (r3).
- **Lernrate/Form je Arm auf der Validierung des Tuning-Seeds 2890** (`gittersuche_stabil`, Stabilitätsabstand, Score = Val-Acc bzw. 1 − bpc/8, Gitter 3e-4/1e-3/3e-3, Faktor 3, beidseitig verlängerbar, Kollaps-Abstand 0,02): Phase A (parallel) **gross** (nach fp-Validierung; die quantisierten Arme erben die Rate, konservativ gegen H1), **klein** je Form und Bit (danach beste Form nach Val bei ihrer Rate), **nr** je Bit, **ref64**; Phase B: Nachtraining **svd_gleich/svd_entropie** je Bit (eigene Rate, Gitter 1e-4/3e-4/1e-3), je Variante gleiche Suchmühe. Die Rate wird bei der vollen Schrittzahl gesucht und für alle Mess-Seeds übernommen. Nachtraining: Bild 5 Epochen, LM 2000 Schritte (Aufwärmen/Kosinus wie oben). Vorbehalt: eine einzige Tuning-Seed (wie v4).
- **Hypothesen (Metrik: Bild Test-Genauigkeit in pp, LM Test-bpc; „Vorsprung“ je Seed so gepaart, dass positiv = erstgenannter Arm besser; gepaarter t-Test, n = 10, α = 0,05; Wilcoxon beschreibend):**
  - **H1** (Holm über die 3 Datensätze, 2 Bit): had ≥ klein + Rand, also Vorsprung(had, klein) **> 0,2 pp** (MNIST, Fashion) bzw. **> 0,02 bpc** (LM); einseitig gegen den Rand. **HADAMARD_BESSER** | **H0** (Vorsprung sicher ≤ Rand, p_klein < α/2) | **HU**.
  - **H2** (Holm über 6 Zellen = 3 Datensätze × {3, 2} Bit): had ≡ orth, **TOST** mit Rand **±0,2 pp** bzw. **±0,02 bpc**. **AEQUIVALENT** | **UNTERSCHIEDLICH** (zweiseitig p < α, nicht äquivalent) | **HU**.
  - **H3** (Holm über 6 Zellen): svd_entropie besser als svd_gleich bei gleichen Parametern (Rand 0, einseitig). **ENTROPIE_BESSER** | **H0** (gleichmäßig sicher besser) | **HU**.
  - **H1b** (3 Bit, beschreibend, gleicher Test, kein Holm). Beschreibend sonst: alle Zellen (Mittel ± sd), Bytes (Linear und Gesamt), MACs, Zusatzoperationen, Lernraten, gewählte Formen, Ränge und effektive Ränge, Abstand roh/had/orth, nr gegen klein, svd gegen klein, LM 4 Bit had gegen ref64, Genauigkeit vor dem Nachtraining.
- **Divergenz/Kollaps:** trainierter Arm diverg (Verlust nicht endlich, Bild-Acc < 50 %, LM-bpc ≥ Unigramm-Entropie) oder Seed schlechter als Zellmedian um > 5 pp (Bild) bzw. > 0,2 bpc (LM) → beteiligte Hypothese = HU; Seeds bleiben in allen Zahlen. H3 ist außerdem HU, wenn die Parameter von svd_entropie/svd_gleich um mehr als 1 % abweichen.
- **Negativkontrolle (Seeds 2810/2811, je Datensatz; gross-fp und had 2 Bit):** Bild: permutierte Trainingslabels, 2 Epochen, bestanden bei mittlerer Test-Acc ≤ 14 %; LM: permutierte Trainingsbytes, 1000 Schritte, bestanden bei mittlerem Test-bpc ≥ 0,9 × Unigramm-Entropie. Durchgefallen → alle Hypothesen dieses Datensatzes = HU.
- **Seeds:** Messung **2800–2809** (10), NK **2810–2811**, Tuning und Rauchtest **2890** (frisch gegen `_BELEGT` im Modul geprüft; vor Start `werkzeuge/seeds_pruefen.py` laufen lassen; Einträge siehe (c)).
- **Aufgabenzahl:** Stufe 1 (gross mit allen Quant-Armen + klein + nr + ref64): 3 Datensätze × 10 Seeds × (1 + 2·2) + 10 ref64 + 6 NK = **166**; Stufe 2 (svd: 3 × 10 × 2 Bit × 2 Varianten, benutzt die in Stufe 1 gespeicherten Gross-Modelle) = **120**; zusammen **286** Aufgaben. Tuning: Phase A 28 Schlüssel (Bild 2 × 9, LM 10), Phase B 12 Schlüssel, je mindestens 3 Raten.
- **Wiederaufnahme/Checkpoints:** je Aufgabe in `ergebnisse/_zwischen_I-048.json`; im Training Checkpoint alle 1000 (Bild) bzw. 2000 (LM) Schritte in `ergebnisse/_ckpt_I-048/ckpt/` (Modell, Optimierer, Plan, Generator; fremde Metadaten werden ignoriert); fertige Gross-Modelle in `ergebnisse/_ckpt_I-048/modelle/` (werden von Stufe 2 und vom Tuning B geladen; fehlt eine Datei, wird neu trainiert).
- **Laufzeit (Container 27.10., 1 Thread, Median):** LM gross 0,083 s/Schritt (Konstante 0,09), klein 0,031 (0,05), ref64 0,035 (0,04); Bild gross 3,45 s/Epoche (3,5), klein 0,83 (1,2). `kosten_schaetzung()` (LPT auf 72 Prozessen, zwei Stufen nacheinander, Tuning 4,5 Raten je Schlüssel in 2 Runden, Überhang 30 s):

| Aufschlag | Kernstunden (Mess + Tuning) | längste Aufgabe | Wandzeit bei 72 Prozessen |
|---|---|---|---|
| 1,0 | 39 (24 + 15) | 0,5 h | 1,5 h |
| **1,3** | **49 (30 + 19)** | **0,6 h** | **1,9 h** |
| 1,5 | 56 (35 + 22) | 0,7 h | 2,2 h |

  Weit unter dem 24-h-Limit; die Aufgaben sind klein geschnitten (längste 0,6 h), bei 72 Prozessen sind sie nur in den ersten Minuten jeder Stufe voll ausgelastet.
- **Vortest bestanden (`kompression_bytes.vortest`, ca. 20 s):** Hadamard/Orthogonale orthogonal; Quantisierer (Stufenzahl, Fehler fällt mit Bitzahl, 8 Bit ≈ fp); Bytes (Formel = QLinear-Summe für 4/3/2 Bit, Bild und LM; LM 2 Bit = 215 040 + 448 B wie w4; orth = had); alle kleinen Formen ≤ Ziel und maximal breit; Rangverteilung (Σ ≤ P, knapp unter P, Obergrenze, Entropie gibt hoher Entropie mehr Rang); SVD mit vollem Rang = Original; effektiver Rang (I₁₀ = 10, Rang-4 ≤ 4); Niedrigrang- und svd-Arme ≤ Ziel und Parameter svd_entropie/gleich auf 1 %; Form/Kausalität/Trainierbarkeit der Modelle; Seeds frisch; Aufgabenzahl 286 und eindeutige Schlüssel; Stufenreihenfolge; Laufzeitplan < 24 h (auch Aufschlag 1,5); Divergenz-Pfad; Checkpoint-Fortsetzung (Bild und LM) mit identischen Gewichten, fremder Checkpoint ignoriert; Wiederaufnahme je Aufgabe; Gross-Modell aus Datei; Prozesspool (spawn); jede Einheit (klein, nr, svd gleich/entropie, gross); alle Urteilszweige (H1/H2/H3 jeweils positiv, H0/UNTERSCHIEDLICH, HU; NK-Fall; Divergenz; Kollaps; fehlende Zelle; Parameter ungleich; Holm-Familien 3/6/6).
- **Rauchtest (nur Tuning-Seed 2890, kleine Daten, 1 Epoche bzw. 24 Schritte, 1 Prozess, direkt über `kompression_bytes.lauf(schnell=True)`, nicht über `direktor.py lauf --schnell`):** grün in 125 s (Tuning A + B, alle Einheiten, Auswertung, Urteil); nur Pipeline geprüft, Ergebnis verworfen (alle Hypothesen HU mangels Seeds, NK-Auswertung läuft).
- **Ehrliche Erwartung vorab (keine Befunde):** **H1 wahrscheinlich HADAMARD_BESSER bei Bild** (r1 +0,4 pp bei 3 Seeds, Rand 0,2 pp ist knapp; bei Fashion offen), **im LM offen bis eher HU/H0**: Erkundung w4 zeigte nur 1200 Schritte und keine Ausreißer; bei 16 000 Schritten könnten Ausreißer entstehen (dann hilft Rotation), aber d = 64 fp16 ist dort kein budgetgleicher Gegner (er liegt bei 4 Bit), und dichte Modelle in d = 48 bis 64 mit 2/3 Bit-Budget sind schwach. **H2 wahrscheinlich AEQUIVALENT** (r1: 98,21 gegen 98,30) bei Bild; Rand ±0,2 pp bei 10 Seeds ist knapp, daher auch HU möglich. **H3 eher HU/H0** (w5: globale Schwelle ebenso gut; bei Bild nur zwei Matrizen, die Verteilung hat wenig Spielraum; im LM mit 16 Matrizen mehr). Ehrlich: Gewinn = **Bytes**, nicht FLOPs (Rotation +2,9 % (Bild) bzw. +3,7 % (LM) Additionen, die Orth-Kontrolle ein Vielfaches); die Aussage ist ausdrücklich „quanten-inspirierter Speichervorteil“.
- **Status:** `agenda.json` „offen, Lauf auf MPCDF Raven“. **Start (auf Raven):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-048` (bei Abbruch dasselbe Kommando erneut; Wiederaufnahme in `ergebnisse/_zwischen_I-048.json`, Checkpoints in `ergebnisse/_ckpt_I-048/`; Zwischenstände committen). Daten MNIST/Fashion-MNIST (`daten/mnist.npz`, `daten/fashion_mnist.npz`) und UD_German-GSD (`daten/de_gsd_*.conllu`) müssen auf Raven liegen (gitignored).


## 27.10.2026 — I-045-v5 „Nachprüfung von I-045-v3/v4: Datenmenge, Schritte, Lernrate je T, beide FLOP-Zählungen“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)

Anlass: Das Laborbuch (27.10.) nennt die Linie I-045 „abgeschlossen“ (Sz verliert bei gleichen FLOPs; schmale dichte FFN schlägt bei T = 16000 sogar die volle Breite). Die Recherchewelle vom 27.10. (w9 Punkte 1, 2, 4; w12) zeigt drei Lücken in der Prüfung: (1) **Datenregime:** T = 16000 × 8 × 128 Bytes sind 16,4 Mio Bytes auf 1.614.280 Trainingsbytes, also **10,15 Epochen** (T = 4000: 2,54; T = 1000: 0,63); „schmal schlägt breit“ kann Überanpassung sein, Train-bpc wurde nie protokolliert. (2) **Lernrate:** in v3/v4 nur bei T = 4000 gesucht und für T = 16000 übernommen (v3/v4-Optima 1,7e-4 bis 5e-4). (3) **FLOP-Zählung:** v4 zählt Fastfood „as implemented“ (zwei dichte Matmuls je Walsh-Transformation: 397.312 FLOPs je Lage bei d = 256, 1.187.840 bei d = 512); **ideal** (schnelle Walsh-Transformation, 2D(1+log₂D) je Block, plus Bias und z²) hat Sz nur **43.264 bzw. 94.720** Operationen (9,2× bzw. 12,5× weniger), der Gegner mit ideal gleichen Operationen ist eine dichte FFN mit **h = 42 bzw. 46** statt 388 bzw. 580. Diese Prüfung wurde nie gerechnet. Dieser Lauf ist ein **Profil/eine Erweiterung von `abteilungen/struktur_sprache.py`** (`lauf_v5`, Agenda-Kennung `I-045-v5`), keine Kopie: gleiche Daten (UD_German-GSD, Byte-Ebene, fester Split), gleiches Modell, gleiche Messung (Test-bpc), gleiche Checkpoint-/Wiederaufnahme-Mechanik wie v3/v4; bestehende Funktionen sind unverändert (Modell `Sprachmodell5` initialisiert die alten Arme bit-gleich, im Vortest geprüft). Wirkung klassisch (I-038); „quanten-inspirierter Vorteil“, kein Quantenvorteil. Gerechnet wird auf MPCDF Raven. **Freigabe Malte 27.10. („mach alle“). Kein Messseed gerechnet, Lauf nicht gestartet.**

- **Faktoren:** Datenmenge (**voll** = 1.614.280 Trainingsbytes | **Hälfte** = die ersten 50 % der Trainingsbytes = 807.140; Val/Test unverändert) × Schritte **T ∈ {4000, 16000}** (voll: 2,54 / 10,15 Epochen; Hälfte: 5,07 / 20,3 Epochen) × **d ∈ {256, 512}** (4 Lagen, Köpfe d/64, Kontext 128, Batch 8×128, Adam, 5 % Aufwärmen, Kosinus, Clip 1,0).
- **Arme (nur die FFN verschieden; alle FFN mit Bias; Breiten und Zählungen aus dem Code, im Vortest gegen die echte Modellzählung geprüft):**

| Arm | Form | h (d=256 / 512) | FFN-Param. (4 Lagen, d=256 / 512) | FFN-FLOPs matmul | FFN-FLOPs ideal | Rolle |
|---|---|---|---|---|---|---|
| **Sz** | Fastfood + z², Breite 4d | 1024 / 2048 | 21.504 / 43.008 | 1.589.248 / 4.751.360 | 173.056 / 378.880 | geprüfter Arm |
| Df_z2 | dicht + z² | 388 / 580 | 797.200 / 2.380.048 | 1.589.248 / 4.751.360 (= Sz) | 1.593.376 / 4.758.048 | Gegner Matmul-gleich (H2: Vergleichsarm D_gelu) |
| **Di_z2** | dicht + z² | **42 / 46** | 87.208 / 190.648 | 172.032 / 376.832 | 173.392 / 379.248 (= Sz, +0,2 %/+0,1 %) | **Gegner H1: ideal gleiche Operationen** |
| Dk_z2 | dicht + z² | 10 / 10 | 21.544 / 43.048 | 40.960 / 81.920 | 42.064 / 84.048 | parametergleich (beschreibend) |
| D_gelu | dicht + GELU, volle Breite 4d | 1024 / 2048 | 2.102.272 / 8.398.848 | 4.194.304 / 16.777.216 | 4.203.520 / 16.795.648 | Referenz volle Breite (H2) |

  „matmul“ = `_ffn_flops_modul` (as implemented, v4-Zählung), „ideal“ = `_ffn_flops_ideal_modul` (Fastfood-Block 2D(1+log₂D), dicht 2·ein·aus, plus Bias und Aktivierung; Permutation/Auswahl kostenlos). **Beide Zählungen werden für alle Arme im Ergebnis ausgewiesen.** Di_z2 hat gegen Sz ~4,4× mehr Parameter bei ~gleichen idealen Operationen; die Parameterzahl ist der offene Preis dieses Gegners. Die Zeit wird in Software **nicht** besser (w12: echte Torch-FWHT bei Batch 1 6,7–8× langsamer als dichte Matmuls); die ideale Zählung ist eine Aussage über Operationen, keine über Zeit.
- **Lernrate (H2):** **je (Arm, d, T) neu** auf dem Tuning-Seed 2891 bei **voller** Datenmenge, Validierung = erste 64 kB dev, `gittersuche_stabil`, Score 1 − bpc/8, Gitter **1e-4 / 3e-4 / 9e-4**, Faktor 3, beidseitig verlängerbar, **höchstens 2 Runden** (danach Notfallwahl unter den gemessenen Raten; Wandzeit). 20 Schlüssel (5 Arme × 2 d × 2 T). **Vorbehalt:** die Rate gilt auch für die halbe Datenmenge (nicht je Datenmenge gesucht); am Rand liegende Raten werden ausgewiesen (`am_rand`).
- **Protokolliert (jede Mess-Aufgabe):** Test-bpc (Hauptmaß), Val-bpc, **Train-bpc** (auf den ersten 64 kB der tatsächlich benutzten Trainingsbytes, bei voll und halb dieselben Bytes), Lücke = Test − Train, Epochen, Trainingszeit. Zusätzlich je (Arm, d): FFN-/Gesamtparameter, beide FLOP-Zählungen, Inferenzzeit je Token (Einzelprozess, 1 Thread).
- **Hypothesen (alle: T = 16000, volle Datenmenge, Test-bpc, gepaarter einseitiger t-Test, n = 8, α = 0,05; Differenz je Seed; Holm über H1a, H1b, H2a, H2b):**
  - **H1a / H1b** Sz < Di_z2 (bei ideal gleichen Operationen), d = 256 / 512: SZ_BESSER | H0 (Di_z2 sicher besser, p_kl < α/2) | HU.
  - **H2a / H2b** Der Vorsprung der schmalen dichten FFN über die volle Breite, W = bpc(D_gelu) − bpc(Df_z2) > 0, bei **neu getunter Lernrate je T**, d = 256 / 512: **VORSPRUNG_BLEIBT** (W > 0, Holm) | **VORSPRUNG_VERSCHWUNDEN** (TOST-gleichwertig innerhalb ±0,02 bpc, oder D_gelu sicher besser, p_kl < α/2) | HU. (Referenz: v4 d = 512, Lernrate nur bei T = 4000: Df_z2 2,097, Df_gelu 2,086 gegen D_z2 2,163.)
  - **Nicht in Holm** (explorativ-bestätigend, zweiseitig, α = 0,05 ohne Korrektur, je Seed über d = 256, 512 gemittelt, T = 16000):
    **H3** (Überanpassung) Lücke G = Test − Train bei voller Datenmenge: G(D_gelu) − G(Df_z2): GROESSERE_LUECKE (D_gelu) | KLEINERE_LUECKE | HU.
    **H4** (Datenmenge) Wechselwirkung W(Hälfte) − W(voll): WAECHST_BEI_WENIGER_DATEN | SCHRUMPFT_BEI_WENIGER_DATEN | HU.
  - Beschreibend: alle 40 Zellen (Arm × T × d × Datenmenge) mit Test-/Val-/Train-bpc und Lücke; Vorsprung von Sz gegen jeden Arm je Zelle; W je Zelle; Lernraten (Rand?); Parameter; FLOPs (matmul, ideal); Zeit/Token; Trainingszeit; Divergenzrate.
- **Divergenz (vorab, wie v3/v4; je Zelle):** Seed divergiert bei nicht endlichem Verlust (bpc := 8) oder End-bpc ≥ Unigramm-Entropie des Tests; Kollaps = Median + 0,2 bpc; Seeds bleiben in allen Zahlen; **jede Hypothese mit einer beteiligten Zelle mit Divergenz/Kollaps ist HU** (H4 umfasst auch die Halb-Zellen, H1/H2 nur die Zellen T = 16000/voll).
- **Negativkontrolle:** Sz und Di_z2, d = 256, 1000 Schritte, volle Daten, permutierte Trainingsbytes, Seeds 2848/2849, Lernrate des Arms bei (d = 256, T = 4000); bestanden bei mittlerem Test-bpc ≥ 0,9 × Unigramm-Entropie des Tests (4,743), sonst alles HU.
- **Seeds:** Messung **2840–2847**, NK **2848–2849**, Tuning/Rauchtest **2891** (Regel Endziffern ≥ 90 für Tuning; Vortest prüft Überschneidungsfreiheit gegen `seeds.json`).
- **Ehrliche Erwartung vorab (keine Befunde):** H1 offen: mit ~1/9 der Operationen von Matmul-Sz hat Di_z2 sehr wenig Kapazität (h = 42/46), Sz hat 4,4× weniger Parameter; Sz könnte hier gleichziehen oder knapp gewinnen, Dk-ähnliche Schwäche von Di_z2 ist ebenso plausibel (HU/H0 nicht ausgeschlossen). H2: Die Überanpassungs-Erklärung sagt voraus, dass W bei halber Datenmenge **wächst** (H4 WAECHST) und G(D_gelu) > G(Df_z2) (H3 GROESSERE_LUECKE); wenn die Lernrate je T das eigentliche Problem war, verschwindet der Vorsprung (H2 VORSPRUNG_VERSCHWUNDEN) auch bei voller Datenmenge. Beides ist offen. Ein Befund „Sz verliert bei ideal gleichen Operationen nicht“ wäre ein Operations-, kein Zeit- und kein Parametervorteil.
- **Aufgabenzahl:** 5 Arme × 2 d × 2 T × 2 Datenmengen × 8 Seeds = 320 Messaufgaben + 4 NK = **324**; Tuning 20 Schlüssel × mindestens 3 Raten (im Mittel ~3,5) à 4000 bzw. 16000 Schritte (Runde 1: 60 Aufgaben, passt auf 72 Prozesse).
- **Laufzeit (Container 27.10., 1 Thread, Median über 15 Schritte, s je Schritt, konservativ gerundet; Sz/D_gelu mit den v3-Maxima):** Sz 0,32 / 0,79, Df_z2 0,20 / 0,52, Di_z2 0,15 / 0,40, Dk_z2 0,15 / 0,40, D_gelu 0,32 / 1,03 (d = 256 / 512; Messwerte: Sz 0,25/0,70, Df 0,16/0,51, Di 0,12/0,35, Dk 0,12/0,37, D_gelu 0,26/0,88). `kosten_schaetzung_v5()` (LPT auf 72 Prozessen, Tuning im Mittel 3,5 Raten je Schlüssel in höchstens 2 Runden, Überhang 30 s je Aufgabe):

| Aufschlag | Kernstunden (Mess + Tuning) | längste Aufgabe (D_gelu, d = 512, T = 16000) | Wandzeit bei 72 Prozessen |
|---|---|---|---|
| 1,0 | 467 (383 + 84) | 4,6 h | 14,6 h |
| **1,3** | **606 (498 + 109)** | **6,0 h** | **18,9 h** |
| 1,5 | 699 (574 + 125) | 6,9 h | 21,8 h |

  Die Wandzeit wird vom Tuning bestimmt (zwei Runden à längste T = 16000-Aufgabe, in denen die Kerne zum Teil leer laufen); sie liegt bei Aufschlag 1,5 knapp unter dem 24-h-Limit. **Wiederaufnahme ist Pflicht:** jede Aufgabe (auch jede Tuning-Rate) einzeln in `ergebnisse/_zwischen_I-045-v5.json`, Checkpoint innerhalb einer Aufgabe alle 2000 Schritte in `ergebnisse/_ckpt_I-045-v5/` (Modell, Optimierer, Plan, Schritt, Zufallszustände; nur bei passenden Metadaten inkl. Datenanteil verwendet; nach Ende gelöscht). Falls das Limit trotzdem erreicht wird, dasselbe Kommando als zweiten Job starten; Lange Aufgaben (D_gelu/Sz, d = 512, T = 16000) laufen zuerst.
- **Vortest bestanden (`vortest()` ruft jetzt `_vortest_bis_v4()` und `_vortest_v5()`):** Beide Zählungen: Sz ideal 43.264 / 94.720 und matmul 397.312 / 1.187.840 je Lage (= w12), h = 42/46 (ideal), 388/580 (matmul), 10 (Dk); Df_z2 matmul-FLOP-gleich und Di_z2 ideal-FLOP-gleich zu Sz (je ±3 %); Sz ideal ≥ 8× unter matmul; Dk parametergleich (±2 %); Parameterformeln (Sz = 4·21·d, D_gelu = 4·(8d²+5d)); Form, Kausalität, Köpfe, Aktivierungen und Breiten aller 5 Arme bei d = 256 und 512; **`Sprachmodell5` initialisiert Sz, Df_z2, Dk_z2, D_gelu bit-gleich zu `Sprachmodell`**; Trainierbarkeit aller Arme (d = 512); Seeds frisch und überschneidungsfrei gegen `seeds.json`; Aufgabenzahl 324, Schlüssel eindeutig, lange zuerst, Lernrate je (Arm, d, T), NK d = 256/T = 1000/voll; Laufzeitplan < 24 h; **`trainiere_v5` (Anteil 1,0) == `trainiere_v3` (Test-bpc identisch)**; Train-/Val-/Test-bpc vorhanden; Hälfte = Präfix der Trainingsbytes, Val/Test unverändert; Epochen T = 16000 ≈ 10,15; Divergenz-Pfad; Checkpoint-Fortsetzung (Di_z2, Hälfte) mit exakt gleichem Test- und Train-bpc, Checkpoint mit anderem Datenanteil wird ignoriert; Wiederaufnahme je Aufgabe (inkl. Datenanteil) und im Tuning (Raten je (Arm, d, T), höchstens 2 Runden); **alle Urteilszweige erzwungen** (H1a/b SZ_BESSER, H0, HU; H2a/b VORSPRUNG_BLEIBT, VORSPRUNG_VERSCHWUNDEN in beiden Formen gleichwertig und D_gelu-besser, HU; H3 GROESSERE_LUECKE, KLEINERE_LUECKE, HU; H4 WAECHST/SCHRUMPFT_BEI_WENIGER_DATEN, HU; NK durchgefallen, Divergenz, Kollaps, fehlende Zelle, Divergenz nur in Halb-Zellen stört nur H4); Holm genau über H1a, H1b, H2a, H2b. Laufzeit `_vortest_v5` ca. 200 s (1 Thread); `vortest()` = alter Vortest bis v4 plus `_vortest_v5()`.
- **Rauchtest (nur Tuning-Seed 2891, kleine Daten, d = 256, T = 6/12, 1 Prozess, direkt über `lauf_v5(schnell=True)`):** Pipeline (Tuning, 24 Mess- und NK-Aufgaben, Zwischendatei, Wiederaufnahme, Zeitmessung, Auswertung, Urteil) auf d = 256 mit 6/12 Schritten fehlerfrei in ca. 5 Minuten (1 Prozess); die Hypothesen sind erwartungsgemäß HU (n = 1 Seed), Ergebnis verworfen. d = 512 deckt der Vortest ab (Modelle, FLOPs, Training, Aufgabenliste).
- **Status:** `agenda.json` „offen, wartet auf Maltes Freigabe (MPCDF Raven)“. **Start (auf Raven):** `cd INSTITUT; INSTITUT_PROZESSE=72 OMP_NUM_THREADS=1 python3 direktor.py lauf I-045-v5` (bei Abbruch dasselbe Kommando erneut).

---

## 28.10.2026 – I-046-v2 ERGEBNIS (Pareto Genauigkeit × Information pro Schuss bei gleichem Parameterbudget, Seeds 2640–2649)
Gerechnet auf MPCDF Raven (Job 31574987, 17 min). Rohdaten `ergebnisse/I-046-v2__20261027_142828.json`. NK bestanden (acc ≈ 10 %), PK bestanden (id 90,27 %).
| Arm | Parameter | acc_inf % | I_C Bit |
|---|---|---|---|
| id / haar (fest) | 0 | 90,27 / 93,89 | 0,360 / 0,162 |
| voll λ=0 / .25 / 1 | 32 640 | **96,30** / 95,89 / 95,32 | 0,174 / 0,388 / **0,614** |
| ff λ=0 / .25 / 1 | 384 | 94,79 / 94,57 / 94,06 | 0,168 / 0,236 / 0,335 |
| givens λ=0 / .25 / 1 | 384 | 93,53 / 93,37 / 90,91 | 0,249 / 0,294 / 0,371 |
- **H1 H0:** ff(λ=.25) dominiert id nicht (+0,68 pp, aber −0,12 Bit). **H2 H0:** ff gegen voll −1,32 pp und −0,15 Bit, also unterlegen. **H3 H0:** ff gegen givens −0,06 Bit (givens hat mehr I_C, ff mehr Genauigkeit). Alle p_Holm = 1.
- **Deutung:** Bei 384 Parametern dominiert keine strukturierte Drehung beide festen Basen. Nur voll(λ=.25) dominiert in 7/10 Seeds, voll(λ=1) in 10/10, kostet aber 85× mehr Parameter. Fastfood und Givens liegen auf derselben Front, nur an verschiedenen Stellen.
- **Folge:** Linie I-046 („strukturierte Messbasis ist günstiger Pareto-Gewinn“) bei diesem Budget nicht belegt. Wirkung klassisch (I-038). Keine Folgefrage ohne Maltes Freigabe.

## 28.10.2026 – T-ternaer-butterfly ERGEBNIS (ternäre Einträge in Butterfly-Struktur, MNIST, Seeds 2660–2669)
Gerechnet auf MPCDF Raven (Job 31574988, 16 min). Rohdaten `ergebnisse/T-ternaer-butterfly__20261027_142656.json`. V-1 H1 (voll − identitaet +4,4 pp), V-2 H1 (dicht_quad − identitaet +5,7 pp).
| Arm | acc % (n=10) | Bit Mitte |
|---|---|---|
| ternaer_quad / dicht_quad | **95,35** / 95,34 | 103 904 / 2,1 M |
| voll | 94,03 | 1 024 |
| bfly_real_quad / bfly_real | 93,40 / 88,62 | 4 096 |
| cliff0 | 91,60 | 64 |
| identitaet | 89,65 | 0 |
| bfly_tern | 82,18 (± 5,8) | 235 |
| bfly_tern_quad | **33,06** (± 9,6) | 235 |
- **B-1 H0, B-2 H0:** bfly_tern_quad liegt 58,5 pp unter cliff0 und 61,0 pp unter voll.
- **Aber kein Geometriebefund:** bfly_tern_quad liegt 56,6 pp **unter identitaet**. Schon im Tuning (Seeds 2694–2696) kollabiert der Arm bei jeder Lernrate (bestes Mittel 31,9 % bei lr 0,01), bfly_tern ist instabil (± 5,8 pp). Das ist ein Optimierungsversagen (ternärer Straight-Through-Gradient durch 4 Butterfly-Lagen + Quadrat), keine Aussage über Clifford- gegen Rotationsgeometrie. Die Frage „Geometrie oder Parameterzahl?“ bleibt für den ternären Arm offen.
- **Brauchbarer Nebenbefund:** Dieselbe Struktur mit reellen Einträgen (bfly_real_quad, 128 Parameter) erreicht voll bis auf −0,63 pp; ternaer_quad − bfly_real_quad +1,95 pp. Struktur trägt also, die Ternärisierung in tiefer Struktur scheitert am Training.
- **Folge (Vorschlag, nicht gestartet):** ternärer Butterfly mit Schichtnormierung oder schrittweiser Ternärisierung (reell vortrainieren, dann quantisieren). Neue Vorregistrierung nur mit Maltes Freigabe.

## 28.10.2026 – I-049 ERGEBNIS (Hourglass + LRU im Byte-Sprachmodell bei gleichen FLOPs, Seeds 2900–2909)
Gerechnet auf MPCDF Raven (Job 31588709, 4 h 48 min). Rohdaten `ergebnisse/I-049__20261028_034057.json`. NK bestanden (4,744 bpc, Unigramm 4,743).
| Arm | T=2000 | T=8000 | T=16000 |
|---|---|---|---|
| FF (flach FLOP-gleich) | 3,351 | 2,154 | 2,077 |
| F4 | 3,266 | 2,125 | 2,077 |
| FF4 | 2,898 | 2,207 | **2,073** |
| FP (parametergleich) | 3,151 | **2,101** | 2,081 |
| HG | 2,790 | 2,309 | 2,194 |
| LRU | **2,305** | 2,125 | 2,168 |
| HGLRU | 2,385 | 2,155 | 2,132 |
- **H1 H0:** Bei T=16000 ist HGLRU **schlechter** als FF (V = −0,055 bpc [−0,058; −0,053], 0/10 Seeds positiv).
- **H2 SCHRUMPFT:** Der Vorsprung fällt von ≈ +0,97 bpc (T=2000) auf −0,055 bpc (T=16000), Δ = −1,02 bpc, p = 2·10⁻¹⁴.
- **Deutung:** Der Rauchtest-Vorteil von r2 war ein reiner Frühregime-Effekt, wie die Berichte vermutet hatten (gleiche Lehre wie I-044/I-045). Rekurrenz lernt schneller, aber bei vollem Training gewinnt der flache Transformer.
- **Folge:** Linie I-049 abgeschlossen. Methodenlehre bestätigt: Effizienzaussagen nur bei vollem Training.

## 28.10.2026 – I-047 ERGEBNIS (Tensor-Train-FFN im Sprachmodell bei gleichen FLOPs, Seeds 2680–2687)
Gerechnet auf MPCDF Raven (Job 31588705, 9 h 28 min). Rohdaten `ergebnisse/I-047__20261028_082024.json`. NK bestanden (4,745 bpc, Unigramm 4,743).
| Arm | T=4000 | T=16000 |
|---|---|---|
| TT_z2 (χ=4) | 2,536 | 2,148 |
| TT_gelu (χ=4) | 2,626 | 2,188 |
| TT_z2_klein (χ=2) | 2,566 | 2,158 |
| Df_z2 (dicht, h=580) | **2,296** | 2,100 |
| Df_gelu (dicht, h=580) | 2,382 | **2,088** |
| Lk_z2 (Rang 116) | 2,379 | 2,089 |
| Sz (Fastfood + z²) | 2,592 | 2,176 |
- **H1 H0:** Df_gelu sicher besser als TT_z2 (−0,061 bpc [−0,065; −0,056]). **H2 H0:** Lk_z2 sicher besser (−0,059 bpc [−0,064; −0,053]).
- **H3 QUADRAT_TRÄGT:** TT_gelu − TT_z2 = +0,040 bpc [+0,031; +0,048], p = 5·10⁻⁵. Im Tensornetz hilft das Born-Quadrat (z²) gegenüber GELU klar.
- **Deutung:** Das Tensornetz schlägt Fastfood (Sz, +0,03 bpc besser), verliert aber bei gleichen FLOPs gegen gewöhnliche dichte und Niedrigrang-FFNs. χ=2 statt 4 kostet nur 0,01 bpc.
- **Folge:** Kein Rechenvorteil bei gleichen FLOPs (wie I-045-v4). Was bleibt: der Born-Quadrat-Befund (H3) als robuster Nebenbefund für die Arbeit. Wirkung klassisch (I-038).

## 28.10.2026 – I-048 ERGEBNIS (Kompression bei gleichen Bytes der Linearschichten, Seeds 2800–2809)
Gerechnet auf MPCDF Raven (Job 31602858, 1 h 24 min, nach zwei Abbrüchen beim Datendownload; Wiederaufnahme aus Zwischendatei). Rohdaten `ergebnisse/I-048__20261028_123048.json`. NK bestanden (MNIST, Fashion, LM).
| Arm (Bytes-Stufe) | MNIST % | Fashion % | LM bpc |
|---|---|---|---|
| fp (unkomprimiert) | 98,51 | 90,18 | 2,094 |
| had b2 / b3 | 98,24 / 98,46 | 86,50 / 89,44 | 3,969 / 2,360 |
| orth b2 / b3 | 98,22 / 98,46 | 87,19 / 89,46 | 3,992 / 2,360 |
| roh b2 / b3 (ohne Rotation) | 96,21 / 98,28 | 75,59 / 88,50 | 3,987 / 2,368 |
| klein b2 / b3 (dicht fp16) | 98,10 / 98,41 | 89,25 / 89,60 | 2,283 / **2,226** |
| nr b2 / b3 (Niedrigrang) | 98,42 / 98,28 | 89,39 / 89,46 | 2,613 / 2,367 |
| svd_entropie b2 / b3 | 98,37 / 98,47 | **89,95 / 90,12** | 2,896 / 2,631 |
| svd_gleich b2 / b3 | 98,39 / 98,40 | 89,87 / 90,08 | 2,797 / 2,627 |
- **H1:** MNIST HU (had2 − klein2 +0,15 pp [+0,07; +0,23], Marge 0,2 nicht gesichert); Fashion H0 (−2,76 pp); LM H0 (−1,69 bpc: 2 Bit zerstört das Sprachmodell).
- **H2:** Hadamard = Zufalls-Orthogonale (ÄQUIVALENT bei MNIST b2/b3 und LM b3; sonst HU). Es kommt auf die Rotation an, nicht auf Hadamard.
- **H3:** Entropie-Rang nirgends gesichert besser; LM b2 sogar H0 (gleichmäßig 0,10 bpc besser).
- **Deutung:** Rotation vor dem Runden hilft bei 2 Bit stark (MNIST +2,0 pp, Fashion +10,9 pp gegen roh), schlägt aber bei gleichen Bytes ein kleines dichtes fp16-Modell nicht gesichert. Im LM ist das kleine dichte Modell klar die beste Wahl. Ergebnis deckt sich mit QuaRot/QuIP-Literatur (Rotation glättet Ausreißer); kein eigener Vorteil.
- **Vorbehalt (Nachtrag 28.10.):** `quant_rows(…, bits=2)` nutzt nur 3 Stufen (ternär, 1,58 Bit), gezählt werden 2 Bit; bei 3 Bit 7 statt 8 Stufen. Das benachteiligt die Quantisierungsarme (had, orth, roh) bei gleichen Bytes, ist also konservativ gegen sie. H1 H0 bei Fashion und LM könnte mit vollen Stufen kleiner ausfallen.
- **Folge:** Linie I-048 abgeschlossen. Wirkung klassisch (I-038).

## 28.10.2026 – I-044-v4 ERGEBNIS (Epochenreihe Strukturkopf mit Ratensuche je Epochenzahl und Augmentierung, CIFAR-10, Seeds 2710–2719)
Gerechnet auf MPCDF Raven (Job 31602856, 2 h 17 min; zuvor zwei Abbrüche am Start, behoben in d609ff3). Rohdaten `ergebnisse/I-044-v4__20261028_132339.json`. NK bestanden (permutierte Labels 9,6 %).
| Epochen | Ks | Klin | Kklein | Ks − Klin |
|---|---|---|---|---|
| 4 | 70,58 | **72,83** | 71,66 | −2,25 |
| 12 | **78,61** | 77,63 | 77,94 | +0,98 |
| 24 | **80,88** | 80,07 | 80,31 | +0,81 |
| 48 (von allen Armen gewählt) | **82,30** | 81,34 | 81,71 | +0,96 |
- **H1 STRUKTUR_HÄLT:** Ks − Klin +0,96 pp [+0,71; +1,21], p_Holm 6·10⁻⁵. **H2 STRUKTUR_HÄLT:** Ks − Kklein +0,59 pp [+0,39; +0,78], p_Holm 2·10⁻⁴.
- **H3 WÄCHST:** (Ks − Klin)@48 − @4 = +3,20 pp [+2,68; +3,72]. Der Strukturkopf braucht längeres Training, dann liegt er vorn.
- **Deutung:** Entgegen der vorab notierten Erwartung (H1 eher H0) hält der Strukturkopf-Vorsprung mit Augmentierung und Lernrate je Epochenzahl. Der v3-Befund (−0,51 pp bei 24 Epochen) war also ein Raten-/Überanpassungsartefakt. Erster gesicherter positiver Strukturbefund bei vollem Training. Wirkung klassisch (I-038), „quanten-inspirierter Vorteil“.
- **Vorbehalt:** Alle Arme wählen 48 Epochen, das Maximum des Gitters; ob der Abstand bei noch längerem Training bleibt, ist offen. Replikation auf frischen Seeds oder einem zweiten Datensatz wäre der nächste Schritt (nur mit Maltes Freigabe).

## 28.10.2026 – I-045-v5 ERGEBNIS (Nachprüfung I-045-v3/v4: Datenmenge, Lernrate je T, ideale FLOP-Zählung, Seeds 2840–2847)
Gerechnet auf MPCDF Raven (Job 31588711, 15 h 18 min). Rohdaten `ergebnisse/I-045-v5__20261028_141022.json`. NK bestanden (4,744 bpc, Unigramm 4,743).
| Zelle (T=16000) | Sz | Df_z2 | Di_z2 | Dk_z2 | D_gelu |
|---|---|---|---|---|---|
| d=256, volle Daten | 2,176 | 2,091 | 2,254 | 2,348 | **2,070** |
| d=256, halbe Daten | **2,250** | 2,252 | 2,255 | 2,328 | 2,335 |
| d=512, volle Daten | 2,144 | 2,092 | 2,252 | 2,367 | **2,079** |
| d=512, halbe Daten | 2,386 | 2,301 | **2,257** | 2,350 | 2,355 |
- **H1a/H1b SZ_BESSER:** Bei ideal gleichen Operationen schlägt Sz die dichte FFN Di_z2 (d=256 +0,078 bpc [+0,071; +0,085], d=512 +0,108 [+0,103; +0,113]). Sz hat dabei 4,4× weniger Parameter.
- **H2a/H2b VORSPRUNG_VERSCHWUNDEN:** Mit Lernrate je T ist die volle Breite (D_gelu) nicht mehr schlechter als die schmale dichte FFN (d=256 sogar −0,020 bpc besser; d=512 gleichwertig, TOST). Der v4-Nebenbefund „schmal schlägt breit“ war ein Lernratenartefakt.
- **H3 GRÖSSERE_LÜCKE:** D_gelu überangepasst stärker (G +0,055 bpc). **H4 WÄCHST_BEI_WENIGER_DATEN:** Bei halben Daten gewinnt die schmale FFN deutlich (+0,085 bpc). Überanpassung erklärt den Rest.
- **Deutung:** Fastfood + z² ist bei gleicher **Operationszahl** (ideale Zählung, FWHT in O(N log N)) besser als eine gleich teure dichte FFN, bei gleicher **Matmul-Rechenzeit** (v4-Zählung) aber schlechter (Df_z2 −0,05/−0,09 bpc). Der Vorteil ist eine Aussage über Operationen und Speicher, nicht über Zeit in heutiger Software (w12: Torch-FWHT bei Batch 1 6,7–8× langsamer). Für die Arbeit: ehrlich als „operationsarm und parameterarm, mit passendem Kernel“ formulieren. Wirkung klassisch (I-038).

## 28.10.2026 — NACHTRAG zu I-045-v3 H2 (Deutung korrigiert, Zahlen unverändert)
Die Auswertung definiert V = bpc(D_z2) − bpc(Sz). **Positives V heißt: Sz ist besser.** Das Urteil „WAECHST (+0,0727 bpc)“ bedeutet daher: Über d = 256 und 512 gemittelt **holt Sz mit mehr Training auf**, der Vorsprung von D_z2 schrumpft. Die Deutung im Ergebnis-Eintrag („Der Vorsprung von D_z2 gegenüber Sz wächst … Sz wurde überholt“) hat das falsche Vorzeichen.
Nachgerechnet aus der Tabelle (Mittel über die Seeds): V(T=1000) = +0,067 (d = 256) bzw. −0,342 (d = 512); V(T=16000) = −0,106 bzw. −0,024. Bei d = 256 verliert Sz mit mehr Training (das trifft die alte Deutung), bei d = 512 holt Sz stark auf. Der Mittelwert über d verdeckt also zwei gegenläufige Trends.
H1a/H1b bleiben unberührt (bei T = 16000 ist D_z2 in beiden Breiten besser). Folge für die Kernaussage: „Struktur verliert mit mehr Training“ gilt nur für d = 256, nicht allgemein. Gefunden in der Ideenwelle 3 (f4), geprüft gegen `ergebnisse/I-045-v3__20261026_052958.json`.

## 03.11.2026 – I-050 ERGEBNIS (Clifford-Orbit-Codebuch gegen E8 bei gleichen Bytes, Byte-LM, Seeds 3000–3004 × T 4000/8000)
Vorregistrierung `vorreg_entwurf/I-050.md` (Freigabe Malte 03.11.). Gerechnet auf MPCDF Raven (Job 31842111, 8 min, 10 Einheiten parallel). Skript `phase2/runde1/i050_lauf.py` (Quantisierer unverändert aus `w6_vortest2.py`), Rohdaten und Auswertung `ergebnisse/I-050/`. Rauchtest vorher nur auf Tuning-Seed 950 (T = 200, verworfen). Test-bpc fp32: 2,447 (T = 4000), 2,203 (T = 8000).
| Arm | 2 bpw: Test-bpc ± sd (bpw) | 3 bpw: Test-bpc ± sd (bpw) |
|---|---|---|
| A Hadamard + Orbit-8D (3 bpw: Orbit-4D) | **2,603 ± 0,055** (2,109) | 2,389 ± 0,118 (3,104) |
| B Hadamard + E8-Nachbau | 2,623 ± 0,077 (2,098) | **2,388 ± 0,119** (3,098) |
| C Hadamard + Lloyd-1D | 2,753 ± 0,064 (2,100) | 2,411 ± 0,115 (3,101) |
| D Lloyd-1D | 2,884 ± 0,123 (2,095) | 2,454 ± 0,107 (3,096) |
| E g16 + 8-Bit-Skalen + Lloyd (3 bzw. 6 Stufen) | 3,256 ± 0,210 (2,102) | 2,497 ± 0,100 (3,169) |
- **H1 (TOST A−B, 2 bpw, ±0,02):** Gleichwertigkeit **nicht** nachgewiesen (p_TOST 0,48). A−B = −0,0195 bpc, 90-%-KI [−0,038; −0,001], zweiseitig p = 0,08, n = 10. Nach der vorab festgelegten Regel lautet das Urteil „Orbit besser als E8“. **Vorbehalt:** Der Unterschied ist zweiseitig nicht signifikant, wird stark von einer Einheit getragen (s3004/T4000: −0,090) und liegt in der Größenordnung des Kodierer-Unterschieds; A hat 0,5 % mehr Bytes (2,109 gegen 2,098 bpw). Ehrliche Lesart: Orbit-8D liegt mindestens gleichauf mit dem E8-Nachbau, eher leicht vorn.
- **H2 (2 bpw, Holm über 6):** A und B sind gegen C, D und E alle gesichert besser (je 10/10, p_Holm ≤ 9·10⁻⁵). Der Abstand zu Hadamard + Lloyd-1D beträgt 0,13–0,15 bpc. Bei 3 bpw (beschreibend) gilt dasselbe kleiner (0,02–0,11 bpc).
- **H3:** Rotation allein (C−D) bringt −0,131 bpc bei 2 bpw [−0,180; −0,082] und −0,043 bei 3 bpw, also **mehr** als die Vorab-Erwartung „wenig“ und mehr als im Vortest (−0,03).
- **Deutung:** Bei 2 bpw trägt vor allem die 8D-Vektorquantisierung (A, B gegen C: −0,13 bis −0,15). Ob die Clifford-Struktur selbst etwas beiträgt, bleibt offen: Orbit ≈ E8, und E8 ist ebenfalls eine 8D-Packung. Die vorab zugelassene langweiligste Erklärung („Gewinn aus der 8D-Packung, nicht aus der Quantenstruktur“) ist mit den Daten vereinbar. Der g16-Gegner mit 8-Bit-Skalen (E) ist hier der schwächste Arm. Formuliert wird „quanten-inspiriert“; Wirkung klassisch (I-038).
- **Abweichungen, im Skript vermerkt:** 3 bpw Arm A = Orbit-4D (Orbit-8D nicht in 2 h je Seed kodierbar, vorab erlaubt). Arm E byte-gleich nur über die Stufenzahl (3 bzw. 6 Stufen, gepackt 1,6/2,67 Bit + 0,5 bpw Skalen). Für H2 nennt die Vorregistrierung keine Rate; geprüft als Holm-Familie bei 2 bpw (wie H1), 3 bpw beschreibend. E8 ist ein Nachbau, nicht E8P (QuIP#). Kodierzeit Orbit-8D ≈ 52 s Buch + 17 s Kodierung je Modell.

## 03.11.2026 – I-051 ERGEBNIS (byte-faire Rate-Güte-Messreihe im Byte-LM, W2, Seeds 3100–3104 × T 2000/4000/8000/16000)
Vorregistrierung `vorreg_entwurf/I-051.md` (Freigabe Malte 03.11.). Vorphase nur Tuning-Seed 950 (Job 31843735): Rauchtest T = 200 (alle 36 Punkte), Lernratenwahl Mittelmodell T = 8000 → `ergebnisse/I-051/lr_wahl.json` (vor den Mess-Seeds committet, 8cee0f1), Wortprüfung fp16 T = 8000: 23,5 % (≥ 5 %, prüfbar). Messung auf MPCDF Raven (Jobs 31848313, 31848314; 43 bzw. 27 min). Skript `phase2/runde2/i051_lauf.py`, Rohdaten und Auswertung `ergebnisse/I-051/`. Bytes gesamt inkl. Skalen, Codebuch, Vorzeichen und fp16-Rest; Vergleich bei Zielbytes 2/3/4 bpw durch Interpolation in log-Bytes.
Test-bpc bei ≈ 2 bpw (Mittel über 5 Seeds):
| T | Had+E8 (A7) | Had+Lloyd (A2) | Lloyd (A1) | g32s8 (A4) | MSB (A9) | Mittelmodell 4 Bit (A10, d = 80) | Mittelmodell fp16 (d = 48) |
|---|---|---|---|---|---|---|---|
| 2000 | **3,100** | 3,143 | 3,234 | 3,348 | 3,358 | 3,163 | 3,142 |
| 4000 | 2,727 | 2,828 | 2,979 | 3,273 | 3,171 | **2,590** | 2,684 |
| 8000 | 2,599 | 2,810 | 2,966 | 3,326 | 3,152 | **2,354** | 2,403 |
| 16000 | 2,702 | 3,022 | 3,294 | 3,680 | 3,569 | **2,251** | 2,286 |
- **Bester Arm je Zielpunkt:** Bei 2 bpw ab T = 4000 und bei 3 bpw überall das kleinere 4-Bit-Mittelmodell; bei 4 bpw ab T = 8000 GPTQ-artig mit Hadamard (2,219 bzw. 2,116), dicht gefolgt vom Mittelmodell 4 Bit (bei T = 16000 +0,041 gesichert schlechter). Bei 2 bpw und T = 2000 Hadamard + E8.
- **H1 ABGELEHNT:** Bei ≈ 2 bpw sind beide Rotationsarme (A2, A7) bei allen T gesichert besser als der beste rotationsfreie Arm (g32s8 bei T = 2000, sonst MSB), um 0,20–0,87 bpc (p_Holm ≤ 0,005). Die Erwartung „Gleichstand“ (S-001) trifft hier nicht zu. **Einschränkung:** GPTQ ohne Rotation (A6) liegt mit 2,25 bpw außerhalb der 5-%-Toleranz um 2 bpw und fehlt deshalb im H1-Vergleich; bei 3 und 4 bpw ist GPTQ mit Hadamard ebenfalls besser als ohne (z. B. 2,231 gegen 2,362 bei 3 bpw, T = 16000).
- **H2 nicht gesichert:** Bei 2 bpw fällt die Differenz Mittelmodell − bester PTQ-Arm in allen 5 Seeds mit T (+0,04 → −0,14 → −0,24 → −0,45 bpc), der Vorzeichentest gibt aber mit n = 5 höchstens p = 0,031, nach Holm über 3 Zielpunkte 0,094. Bei 3 bpw bleibt die Differenz etwa konstant (−0,03 bis −0,05), bei 4 bpw dreht sie ins Positive (−0,14 → +0,04). Lesart: Bei kleinen Budgets lohnt das kleinere Modell umso mehr, je länger trainiert wird; der Test hat mit 5 Seeds dafür zu wenig Trennschärfe.
- **H3 NEIN:** Die Rangfolge nach Wortvervollständigung stimmt bei 2 bpw mit der nach bpc weitgehend überein (Spearman ρ 0,84/0,94/0,90/0,76, Mittel 0,86 ≥ 0,8). S-009 („Aufgabe ordnet anders als bpc“) zeigt sich im Kleinmodell nicht.
- **Nebenbefund:** Der PTQ-Schaden bei 2 bpw wächst mit der Trainingslänge (Had+E8 2,599 bei T = 8000, 2,702 bei T = 16000, obwohl das fp-Modell besser wird), wie in der Erkundung Z1_ptq_laenge.
- **Vorbehalte:** Lernrate des Mittelmodells bei d = 48/64/80 am oberen Gitterrand (4e-3; Gitter vorab fest, nicht erweitert), Mittelmodell eher benachteiligt. Mittelmodell fp16 bei 2 und 3 bpw dieselbe Breite d = 48 (263 KB statt bis 407 KB erlaubt; d = 56 passt nicht zur Kopfzahl). MSB nach Volltext, aber ohne lokale Suche WGM-LO. GPTQ-artig mit Eingaben aus dem fp-Modell (nicht sequentiell). A8 Orbit-8D nur Anschluss an I-050 (andere Seeds), nicht gepaart getestet. Ein Modell, ein Datensatz, Kleinmodell. Wirkung klassisch (I-038).


## 16.11.2026 – I-043-1B ERGEBNIS (Strukturadapter auf LLäMmlein-1B gegen LoRA bei gleicher Parameterzahl, Seeds 2670–2674; nachgetragen 02.12.2026)
Vorregistrierung siehe Eintrag 27.10.2026. Gerechnet auf MPCDF Raven GPU (4× A100, 12,6 GPU-Stunden, 3,7 h Wandzeit), Rohdaten und Auswertung `ergebnisse/I-043-1B__20261116_222534.json`. Tuning-Seed 2692 (Lernrate je Arm, keiner am Gitterrand).
- **NK BESTANDEN:** permutierte Trainingstokens 7,027 nats gegen Basis 2,685 (Schwelle 0,9×).
- **PK (vorregistriert, im JSON nicht als eigenes Urteil):** L16 2,2808 gegen Basis 2,6846 nats, also deutlich mehr als 0,02 → erfüllt.
- **H1 H0:** LoRA mit gleichem Budget (L_budget, 563.200 Parameter) ist sicher besser als der Strukturadapter FF (574.464): d = −0,0022 nats [−0,0030; −0,0014], n = 5, p_Holm 0,998. Der Unterschied ist sehr klein (≈ 0,1 %).
- **H2 BORN_TRAEGT:** FF (z²) schlägt FF_gelu: d = +0,0025 nats [+0,0016; +0,0033], p_Holm 0,00345.
- **H3 (beschreibend):** FF gegen L16 (≈ 4× mehr Parameter): −0,0056 nats.
- **B:** Test-Verlust basis 2,6846, L16 2,2808, L_budget 2,2841, FF 2,2864, FF_gelu 2,2888 nats/Token.
- **Deutung:** Beim Feinabstimmen eines 1-Mrd.-Modells ist der quanten-inspirierte Adapter bei gleicher Parameterzahl knapp schlechter als LoRA; innerhalb der Strukturfamilie trägt das Born-Quadrat messbar, aber klein. Ein Modell, ein Datensatz, n = 5. Wirkung klassisch (I-038).

## 02.12.2026 – I-053 „Replikation Strukturkopf bei gleichem Budget (CIFAR-100, SVHN, 96 Epochen)“: VORREGISTRIERUNG (vor jeder Zahl auf Mess-Seeds)
Vollständige Vorregistrierung in `vorreg_entwurf/I-053.md` (Entwurf 02.12. samt Nachtrag nach Modulbau und Vortest: Breite w = 48 bei K = 10 mit Toleranz 1,1 %, zusätzlicher Tuning-Schlüssel `cifar10|Ks@12`). Freigabe Malte 02.12.2026 („auf Raven“). Vorhaben `VORHABEN/FLAGGSCHIFF_QIRE-LM.md` (Spur 2).
- Modul `abteilungen/struktur_kopf_fair.py`, Profil `lauf_v5` (Kriterien im Code), Lader in `abteilungen/struktur_gross.py`. Vortest `_vortest_v5` bestanden (alle Urteilszweige erzwungen). Rauchtest nur auf Tuning-Seed 3390 (`phase2/flaggschiff/I-053_rauchtest.md`, kein Befund).
- Hypothesen H1a, H1b (Ks − Kklein > 0 auf CIFAR-100 bzw. SVHN), H2a, H2b (Ks − Klin > 0), Holm über diese vier, n = 10, gepaart einseitig t; Gesamturteil REPLIZIERT | TEILWEISE | NICHT_REPLIZIERT; H3 CIFAR-10 bei 96 Epochen außerhalb Holm; NK permutierte Labels, Kollaps-Regel, PK im Vortest.
- **Seeds:** Messung 3300–3309 (CIFAR-100), 3310–3319 (SVHN), 3320–3329 (CIFAR-10); Tuning 3390. Ort MPCDF Raven (CPU), Glieder ≤ 8 h mit Wiederaufnahme.
