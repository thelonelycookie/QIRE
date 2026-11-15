## 4 Methode

<!-- Entwurf, Stand 15.11.2026 (überarbeitet). Quellen: INSTITUT/UEBERGABE.md §3, FORSCHUNGSMETHODIK.md, KERNAUSSAGE_2026-10-07.md, WISSEN/schluesse/S-001_bis_S-008.md (S-002), labor/statistik.py, seeds.json, werkzeuge/, MPI/ANLEITUNG.md. Literaturverweise noch Platzhalter. -->

Dieses Kapitel beschreibt, wie die Ergebnisse der Kapitel 5 bis 10 zustande kommen. Eine Zahl soll nicht vom Zufall, vom Seed oder vom Wohlwollen gegenüber dem eigenen Modell abhängen.

### 4.1 Vorregistrierung
Jeder Lauf bekommt eine Kennung und wird vor dem Rechnen festgelegt: Hypothesen, Urteilskriterien, Seeds (Startwerte des Zufallsgenerators; je Seed eine unabhängige Wiederholung), Arme (die verglichenen Varianten) und Auswertung. Die Kriterien stehen im Code, das Urteil wird automatisch als Text erzeugt. Eine Sperre beim Speichern nimmt Ergebnisdateien nur an, wenn das Modul schon früher eingecheckt war, die Kennung in der Agenda steht und die Seeds im Seed-Register eingetragen sind. pp = Prozentpunkte, bpc = Bit pro Zeichen (Sprachmodell, kleiner ist besser).

### 4.2 Tuning- und Mess-Seeds
Seit den Läufen ab I-036 gilt: Messläufe nutzen Seeds ab 2000 mit Endziffern unter 90, Tuning und Rauchtests Endziffern ab 90 (z. B. 2099); ein Seed wird je Datensatz nur einmal vergeben (`seeds_pruefen.py`). Die Lernrate wird für jeden Arm, auch für Referenzarme, auf eigenen Tuning-Seeds mit gleichem Budget gesucht; maßgeblich ist der schlechteste Tuning-Seed, weil die Wahl bei nur zwei Seeds mehrfach wechselte.

**Ausnahmen.** Ältere Läufe der Clifford-Linie haben eigene Bereiche, ihre Rauchtests liefen auf ersten Mess-Seeds. T-ternaer (MNIST) und I-005-v2 (Fashion) teilen die Seeds 310 bis 319 auf verschiedenen Datensätzen. I-015-hybrid war als „frisch“ angemeldet, teilt aber die MNIST-Seeds 100 bis 109 mit I-024 (andere Fragen, gleiche Datenaufteilung). Kapitel 5 und 6 nutzen davon nur I-005-v2.

### 4.3 Negativ- und Positivkontrollen
Jedes Ergebnis enthält eine Negativkontrolle: Training mit zufällig vertauschten Labels muss auf Zufallsniveau bleiben (zehn Klassen: Mittel zwischen 5 und 15 %; I-048 prüft nur die Obergrenze), sonst gelten alle Hypothesen des Laufs als „unentschieden“. Die Positivkontrolle zeigt, dass die Messkette einen echten Unterschied finden kann; bei I-040 versagte sie (0,868 gegen Schwelle 0,88), der Lauf wurde als I-040-v2 wiederholt. Gleichwertigkeit wird nie aus „nicht signifikant“ geschlossen (4.5).

### 4.4 Fairness: gleiche Parameter, Bytes und FLOPs
Ein Vorteil zählt nur gegen die stärksten klassischen Gegner bei gleichem Budget (S-002). Die Gegnerliste ist Pflichtfeld jeder Vorregistrierung, u. a. gerundete Gewichte (GPTQ), dünn besetzte und niedrigrangige Schichten, schnelle Transformationen (DCT, Monarch), quadriertes ReLU. Verglichen wird bei gleicher Zahl trainierter reeller Parameter, gleichen Bytes oder gleichen FLOPs (Rechenoperationen), über mindestens zwei Trainingslängen; diskrete Strukturbits werden getrennt gezählt. Der Vorsprung von +5,61 pp gegen ein klassisches Modell mit 118 Parametern (Zelle: 110) war bei gleichem Bitbudget kein Born-Effekt (I-039-v2).

### 4.5 Statistik
Alle Vergleiche sind gepaart: Je Seed laufen zwei Arme auf denselben Daten, getestet wird die Differenz. Berichtet werden Mittel und 90-%-Konfidenzintervall (t-Intervall), nie der beste Lauf. Der Test steht je Lauf in der Vorregistrierung:
- **Bildläufe** (I-038, I-041, I-039-v2, I-005-v2): exakter Wilcoxon-Test, einseitig, wenn die Richtung vorab feststand.
- **CIFAR-10 und Sprachmodell** (I-042, I-044, I-044-v4, I-045-Reihe, I-047, I-048): einseitiger gepaarter t-Test. Bei n = 5 (I-042, I-044) ist Wilcoxon zu grob (kleinster p-Wert 1/32), dort steht er nur beschreibend daneben. Exakter Wilcoxon liefert zweiseitig frühestens 2/2ⁿ (n = 10: 0,002); kleinere Holm-p-Werte stammen daher aus t-Tests.
- **Messphysik** (I-046-v2): exakter Wilcoxon, n = 10.
- **Gleichwertigkeit** (TOST) in allen Gruppen: zwei einseitige t-Tests gegen die Bandgrenzen, Band ±0,5 pp (I-039-v2: ±1 pp; I-045-v5: ±0,02 bpc). Gleichwertig heißt: Das 90-%-Intervall liegt ganz im vorab festgelegten Band (5 % Irrtumswahrscheinlichkeit). Das ist nicht „genau null“: Ein Intervall kann die Null ausschließen und im Band liegen; der Unterschied ist dann messbar, aber praktisch bedeutungslos.
- **Holm-Korrektur** (gegen Zufallstreffer bei mehreren Tests) nur über die vorab angemeldete Familie, in I-038 sieben Hypothesen je Datensatz. Befunde aus verschiedenen Läufen zähle ich erst nach Wiederholung (z. B. I-042 mit I-042-r).
- **±** vor einer Grenze (±0,5 pp) heißt: Band um null. Streuungen nenne ich ausdrücklich als Standardabweichung oder Intervall.

### 4.6 Wiederaufnahme, Fehlerbuch und Zahlen-Audit
Jeder Lauf speichert nach jedem Seed einen Zwischenstand und setzt nach einem Abbruch dort fort (bestätigt durch den Verlust von I-036 beim Container-Neustart am 05.10.). Fehlversuche stehen mit Lehre in einem Fehlerbuch; ein Zahlen-Audit gleicht Tabellenzahlen mit den Ergebnisdateien ab.

**Offenlegungen.** I-039: Der Rauchtest lief einmal auf Mess-Seed 2020. I-038: Die Clifford-Suche lief gepaart nur auf 10 Seeds, und der einseitige Wilcoxon-p-Wert in Gegenrichtung ist zu klein berechnet (in Datenrichtung korrekt). MNIST und Fashion-MNIST sind auf 16×16 verkleinert oder auf 32×32 umgerechnet; CIFAR-10 hat 32×32, die Ziffern in Kap. 9 8×8. I-042 und I-044 begannen mit 5 Seeds und 4 bis 5 Epochen.

### 4.7 Rechenumgebung und Eigenanteil
Gerechnet wurde im Cloud-Container (4 Kerne), auf dem privaten PC (Ryzen 5 3600, 16 GB) und ab Oktober 2026 für längere Läufe auf dem Cluster Raven des MPCDF (Slurm, bis 4 A100-GPUs je Knoten): I-044-v4, I-045-v3 bis v5, I-046-v2, I-047, I-048, I-049, T-ternaer-butterfly, I-050/I-051 (Ergebnisse noch nicht im Repository, nicht verwendet) und der GPU-Lauf I-043-1B (gestartet 29.10.2026, ohne Ergebnis). [PLATZHALTER Malte: wer den Zugang zu Raven ermöglicht hat.] Werkzeuge: Python, PyTorch, NumPy, SciPy, Qiskit, matplotlib und eigene Skripte.

**Was ich selbst gemacht habe.** Die Fragestellung und die Regeln in 4.1 bis 4.5 stammen von mir [PLATZHALTER Malte: Anlass der Fragestellung]. Konkret habe ich entschieden:
- [PLATZHALTER Malte: eine eigene Idee, z. B. warum ich die gelernte Zelle gegen eine feste Mischung testen wollte]
- [PLATZHALTER Malte: ein Ergebnis, das ich angezweifelt habe, und der Lauf, den ich daraufhin angesetzt habe, z. B. I-039-v2, I-044-v4, I-045-v3 bis v5; nur eintragen, was zutrifft]
- [PLATZHALTER Malte: eine Regel, die ich eingeführt habe, und warum]
- [PLATZHALTER Malte: eine Deutung, die ich zurückgenommen habe (Kap. 8.2, 11.2), und was ich selbst nachgerechnet oder geprüft habe]

Programmcode, Literaturarbeit, Rechnungen und Textentwürfe entstanden mit KI-Assistenz (Sprachmodelle), von mir angeleitet und geprüft (Kapitel „Unterstützungsleistungen“, Wortlaut noch zu prüfen).
