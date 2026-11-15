## 4 Methode

<!-- Entwurf, Stand 15.11.2026 (überarbeitet). Quellen: INSTITUT/UEBERGABE.md §3, FORSCHUNGSMETHODIK.md, KERNAUSSAGE_2026-10-07.md, WISSEN/schluesse/S-001_bis_S-008.md, labor/statistik.py, seeds.json, werkzeuge/, MPI/ANLEITUNG.md. Literaturverweise noch Platzhalter. -->

Dieses Kapitel beschreibt, wie die Ergebnisse der Kapitel 5 bis 10 zustande kommen. Eine Zahl soll nicht vom Zufall, vom Seed oder vom Wohlwollen gegenüber dem eigenen Modell abhängen.

### 4.1 Vorregistrierung
Jeder Lauf wird vor dem Rechnen festgelegt: Hypothesen, Urteilskriterien, Seeds (Startwerte des Zufallsgenerators; je Seed eine unabhängige Wiederholung), Arme (die verglichenen Varianten) und Auswertung. Die Kriterien stehen im Code, das Urteil entsteht automatisch; eine Sperre beim Speichern lässt Ergebnisse nur zu, wenn Modul, Kennung und Seeds vorher eingetragen waren. pp = Prozentpunkte, bpc = Bit pro Zeichen (Sprachmodell, kleiner ist besser).

### 4.2 Tuning- und Mess-Seeds
Seit I-038 gilt: Messläufe nutzen Seeds ab 2000 mit Endziffern unter 90, Tuning und Rauchtests Endziffern ab 90 (z. B. 2099); ein Seed wird je Datensatz nur einmal vergeben. Die Lernrate wird für jeden Arm, auch für Referenzarme, auf eigenen Tuning-Seeds mit gleichem Budget gesucht (maßgeblich: der schlechteste Seed).

**Ausnahmen.** Ältere Läufe der Clifford-Linie haben eigene Bereiche; ihre Rauchtests liefen auf Mess-Seeds. T-ternaer (MNIST) und I-005-v2 (Fashion) teilen die Seeds 310 bis 319 auf verschiedenen Datensätzen. I-015-hybrid war als „frisch“ angemeldet, teilt aber die MNIST-Seeds 100 bis 109 mit I-024. Kapitel 5 und 6 nutzen davon nur I-005-v2.

### 4.3 Negativ- und Positivkontrollen
Jedes Ergebnis enthält eine Negativkontrolle: Training mit zufällig vertauschten Labels muss auf Zufallsniveau bleiben (zehn Klassen: Mittel zwischen 5 und 15 %), sonst gelten alle Hypothesen des Laufs als „unentschieden“. Die Positivkontrolle zeigt, dass die Messkette einen echten Unterschied findet; bei I-040 versagte sie, der Lauf wurde wiederholt.

### 4.4 Fairness: gleiche Parameter, Bytes und FLOPs
Ein Vorteil zählt nur gegen die stärksten klassischen Gegner bei gleichem Budget (S-002). Die Gegnerliste ist Pflichtfeld jeder Vorregistrierung (u. a. gerundete, niedrigrangige, dünn besetzte Schichten). Verglichen wird bei gleicher Zahl trainierter reeller Parameter, gleichen Bytes oder gleichen FLOPs (Rechenoperationen), über mindestens zwei Trainingslängen. Der Vorsprung von +5,61 pp gegen ein klassisches Modell mit 118 Parametern (Zelle: 110) war bei gleichem Bitbudget kein Born-Effekt (I-039-v2).

### 4.5 Statistik
Alle Vergleiche sind gepaart: Je Seed laufen zwei Arme auf denselben Daten, getestet wird die Differenz. Berichtet werden Mittel und 90-%-Konfidenzintervall (t-Intervall), nie der beste Lauf. Der Test stand je Lauf vorab fest:
- **Bildläufe** (I-038, I-041, I-039-v2, I-005-v2): exakter Wilcoxon-Test, einseitig, wenn die Richtung vorab feststand.
- **CIFAR-10 und Sprachmodell** (I-042, I-044, I-044-v4, I-045-Reihe, I-047, I-048): einseitiger gepaarter t-Test. Wilcoxon wäre bei n = 5 (I-042, I-044) zu grob (kleinster p-Wert 1/32) und steht dort nur beschreibend daneben; bei n = 10 reicht er nur bis p = 0,001.
- **Messphysik** (I-040-v2, I-046, I-046-v2): exakter Wilcoxon, n = 10.
- **Gleichwertigkeit** (TOST) in allen Gruppen: zwei einseitige t-Tests gegen die Bandgrenzen, Band ±0,5 pp (I-039-v2: ±1 pp; I-045-v5: ±0,02 bpc). Gleichwertig heißt: Das 90-%-Intervall liegt ganz im vorab festgelegten Band (5 % Irrtumswahrscheinlichkeit). Das Intervall kann die Null ausschließen und doch im Band liegen: messbar, aber praktisch bedeutungslos.
- **Holm-Korrektur** (gegen Zufallstreffer bei mehreren Tests) nur über die vorab angemeldete Familie (I-038: sieben Hypothesen je Datensatz).
- **±** vor einer Grenze (±0,5 pp) heißt: Band um null. Streuungen benenne ich ausdrücklich.

### 4.6 Wiederaufnahme, Fehlerbuch und Zahlen-Audit
Jeder Lauf speichert nach jedem Seed einen Zwischenstand und setzt nach Abbruch dort fort. Ein Zahlen-Audit gleicht Tabellenzahlen mit den Ergebnisdateien ab.

**Offenlegungen.** I-039: Der Rauchtest lief einmal auf Mess-Seed 2020. I-038: Die Clifford-Suche lief gepaart nur auf 10 Seeds, und der einseitige Wilcoxon-p-Wert in Gegenrichtung ist zu klein berechnet (in Datenrichtung korrekt). MNIST und Fashion-MNIST sind auf 16×16 verkleinert oder auf 32×32 umgerechnet; CIFAR-10 hat 32×32, die Ziffern in Kap. 9 8×8.

### 4.7 Rechenumgebung und Eigenanteil
Gerechnet wurde im Cloud-Container (4 Kerne), auf dem privaten PC (Ryzen 5 3600) und ab Oktober 2026 für längere Läufe auf dem Cluster Raven des MPCDF (bis 4 A100-GPUs je Knoten): I-044-v4, I-045-v3 bis v5, I-046-v2, I-047 bis I-049, T-ternaer-butterfly sowie I-050 und I-051 (noch ohne Ergebnisse, nicht verwendet); der GPU-Lauf I-043-1B (etwa 1 Mrd. Parameter) startete dort am 29.10.2026. [PLATZHALTER Malte: wer den Zugang zu Raven ermöglicht hat.]

**Was ich selbst gemacht habe.** Die Fragestellung und die Regeln in 4.1 bis 4.5 stammen von mir [PLATZHALTER Malte: Anlass der Fragestellung]. Konkret:
- [PLATZHALTER Malte: eine eigene Idee]
- [PLATZHALTER Malte: ein angezweifeltes Ergebnis und der Lauf, den ich daraufhin ansetzte, z. B. I-039-v2, I-044-v4; nur was zutrifft]
- [PLATZHALTER Malte: eine eingeführte Regel samt Grund; eine zurückgenommene Deutung (Kap. 8.2, 11.2); was ich selbst nachgerechnet habe]

Programmcode, Literaturarbeit, Rechnungen und Textentwürfe entstanden mit KI-Assistenz (Sprachmodelle), von mir angeleitet und geprüft (siehe „Unterstützungsleistungen“; Wortlaut noch zu prüfen).
