## 4 Methode

<!-- Entwurf, Stand 14.11.2026. Quellen: INSTITUT/UEBERGABE.md §3, FORSCHUNGSMETHODIK.md, KERNAUSSAGE_2026-10-07.md, WISSEN/schluesse/S-001_bis_S-008.md (S-002), labor/statistik.py, seeds.json, werkzeuge/, MPI/ANLEITUNG.md. Literaturverweise noch Platzhalter. -->

Dieses Kapitel beschreibt, wie die Ergebnisse der Kapitel 5 bis 10 zustande kommen. Eine Zahl soll nicht vom Zufall, vom Seed oder vom Wohlwollen gegenüber dem eigenen Modell abhängen.

### 4.1 Vorregistrierung
Jeder Lauf bekommt eine Kennung (z. B. I-038) und wird vor dem Rechnen festgelegt: Hypothesen, Urteilskriterien (Äquivalenzgrenzen, Mindestgrößen), Seeds, Arme und Auswertung. Die Kriterien stehen im Code des Moduls, das Urteil wird automatisch als Text erzeugt. Ein Pre-commit-Hook nimmt Ergebnisdateien nur an, wenn das Modul schon in einem früheren Commit lag, die Kennung in der Agenda steht und die Seeds im Seed-Register eingetragen sind. Ein Vortest erzwingt jeden Urteilszweig auf synthetischen Daten.

### 4.2 Tuning- und Mess-Seeds
Messläufe nutzen Seeds ab 2000 mit Endziffern unter 90; Tuning, Entwürfe und Rauchtests nutzen Endziffern ab 90 (z. B. 2099). Ein Seed wird nur einmal vergeben (`seeds_pruefen.py` prüft das gegen `seeds.json`). Die Lernrate wird für jeden Arm, auch für Referenzarme, auf eigenen Tuning-Seeds mit gleichem Budget gesucht. Maßgeblich ist der schlechteste Tuning-Seed, nicht das Mittel, weil die einfache Suche mit zwei Seeds in einer Nacht dreimal kippte.

### 4.3 Negativ- und Positivkontrollen
Jedes Ergebnis enthält eine Negativkontrolle (NK): Training mit zufällig vertauschten Labels muss auf Zufallsniveau bleiben (Mittel in 0,05 bis 0,15 bei zehn Klassen); sonst werden alle Hypothesen des Laufs „unentschieden“ (HU). Die Positivkontrolle (PK) zeigt, dass die Messkette einen echten Unterschied finden kann. In I-040 versagte PK-1 (0,868 gegen Schwelle 0,88); deshalb galt nur H1, und der Lauf wurde als I-040-v2 wiederholt. Gleichwertigkeit wird nie aus „nicht signifikant“ geschlossen, sondern per Äquivalenztest (4.5).

### 4.4 Fairness: gleiche Parameter, Bytes und FLOPs
Ein Vorteil zählt nur gegen die stärksten klassischen Gegner bei gleichem Budget (S-002). Die Gegnerliste ist Pflichtfeld jeder Vorregistrierung, u. a. Gruppenskalen mit GPTQ-Rundung, Lloyd-Gitter, Sparsity mit Maske, Low-Rank, Monarch/BTT, DCT, FlyHash, ReLU² und ein diagonales SSM. Verglichen wird bei gleicher Zahl trainierter reeller Parameter, gleichen Bytes (inklusive Skalen, Masken, Codebuch) oder gleichen FLOPs, über mindestens zwei Trainingslängen. Die Zählregel trennt reelle Parameter von diskreten Strukturbits und weist „formal“ und „streng“ aus. Der Vorsprung von +5,61 pp gegen ein klassisches 118-Parameter-Modell (I-039) war bei gleichem Bitbudget kein Born-Effekt (I-039-v2); Rauchtests mit zu wenigen Schritten täuschten ebenfalls (I-049).

### 4.5 Statistik
Alle Vergleiche sind gepaart (je Seed zwei Arme auf denselben Daten). Berichtet werden Mittel und 90-%-Konfidenzintervall, nie der beste Lauf. Verwendet werden:

- **Exakter Wilcoxon-Vorzeichen-Rang-Test**, nie asymptotisch; der kleinste p-Wert ist 2/2ⁿ. Bei n = 5 (I-042) wurde daher ein gepaarter t-Test konfirmatorisch verwendet und Wilcoxon beschreibend dazugestellt.
- **TOST** für Gleichwertigkeit mit Grenzen relativ zum erwarteten Effekt: ±0,5 pp in I-038, ±1 pp in I-039-v2.
- **Holm-Korrektur** nur über die vorab angemeldete Hypothesenfamilie (z. B. ×7 in I-038).

### 4.6 Wiederaufnahme, Fehlerbuch und Zahlen-Audit
Jeder Lauf speichert nach jedem Seed einen Zwischenstand und setzt nach einem Abbruch dort fort; der Verlust von I-036 beim Container-Neustart (05.10.) hat das bestätigt. Gescheiterte Versuche stehen mit Lehre im `FEHLERBUCH.md`; ein Lint prüft Module auf bekannte Fehlerklassen. Ein Zahlen-Audit gleicht Tabellenzahlen mit den Ergebnis-JSONs ab.

**Offenlegungen.** I-039: Der Rauchtest lief einmal auf Mess-Seed 2020. I-038: Die Clifford-Suche lief gepaart nur auf 10 Seeds. Alle Bilder sind 16×16 oder auf 32×32 hochskaliert. I-042 und I-044 begannen mit 5 Seeds und 4 bis 5 Epochen. Bekannte Mängel einzelner Altmodule stehen in `START.md` §5.

### 4.7 Rechenumgebung und Werkzeuge
Gerechnet wurde im Cloud-Container (4 Kerne, ein Lauf nach dem anderen), auf dem privaten PC (Ryzen 5 3600, 6 Kerne, 16 GB) für lange Läufe wie die Sprachmodelle und auf dem Cluster Raven des MPCDF (Slurm, bis zu 4 A100-GPUs je Knoten, 24 Stunden je Job), der für den GPU-Lauf I-043-1B (etwa 1 Mrd. Parameter) vorbereitet und am 27.10.2026 getestet wurde.

| Werkzeug | Zweck |
|---|---|
| Python, PyTorch, NumPy, SciPy, Qiskit | Modelle, Training, Statistik, Simulation |
| `direktor.py`, `labor/` | Laufsteuerung, Urteil, Statistik, Lernratensuche |
| `seeds.json`, Pre-commit-Hook | Seed-Register, Vorregistrierung erzwingen |
| `fehlerbuch_lint.py`, `zahlen_audit.py` | Fehlerprüfung, Zahlenabgleich |
| matplotlib | Abbildungen aus Ergebnis-JSONs |

**Eigenanteil und Hilfsmittel.** Fragestellung, Entscheidungen und Bewertung stammen vom Verfasser. Programmcode, Literaturarbeit und Rechnungen entstanden mit KI-Assistenz (Sprachmodelle), vom Verfasser angeleitet und geprüft; das steht im Kapitel „Unterstützungsleistungen“ (Wortlaut noch zu prüfen).
