# 4 Methode

*Entwurf, Stand 14.11.2026. Alle Angaben aus `INSTITUT/UEBERGABE.md` §3, `INSTITUT/FORSCHUNGSMETHODIK.md`, `INSTITUT/KERNAUSSAGE_2026-10-07.md`, `WISSEN/schluesse/S-001_bis_S-008.md` (S-002), `INSTITUT/labor/statistik.py`, `INSTITUT/seeds.json`, `werkzeuge/` und `MPI/ANLEITUNG.md`. Literaturverweise noch als Platzhalter.*

Dieses Kapitel beschreibt, wie die Ergebnisse der Kapitel 5 bis 10 zustande kommen. Das Ziel ist, dass eine Zahl nicht vom Zufall, vom Seed oder vom Wohlwollen gegenüber dem eigenen Modell abhängt. Dazu dienen feste Regeln, die vor jedem Lauf gelten.

## 4.1 Vorregistrierung

Jeder Lauf bekommt eine Kennung (z. B. I-038) und wird vor dem Rechnen festgelegt. Festgelegt werden die Hypothesen, die Urteilskriterien (Äquivalenzgrenzen, Mindestgrößen), die Seeds, die Arme und die Auswertung. Die Kriterien stehen im Code des Moduls; das Urteil wird als Text automatisch erzeugt. Die Vorregistrierung wird vor den Ergebnissen eingecheckt. Ein Pre-commit-Hook erzwingt das: Ergebnisdateien werden nur angenommen, wenn das Modul schon in einem früheren Commit lag, die Kennung in der Agenda steht und die Seeds im Seed-Register eingetragen sind. Zu jedem Modul gehört ein Vortest, der jeden Urteilszweig auf synthetischen Daten erzwingt, damit kein Zweig der Auswertung ungeprüft bleibt.

## 4.2 Tuning-Seeds und Mess-Seeds

Seeds sind in Blöcken getrennt. Messläufe nutzen Seeds ab 2000 mit Endziffern unter 90; Tuning, Entwürfe und Rauchtests nutzen Seeds mit Endziffern ab 90 (z. B. 2099). Seeds eines Messlaufs werden nur einmal vergeben. Ein Skript (`werkzeuge/seeds_pruefen.py`) prüft Blockregeln und Doppelnutzung gegen `INSTITUT/seeds.json`. Die Lernrate wird für jeden Arm auf eigenen Tuning-Seeds gesucht, mit einem Gitter, das in beide Richtungen verlängert werden kann. Maßgeblich ist der schlechteste Tuning-Seed, nicht das Mittel (`gittersuche_stabil`), weil die einfache Suche mit zwei Seeds in einer Nacht dreimal kippte. Auch Referenzarme bekommen ihre eigene Rate und dasselbe Budget.

## 4.3 Negativ- und Positivkontrollen

Jedes Ergebnis enthält eine Negativkontrolle (NK): Das Modell wird auf Trainingsdaten mit zufällig vertauschten Labels trainiert und muss auf Zufallsniveau bleiben (z. B. Mittel in 0,05 bis 0,15 bei zehn Klassen). Besteht sie nicht, werden alle Hypothesen des Laufs „unentschieden“ (HU). Die Positivkontrolle (PK) zeigt, dass die Messkette einen echten Unterschied finden kann; ohne sie wäre „kein Unterschied“ wertlos. Ein Beispiel für die Wirkung: In I-040 versagte PK-1 (0,868 gegen Schwelle 0,88), deshalb galt dort nur H1, und der Lauf wurde als I-040-v2 wiederholt. Gleichwertigkeit wird nie aus „nicht signifikant“ geschlossen, sondern mit einem Äquivalenztest (4.5) gezeigt.

## 4.4 Fairness: gleiche Parameter, Bytes und FLOPs

Ein Vorteil zählt nur gegen die stärksten klassischen Gegner, bei gleichem Budget (Schluss S-002 in `WISSEN/schluesse`). Die Gegnerliste ist Pflichtfeld jeder Vorregistrierung; sie enthält u. a. Gruppenskalen mit GPTQ-Rundung, Lloyd-Gitter, Sparsity mit eingerechneter Maske, Low-Rank, Monarch/BTT, DCT, FlyHash, ReLU² und ein diagonales SSM. Verglichen wird bei gleicher Zahl trainierter reeller Parameter, gleichen Bytes inklusive Skalen, Masken und Codebuch, oder gleichen FLOPs, und über mindestens zwei Trainingslängen. Die Zählregel trennt reelle Parameter von diskreten Strukturbits und weist beide Fassungen („formal“ und „streng“) aus. Wie nötig das ist, zeigte I-039: Der Vorsprung von +5,61 pp gegen ein klassisches 118-Parameter-Modell war bei gleichem Bitbudget kein Born-Effekt (I-039-v2). Rauchtests mit zu wenigen Schritten täuschten ebenfalls (I-049).

## 4.5 Statistik

Alle Vergleiche sind gepaart: Je Seed werden zwei Arme auf denselben Daten verglichen und die Differenz ausgewertet. Berichtet werden Mittel und 90-%-Konfidenzintervall (t-Intervall, entspricht zwei einseitigen Tests zum Niveau 5 %), nie der beste Lauf. Verwendet werden:

- **Exakter Wilcoxon-Vorzeichen-Rang-Test**, nie asymptotisch. Der kleinste erreichbare p-Wert ist 2/2ⁿ; daher muss n groß genug sein. Bei n = 5 (I-042) wurde deshalb ein gepaarter t-Test konfirmatorisch verwendet und der Wilcoxon-Test beschreibend daneben gestellt.
- **TOST** (zwei einseitige Tests) für Gleichwertigkeit, mit Grenzen relativ zum erwarteten Effekt: ±0,5 pp in I-038, ±1 pp in I-039-v2. Auch als verteilungsfreie Wilcoxon-Variante.
- **Holm-Korrektur** nur über die vorab angemeldete Familie von Hypothesen (z. B. ×7 in I-038).

## 4.6 Wiederaufnahme, Fehlerbuch und Zahlen-Audit

Jeder Lauf speichert nach jedem Seed einen Zwischenstand und setzt nach einem Abbruch dort fort (Wiederaufnahme je Seed, Pflicht). Der Verlust von I-036 beim Neustart eines Containers (05.10.) hat das bestätigt. Rohdaten werden sofort gesichert und nie überschrieben.

Gescheiterte Versuche werden nicht gelöscht, sondern im `FEHLERBUCH.md` mit Lehre und Folgefrage festgehalten; ein Lint (`werkzeuge/fehlerbuch_lint.py`) prüft Module auf bekannte Fehlerklassen (z. B. Arm erbt fremden Kopf, BLAS-Threads, Rauchtest auf Mess-Seed). Ein Zahlen-Audit (`werkzeuge/zahlen_audit.py`) gleicht die Tabellenzahlen im Laborbuch mit den Ergebnis-JSONs ab; nur „abweichend“ löst Alarm aus. Alle Abbildungen dieser Arbeit werden direkt aus den Ergebnis-JSONs erzeugt, nichts wird dafür neu gerechnet.

**Offenlegungen.** I-039: der Rauchtest lief einmal auf Mess-Seed 2020. I-038: Die Clifford-Suche lief gepaart nur auf 10 Seeds. Alle Bilder sind 16×16 oder auf 32×32 hochskaliert (kein neuer Bildinhalt). I-042 und I-044 begannen mit 5 Seeds und 4 bis 5 Epochen. Bekannte, nicht behobene Mängel einzelner Altmodule stehen in `START.md` §5.

## 4.7 Rechenumgebung und Werkzeuge

Gerechnet wurde in drei Umgebungen: im Cloud-Container (4 Kerne, ein Lauf nach dem anderen, `OMP_NUM_THREADS=1`), auf dem privaten PC (AMD Ryzen 5 3600, 6 Kerne, 16 GB) für lange Läufe wie die Sprachmodelle, und auf dem Cluster Raven des MPCDF in Garching (Slurm, Knoten mit je bis zu 4 A100-GPUs, 24 Stunden je Job), der für einen GPU-Lauf mit einem Sprachmodell von etwa 1 Mrd. Parametern (I-043-1B) vorbereitet und am 27.10.2026 getestet wurde. Der Zugang läuft über SSH mit Zwei-Faktor-Anmeldung durch den Verfasser.

| Werkzeug | Zweck |
|---|---|
| Python, PyTorch, NumPy, SciPy | Modelle, Training, Statistik |
| Qiskit | Quantenschaltungen im Simulator (exakte Simulation) |
| `direktor.py`, `abteilungen/` | Laufsteuerung, Vorregistrierung, automatisches Urteil, Wiederaufnahme |
| `labor/statistik.py`, `labor/gemeinsam.py` | gepaarte Tests, TOST, Holm, Konfidenzintervalle, Lernratensuche |
| `seeds.json`, `seeds_pruefen.py` | Seed-Register und Blockprüfung |
| Pre-commit-Hook, pytest | Vorregistrierung erzwingen, schnelle Tests |
| `FEHLERBUCH.md`, `fehlerbuch_lint.py` | Fehlerkultur und statische Prüfung |
| `zahlen_audit.py` | Abgleich Tabellenzahlen gegen Ergebnis-JSONs |
| matplotlib | Abbildungen aus den Ergebnis-JSONs |
| Slurm (Raven) | Langläufe und GPU-Läufe auf dem Cluster |

**Eigenanteil und Hilfsmittel.** Fragestellung, Entscheidungen und Bewertung stammen vom Verfasser. Programmcode, Literaturarbeit und Rechnungen wurden mit KI-Assistenz (Sprachmodelle) erstellt, vom Verfasser angeleitet und geprüft. Das wird im Kapitel „Unterstützungsleistungen“ ausgewiesen (Pflicht nach Leitfaden, Wortlaut noch zu prüfen).
