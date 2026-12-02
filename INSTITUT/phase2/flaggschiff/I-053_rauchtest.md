# I-053 Rauchtest (KEIN BEFUND)

**Rauchtest, kein Befund.** Nur Tuning-Seed 3390, CPU, 1 Thread (`OMP_NUM_THREADS=1`), Lernrate 3e-3, je Arm 1 Epoche. Genauigkeiten werden nicht berichtet und haben keine Aussage. Zweck: Funktionsprüfung von Ladern und `lauf_v5`-Bausteinen, Zeit je Epoche, Hochrechnung der Kernstunden gegen den Entwurf (≈ 370 h). Skript: `I-053_rauchtest.py`, Rohdaten: `I-053_rauchtest.json`.

Messbedingung: gemeinsamer Container (4 Kerne), Lastmittel 2,3–2,4 (Fremdprozesse anderer Arbeiten liefen parallel). Die Zeiten sind eher pessimistisch (gemessen mit Fremdlast), Schwankung geschätzt ±10 %.

## Zeit je Epoche (Sekunden, 1 Kern)
Teilmenge = 2560 Bilder (10 Batches), Hochrechnung = Zeit je Batch × Batches des vollen Trainings; „voll“ = 1 echte Epoche auf dem vollen Training (Eichung).

| Datensatz | n Training | Arm | Epoche Teilmenge (s) | hochgerechnet auf voll (s) | Epoche voll gemessen (s) |
|---|---|---|---|---|---|
| cifar100 | 50000 | Ks | 1.45 | 28.5 | 27.2 |
| cifar100 | 50000 | Klin | 1.07 | 20.9 | 23.6 |
| cifar100 | 50000 | Kklein | 1.28 | 25.0 | 24.6 |
| svhn | 73257 | Ks | 1.43 | 41.1 | 38.4 |
| svhn | 73257 | Klin | 1.18 | 33.9 | 34.3 |
| svhn | 73257 | Kklein | 1.03 | 29.4 | 33.4 |
| cifar10 | 50000 | Ks | 1.47 | 28.9 | 26.4 |
| cifar10 | 50000 | Klin | 1.38 | 27.1 | 23.2 |
| cifar10 | 50000 | Kklein | 1.38 | 27.1 | 23.4 |

Entwurf nahm 55 s je Epoche und Arm bei 50.000 Bildern an; gemessen werden 23–27 s (CIFAR) bzw. 33–38 s (SVHN, 1,47-fache Datenmenge). Die Hochrechnung aus der Teilmenge trifft die Volleppoche auf ca. ±10–20 % (zu klein, um sie für die Planung statt der Voll-Eichung zu nehmen).

## Hochrechnung Kernstunden (aus den gemessenen Vollepochen)
Messung = je (Datensatz, Arm) Σ Epochen (12+24+48+96, CIFAR-10: 48+96) × 10 Seeds. NK = Ks, 12 Epochen × 10 Seeds je Datensatz. Tuning = Seed 3390, 3 (unten) bis 4,5 (oben) Lernraten je (Datensatz, Arm, Epochenzahl) mit 90 % der Daten, plus Ks@12 für CIFAR-10 (NK-Rate).

| Teil | Messung (h) | NK (h) | Tuning (h) |
|---|---|---|---|
| A CIFAR-100 | 38 | 0.9 | 10–15 |
| B SVHN | 53 | 1.3 | 14–22 |
| C CIFAR-10 | 29 | 0.9 | 8–12 |
| **Summe** | 120 | 3.1 | 33–49 |

**Gesamt ≈ 156–172 Kernstunden** (aus der Teilmenge hochgerechnet: 159–176 h) gegen **≈ 370 h im Entwurf**, also etwa **2,2-mal weniger**. Ursache: Der Entwurf rechnete mit 55 s je Epoche aus der I-044-v4-Messung auf Raven; im Container laufen CIFAR-Epochen in ≈ 24–27 s. Die Rechnerei der Teile A/C im Entwurf (83 h / 66 h) liegt bei 38 h / 29 h, B (122 h) bei 53 h. Auf Raven (andere Kerne, ggf. langsamer) ist die Zeit neu zu messen; der Entwurf bleibt dort die vorsichtigere Obergrenze.

Wandzeit (bei 172 h): Ryzen 6 Kerne ≈ 1,2 Tage (aber Speicher, siehe Abweichungen), Raven 72 Prozesse ≈ 3–4 h. Längste Einzelaufgabe: SVHN, 96 Epochen ≈ 1.0 h.

## Was der Rauchtest geprüft hat
- Lader CIFAR-100 (50.000/10.000, 100 Klassen) und SVHN (73.257/26.032, 10 Klassen, ohne „extra“) laufen, Validierungsausschnitt (letzte 10 %) enthält alle Klassen.
- `trainiere_v5` läuft für alle drei Arme auf allen drei Datensätzen (1 Epoche, ohne Instabilität).
- Ausdrücklich NICHT geprüft/gemessen: Genauigkeiten, Lernraten, Epochenwahl.
