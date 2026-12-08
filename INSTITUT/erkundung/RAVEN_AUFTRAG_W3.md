# Auftrag an die Raven-/Pi-Sitzung: Erkundungspaket Welle 3 (zum Einfügen)

Erkundungspaket Welle 3 starten (Freigabe Malte 08.12.: „alles testen, ganz breit“). Das sind **Erkundungen auf Tuning-Seeds 950–954, keine Befunde**: nichts in LABORBUCH, `agenda.json` oder `seeds.json`, kein direktor-Lauf. Plan: `INSTITUT/erkundung/WELLE3_PLAN.md`.

1. **Code holen:** `cd ~/qire && git stash; git pull --no-rebase` (main). Prüfen: `ls INSTITUT/erkundung/W[0-9][0-9].py | wc -l` muss **15** ergeben; `ls MPI/daten_welle3.sh MPI/slurm/erkundung_w3.sbatch MPI/slurm/w01_merkmale.sbatch` muss alle drei finden.
2. **Umgebung:** In `~/venvs/qire` müssen `torch`, `torchvision`, `numpy`, `scipy`, `pillow` liegen (`python -c "import torchvision"`); sonst `pip install torchvision pillow`.
3. **Daten (Login-Knoten, mit Internet, idempotent):** `bash MPI/daten_welle3.sh`. Lädt ResNet-18-Gewichte nach `$HOME/qire_modelle/resnet18-f37072fd.pth` (SHA-256-Präfix geprüft), CIFAR-100 (md5 `eb9058c3a382ffc7106e4002c42a8d85` geprüft → `INSTITUT/daten/cifar100.npz`), SVHN, CIFAR-10, MNIST, Fashion, deutschen Text (de_gsd) und den BPE-Cache. Am Ende steht der Pfad für `QIRE_RESNET18`. Bei Fehler (z. B. md5, fehlendes Paket) melden, nicht umbauen. Der CIFAR-100-Download (ca. 160 MB) kann je nach Verbindung mehrere Minuten dauern.
4. **ResNet-Merkmale (W01-Cache, Rechenknoten, eigener Job):** `mkdir -p logs && sbatch MPI/slurm/w01_merkmale.sbatch` (16 Kerne, ≤ 4 h, erwartet 10–30 min). Warten, bis `INSTITUT/daten/merkmale_resnet18_{cifar10,cifar100,svhn}.npz` alle existieren (`ls -l INSTITUT/daten/merkmale_resnet18_*.npz`; bei Zeitlimit einfach neu einreichen, Vorhandenes wird übersprungen). W01, W09 und W15 lesen diese Caches.
5. **Hauptlauf:** `sbatch MPI/slurm/erkundung_w3.sbatch` (1 Knoten, 72 Kerne, 24 h; 75 Aufgaben = 15 Skripte × Seeds 950–954, je ≤ 45 min auf 1 Kern; Log in `logs/qire-erkundung-w3-<Job>.out`). Fertige `roh/W*_s95?.json` werden übersprungen; bei Abbruch einfach neu einreichen. Nur einzelne Skripte: `sbatch MPI/slurm/erkundung_w3.sbatch --nur W14 W15`.
6. **Prüfung nach dem Lauf:**
   - `ls INSTITUT/erkundung/roh/W[0-9][0-9]_s95[0-4].json | wc -l` → 75.
   - Fehler: `grep -l FEHLER INSTITUT/erkundung/roh/W*.log` und Log-Enden lesen (Job-Ausgabe zeigt `FEHLER <Code>` je Aufgabe). Fehler melden, nicht umbauen.
   - Ampel: `cd INSTITUT && python3 erkundung/auswertung.py --nur W --out erkundung/auswertung_w3.md` (Tabelle der 15 Kandidaten mit Gewinn, plus/n, t, Ampel; Nebenvergleiche `W14.1` … aus den `haupt_*`-Feldern). Die Tabelle ins Gespräch kopieren.
7. **Ergebnisse sichern und pushen:**
   - `tar czf logs/erkundung_w3_roh.tgz INSTITUT/erkundung/roh/W*` (Rohdaten und Logs; `roh/` und `logs/` sind gitignored).
   - Die endgültigen JSON einchecken (nicht `*_schnell*`, nicht `*.partial`): `git add -f INSTITUT/erkundung/roh/W[0-9][0-9]_s95[0-4].json INSTITUT/erkundung/auswertung_w3.md`, Commit **unter Maltes Namen, ohne Co-Authored-By-, Session- oder KI-Zeilen**, dann `git pull --no-rebase && git push` auf `main`.
   - Bescheid geben: Pfad der `.tgz`, Zahl fertiger Aufgaben, Fehler, Laufzeit des Jobs.
8. **Nicht tun:** LABORBUCH, `agenda.json`, `seeds.json`, `direktor.py lauf` anfassen; Mess-Seeds benutzen; Skripte umbauen. Grüne Kandidaten bekommen erst danach eine eigene Vorregistrierung (I-06x) und laufen auf Mess-Seeds nur mit Maltes Zustimmung.

## Aufwand (Schätzung aus den Kopfkommentaren der Skripte, Minuten je Seed auf 1 Kern)
W01 8 · W02 6 · W03 20 · W04 12 · W05 3 · W06 25 · W07 25 · W08 15 · W09 5 · W10 25 · W11 21 · W12 43 · W13 33 · W14 10 · W15 16 = **267 min je Seed-Satz**.
- × 5 Seeds = 1335 min ≈ **22 Kernstunden** reine Rechnung (75 Aufgaben).
- Merkmals-Job (W01-Cache): ca. 75000 Bilder à 224×224, ca. 35–45 Bilder/s je Kern → ca. 0,6 Kernstunden Rechnung; als 16-Kern-Job ca. 10–30 min Laufzeit (≈ 3–8 Kernstunden reserviert).
- Hauptlauf: auf 72 Kernen Untergrenze ca. 19 min; wegen der längsten Aufgabe (W12, 43 min) und Speicherbandbreite bei 72 gleichzeitigen Prozessen realistisch **1–1,5 h Laufzeit** ≈ 72–108 Kernstunden reserviert. Das 24-h-Limit ist sehr großzügig; die Zeiten kommen großteils aus dem Container (Raven vermutlich schneller).
- Gesamt: ca. **25 Kernstunden Rechnung**, ca. **80–120 Kernstunden abgerechnet**, wenn der volle Knoten für die Laufzeit gezählt wird.
