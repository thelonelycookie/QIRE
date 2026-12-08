# Erkundungspaket Welle 3 (08.12.2026): Plan

Freigabe Malte 08.12.: „alles testen, ganz breit, auch verrückte Ideen“. Wie Welle 2 (`00_AUFTRAG.md`) sind das **Erkundungen, keine Befunde**: Tuning-Seeds 950–954, nichts in LABORBUCH, agenda oder seeds.json, kein direktor-Lauf. Was grün wird, bekommt danach eine eigene Vorregistrierung (I-06x) und läuft auf Mess-Seeds nur mit Maltes Zustimmung. Wirkung klassisch (I-038), formuliert wird „quanten-inspiriert“.

## 1. Abgleich mit Bestehendem (nicht doppelt bauen)
| Idee aus dem Chat 07./08.12. | schon abgedeckt durch | Folge |
|---|---|---|
| Hadamard-KV-Cache 2–3 Bit | Welle 2 K05, Flaggschiff I-052 | nicht neu bauen |
| Training in Hadamard-Basis / Optimiererzustand | Welle 2 K07, K08 | nicht neu bauen |
| geteilte Schicht, verschiedene Drehungen | Welle 2 K01 | nicht neu bauen |
| Dekohärenz-Dropout | Welle 2 K15 | nicht neu bauen |
| Born-Normierung | Welle 2 K09 | nicht neu bauen |
| Abkühlen zur Quantisierung | Welle 2 E3 (weicher Übergang fp→2 Bit) | nicht neu bauen |
| Phasen-Fastfood | Welle 27.10. r3: reell + z² schlägt Nur-Phase | gestrichen |
| QIRE-Adapter + LoRA | T-005: „QIRE+LoRA ergänzt nicht“ | gestrichen |
| Born-Aufmerksamkeit, MPO-Kompression | Flaggschiff I-058, I-054 | dort |
| Strukturkopf-Replikation CIFAR-100/SVHN | I-053 (vorregistriert) | dort |

**Offen:** Ob Welle 2 auf Raven gerechnet wurde, ist unklar (`roh/` auf main leer). Anfrage an die Pi-/Raven-Session läuft.

## 2. Die neuen Kandidaten
Je Kandidat ein Skript `INSTITUT/erkundung/Wxx.py` nach den Regeln aus `00_AUFTRAG.md` (`main(seed) -> dict`, `--seed`, `--schnell` ≤ 2 min im Container, Ausgabe `roh/Wxx_s<seed>.json`, je Seed ≤ 45 min auf 1 Kern, härteste klassische Kontrolle, Parameter/FLOPs/Bytes ausweisen). Hauptvergleich und Schwelle stehen vorab fest (für `auswertung.py`: gewonnen = Idee besser als beste Kontrolle; Schwelle 0,5 pp bzw. 0,010 bpc).

| ID | Idee | Quanten-Bild | Hauptvergleich (Idee gegen härteste Kontrolle) | Daten | P (vorab) |
|---|---|---|---|---|---|
| W01 | Strukturkopf auf eingefrorenen vortrainierten Merkmalen | Messung nach Mischung | Fastfood + z² + linear gegen dichten Kopf gleicher Parameter und gegen linearen Kopf; Merkmale aus ImageNet-ResNet-18 (torchvision), vorab einmal berechnet | CIFAR-10, CIFAR-100, SVHN | 45 % |
| W02 | Komplementäre Messbasen (Z- und X-Basis) | Tomografie: in zwei Basen messen | Pixel-z² ⊕ Hadamard-z² gegen zwei verschiedene Hadamard-Basen gleicher Merkmalzahl und gegen eine Basis doppelter Breite | MNIST, Fashion 16×16 | 35 % |
| W03 | Born-Softmax: p ∝ z² statt exp | Born-Regel als Ausgabe | Test-Genauigkeit/-Verlust gegen Softmax, Lernrate je Arm getunt; Zeit für die Ausgabeschicht ausweisen | MNIST-MLP, Byte-LM d = 128 | 30 % (gleichauf 50 %) |
| W04 | 1-Bit-Fastfood: Diagonalen ±1 fest, Eingang Vorzeichen | Clifford-Gatter ohne Magie | Genauigkeit gegen dichte Binärschicht (XNOR) gleicher Bits und gegen Fastfood fp32; gezählt: Multiplikationen (0) | MNIST, Fashion | 30 % |
| W05 | Walsh-Spektrum sagt vorher, wo Struktur hilft | Spektrum im Hadamard-Raum | Rangkorrelation zwischen Flachheit des Walsh-Spektrums (Datensatz/Merkmale) und Struktur-minus-dicht aus I-042-r, I-044, W01; Kontrolle: Zufallsbasis-Spektrum | vorhandene Ergebnisse + W01 | 40 % |
| W06 | Born-Kaskade: frühes Aussteigen im Byte-LM | Messung bricht ab, wenn sicher | bpc gegen eingesparte FLOPs: Aussteigen nach Born-Sicherheit gegen Aussteigen nach Softmax-Sicherheit und gegen kleineres Modell gleicher FLOPs | Byte-LM d = 128, 4 Lagen | 35 % |
| W07 | Mischung aus Basen (MoE aus Drehungen) | Superposition von Basen | Router wählt je Token 1 von K = 4 festen Vorzeichen-Hadamard-Drehungen vor geteilter FFN, gegen gleiche FFN ohne Router (zufällige Wahl) und dichte FFN gleicher Parameter | Byte-LM d = 128 | 25 % |
| W08 | Quantenspaziergang als lokale Mischung | kontinuierlicher Quantenwalk exp(−iAt) auf dem Pixelgitter | |ψ|²-Merkmale nach Walk (A = Gitter-Nachbarschaft, t aus {0,5; 1; 2}, 0 gelernte Mischparameter) gegen Fastfood (global) und gegen 2×2-Block-Walsh; Ziel: lokale Mischung rettet Rohpixel | CIFAR-10 Rohpixel 32×32, Fashion | 25 % |
| W09 | Amplituden-Normierung vor der Mischung | Zustand hat Länge 1 | Eingabe L2-normiert vor Fastfood + z² gegen LayerNorm davor und gegen ohne | MNIST, Fashion, CIFAR-Merkmale aus W01 | 25 % |
| W10 | Tensornetz-Born-Maschine als Sprachmodell (verrückt) | MPS-Zustand, Wahrscheinlichkeit = |Amplitude|² | MPS-Born-Maschine über Byte-Kontext 8 gegen Byte-LM (Transformer) gleicher Parameter und gegen n-Gramm; bpc | Byte-Text (wie I-045) | 10 % |
| W11 | Haar-Interferenz-Pooling im CNN | 2×2-Hadamard = Interferenz | 2×2-Walsh-Pooling (Summen- und Differenzkanäle) gegen Max-Pooling und Strided-Conv gleicher Parameter | CIFAR-10, kleines CNN, 12 Epochen | 30 % |

## 2b. Nachtrag 08.12. (Ideenwelle hier, zweite Runde)
| ID | Idee | Quanten-Bild | Hauptvergleich (Idee gegen härteste Kontrolle) | Daten | P (vorab) |
|---|---|---|---|---|---|
| W12 | Unitäre Fastfood-Rekurrenz: Zustand h ← σ(H·D·h + W·x), D gelernte Diagonale (O(d log d), Norm erhalten) | unitäre Zeitentwicklung | bpc gegen LRU/GRU gleicher Parameter und gegen dieselbe Rekurrenz mit dichter Matrix | Byte-LM, Kontext 256 | 25 % |
| W13 | Verschränkte Einbettung (Kronecker, word2ket, Panahi et al. 2020): e(t) = a(t₁) ⊗ b(t₂) | Tensorprodukt-Zustand | Bytes der Einbettung gegen bpc: Kronecker gegen niedrigen Rang gleicher Parameter und gegen kleinere dichte Einbettung | Byte-LM mit Byte-Paar-Vokabular 4096 | 40 % |
| W14 | Born-Wichtigkeit fürs Ausdünnen: Neuronen nach mittlerem z² (Messwahrscheinlichkeit) entfernen | Messstatistik | Genauigkeit nach 50 %/75 % Ausdünnung ohne Nachtraining gegen Betrags-Ausdünnung und Zufall | MNIST/Fashion-MLP, Byte-LM-FFN | 35 % |
| W15 | Training auf Walsh-komprimierten Eingaben: nur die k stärksten Walsh-Koeffizienten (vorab aus Trainingsdaten) | Tomografie mit wenigen Messungen | Genauigkeit gegen Trainings-FLOPs: Walsh-Top-k gegen PCA-Top-k und gegen herunterskalierte Pixel gleicher Dimension | MNIST, Fashion, CIFAR-Merkmale | 35 % |

## 3. Ablauf
1. Module bauen (Sonnet-Agenten, je Kandidat eine Datei, kein git durch Agenten), `--schnell` im Container auf Seed 959.
2. `lauf_alle.py` um das Muster `W[0-9][0-9].py` erweitern; `auswertung.py` um die W-Vergleiche (SPEC).
3. Daten-Vorbereitung für Raven (Rechenknoten offline): ResNet-18-Gewichte, CIFAR-100, SVHN auf dem Login-Knoten laden (`MPI/daten_welle3.sh`).
4. Einreichen: über Maltes Pi-Webseite oder `sbatch MPI/slurm/erkundung.sbatch --nur W01 … W11` (55 Aufgaben = 11 × 5 Seeds).
5. Auswertung mit Ampel; grüne Kandidaten → Vorregistrierung I-06x, Zustimmung Malte.
