# Energie je Token messen (PC Ryzen 5 3600, Raven-GPU)

Abruf aller Quellen: 02.12.2026. „zu prüfen“ = nicht belegt.

## 1. PC: Ryzen 5 3600 (Zen 2, Desktop)

### Was die Hardware liefert
- AMD Family 17h (Zen/Zen 2) hat RAPL-artige Zähler (Package, Kern; **keine DRAM-Domäne**). Die Register sind „semi-kompatibel“ zu Intel (gleiche Inhalte, andere MSR-Nummern). Quelle: https://web.eece.maine.edu/~vweaver/projects/rapl/rapl_support.html (Tabelle dort teils veraltet/unstimmig, nur als Hinweis).
- Linux-Kernel: perf-Unterstützung für AMD Fam17h-RAPL kam mit **5.8** (https://www.phoronix.com/news/AMD-Zen-RAPL-Linux-5.8), die powercap-Schnittstelle (`/sys/class/powercap/intel-rapl*`) für Zen 1/2/3 mit **5.11** (https://www.phoronix.com/news/AMD-Zen-PowerCap-RAPL-5.11; Seite per WebFetch 403, Angabe aus Suchergebnis, zu prüfen). Prüfbefehle auf Maltes Rechner: `ls /sys/class/powercap` und `perf list | grep energy`.
- Der Treiber `amd_energy` (hwmon) listet Family 17h Model 30h und Family 19h/1Ah; der Ryzen 3600 ist Family 17h Model 71h, also **nicht** in der Liste (zu prüfen). Quelle: https://github.com/amd/amd_energy
- Aus Sicherheitsgründen (CVE-2020-12912 für amd_energy; allgemein auch bei intel_rapl) sind Energiedateien oft nur für root lesbar; Messung deshalb mit `sudo` oder angepassten Rechten.

### Genauigkeit und Grenzen (wichtig für die Ehrlichkeit der Arbeit)
- TU Dresden (Schöne et al., EPYC 7502, Zen 2): Die Zählerwerte sind **modelliert, nicht gemessen**. AMDs RAPL sei „als ungenau zu betrachten“, z. B. unabhängig vom Datenmuster der Operanden: bei `vxorps` änderte sich die Systemleistung um 7,6 % (21 W), der RAPL-Mittelwert um nur 0,08 %. DRAM-Energie fehlt weitgehend. Aktualisierung ca. 1 ms. Quelle: https://ar5iv.labs.arxiv.org/html/2108.00808 (arXiv 2108.00808). Das gilt für Server-Zen-2; Übertragung auf den Desktop-3600 plausibel, nicht belegt.
- Folge: RAPL taugt für **relative Vergleiche gleichartiger Last** (gleiche Modellgröße, gleiche Rechenart), schlecht für absolute Joule und für den Vergleich ganz verschiedener Rechenarten (z. B. Tabellenzugriffe/2-Bit-Entpacken vs. dichtes fp16-GEMM), weil gerade die Datenabhängigkeit und der Speicherzugriff schlecht abgebildet werden. Genau das trifft einen komprimierten Speicherbandbreiten-gebundenen Vergleich.
- Maßnahme: **Wandsteckdosen-Messung** (Steckdosen-Leistungsmesser mit Messwertausgabe, ca. 20–40 EUR, Genauigkeit meist 1–2 %, zu prüfen je Gerät) als Referenz zusätzlich zu RAPL. Gemessen wird dann Gesamtsystem minus Leerlauf. Das ist die belastbarste Absolutzahl für den Stand.

### Werkzeuge
| Werkzeug | AMD Zen 2 | Anmerkungen | Quelle |
|---|---|---|---|
| `perf stat -e power/energy-pkg/` | ja ab Kernel 5.8 (zu prüfen auf dem Gerät) | direkt, ohne Programmänderung; Package-Joule je Lauf; root | https://www.phoronix.com/news/AMD-Zen-RAPL-Linux-5.8 |
| sysfs powercap (`energy_uj`) | ja ab 5.11 | Differenz vor/nach der Messung lesen, Zähler läuft über (32 Bit) | https://www.phoronix.com/news/AMD-Zen-PowerCap-RAPL-5.11 |
| CodeCarbon (Python) | nutzt RAPL, auch bei AMD ab Kernel 5.8; sonst Schätzung (50 % der TDP) | misst Prozess nicht einzeln; RAM pauschal geschätzt (je nach Version 5 W je Steckplatz bzw. 3 W je 8 GB); Taktung standardmäßig 15 s, für Token-Messung zu grob | https://docs.codecarbon.io/methodology.html ; https://docs.codecarbon.io/3.2/explanation/methodology/ ; https://arxiv.org/pdf/2306.08323 |
| Scaphandre | Linux: powercap auf AMD Zen ab Kernel 5.11 bestätigt; Windows: MsrRAPL-Treiber, AMD „wahrscheinlich, nicht getestet“, Treiber unsigniert (Testmodus) | gedacht für Prozess-/Servermonitoring, Projekt „sehr frühes Stadium“ | https://hubblo-org.github.io/scaphandre-documentation/compatibility.html ; https://github.com/hubblo-org/scaphandre ; https://github.com/hubblo-org/windows-rapl-driver |
| LIKWID `likwid-powermeter` | AMD-Domänen CORE, PKG, DRAM, L3 genannt, Zen-2-Unterstützung auf der Seite nicht belegt (zu prüfen); braucht MSR-Zugriff | `likwid-powermeter ./programm` | https://github.com/RRZE-HPC/likwid/wiki/likwid-powermeter |
| AMD uProf (Power Profiler, Timechart) | Windows und Linux; 3. Gen Ryzen Desktop seit uProf 3.0 genannt (zu prüfen für aktuelle Version); braucht Power-Treiber | z. B. `AMDuProfCLI timechart -e power -t 500 -d 10` | https://www.amd.com/en/developer/uprof.html ; https://www.amd.com/de/developer/uprof/uprof-power-profiling.html |

### Windows
- Es gibt kein eingebautes RAPL wie unter Linux; Zugriff nur über Treiber (uProf, HWiNFO, Scaphandre-Treiber). Empfehlung: Messungen unter Linux (Live-USB/Dual-Boot) oder WSL2 (WSL hat keinen RAPL-Zugriff, zu prüfen) und Referenz per Steckdosenmesser.

### Token-bezogene Methodik (Vorschlag)
- Joule je Token = (E_Lauf − P_Leerlauf · t) / Anzahl erzeugter Token. Feste Eingabe (Prompt), feste Tokenzahl (z. B. 256 neue Token, Batch 1, Greedy), 5 bis 10 Wiederholungen, erste Lauf verwerfen (Aufwärmen), Thermik: vorab 2 min Last, Energiesparen aus, Takt fixieren (z. B. `cpupower frequency-set` oder Governor performance), nichts anderes im Hintergrund.
- Joule je **Byte** bzw. je Zeichen zusätzlich, weil Tokenizer verschieden (sonst ist „Joule je Token“ zwischen Modellen mit 32k und 256k Vokabular nicht vergleichbar).
- Berichten: Median und Spannweite, RAPL-Package, Steckdose (Netto), Tokens/s, MB Gewichte.

## 2. Raven (MPCDF), A100-GPU

- Hardware: 192 GPU-Knoten, je 4 x A100 40 GB (NVLink 3), CPU Intel Xeon Platinum 8360Y (IceLake), 512 GB RAM. Anforderung: `--constraint="gpu" --gres=gpu:a100:N`; Entwicklungspartition `gpudev` (1 Knoten, 15 min). Quelle: https://docs.mpcdf.mpg.de/doc/computing/raven-user-guide.html ; https://docs.mpcdf.mpg.de/doc/computing/raven-details.html
- MPCDF-Monitoring `hpcmd`: Takt 4 Minuten, nur für Jobs ab 20 min, Berichte unter https://hpc-reports.mpcdf.mpg.de/; GPU-Auslastung und -Speicher aus nvidia-smi/DCGM, **kein** Energiewert in der Beschreibung. Mit `hpcmd_suspend` lässt sich hpcmd für eigene Werkzeuge (VTune, PAPI, LIKWID, perf) pausieren. Quelle: https://docs.mpcdf.mpg.de/doc/computing/performance-monitoring.html
- GPU-Energie selbst messen:
  - NVML: `nvmlDeviceGetTotalEnergyConsumption` (Millijoule seit Treiberstart, Volta und neuer; Differenz vor/nach dem Lauf), alternativ `nvidia-smi --query-gpu=power.draw --format=csv -lms 100` oder pynvml. Offizielle Seite war nicht abrufbar (404); Einheit/Verfügbarkeit aus Sekundärquellen (zu prüfen): https://nvidia.github.io/cuda-python/cuda-bindings/13.3.1/module/generated/cuda.bindings.nvml.device_get_total_energy_consumption.html
  - Genauigkeit: Yang et al. (2024) fanden bei nvidia-smi-Leistung ±5 % statt der beworbenen ±5 W, und ein zeitlich lückenhaftes Abtasten (nvidia-smi sieht nur einen Teil der Zeit): https://arxiv.org/abs/2312.02741 (Titel „Part-time Power Measurements“). Der Energiezähler ist weniger anfällig für Abtastlücken als aufgesammelte Leistungsproben (Sekundärquelle, zu prüfen).
  - Slurm `sacct -o ConsumedEnergy`: nur Knotenebene und nur, wenn MPCDF das Energie-Plugin aktiviert hat (zu prüfen, Anfrage an MPCDF-Support). Quelle zur Methode: https://compendium.hpc.tu-dresden.de/software/energy_measurement/
  - Intel-CPU-RAPL auf Raven: grundsätzlich vorhanden, aber Lesezugriff für Nutzer meist gesperrt (zu prüfen).
- Grenzen: Eine A100 gemeinsam mit anderen Jobs/Prozessen (MPS) teilen verfälscht die Zahl; dann nur ganze GPU (`--gres=gpu:a100:1`, Knoten nicht geteilt?) und Messung im Leerlauf zuziehen. GPU-Energie je Token auf einer A100 (40 GB) ist für die Aussage „Gerät“ weniger wichtig als die PC-Messung.

## 3. Vorschlag für I-056 (Energie am Gerät)
1. **Hauptgerät:** Maltes Ryzen 5 3600 unter Linux, CPU-Inferenz, Batch 1, fester Prompt, 256 Token, Greedy, jeweils QIRE-LM (240 MB) gegen LLäMmlein-120M fp16, dessen AWQ/GGUF und eine eigene dichte Stufe-1-Basis. Gleiche Laufzeit (z. B. llama.cpp bzw. eigene Kernels für beide, Rechenpfad gleich optimiert). Wichtig: Wenn QIRE-LM zum Rechnen erst entpacken muss, ist die Energie trotz kleinerer Datei nicht automatisch geringer; das Ergebnis ehrlich berichten.
2. **Zwei unabhängige Zähler:** perf-`energy-pkg` (Package-Joule) **und** Steckdosenmessgerät (Netto, Leerlauf abgezogen). Nur Befunde, bei denen beide dasselbe Vorzeichen zeigen, als „Energie gespart“ bezeichnen; absolute Joule nur mit dem Steckdosenwert.
3. **Raven-GPU:** NVML-Energiezähler, ganze GPU belegt, Prefill getrennt von Decode; zusätzlich Speicherbedarf und Tokens/s. Nur als Nebenbefund.
4. **Vor-Vortest:** Rauschen bestimmen (10 Wiederholungen identischer Läufe, Variationskoeffizient); erst wenn Unterschied > 3-fache Streuung, als Befund werten.
5. Zu klären (Malte): Messgerät-Beschaffung, Linux auf dem PC (Live-USB reicht), root-Rechte, Netzteil/Idle-Leistung des Rechners.
