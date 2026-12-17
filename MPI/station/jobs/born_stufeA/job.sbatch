#!/bin/bash
# QIRE Raven-Station -- Job born_stufeA: Born-Sampling Stufe A im Heimatregime: synthetische Landkarte, Training MLP (MNIST/Fashion) und Byte-LM, Mischung Top-k + Born-Rest (Tuning-Seeds 950-952, nur CPU)
# Erzeugt von MPI/station/baue_job.py am 2026-12-17 19:53. NICHT von Hand aendern (neu bauen), ausser Partition/Zeit nach Rueckfrage.
#
# Ablauf: Umgebung aus /ptmp/$USER/pruefstand_v2/umgebung.env (von MPI/station/vorbereiten_login.sh), Rechenknoten ohne Internet
#         -> HF_HUB_OFFLINE=1. Keine Laufzeitschaetzung (rechnet sofort): Landkarte, dann je Zelle erst Lernratensuche (Seed 950), dann Seeds 950-952; je Lauf eine JSON-Datei in ergebnisse/zwischen/.
# Wiederaufnahme: je Konfiguration atomar in ergebnisse/zwischen/*.json; Neustart ueberspringt Fertiges. --requeue + SIGUSR1 10 min vor
#         Zeitende: Python beendet die laufende Konfiguration, der Job reiht sich neu ein (max. 8 Neustarts).
# Zeitlimit 10:00:00: Schätzung 2-4 h auf 72 Kernen. Container-Messung, 1 Kern: MLP 784-512-512-10 Batch 128 ~6-8 ms/Schritt (dicht und genähert gleich, Python-Aufwand), 12000 Schritte ~1,5 min; 984 Läufe (82 Arme x 4 Zellen x 3 Seeds) + Lernratensuche (82 x 4 x 3-5 Raten x 1500 Schritte) = ~32 Kern-Stunden. Byte-LM d=128, 4 Lagen, Batch 32 x 64: 133 ms/Schritt dicht, 190 ms genähert; 6000 Schritte ~14-19 min; 246 Läufe + Suche = ~77 Kern-Stunden. Landkarte: 156 Zellen x 10 Verfahren x 40 Ziehungen x 3 Seeds, wenige Minuten. Summe ~110 Kern-Stunden / 72 Kerne = 1,5 h bei idealer Verteilung, mit Blockgrenzen und Speicherbandbreite 2-4 h. 10 h = ~3 x Schätzung (unter dem 24-h-Limit); Rest über Wiederaufnahme.
# Speicher 96G: 72 Prozesse x ~0,3 GB (Modell, Optimierer, Batches) + einmal geladene Daten (MNIST/Fashion float32 je ~0,25 GB, per fork geteilt) = ~30 GB; 96 GB = 3 x Reserve.
# Partition/Account: CPU-Variante wie MPI/slurm/i051.sbatch/cpu_lauf.sbatch (Standardpartition, kein Account); GPU-Variante: baue_job.py --gpu.
#
#SBATCH --job-name=qire-born-a
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --open-mode=append
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=96G
##SBATCH --partition=<Name>     # CPU: wie cpu_lauf.sbatch/i051.sbatch keine Partition/kein Account (Standard); bei Bedarf einkommentieren
##SBATCH --account=<Name>
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

set -uo pipefail
MAX_NEUSTARTS="${MAX_NEUSTARTS:-8}"
SIGNAL_VORLAUF="${SIGNAL_VORLAUF:-600}"          # muss zu --signal=B:USR1@... passen
JOBDIR="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$JOBDIR/code/born_stufeA.py" ] || JOBDIR="/ptmp/$USER/station/born_stufeA"
cd "$JOBDIR" || { echo "FEHLER: Job-Ordner nicht gefunden" >&2; exit 2; }
mkdir -p ergebnisse

ENVDATEI="${PRUEFSTAND_ENV:-/ptmp/$USER/pruefstand_v2/umgebung.env}"
if [ ! -f "$ENVDATEI" ]; then
    echo "FEHLER: $ENVDATEI fehlt. Erst auf dem Login-Knoten: bash vorbereiten_login.sh (MPI/station/)" >&2
    exit 4
fi
set -a; . "$ENVDATEI"; set +a
[ -f "${J3_DATEN:-/nichts}/mnist.npz" ] && [ -f "$J3_DATEN/fashion_mnist.npz" ] && [ -f "$J3_DATEN/de_gsd_train.conllu" ] || { echo "FEHLER: Daten fuer born_stufeA fehlen (J3_DATEN). vorbereiten_login.sh erneut ausfuehren." >&2; exit 4; }

if [ -f ergebnisse/fertig.json ] && [ -z "${NEU:-}" ]; then
    echo "ergebnisse/fertig.json existiert -- Job ist fertig (NEU=1 erzwingt eine Pruefung auf Luecken)."
    exit 0
fi
if [ "${SLURM_RESTART_COUNT:-0}" -gt "$MAX_NEUSTARTS" ]; then
    echo "Zu viele Neustarts ($MAX_NEUSTARTS) -- Abbruch. Log pruefen." >&2
    exit 3
fi

# --- Software: venv aus der Vorbereitung (Rechenknoten ohne Internet) ---
command -v module >/dev/null 2>&1 && { module load python-waterboa/2025.06 2>/dev/null || true; }
[ -f "$PRUEFSTAND_VENV/bin/activate" ] && . "$PRUEFSTAND_VENV/bin/activate"
# libgomp von torch beim Start vorladen: sonst auf MPCDF Raven "cannot allocate memory in static TLS block"
GOMP="$(ls "${VIRTUAL_ENV:-/nonexistent}"/lib/python3*/site-packages/torch/lib/libgomp*.so* 2>/dev/null | head -1)"
[ -n "$GOMP" ] && export LD_PRELOAD="$GOMP${LD_PRELOAD:+:$LD_PRELOAD}"
export HF_HOME="${HF_HOME:-/ptmp/$USER/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

echo "[$(date +%F_%T)] Start born_stufeA auf ${SLURMD_NODENAME:-?}, Job ${SLURM_JOB_ID:-?}, Neustart Nr. ${SLURM_RESTART_COUNT:-0}, Kerne ${SLURM_CPUS_PER_TASK:-?}"
python -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)" || exit 5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # je Prozess 1 Thread; Parallelitaet ueber --prozesse (= SLURM_CPUS_PER_TASK)
ARGS=(--daten "$J3_DATEN" --aus ergebnisse )

unterbrochen=0
python code/born_stufeA.py "${ARGS[@]}" &
PID=$!
# Zeitende naht: Python bekommt SIGTERM (beendet die laufende Konfiguration, speichert, Exit 75), dann Requeue.
trap 'unterbrochen=1; echo "[$(date +%F_%T)] SIGUSR1: Zeitlimit naht."; kill -TERM "$PID" 2>/dev/null' USR1
wait "$PID"; RC=$?
while kill -0 "$PID" 2>/dev/null; do wait "$PID"; RC=$?; done      # wait kehrt beim Signal vorzeitig zurueck

echo "[$(date +%F_%T)] python beendet mit Code $RC (unterbrochen=$unterbrochen)"
if { [ "$unterbrochen" = 1 ] && [ "$RC" != 0 ]; } || [ "$RC" = 75 ]; then
    echo "Stelle Job neu in die Warteschlange (Wiederaufnahme je Konfiguration)."
    scontrol requeue "${SLURM_JOB_ID:?}" && exit 0
    echo "scontrol requeue nicht erlaubt -> den Job-Ordner erneut mit raven push einreichen (setzt fort)." >&2
fi
exit "$RC"
