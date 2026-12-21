#!/bin/bash
# QIRE Raven-Station -- Job w12_rekurrenz: Nachtest W12: Fastfood-Rekurrenz gegen dichte Rekurrenz, GRU, LRU auf Kopier- und Additionsaufgabe (Luecke 50-400) und Byte-LM (d 64/128/256)
# Erzeugt von MPI/station/baue_job.py am 2026-12-21 23:02. NICHT von Hand aendern (neu bauen), ausser Partition/Zeit nach Rueckfrage.
#
# Ablauf: Umgebung aus /ptmp/$USER/pruefstand_v2/umgebung.env (von MPI/station/vorbereiten_login.sh), Rechenknoten ohne Internet
#         -> HF_HUB_OFFLINE=1. Keine Laufzeitschaetzung (rechnet sofort). Stufe A (Lernratensuche Seed 950, dann Seeds 951-958), dann Stufe B (Wahl nach 800 Schritten, dann 4000 Schritte); ergebnisse/zwischen/, Suchlaeufe in ergebnisse/suche/.
# Wiederaufnahme: je Konfiguration atomar in ergebnisse/zwischen/*.json; Neustart ueberspringt Fertiges. --requeue + SIGUSR1 10 min vor
#         Zeitende: Python beendet die laufende Konfiguration, der Job reiht sich neu ein (max. 8 Neustarts).
# Zeitlimit 20:00:00: Schätzung 4-7 h auf 72 Kernen. Container, 1 Kern: Schritt Luecke 400 ~0,3-0,9 s (4000 Schritte ~20-60 min), Byte-LM d=256 ~0,3-0,45 s; ~1000 Läufe, ~250 Kern-Stunden. 20 h = ~3 x Schätzung; Rest über --requeue.
# Speicher 128G: 72 Prozesse x ~0,8 GB (BPTT ueber 420 Schritte, d=256-LM) = ~60 GB; 128 GB = 2 x Reserve.
# Partition/Account: CPU-Variante wie MPI/slurm/i051.sbatch/cpu_lauf.sbatch (Standardpartition, kein Account); GPU-Variante: baue_job.py --gpu.
#
#SBATCH --job-name=qire-w12
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --open-mode=append
#SBATCH --time=20:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=128G
##SBATCH --partition=<Name>     # CPU: wie cpu_lauf.sbatch/i051.sbatch keine Partition/kein Account (Standard); bei Bedarf einkommentieren
##SBATCH --account=<Name>
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

set -uo pipefail
MAX_NEUSTARTS="${MAX_NEUSTARTS:-8}"
SIGNAL_VORLAUF="${SIGNAL_VORLAUF:-600}"          # muss zu --signal=B:USR1@... passen
JOBDIR="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$JOBDIR/code/w12_rekurrenz.py" ] || JOBDIR="/ptmp/$USER/station/w12_rekurrenz"
cd "$JOBDIR" || { echo "FEHLER: Job-Ordner nicht gefunden" >&2; exit 2; }
mkdir -p ergebnisse

ENVDATEI="${PRUEFSTAND_ENV:-/ptmp/$USER/pruefstand_v2/umgebung.env}"
if [ ! -f "$ENVDATEI" ]; then
    echo "FEHLER: $ENVDATEI fehlt. Erst auf dem Login-Knoten: bash vorbereiten_login.sh (MPI/station/)" >&2
    exit 4
fi
set -a; . "$ENVDATEI"; set +a
[ -f "${J3_DATEN:-/nichts}/de_gsd_train.conllu" ] && [ -f "${J3_DATEN:-/nichts}/de_gsd_dev.conllu" ] && [ -f "${J3_DATEN:-/nichts}/de_gsd_test.conllu" ] || { echo "FEHLER: Daten fehlen (J3_DATEN). vorbereiten_login.sh erneut ausfuehren." >&2; exit 4; }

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

echo "[$(date +%F_%T)] Start w12_rekurrenz auf ${SLURMD_NODENAME:-?}, Job ${SLURM_JOB_ID:-?}, Neustart Nr. ${SLURM_RESTART_COUNT:-0}, Kerne ${SLURM_CPUS_PER_TASK:-?}"
python -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)" || exit 5
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # je Prozess 1 Thread; Parallelitaet ueber --prozesse (= SLURM_CPUS_PER_TASK)
ARGS=(--daten "$J3_DATEN" --aus ergebnisse )

unterbrochen=0
python code/w12_rekurrenz.py "${ARGS[@]}" &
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
