#!/bin/bash
# QIRE Raven-Station -- Job pruefstand_v2_rotation: Pruefstand v2, Stufe B: Rotation/Quantisierung an LLaeMmlein-120M (reine Messung, Tuning-Seeds 950-952)
# Erzeugt von MPI/station/baue_job.py am 2026-12-14 08:04. NICHT von Hand aendern (neu bauen), ausser Partition/Zeit nach Rueckfrage.
#
# Ablauf: Umgebung aus /ptmp/$USER/pruefstand_v2/umgebung.env (von MPI/station/vorbereiten_login.sh), Rechenknoten ohne Internet
#         -> HF_HUB_OFFLINE=1. Erst Laufzeitschaetzung (ergebnisse/schaetzung.json, wenige Minuten), dann die Messung.
# Wiederaufnahme: je Konfiguration atomar in ergebnisse/zwischen/*.json; Neustart ueberspringt Fertiges. --requeue + SIGUSR1 10 min vor
#         Zeitende: Python beendet die laufende Konfiguration, der Job reiht sich neu ein (max. 8 Neustarts).
# Zeitlimit 16:00:00: Schätzung 4-8 h auf dem 72-Kern-Knoten (Container-Messung auf 4 Kernen: ~1700 Token/s Auswertung, GPTQ-light ~65 s je Modell, hochgerechnet auf ~160 Gewichte-Konfigurationen + KV/W4A4/Aktivierung; die echte Schätzung schreibt der Job beim Start nach ergebnisse/schaetzung.json). 16 h = 2-4 x Schätzung, unter dem 24-h-Limit. Bei Überschreitung setzt --requeue (SIGUSR1 10 min vor Zeitende) bzw. ein erneutes `raven push` mit Wiederaufnahme je Konfiguration fort.
# Speicher 64G: Spitzenbedarf ca. 6 GB (Modell fp32 0,5 GB, Referenz-Kopien, Hessians 0,4 GB, Logits Batch 8x512x32064 fp32 ~0,5 GB, Momentensummen); 64 GB = 10 x Reserve.
# Partition/Account: CPU-Variante wie MPI/slurm/i051.sbatch/cpu_lauf.sbatch (Standardpartition, kein Account); GPU-Variante: baue_job.py --gpu.
#
#SBATCH --job-name=qire-pruefstand-v2
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --open-mode=append
#SBATCH --time=16:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=64G
##SBATCH --partition=<Name>     # CPU: wie cpu_lauf.sbatch/i051.sbatch keine Partition/kein Account (Standard); bei Bedarf einkommentieren
##SBATCH --account=<Name>
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

set -uo pipefail
MAX_NEUSTARTS="${MAX_NEUSTARTS:-8}"
SIGNAL_VORLAUF="${SIGNAL_VORLAUF:-600}"          # muss zu --signal=B:USR1@... passen
JOBDIR="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$JOBDIR/code/pruefstand_v2.py" ] || JOBDIR="/ptmp/$USER/station/pruefstand_v2_rotation"
cd "$JOBDIR" || { echo "FEHLER: Job-Ordner nicht gefunden" >&2; exit 2; }
mkdir -p ergebnisse

ENVDATEI="${PRUEFSTAND_ENV:-/ptmp/$USER/pruefstand_v2/umgebung.env}"
if [ ! -f "$ENVDATEI" ]; then
    echo "FEHLER: $ENVDATEI fehlt. Erst auf dem Login-Knoten: bash vorbereiten_login.sh (MPI/station/)" >&2
    exit 4
fi
set -a; . "$ENVDATEI"; set +a
[ -f "$PRUEFSTAND_DATEN/wiki_test.npy" ] || { echo "FEHLER: Daten fehlen in $PRUEFSTAND_DATEN" >&2; exit 4; }
[ -f "$PRUEFSTAND_MODELL/config.json" ] || { echo "FEHLER: Modell fehlt in $PRUEFSTAND_MODELL" >&2; exit 4; }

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

echo "[$(date +%F_%T)] Start pruefstand_v2_rotation auf ${SLURMD_NODENAME:-?}, Job ${SLURM_JOB_ID:-?}, Neustart Nr. ${SLURM_RESTART_COUNT:-0}, Kerne ${SLURM_CPUS_PER_TASK:-?}"
python -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)" || exit 5
ARGS=(--modell "$PRUEFSTAND_MODELL" --daten "$PRUEFSTAND_DATEN" --aus ergebnisse )

# Kurze Laufzeitschaetzung (nur beim ersten Start); misst Durchsatz, rechnet nichts Ersatzweises
if [ ! -f ergebnisse/schaetzung.json ]; then
    python code/pruefstand_v2.py "${ARGS[@]}" --schaetzung || echo "WARNUNG: Schaetzung fehlgeschlagen (kein Abbruch)" >&2
fi

unterbrochen=0
python code/pruefstand_v2.py "${ARGS[@]}" &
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
