#!/bin/bash
# QIRE Raven-Station -- Job cluster3_spekulativ: Cluster 3: spekulatives Dekodieren (Ziel LLaeMmlein-1B, Entwurf 120M fp16 und rotiert 2-4 Bit) + Fruehausstieg am 1B (Tuning-Seeds 950-952, nur CPU)
# Erzeugt von MPI/station/baue_job.py am 2026-12-17 19:54. NICHT von Hand aendern (neu bauen), ausser Partition/Zeit nach Rueckfrage.
#
# Ablauf: Umgebung aus /ptmp/$USER/pruefstand_v2/umgebung.env (von MPI/station/vorbereiten_login.sh), Rechenknoten ohne Internet
#         -> HF_HUB_OFFLINE=1. Keine Laufzeitschaetzung; je Seed: Basis (1B ohne Spekulation, Token/s bei 1/8/voll Threads), Entwuerfe (Annahme exakt simuliert + echte Zeitlaeufe), Fruehausstieg.
# Wiederaufnahme: je Konfiguration atomar in ergebnisse/zwischen/*.json; Neustart ueberspringt Fertiges. --requeue + SIGUSR1 10 min vor
#         Zeitende: Python beendet die laufende Konfiguration, der Job reiht sich neu ein (max. 8 Neustarts).
# Zeitlimit 06:00:00: Schätzung 2-3 h (Vollknoten 72 Kerne, die Zeitmessung braucht einen ungestörten Knoten). Je Seed ~40 min: 1B-Basis 32 Prompts x 96 Token gierig (~3 min bei vollen Kernen), Basis-Token/s bei 1/8/72 Threads (4 Prompts x 64 Token, 1 Thread ~0,3-0,6 s/Token = ~2 min), 11 Entwürfe: Quantisierung 120M (Container: GPTQ-light 65 s je Modell auf 4 Kernen, hier ~20 s) + Annahme-Simulation (Entwurfsvorwärtslauf über 32 x 224 Token, Sekunden) + 10 Zeitkonfigurationen x 3 Thread-Zahlen (1 Thread ~1-2 min, sonst < 1 min) ~25 min; Frühausstieg 1B-Vorwärtsläufe über 32 x 256 und 32 x 224 Token ~1-2 min. Annahme: 1B-Dekodierung ist speicherbandbreitengebunden (4,4 GB fp32 je Token). 6 h = 2-3 x Schätzung.
# Speicher 48G: 1B fp32 4,4 GB + 120M (Env mit Kopien) ~1,5 GB + log-softmax-Zielverteilung 32 x 256 x 32064 fp16 0,5 GB + Hidden-States 32 x 224 x 2048 x 23 Lagen fp32 1,4 GB + Logits ~1 GB = ~10 GB; 48 GB = 4-5 x Reserve.
# Partition/Account: CPU-Variante wie MPI/slurm/i051.sbatch/cpu_lauf.sbatch (Standardpartition, kein Account); GPU-Variante: baue_job.py --gpu.
#
#SBATCH --job-name=qire-spek
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --open-mode=append
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=48G
##SBATCH --partition=<Name>     # CPU: wie cpu_lauf.sbatch/i051.sbatch keine Partition/kein Account (Standard); bei Bedarf einkommentieren
##SBATCH --account=<Name>
#SBATCH --requeue
#SBATCH --signal=B:USR1@600

set -uo pipefail
MAX_NEUSTARTS="${MAX_NEUSTARTS:-8}"
SIGNAL_VORLAUF="${SIGNAL_VORLAUF:-600}"          # muss zu --signal=B:USR1@... passen
JOBDIR="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$JOBDIR/code/spekulativ_v2.py" ] || JOBDIR="/ptmp/$USER/station/cluster3_spekulativ"
cd "$JOBDIR" || { echo "FEHLER: Job-Ordner nicht gefunden" >&2; exit 2; }
mkdir -p ergebnisse

ENVDATEI="${PRUEFSTAND_ENV:-/ptmp/$USER/pruefstand_v2/umgebung.env}"
if [ ! -f "$ENVDATEI" ]; then
    echo "FEHLER: $ENVDATEI fehlt. Erst auf dem Login-Knoten: bash vorbereiten_login.sh (MPI/station/)" >&2
    exit 4
fi
set -a; . "$ENVDATEI"; set +a
[ -f "$PRUEFSTAND_DATEN/wiki_test.npy" ] || { echo "FEHLER: Daten fehlen in $PRUEFSTAND_DATEN" >&2; exit 4; }
[ -f "$PRUEFSTAND_MODELL/config.json" ] || { echo "FEHLER: Modell 120M fehlt in $PRUEFSTAND_MODELL" >&2; exit 4; }
[ -f "${PRUEFSTAND_MODELL_1B:-/nichts}/config.json" ] || { echo "FEHLER: Modell 1B fehlt (PRUEFSTAND_MODELL_1B). vorbereiten_login.sh erneut ausfuehren." >&2; exit 4; }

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

echo "[$(date +%F_%T)] Start cluster3_spekulativ auf ${SLURMD_NODENAME:-?}, Job ${SLURM_JOB_ID:-?}, Neustart Nr. ${SLURM_RESTART_COUNT:-0}, Kerne ${SLURM_CPUS_PER_TASK:-?}"
python -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)" || exit 5

ARGS=(--modell-gross "$PRUEFSTAND_MODELL_1B" --modell-klein "$PRUEFSTAND_MODELL" --daten "$PRUEFSTAND_DATEN" --aus ergebnisse )

unterbrochen=0
python code/spekulativ_v2.py "${ARGS[@]}" &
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
