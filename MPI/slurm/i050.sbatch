#!/bin/bash
# I-050 (vorregistriert): 10 Einheiten (Seeds 3000-3004 x T 4000/8000) parallel auf einem CPU-Knoten, je 7 Threads.
#   mkdir -p logs && sbatch MPI/slurm/i050.sbatch        danach: python3 INSTITUT/phase2/runde1/i050_lauf.py auswertung
# Wiederaufnahme: Checkpoint nach dem Training und jeder Arm einzeln (ergebnisse/I-050/roh_*.json) -> bei Abbruch einfach erneut einreichen.
#SBATCH --job-name=qire-i050
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=200G
set -uo pipefail
WURZEL="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$WURZEL/MPI/lokal.env" ] && { set -a; . "$WURZEL/MPI/lokal.env"; set +a; }
module load python-waterboa/2025.06 2>/dev/null; . "${QIRE_ENV:-$HOME/venvs/qire}/bin/activate"
GOMP="$(ls "$VIRTUAL_ENV"/lib/python3*/site-packages/torch/lib/libgomp*.so* 2>/dev/null | head -1)"
[ -n "$GOMP" ] && export LD_PRELOAD="$GOMP${LD_PRELOAD:+:$LD_PRELOAD}"
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7 MKL_NUM_THREADS=7
cd "$WURZEL/INSTITUT/phase2/runde1"
fehler=0
for s in 3000 3001 3002 3003 3004; do
    for T in 4000 8000; do
        python3 i050_lauf.py einheit "$s" "$T" > "$WURZEL/logs/i050_s${s}_T${T}.log" 2>&1 &
    done
done
for p in $(jobs -p); do wait "$p" || fehler=$((fehler + 1)); done
echo "Einheiten mit Fehler: $fehler"
python3 i050_lauf.py auswertung
exit "$fehler"
