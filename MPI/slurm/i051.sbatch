#!/bin/bash
# I-051 Messlauf: Einheiten Seed x T parallel auf einem CPU-Knoten (je 7 Threads). Benoetigt ergebnisse/I-051/lr_wahl.json.
#   sbatch MPI/slurm/i051.sbatch "16000 2000"     sbatch MPI/slurm/i051.sbatch "8000 4000"
# Wiederaufnahme: Checkpoint je Modell, jeder Punkt einzeln (ergebnisse/I-051/roh_*.json) -> bei Abbruch einfach erneut einreichen.
#SBATCH --job-name=qire-i051
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=200G
set -uo pipefail
WURZEL="${SLURM_SUBMIT_DIR:-$PWD}"
module load python-waterboa/2025.06 2>/dev/null; . "${QIRE_ENV:-$HOME/venvs/qire}/bin/activate"
GOMP="$(ls "$VIRTUAL_ENV"/lib/python3*/site-packages/torch/lib/libgomp*.so* 2>/dev/null | head -1)"
[ -n "$GOMP" ] && export LD_PRELOAD="$GOMP${LD_PRELOAD:+:$LD_PRELOAD}"
export OMP_NUM_THREADS=7 OPENBLAS_NUM_THREADS=7 MKL_NUM_THREADS=7
cd "$WURZEL/INSTITUT/phase2/runde2"
fehler=0
for T in ${1:-"2000 4000 8000 16000"}; do
    for s in 3100 3101 3102 3103 3104; do
        python3 i051_lauf.py einheit "$s" "$T" > "$WURZEL/logs/i051_s${s}_T${T}.log" 2>&1 &
    done
done
for p in $(jobs -p); do wait "$p" || fehler=$((fehler + 1)); done
echo "Einheiten mit Fehler: $fehler"
python3 i051_lauf.py auswertung || true
exit "$fehler"
