#!/bin/bash
# I-051 Vorphase (nur Tuning-Seed 950): Rauchtest T=200, Lernratenwahl Mittelmodell (Breiten x 3 Raten, T=8000), Wortpruefung fp16 T=8000.
#   mkdir -p logs && sbatch MPI/slurm/i051_tuning.sbatch      -> ergebnisse/I-051/lr_wahl.json (vor den Mess-Seeds committen)
#SBATCH --job-name=qire-i051t
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=200G
set -uo pipefail
WURZEL="${SLURM_SUBMIT_DIR:-$PWD}"
module load python-waterboa/2025.06 2>/dev/null; . "${QIRE_ENV:-$HOME/venvs/qire}/bin/activate"
GOMP="$(ls "$VIRTUAL_ENV"/lib/python3*/site-packages/torch/lib/libgomp*.so* 2>/dev/null | head -1)"
[ -n "$GOMP" ] && export LD_PRELOAD="$GOMP${LD_PRELOAD:+:$LD_PRELOAD}"
cd "$WURZEL/INSTITUT/phase2/runde2"
L="$WURZEL/logs"
OMP_NUM_THREADS=8 python3 i051_lauf.py rauchtest > "$L/i051_rauchtest.log" 2>&1 &
OMP_NUM_THREADS=4 python3 i051_lauf.py wortpruefung > "$L/i051_wortpruefung.log" 2>&1 &
for d in $(python3 -c "import i051_lauf as L; print(' '.join(str(d) for d in sorted(set(L.breiten().values()))))" 2>/dev/null); do
    for lr in 0.001 0.002 0.004; do
        OMP_NUM_THREADS=4 python3 i051_lauf.py lrwahl "$d" "$lr" > "$L/i051_lrwahl_d${d}_lr${lr}.log" 2>&1 &
    done
done
fehler=0; for p in $(jobs -p); do wait "$p" || fehler=$((fehler + 1)); done
echo "Prozesse mit Fehler: $fehler"
python3 i051_lauf.py lrwahl_fest
exit "$fehler"
