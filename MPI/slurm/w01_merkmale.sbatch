#!/bin/bash
# W01-Merkmals-Cache (ResNet-18, CIFAR-10/-100, SVHN; je 20000 Train + 5000 Test) als eigener Job mit 16 Kernen. Voraussetzung: bash MPI/daten_welle3.sh (Login-Knoten).
#   mkdir -p logs && sbatch MPI/slurm/w01_merkmale.sbatch
# Idempotent: vorhandene Caches (INSTITUT/daten/merkmale_resnet18_<ds>.npz) werden nicht neu berechnet. Erwartet ca. 10-30 min (16 Kerne, ca. 75000 Bilder 224x224).
#SBATCH --job-name=qire-w01-merkmale
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
set -uo pipefail
WURZEL="${QIRE_WURZEL:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$WURZEL/MPI/lokal.env" ] && { set -a; . "$WURZEL/MPI/lokal.env"; set +a; }
module load python-waterboa/2025.06 2>/dev/null; . "${QIRE_ENV:-$HOME/venvs/qire}/bin/activate"
export QIRE_RESNET18="${QIRE_RESNET18:-${QIRE_MODELLE:-$HOME/qire_modelle}/resnet18-f37072fd.pth}"
[ -s "$QIRE_RESNET18" ] || { echo "FEHLER: ResNet-Gewichte fehlen: $QIRE_RESNET18 (erst bash MPI/daten_welle3.sh auf dem Login-Knoten)" >&2; exit 2; }
export QIRE_FEAT_THREADS="${SLURM_CPUS_PER_TASK:-16}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
GOMP="$(ls "$VIRTUAL_ENV"/lib/python3*/site-packages/torch/lib/libgomp*.so* 2>/dev/null | head -1)"
[ -n "$GOMP" ] && export LD_PRELOAD="$GOMP${LD_PRELOAD:+:$LD_PRELOAD}"
cd "$WURZEL/INSTITUT" && python3 erkundung/W01.py --merkmale
