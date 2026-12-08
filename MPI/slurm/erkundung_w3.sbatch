#!/bin/bash
# Erkundungspaket Welle 3 (W01-W15; Rauchtests/Erkundungen, Tuning-Seeds 950-954, keine Befunde): alle INSTITUT/erkundung/W[0-9][0-9].py.
#   Vorher: bash MPI/daten_welle3.sh (Login-Knoten) und sbatch MPI/slurm/w01_merkmale.sbatch (Merkmals-Cache fertig abwarten).
#   mkdir -p logs && sbatch MPI/slurm/erkundung_w3.sbatch [--nur W01 W14]
# Wiederaufnahme: fertige roh/W*_s95?.json werden uebersprungen -> bei Zeitlimit einfach erneut einreichen.
# Aufwand: 75 Aufgaben (15 Skripte x 5 Seeds), zusammen ca. 22 Kernstunden Rechnung (Minuten je Seed aus den Skript-Koepfen, RAVEN_AUFTRAG_W3.md); auf 72 Kernen realistisch 1-1,5 h Laufzeit, 24 h sind sehr grosszuegig.
#SBATCH --job-name=qire-erkundung-w3
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=200G
set -uo pipefail
WURZEL="${QIRE_WURZEL:-${SLURM_SUBMIT_DIR:-$PWD}}"
[ -f "$WURZEL/MPI/lokal.env" ] && { set -a; . "$WURZEL/MPI/lokal.env"; set +a; }
module load python-waterboa/2025.06 2>/dev/null; . "${QIRE_ENV:-$HOME/venvs/qire}/bin/activate"
GOMP="$(ls "$VIRTUAL_ENV"/lib/python3*/site-packages/torch/lib/libgomp*.so* 2>/dev/null | head -1)"
[ -n "$GOMP" ] && export LD_PRELOAD="$GOMP${LD_PRELOAD:+:$LD_PRELOAD}"
export QIRE_RESNET18="${QIRE_RESNET18:-${QIRE_MODELLE:-$HOME/qire_modelle}/resnet18-f37072fd.pth}"   # Rechenknoten offline: Gewichte aus Datei (W01/W09/W15 brauchen sie nur ohne Merkmals-Cache)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 INSTITUT_PROZESSE="${SLURM_CPUS_PER_TASK:-72}"
cd "$WURZEL/INSTITUT" && python3 erkundung/lauf_alle.py --welle 3 --seeds 950 951 952 953 954 "$@"
