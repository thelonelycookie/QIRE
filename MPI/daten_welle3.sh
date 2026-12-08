#!/bin/bash
# QIRE Erkundung Welle 3 (W01-W15): alle Daten und Modelle vorbereiten. NUR AUF DEM LOGIN-KNOTEN (braucht Internet; Rechenknoten sind offline).
#   bash MPI/daten_welle3.sh                    # alles; idempotent (Vorhandenes wird erkannt und uebersprungen)
#   bash MPI/daten_welle3.sh --merkmale-hier    # zusaetzlich die ResNet-Merkmale (W01-Cache) HIER berechnen (schwer, 30-60 min auf 1 Kern; Login-Knoten haben meist ein CPU-Limit)
# Erzeugt:
#   $HOME/qire_modelle/resnet18-f37072fd.pth      ResNet-18-Gewichte (torchvision IMAGENET1K_V1; Pfad fuer QIRE_RESNET18 wird am Ende ausgegeben)
#   INSTITUT/daten/cifar100.npz                   CIFAR-100 (Tarball mit md5-Pruefung eb9058c3a382ffc7106e4002c42a8d85)
#   INSTITUT/daten/{svhn,cifar10,mnist,fashion_mnist}.npz, de_gsd_{train,dev,test}.conllu, bpe4096_de_gsd.npz
#   INSTITUT/daten/merkmale_resnet18_{cifar10,cifar100,svhn}.npz  (nur mit --merkmale-hier; sonst Job: sbatch MPI/slurm/w01_merkmale.sbatch)
# Voraussetzung: Umgebung wie fuer die CPU-Laeufe (QIRE_ENV, Standard $HOME/venvs/qire) mit torch, numpy, scipy, pillow UND torchvision (pip install torchvision).
set -euo pipefail
WURZEL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$WURZEL/MPI/lokal.env" ] && { set -a; . "$WURZEL/MPI/lokal.env"; set +a; }
if command -v module >/dev/null 2>&1; then module load python-waterboa/2025.06 2>/dev/null || true; fi
[ -f "${QIRE_ENV:-$HOME/venvs/qire}/bin/activate" ] && . "${QIRE_ENV:-$HOME/venvs/qire}/bin/activate"
MERKMALE_HIER=0
for a in "$@"; do [ "$a" = "--merkmale-hier" ] && MERKMALE_HIER=1; done

MODELLE="${QIRE_MODELLE:-$HOME/qire_modelle}"
RESNET="$MODELLE/resnet18-f37072fd.pth"
DATEN="$WURZEL/INSTITUT/daten"
TV="$DATEN/tv"
mkdir -p "$MODELLE" "$TV"

python3 -c "import torch, torchvision, numpy, PIL" 2>/dev/null || { echo "FEHLER: torch/torchvision/numpy/pillow fehlen in der Umgebung. Z. B.: pip install torchvision pillow" >&2; exit 2; }

# ---- 1. ResNet-18-Gewichte --------------------------------------------------------------------------------
# Der Dateiname enthaelt die ersten 8 Hex-Stellen der SHA-256-Summe (f37072fd) -> daran pruefen.
gewicht_ok() { [ -s "$RESNET" ] && [ "$(sha256sum "$RESNET" | cut -c1-8)" = "f37072fd" ]; }
if gewicht_ok; then
    echo "[1/6] ResNet-18-Gewichte vorhanden: $RESNET"
else
    echo "[1/6] lade ResNet-18-Gewichte ..."
    curl -fL --retry 3 -o "$RESNET.tmp" https://download.pytorch.org/models/resnet18-f37072fd.pth
    mv "$RESNET.tmp" "$RESNET"
    gewicht_ok || { echo "FEHLER: SHA-256-Praefix von $RESNET ist nicht f37072fd (Datei beschaedigt?)" >&2; rm -f "$RESNET"; exit 1; }
fi

# ---- 2. CIFAR-100 (Tarball mit md5-Pruefung -> npz) -----------------------------------------------------------
C100_MD5=eb9058c3a382ffc7106e4002c42a8d85
C100="$TV/cifar-100-python.tar.gz"
md5_ok() { [ -s "$C100" ] && [ "$(md5sum "$C100" | cut -d' ' -f1)" = "$C100_MD5" ]; }
if [ -s "$DATEN/cifar100.npz" ]; then
    echo "[2/6] cifar100.npz vorhanden"
else
    md5_ok || { echo "[2/6] lade CIFAR-100 ..."; curl -fL --retry 3 -o "$C100.tmp" https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz && mv "$C100.tmp" "$C100"; }
    md5_ok || { echo "FEHLER: md5 von $C100 ist nicht $C100_MD5" >&2; rm -f "$C100"; exit 1; }
    ( cd "$WURZEL/INSTITUT" && python3 -c "
from abteilungen import struktur_gross as sg
x = sg._cifar100_laden(); print('cifar100.npz:', x[0].shape, x[2].shape, 'Klassen', int(x[1].max()) + 1)" )
fi

# ---- 3. SVHN, CIFAR-10, MNIST, Fashion -----------------------------------------------------------------------
echo "[3/6] SVHN, CIFAR-10, MNIST, Fashion-MNIST (vorhandene Caches werden uebersprungen) ..."
( cd "$WURZEL/INSTITUT" && python3 -c "
from abteilungen import struktur_gross as sg
from labor import gemeinsam as g
a = sg._svhn_laden();  print('svhn:', a[0].shape, a[2].shape)
b = sg._cifar_laden(); print('cifar10:', b[0].shape, b[2].shape)
for n in ('mnist', 'fashion_mnist'):
    x, y = g._roh(n); print(n + ':', x.shape)" )

# ---- 4. Deutscher Text (UD_German-GSD) ---------------------------------------------------------------------
echo "[4/6] deutscher Text (de_gsd) ..."
( cd "$WURZEL/INSTITUT" && python3 -c "
from abteilungen import struktur_sprache as ss
for t in ('train', 'dev', 'test'): print('de_gsd_' + t, len(ss._text_laden(t)), 'Bytes')" )

# ---- 5. BPE-Cache (Vokabular 4096) fuer W13 ------------------------------------------------------------------
echo "[5/6] BPE-Cache (bpe4096_de_gsd.npz; beim ersten Mal ca. 1-2 Minuten) ..."
( cd "$WURZEL/INSTITUT" && python3 -c "
import sys; sys.path.insert(0, 'erkundung')
import _w3lm2 as L
p, tr = L.bpe_laden(4096); print('BPE:', len(p), 'Verschmelzungen, Trainingsstrom', len(tr), 'Token')" )

# ---- 6. ResNet-Merkmale (W01-Cache) -------------------------------------------------------------------------
fehlt=0
for d in cifar10 cifar100 svhn; do [ -s "$DATEN/merkmale_resnet18_$d.npz" ] || fehlt=1; done
if [ "$fehlt" = 0 ]; then
    echo "[6/6] ResNet-Merkmale vollstaendig (merkmale_resnet18_{cifar10,cifar100,svhn}.npz)"
elif [ "$MERKMALE_HIER" = 1 ]; then
    echo "[6/6] berechne ResNet-Merkmale auf dem Login-Knoten (QIRE_FEAT_THREADS=${QIRE_FEAT_THREADS:-4}) ..."
    ( cd "$WURZEL/INSTITUT" && QIRE_RESNET18="$RESNET" QIRE_FEAT_THREADS="${QIRE_FEAT_THREADS:-4}" python3 erkundung/W01.py --merkmale )
else
    echo "[6/6] ResNet-Merkmale fehlen. Zu schwer fuer den Login-Knoten (ca. 75000 Bilder, 224x224). Als eigener Job einreichen:"
    echo "      mkdir -p logs && sbatch MPI/slurm/w01_merkmale.sbatch"
    echo "      (oder dieses Skript mit --merkmale-hier wiederholen, falls das CPU-Limit des Login-Knotens es erlaubt)"
fi

echo
echo "fertig. Fuer die Rechenknoten (offline):"
echo "  export QIRE_RESNET18=$RESNET"
echo "(MPI/slurm/erkundung_w3.sbatch und w01_merkmale.sbatch setzen genau diesen Pfad als Standard; abweichend ueber QIRE_RESNET18 oder QIRE_MODELLE in MPI/lokal.env.)"
