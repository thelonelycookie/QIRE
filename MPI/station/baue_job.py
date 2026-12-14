#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Raven-Station: baut einen Job-Ordner für `raven push <ordner>` (Maltes PC).

    python MPI/station/baue_job.py <jobname> [--gpu] [--zeit HH:MM:SS] [--stufen a,b] [--seeds 950 951 952] [--trocken] [--vortest]
    python MPI/station/baue_job.py --liste

Erzeugt MPI/station/jobs/<jobname>/ mit
    job.sbatch     #SBATCH-Zeilen + Ablauf (Wiederaufnahme, Requeue vor Zeitende)
    station.toml   projekt, name, nach, holen, notiz  (Bedeutung von `nach`/`holen`: siehe Kommentare dort; BITTE PRÜFEN)
    code/          NUR die benötigten Python-Dateien (kein Git-Checkout auf Raven!)
    MANIFEST.json  Prüfsummen und Bauzeit

Der Ordner wird unverändert nach /ptmp/<benutzer>/station/<name>/ kopiert (Auskunft Pi-Session 14.12., ENTSCHEIDUNGEN_2026-12-09.md).
Rechenknoten haben kein Internet: Modell und Daten müssen vorher auf dem Login-Knoten liegen (MPI/station/vorbereiten_login.sh).
Der Job wird NICHT eingereicht und nichts wird gerechnet; Einreichen und Freigeben macht Malte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

STATION = Path(__file__).resolve().parent
WURZEL = STATION.parent.parent
JOBS_DIR = STATION / "jobs"
BAUSTEINE = WURZEL / "INSTITUT" / "labor" / "qire_bausteine"

# ---------------------------------------------------------------------------------------------------------------------------------------
# Muster aus MPI/slurm/*.sbatch und MPI/ANLEITUNG.md §6a:
#   CPU: keine Partition/Account festgelegt (Standard), 72 Kerne/200 GB wie i051.sbatch, venv + `module load python-waterboa/2025.06`,
#        --requeue + --signal=B:USR1@..., LD_PRELOAD libgomp von torch (sonst "cannot allocate memory in static TLS block").
#   GPU: Partition gpu, Account msp_gpu, --gres=gpu:a100:N, 18 Kerne und 120 GB je GPU, 24-h-Limit.
# ---------------------------------------------------------------------------------------------------------------------------------------
JOBS = {
    "pruefstand_v2_rotation": {
        "beschreibung": "Pruefstand v2, Stufe B: Rotation/Quantisierung an LLaeMmlein-120M (reine Messung, Tuning-Seeds 950-952)",
        "code": [(STATION / "quellen" / "pruefstand_v2.py", "pruefstand_v2.py"), (BAUSTEINE / "rotation_quant.py", "rotation_quant.py")],
        "skript": "code/pruefstand_v2.py",
        "job_name": "qire-pruefstand-v2",
        "cpu": {"zeit": "16:00:00", "cpus": 72, "mem": "64G"},
        "gpu": {"zeit": "08:00:00", "cpus": 18, "mem": "120G", "gres": "gpu:a100:1", "partition": "gpu", "account": "msp_gpu"},
        "zeit_begruendung": {
            "cpu": "Schätzung 4-8 h auf dem 72-Kern-Knoten (Container-Messung auf 4 Kernen: ~1700 Token/s Auswertung, GPTQ-light ~65 s je Modell, "
                   "hochgerechnet auf ~160 Gewichte-Konfigurationen + KV/W4A4/Aktivierung; die echte Schätzung schreibt der Job beim Start nach "
                   "ergebnisse/schaetzung.json). 16 h = 2-4 x Schätzung, unter dem 24-h-Limit. Bei Überschreitung setzt --requeue (SIGUSR1 10 min vor "
                   "Zeitende) bzw. ein erneutes `raven push` mit Wiederaufnahme je Konfiguration fort.",
            "gpu": "Schätzung 2-4 h (Auswertung auf GPU schnell, GPTQ-light/Hadamard bleiben auf der CPU); 8 h = 2-4 x Schätzung."},
        "mem_begruendung": "Spitzenbedarf ca. 6 GB (Modell fp32 0,5 GB, Referenz-Kopien, Hessians 0,4 GB, Logits Batch 8x512x32064 fp32 ~0,5 GB, "
                           "Momentensummen); 64 GB = 10 x Reserve.",
        "toml": {
            "projekt": "qire",
            "name": "pruefstand_v2_rotation",
            "nach": "raven",
            "holen": ["ergebnisse/", "*.out", "*.err"],
            "notiz": "Pruefstand v2 Stufe B (Protokoll v2): Rotation/Quantisierung an LLaeMmlein-120M, reine Messung, Tuning-Seeds 950-952, "
                     "Wiederaufnahme je Konfiguration. VORHER auf dem Login-Knoten: vorbereiten_login.sh. Auswertung: "
                     "python MPI/station/auswerten_pruefstand_v2.py <zurueckgeholter ergebnisse-Ordner>",
        },
    },
}

SBATCH_KOPF = """#!/bin/bash
# QIRE Raven-Station -- Job {name}: {beschreibung}
# Erzeugt von MPI/station/baue_job.py am {zeit}. NICHT von Hand aendern (neu bauen), ausser Partition/Zeit nach Rueckfrage.
#
# Ablauf: Umgebung aus /ptmp/$USER/pruefstand_v2/umgebung.env (von MPI/station/vorbereiten_login.sh), Rechenknoten ohne Internet
#         -> HF_HUB_OFFLINE=1. Erst Laufzeitschaetzung (ergebnisse/schaetzung.json, wenige Minuten), dann die Messung.
# Wiederaufnahme: je Konfiguration atomar in ergebnisse/zwischen/*.json; Neustart ueberspringt Fertiges. --requeue + SIGUSR1 10 min vor
#         Zeitende: Python beendet die laufende Konfiguration, der Job reiht sich neu ein (max. {max_neustarts} Neustarts).
# Zeitlimit {zeit_limit}: {zeit_begruendung}
# Speicher {mem}: {mem_begruendung}
# Partition/Account: {partition_hinweis}
#
#SBATCH --job-name={job_name}
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --open-mode=append
#SBATCH --time={zeit_limit}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
{extra_sbatch}#SBATCH --requeue
#SBATCH --signal=B:USR1@{vorlauf}
"""

SBATCH_RUMPF = r"""
set -uo pipefail
MAX_NEUSTARTS="${MAX_NEUSTARTS:-8}"
SIGNAL_VORLAUF="${SIGNAL_VORLAUF:-__VORLAUF__}"          # muss zu --signal=B:USR1@... passen
JOBDIR="${SLURM_SUBMIT_DIR:-$PWD}"
[ -f "$JOBDIR/__SKRIPT__" ] || JOBDIR="/ptmp/$USER/station/__NAME__"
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

echo "[$(date +%F_%T)] Start __NAME__ auf ${SLURMD_NODENAME:-?}, Job ${SLURM_JOB_ID:-?}, Neustart Nr. ${SLURM_RESTART_COUNT:-0}, Kerne ${SLURM_CPUS_PER_TASK:-?}"
python -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__)" || exit 5
ARGS=(--modell "$PRUEFSTAND_MODELL" --daten "$PRUEFSTAND_DATEN" --aus ergebnisse __PYARGS__)

# Kurze Laufzeitschaetzung (nur beim ersten Start); misst Durchsatz, rechnet nichts Ersatzweises
if [ ! -f ergebnisse/schaetzung.json ]; then
    python __SKRIPT__ "${ARGS[@]}" --schaetzung || echo "WARNUNG: Schaetzung fehlgeschlagen (kein Abbruch)" >&2
fi

unterbrochen=0
python __SKRIPT__ "${ARGS[@]}" &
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
"""

TOML_KOPF = """# Raven-Station: station.toml  (erzeugt von MPI/station/baue_job.py am {zeit})
# Felder laut Auskunft der Pi-Session (14.12.): projekt, name, nach, holen, notiz.
# *** UNKLAR, BITTE MALTE PRUEFEN (Bedeutung ist in der Doku nur indirekt beschrieben) ***
#   nach  = ANNAHME: Zielsystem der Einreichung ("raven"). Moegliche Alternative: Zielpfad /ptmp/maliebsc/station/<name>/ (der Ordner
#           wird laut Doku dorthin kopiert) -- dann Feld auf diesen Pfad setzen oder weglassen.
#   holen = ANNAHME: was nach dem Lauf zurueckgeholt wird (relativ zum Job-Ordner; Ordner mit '/', sonst Muster). Laut Doku landen
#           Ergebnisse auf dem Pi unter /data/raven/ergebnisse/<projekt>/<job>/ (Laufwerk R:). Falls `holen` den ganzen Ordner meint
#           oder ein anderes Format erwartet (z. B. Zeichenkette statt Liste), anpassen.
"""


def toml_wert(v):
    if isinstance(v, list):
        return "[" + ", ".join(toml_wert(x) for x in v) + "]"
    return json.dumps(v, ensure_ascii=False)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_stand() -> str:
    try:
        return subprocess.run(["git", "-C", str(WURZEL), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip() or "?"
    except Exception:
        return "?"


def baue(name: str, gpu: bool, zeit: str | None, stufen: str | None, seeds: list[str] | None, trocken: bool, ziel: Path | None = None) -> Path:
    if name not in JOBS:
        raise SystemExit(f"Unbekannter Job {name!r}. Bekannt: {', '.join(JOBS)}  (neue Jobs in MPI/station/baue_job.py unter JOBS eintragen)")
    j = JOBS[name]
    art = "gpu" if gpu else "cpu"
    r = dict(j[art])
    if zeit:
        r["zeit"] = zeit
    ordner = ziel or (JOBS_DIR / name)
    for src, _ in j["code"]:
        if not src.exists():
            raise SystemExit(f"Quelle fehlt: {src}")
    jetzt = time.strftime("%Y-%m-%d %H:%M")
    extra = ""
    if gpu:
        extra += f"#SBATCH --partition={r['partition']}\n#SBATCH --account={r['account']}\n#SBATCH --gres={r['gres']}\n"
        hinweis = f"GPU-Variante wie MPI/slurm/gpu_lauf.sbatch (Partition {r['partition']}, Account {r['account']}, {r['gres']})."
    else:
        extra += "##SBATCH --partition=<Name>     # CPU: wie cpu_lauf.sbatch/i051.sbatch keine Partition/kein Account (Standard); bei Bedarf einkommentieren\n"
        extra += "##SBATCH --account=<Name>\n"
        hinweis = "CPU-Variante wie MPI/slurm/i051.sbatch/cpu_lauf.sbatch (Standardpartition, kein Account); GPU-Variante: baue_job.py --gpu."
    vorlauf = 600
    kopf = SBATCH_KOPF.format(name=name, beschreibung=j["beschreibung"], zeit=jetzt, max_neustarts=8, zeit_limit=r["zeit"], zeit_begruendung=j["zeit_begruendung"][art],
                              mem=r["mem"], mem_begruendung=j["mem_begruendung"], partition_hinweis=hinweis, job_name=j["job_name"], cpus=r["cpus"],
                              extra_sbatch=extra, vorlauf=vorlauf)
    pyargs = []
    if stufen:
        pyargs += ["--stufen", stufen]
    if seeds:
        pyargs += ["--seeds"] + seeds
    if gpu:
        pyargs += ["--geraet", "cuda"]
    rumpf = (SBATCH_RUMPF.replace("__NAME__", name).replace("__SKRIPT__", j["skript"]).replace("__VORLAUF__", str(vorlauf))
             .replace("__PYARGS__", " ".join(pyargs)))
    sbatch = kopf + rumpf
    toml = TOML_KOPF.format(zeit=jetzt) + "\n".join(f"{k} = {toml_wert(v)}" for k, v in j["toml"].items()) + "\n"
    if trocken:
        print(sbatch)
        print("-" * 60)
        print(toml)
        print("Code-Buendel:", [str(s.relative_to(WURZEL)) + " -> code/" + d for s, d in j["code"]])
        return ordner
    if ordner.exists():
        shutil.rmtree(ordner)
    (ordner / "code").mkdir(parents=True)
    (ordner / "job.sbatch").write_text(sbatch, encoding="utf-8")
    (ordner / "job.sbatch").chmod(0o755)
    (ordner / "station.toml").write_text(toml, encoding="utf-8")
    man = {"job": name, "gebaut": jetzt, "git_stand": git_stand(), "variante": art, "dateien": {}}
    for src, dst in j["code"]:
        shutil.copyfile(src, ordner / "code" / dst)
        man["dateien"]["code/" + dst] = {"sha256": sha(ordner / "code" / dst), "quelle": str(src.relative_to(WURZEL))}
    (ordner / "MANIFEST.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    # Gegenprobe: bash-Syntax, TOML parsbar, Python kompiliert
    pruef = []
    pruef.append(("bash -n job.sbatch", subprocess.run(["bash", "-n", str(ordner / "job.sbatch")], capture_output=True, text=True).returncode == 0))
    try:
        import tomllib
        tomllib.loads(toml)
        pruef.append(("station.toml parsbar", True))
    except Exception as e:  # pragma: no cover
        pruef.append((f"station.toml parsbar ({e})", False))
    for _, dst in j["code"]:
        pruef.append((f"py_compile code/{dst}", subprocess.run([sys.executable, "-m", "py_compile", str(ordner / "code" / dst)], capture_output=True).returncode == 0))
    for d in (ordner / "code").rglob("__pycache__"):
        shutil.rmtree(d, ignore_errors=True)
    for t, ok in pruef:
        print(f"  [{'OK' if ok else 'FEHLER'}] {t}")
    if not all(ok for _, ok in pruef):
        raise SystemExit("Pruefung fehlgeschlagen")
    print(f"Job-Ordner: {ordner}  ({sum(f.stat().st_size for f in ordner.rglob('*') if f.is_file()) / 1024:.0f} KB, {len(list(ordner.rglob('*.py')))} Python-Dateien)")
    return ordner


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jobname", nargs="?")
    ap.add_argument("--liste", action="store_true")
    ap.add_argument("--gpu", action="store_true", help="GPU-Variante (Partition gpu, Account msp_gpu, 1 A100) statt CPU")
    ap.add_argument("--zeit", default=None, help="Zeitlimit überschreiben (HH:MM:SS)")
    ap.add_argument("--stufen", default=None, help="nur diese Stufen (kommagetrennt)")
    ap.add_argument("--seeds", nargs="+", default=None)
    ap.add_argument("--trocken", action="store_true", help="nur anzeigen, nichts schreiben")
    ap.add_argument("--vortest", action="store_true", help="nach dem Bauen den Vortest (winziges Zufallsmodell, Seed 959) im gebauten Bündel laufen lassen")
    a = ap.parse_args()
    if a.liste or not a.jobname:
        for k, v in JOBS.items():
            print(f"{k}: {v['beschreibung']}")
        return
    ordner = baue(a.jobname, a.gpu, a.zeit, a.stufen, a.seeds, a.trocken)
    if a.vortest and not a.trocken:
        skript = ordner / JOBS[a.jobname]["skript"]
        print("Vortest (nur Funktionspruefung, keine Messung) ...")
        rc = subprocess.run([sys.executable, "-I", str(skript), "--vortest"]).returncode
        for d in (ordner / "code").rglob("__pycache__"):
            shutil.rmtree(d, ignore_errors=True)
        sys.exit(rc)
    if not a.trocken:
        print("Naechste Schritte (Malte): 1) vorbereiten_login.sh auf dem Login-Knoten  2) raven push", ordner.relative_to(WURZEL), " 3) Job in der App freigeben")


if __name__ == "__main__":
    main()
