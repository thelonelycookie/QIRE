#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Raven-Station: baut einen Job-Ordner für `raven push <ordner>` (Maltes PC).

    python MPI/station/baue_job.py <jobname> [--gpu] [--zeit HH:MM:SS] [--stufen a,b] [--seeds 950 951 952] [--nach <Vorgaenger-Job>] [--trocken] [--vortest]
    python MPI/station/baue_job.py --liste

Erzeugt MPI/station/jobs/<jobname>/ mit
    job.sbatch     #SBATCH-Zeilen + Ablauf (Wiederaufnahme, Requeue vor Zeitende)
    station.toml   projekt, name, holen, notiz (optional nach = Vorgänger-Job)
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
            "holen": ["ergebnisse/", "*.out", "*.err"],
            "notiz": "Pruefstand v2 Stufe B (Protokoll v2): Rotation/Quantisierung an LLaeMmlein-120M, reine Messung, Tuning-Seeds 950-952, "
                     "Wiederaufnahme je Konfiguration. VORHER auf dem Login-Knoten: vorbereiten_login.sh. Auswertung: "
                     "python MPI/station/auswerten_pruefstand_v2.py <zurueckgeholter ergebnisse-Ordner>",
        },
    },
    "pruefstand_v2_skala": {
        "beschreibung": "Pruefstand v2, Skalierungsreihe: Rotation/Quantisierung an LLaeMmlein-120M und -1B + Kontrolle kleineres Modell gleicher Bytes (Tuning-Seeds 950-952)",
        "code": [(STATION / "quellen" / "pruefstand_v2.py", "pruefstand_v2.py"), (STATION / "quellen" / "skala_v2.py", "skala_v2.py"),
                 (BAUSTEINE / "rotation_quant.py", "rotation_quant.py"), (STATION / "auswerten_skala_v2.py", "auswerten_skala_v2.py")],
        "skript": "code/skala_v2.py",
        "job_name": "qire-skala-v2",
        "pflicht": [
            '[ -f "$PRUEFSTAND_DATEN/wiki_test.npy" ] || { echo "FEHLER: Daten fehlen in $PRUEFSTAND_DATEN" >&2; exit 4; }',
            '[ -f "$PRUEFSTAND_MODELL/config.json" ] || { echo "FEHLER: Modell 120M fehlt in $PRUEFSTAND_MODELL" >&2; exit 4; }',
            '[ -f "${PRUEFSTAND_MODELL_1B:-/nichts}/config.json" ] || { echo "FEHLER: Modell 1B fehlt (PRUEFSTAND_MODELL_1B). vorbereiten_login.sh erneut ausfuehren." >&2; exit 4; }',
        ],
        "args_basis": '--modelle 120M="$PRUEFSTAND_MODELL" 1B="$PRUEFSTAND_MODELL_1B" --daten "$PRUEFSTAND_DATEN" --aus ergebnisse',
        "ablauf": "Erst Laufzeitschaetzung (ergebnisse/schaetzung.json), dann je Modell (120M, dann 1B) Ausreisserstatistik + Gewichtsquantisierung.",
        "cpu": {"zeit": "16:00:00", "cpus": 72, "mem": "96G"},
        "gpu": {"zeit": "16:00:00", "cpus": 18, "mem": "120G", "gres": "gpu:a100:1", "partition": "gpu", "account": "msp_gpu"},
        "zeit_begruendung": {
            "gpu": "Schätzung 6-9 h: 120M ~1,5 h (72 Konfigurationen; Container: GPTQ-light 65 s je Modell auf 4 Kernen, hier auf der GPU); 1B ~72 Konfigurationen x 4-6 min "
                   "(Auswertung 768 Abschnitte x 512 Token in fp32 auf A100 ~90 s, GPTQ-light auf der GPU ~1-3 min, Hadamard-Rotation der Hessians auf der CPU ~100 s). "
                   "Container-Messung GPTQ-light 1B auf 4 Kernen: 199 s je Block, 73 min je Konfiguration; deshalb läuft GPTQ hier auf der GPU. 16 h = ~2x Schätzung; Rest über --requeue/Wiederaufnahme.",
            "cpu": "Fallback, Schätzung 7-9 h: 120M komplett ~2,5 h (72 Konfigurationen x ~2 min auf 72 Kernen); 1B nur die RTN-Familie (32 Konfigurationen x ~8 min mit der kleinen "
                   "Auswertemenge 64/128 Abschnitte); GPTQ-Arme des 1B werden auf der CPU ausgelassen (Container: 73 min je Konfiguration auf 4 Kernen, ~10-20 min auf 72 Kernen, "
                   "42 Konfigurationen > 12 h). Für die vollständige Reihe die GPU-Variante bauen. 16 h = ~2x Schätzung."},
        "mem_begruendung": "1B: Modell fp32 4,4 GB + fp32-Referenzkopie 4,4 GB + Originalgewichte 3,6 GB + Hessians (float64 bis ~8 GB, danach float32 4 GB) + Logits Batch 8x512x32064 0,5 GB, "
                           "insgesamt ~25 GB; 96-120 GB = 4x Reserve.",
        "toml": {
            "projekt": "qire",
            "name": "pruefstand_v2_skala",
            "holen": ["ergebnisse/", "*.out", "*.err"],
            "notiz": "Pruefstand v2 Skalierungsreihe: Rotation/Quantisierung an LLaeMmlein-120M und -1B, Kontrolle kleineres Modell gleicher Bytes, Tuning-Seeds 950-952, "
                     "Wiederaufnahme je Konfiguration. VORHER auf dem Login-Knoten: vorbereiten_login.sh (laedt auch 1B). Auswertung: "
                     "python MPI/station/auswerten_skala_v2.py <zurueckgeholter ergebnisse-Ordner>",
        },
    },
    "born_stufeA": {
        "beschreibung": "Born-Sampling Stufe A im Heimatregime: synthetische Landkarte, Training MLP (MNIST/Fashion) und Byte-LM, Mischung Top-k + Born-Rest (Tuning-Seeds 950-952, nur CPU)",
        "code": [(STATION / "quellen" / "born_stufeA.py", "born_stufeA.py"), (BAUSTEINE / "born_sampling.py", "born_sampling.py"), (BAUSTEINE / "lm_gestell.py", "lm_gestell.py"),
                 (STATION / "auswerten_born_stufeA.py", "auswerten_born_stufeA.py")],
        "skript": "code/born_stufeA.py",
        "job_name": "qire-born-a",
        "pflicht": [
            '[ -f "${J3_DATEN:-/nichts}/mnist.npz" ] && [ -f "$J3_DATEN/fashion_mnist.npz" ] && [ -f "$J3_DATEN/de_gsd_train.conllu" ] || { echo "FEHLER: Daten fuer born_stufeA fehlen (J3_DATEN). vorbereiten_login.sh erneut ausfuehren." >&2; exit 4; }',
        ],
        "args_basis": '--daten "$J3_DATEN" --aus ergebnisse',
        "schaetzung": False,
        "extra_env": ["export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # je Prozess 1 Thread; Parallelitaet ueber --prozesse (= SLURM_CPUS_PER_TASK)"],
        "ablauf": "Keine Laufzeitschaetzung (rechnet sofort): Landkarte, dann je Zelle erst Lernratensuche (Seed 950), dann Seeds 950-952; je Lauf eine JSON-Datei in ergebnisse/zwischen/.",
        "cpu": {"zeit": "10:00:00", "cpus": 72, "mem": "96G"},
        "zeit_begruendung": {
            "cpu": "Schätzung 2-4 h auf 72 Kernen. Container-Messung, 1 Kern: MLP 784-512-512-10 Batch 128 ~6-8 ms/Schritt (dicht und genähert gleich, Python-Aufwand), "
                   "12000 Schritte ~1,5 min; 984 Läufe (82 Arme x 4 Zellen x 3 Seeds) + Lernratensuche (82 x 4 x 3-5 Raten x 1500 Schritte) = ~32 Kern-Stunden. Byte-LM d=128, 4 Lagen, Batch 32 x 64: "
                   "133 ms/Schritt dicht, 190 ms genähert; 6000 Schritte ~14-19 min; 246 Läufe + Suche = ~77 Kern-Stunden. Landkarte: 156 Zellen x 10 Verfahren x 40 Ziehungen x 3 Seeds, wenige Minuten. "
                   "Summe ~110 Kern-Stunden / 72 Kerne = 1,5 h bei idealer Verteilung, mit Blockgrenzen und Speicherbandbreite 2-4 h. 10 h = ~3 x Schätzung (unter dem 24-h-Limit); Rest über Wiederaufnahme."},
        "mem_begruendung": "72 Prozesse x ~0,3 GB (Modell, Optimierer, Batches) + einmal geladene Daten (MNIST/Fashion float32 je ~0,25 GB, per fork geteilt) = ~30 GB; 96 GB = 3 x Reserve.",
        "toml": {
            "projekt": "qire",
            "name": "born_stufeA",
            "holen": ["ergebnisse/", "*.out", "*.err"],
            "notiz": "Born-Sampling Stufe A (Protokoll v2 §6): Landkarte, Training MLP/Byte-LM mit Born/optimal/uniform/topk/Mischung, Kontrollen inkl. dichtes Netz gleicher Kosten, "
                     "Tuning-Seeds 950-952, nur CPU. VORHER auf dem Login-Knoten: vorbereiten_login.sh (laedt MNIST/Fashion/GSD). Auswertung: "
                     "python MPI/station/auswerten_born_stufeA.py <zurueckgeholter ergebnisse-Ordner>",
        },
    },
    "cluster3_spekulativ": {
        "beschreibung": "Cluster 3: spekulatives Dekodieren (Ziel LLaeMmlein-1B, Entwurf 120M fp16 und rotiert 2-4 Bit) + Fruehausstieg am 1B (Tuning-Seeds 950-952, nur CPU)",
        "code": [(STATION / "quellen" / "spekulativ_v2.py", "spekulativ_v2.py"), (STATION / "quellen" / "pruefstand_v2.py", "pruefstand_v2.py"), (BAUSTEINE / "rotation_quant.py", "rotation_quant.py"),
                 (BAUSTEINE / "lm_gestell.py", "lm_gestell.py"), (STATION / "auswerten_cluster3_spekulativ.py", "auswerten_cluster3_spekulativ.py")],
        "skript": "code/spekulativ_v2.py",
        "job_name": "qire-spek",
        "pflicht": [
            '[ -f "$PRUEFSTAND_DATEN/wiki_test.npy" ] || { echo "FEHLER: Daten fehlen in $PRUEFSTAND_DATEN" >&2; exit 4; }',
            '[ -f "$PRUEFSTAND_MODELL/config.json" ] || { echo "FEHLER: Modell 120M fehlt in $PRUEFSTAND_MODELL" >&2; exit 4; }',
            '[ -f "${PRUEFSTAND_MODELL_1B:-/nichts}/config.json" ] || { echo "FEHLER: Modell 1B fehlt (PRUEFSTAND_MODELL_1B). vorbereiten_login.sh erneut ausfuehren." >&2; exit 4; }',
        ],
        "args_basis": '--modell-gross "$PRUEFSTAND_MODELL_1B" --modell-klein "$PRUEFSTAND_MODELL" --daten "$PRUEFSTAND_DATEN" --aus ergebnisse',
        "schaetzung": False,
        "ablauf": "Keine Laufzeitschaetzung; je Seed: Basis (1B ohne Spekulation, Token/s bei 1/8/voll Threads), Entwuerfe (Annahme exakt simuliert + echte Zeitlaeufe), Fruehausstieg.",
        "cpu": {"zeit": "06:00:00", "cpus": 72, "mem": "48G"},
        "zeit_begruendung": {
            "cpu": "Schätzung 2-3 h (Vollknoten 72 Kerne, die Zeitmessung braucht einen ungestörten Knoten). Je Seed ~40 min: 1B-Basis 32 Prompts x 96 Token gierig (~3 min bei vollen Kernen), Basis-Token/s bei 1/8/72 Threads "
                   "(4 Prompts x 64 Token, 1 Thread ~0,3-0,6 s/Token = ~2 min), 11 Entwürfe: Quantisierung 120M (Container: GPTQ-light 65 s je Modell auf 4 Kernen, hier ~20 s) + Annahme-Simulation (Entwurfsvorwärtslauf "
                   "über 32 x 224 Token, Sekunden) + 10 Zeitkonfigurationen x 3 Thread-Zahlen (1 Thread ~1-2 min, sonst < 1 min) ~25 min; Frühausstieg 1B-Vorwärtsläufe über 32 x 256 und 32 x 224 Token ~1-2 min. "
                   "Annahme: 1B-Dekodierung ist speicherbandbreitengebunden (4,4 GB fp32 je Token). 6 h = 2-3 x Schätzung."},
        "mem_begruendung": "1B fp32 4,4 GB + 120M (Env mit Kopien) ~1,5 GB + log-softmax-Zielverteilung 32 x 256 x 32064 fp16 0,5 GB + Hidden-States 32 x 224 x 2048 x 23 Lagen fp32 1,4 GB + Logits ~1 GB = ~10 GB; 48 GB = 4-5 x Reserve.",
        "toml": {
            "projekt": "qire",
            "name": "cluster3_spekulativ",
            "holen": ["ergebnisse/", "*.out", "*.err"],
            "notiz": "Cluster 3 an echten Modellen: spekulatives Dekodieren (Ziel LLaeMmlein-1B, Entwurf 120M fp16/rotiert 2-4 Bit, n-Gramm- und Ohne-Spekulation-Kontrolle, Token/s bei 1/8/voll Threads, "
                     "Ausgabe exakt geprueft) und Fruehausstieg am 1B, Tuning-Seeds 950-952, nur CPU. VORHER auf dem Login-Knoten: vorbereiten_login.sh (laedt 120M und 1B). Auswertung: "
                     "python MPI/station/auswerten_cluster3_spekulativ.py <zurueckgeholter ergebnisse-Ordner>",
        },
    },
}


def _nachtest(name, skript, auswerter, job_name, beschreibung, ablauf, dateien, cpus, mem, zeit, zeit_text, mem_text, notiz):
    """Nachtests Welle 3 (Protokoll v2): reine CPU-Jobs mit gemeinsamem Modul station_gemeinsam.py, Daten aus J3_DATEN."""
    pflicht = " && ".join(f'[ -f "${{J3_DATEN:-/nichts}}/{d}" ]' for d in dateien)
    return {
        "beschreibung": beschreibung,
        "code": [(STATION / "quellen" / skript, skript), (STATION / "quellen" / "station_gemeinsam.py", "station_gemeinsam.py"), (STATION / auswerter, auswerter)],
        "skript": "code/" + skript,
        "job_name": job_name,
        "pflicht": [pflicht + ' || { echo "FEHLER: Daten fehlen (J3_DATEN). vorbereiten_login.sh erneut ausfuehren." >&2; exit 4; }'],
        "args_basis": '--daten "$J3_DATEN" --aus ergebnisse',
        "schaetzung": False,
        "extra_env": ["export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1      # je Prozess 1 Thread; Parallelitaet ueber --prozesse (= SLURM_CPUS_PER_TASK)"],
        "ablauf": "Keine Laufzeitschaetzung (rechnet sofort). " + ablauf,
        "cpu": {"zeit": zeit, "cpus": cpus, "mem": mem},
        "zeit_begruendung": {"cpu": zeit_text},
        "mem_begruendung": mem_text,
        "toml": {"projekt": "qire", "name": name, "holen": ["ergebnisse/", "*.out", "*.err"],
                 "notiz": notiz + f" Tuning-Seeds 950-958, nur CPU. VORHER auf dem Login-Knoten: vorbereiten_login.sh (Daten wie born_stufeA). Auswertung: python MPI/station/{auswerter} <zurueckgeholter ergebnisse-Ordner>"},
    }


_BILDER = ["mnist.npz", "fashion_mnist.npz"]
_TEXT = ["de_gsd_train.conllu", "de_gsd_dev.conllu", "de_gsd_test.conllu"]
JOBS["w14_ausduennen"] = _nachtest(
    "w14_ausduennen", "w14_ausduennen.py", "auswerten_w14.py", "qire-w14",
    "Nachtest W14: Ausduennen nach a^2*||w_aus||^2 gegen Taylor/Betrag/Gewicht/Zufall, mit und ohne Nachtraining, MNIST/Fashion + Byte-LM-FFN",
    "Phasen: Basisnetze, Lernratensuche auf Seed 950 je Arm und Stufe, dann Seeds 951-958; je Aufgabe eine JSON-Datei in ergebnisse/zwischen/.",
    _BILDER + _TEXT, 72, "96G", "06:00:00",
    "Schätzung 1-2 h auf 72 Kernen. Container, 1 Kern: MLP-Epoche 4,3 s, LM-Schritt 46 ms (d=64) / 94 ms (d=128); ~2300 kurze Läufe, zusammen ~20 Kern-Stunden. 6 h = ~3 x Schätzung.",
    "72 Prozesse x ~0,5 GB (Netz, Optimierer, Batches) + einmal geladene Daten (per fork geteilt) < 40 GB; 96 GB Reserve.",
    "W14 Ausduennen nach Born-Beitrag (Protokoll v2): 9 Kriterien + gleich klein neu, 5 Stufen, Positivkontrolle und Placebo.")
JOBS["w06_ausstieg"] = _nachtest(
    "w06_ausstieg", "w06_ausstieg.py", "auswerten_w06.py", "qire-w06",
    "Nachtest W06: Sigma p^2 nur als Ausstiegskriterium an softmax-trainierter Kaskade, gegen max p, Entropie, Zufall, Orakel; Kosten-Qualitaets-Kurve",
    "Erst Lernratensuche auf Seed 950 (je lr eine Aufgabe), dann Seeds 951-958; Ergebnisse in ergebnisse/zwischen/ (Einzellaeufe der Suche in ergebnisse/suche/).",
    _TEXT, 40, "128G", "08:00:00",
    "Schätzung 1-2 h auf 40 Kernen. Container, 1 Kern: Schritt 51 ms (d=64) / 110 ms (d=128), 8000 Schritte = 7/15 min; ~120 Läufe, ~22 Kern-Stunden. 8 h = Reserve.",
    "Die Auswertung haelt Logits (4 Lagen x 65536 x 256) mehrfach im Speicher: ~2,5 GB je Prozess, 40 Prozesse = 100 GB (deshalb 40 statt 72 Kerne).",
    "W06 Born-Sicherheit nur als Ausstiegskriterium (Protokoll v2): 2 Groessen, 9 Kriterien, FLOP-gleiche kleine Modelle, Placebo.")
JOBS["w12_rekurrenz"] = _nachtest(
    "w12_rekurrenz", "w12_rekurrenz.py", "auswerten_w12.py", "qire-w12",
    "Nachtest W12: Fastfood-Rekurrenz gegen dichte Rekurrenz, GRU, LRU auf Kopier- und Additionsaufgabe (Luecke 50-400) und Byte-LM (d 64/128/256)",
    "Stufe A (Lernratensuche Seed 950, dann Seeds 951-958), dann Stufe B (Wahl nach 800 Schritten, dann 4000 Schritte); ergebnisse/zwischen/, Suchlaeufe in ergebnisse/suche/.",
    _TEXT, 72, "128G", "20:00:00",
    "Schätzung 4-7 h auf 72 Kernen. Container, 1 Kern: Schritt Luecke 400 ~0,3-0,9 s (4000 Schritte ~20-60 min), Byte-LM d=256 ~0,3-0,45 s; ~1000 Läufe, ~250 Kern-Stunden. 20 h = ~3 x Schätzung; Rest über --requeue.",
    "72 Prozesse x ~0,8 GB (BPTT ueber 420 Schritte, d=256-LM) = ~60 GB; 128 GB = 2 x Reserve.",
    "W12 Fastfood-Rekurrenz (Protokoll v2): Heimregime Gedaechtnisaufgaben + Byte-LM, Positivkontrolle und Placebo.")

PFLICHT_STANDARD = [
    '[ -f "$PRUEFSTAND_DATEN/wiki_test.npy" ] || { echo "FEHLER: Daten fehlen in $PRUEFSTAND_DATEN" >&2; exit 4; }',
    '[ -f "$PRUEFSTAND_MODELL/config.json" ] || { echo "FEHLER: Modell fehlt in $PRUEFSTAND_MODELL" >&2; exit 4; }',
]
ARGS_STANDARD = '--modell "$PRUEFSTAND_MODELL" --daten "$PRUEFSTAND_DATEN" --aus ergebnisse'
SCHAETZUNG_BLOCK = """# Kurze Laufzeitschaetzung (nur beim ersten Start); misst Durchsatz, rechnet nichts Ersatzweises
if [ ! -f ergebnisse/schaetzung.json ]; then
    python __SKRIPT__ "${ARGS[@]}" --schaetzung || echo "WARNUNG: Schaetzung fehlgeschlagen (kein Abbruch)" >&2
fi
"""

SBATCH_KOPF = """#!/bin/bash
# QIRE Raven-Station -- Job {name}: {beschreibung}
# Erzeugt von MPI/station/baue_job.py am {zeit}. NICHT von Hand aendern (neu bauen), ausser Partition/Zeit nach Rueckfrage.
#
# Ablauf: Umgebung aus /ptmp/$USER/pruefstand_v2/umgebung.env (von MPI/station/vorbereiten_login.sh), Rechenknoten ohne Internet
#         -> HF_HUB_OFFLINE=1. {ablauf}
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
__PFLICHT__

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
__EXTRA_ENV__
ARGS=(__ARGS_BASIS__ __PYARGS__)
__SCHAETZUNG__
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
# Felder (Auskunft Pi-Session 14.12.): projekt, name, holen, notiz; optional nach = Name eines Vorgaenger-Jobs,
#   der erfolgreich fertig sein muss. holen = Muster relativ zum Job-Ordner (Ordner mit '/', kein '..'); ohne holen wird alles geholt.
# Die Station ruft `sbatch --job-name=st-<name> job.sbatch` in /ptmp/<user>/station/<name>/ auf; Exit 0 = Erfolg.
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


def baue(name: str, gpu: bool, zeit: str | None, stufen: str | None, seeds: list[str] | None, trocken: bool, ziel: Path | None = None, nach: str | None = None) -> Path:
    if name not in JOBS:
        raise SystemExit(f"Unbekannter Job {name!r}. Bekannt: {', '.join(JOBS)}  (neue Jobs in MPI/station/baue_job.py unter JOBS eintragen)")
    j = JOBS[name]
    art = "gpu" if gpu else "cpu"
    if art not in j:
        raise SystemExit(f"Job {name!r} hat keine {art.upper()}-Variante (nur: {', '.join(k for k in ('cpu', 'gpu') if k in j)}).")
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
    kopf = SBATCH_KOPF.format(name=name, beschreibung=j["beschreibung"], zeit=jetzt, max_neustarts=8, ablauf=j.get("ablauf", "Erst Laufzeitschaetzung (ergebnisse/schaetzung.json, wenige Minuten), dann die Messung."), zeit_limit=r["zeit"], zeit_begruendung=j["zeit_begruendung"][art],
                              mem=r["mem"], mem_begruendung=j["mem_begruendung"], partition_hinweis=hinweis, job_name=j["job_name"], cpus=r["cpus"],
                              extra_sbatch=extra, vorlauf=vorlauf)
    pyargs = []
    if stufen:
        pyargs += ["--stufen", stufen]
    if seeds:
        pyargs += ["--seeds"] + seeds
    if gpu:
        pyargs += ["--geraet", "cuda"]
    pflicht = "\n".join(j.get("pflicht", PFLICHT_STANDARD))
    schaetz = SCHAETZUNG_BLOCK if j.get("schaetzung", True) else ""
    extra_env = "\n".join(j.get("extra_env", []))
    rumpf = (SBATCH_RUMPF.replace("__PFLICHT__", pflicht).replace("__EXTRA_ENV__", extra_env).replace("__SCHAETZUNG__", schaetz)
             .replace("__ARGS_BASIS__", j.get("args_basis", ARGS_STANDARD)).replace("__NAME__", name).replace("__SKRIPT__", j["skript"]).replace("__VORLAUF__", str(vorlauf))
             .replace("__PYARGS__", " ".join(pyargs)))
    sbatch = kopf + rumpf
    tv = dict(j["toml"])
    if nach:
        tv["nach"] = nach                      # Kette: startet erst, wenn der Vorgaenger-Job erfolgreich fertig ist (hoechstens 3 Ketten parallel)
    toml = TOML_KOPF.format(zeit=jetzt) + "\n".join(f"{k} = {toml_wert(v)}" for k, v in tv.items()) + "\n"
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
    ap.add_argument("--nach", default=None, help="Name eines Vorgaenger-Jobs (station.toml: nach = ...); macht den Job zum Glied einer Kette")
    ap.add_argument("--trocken", action="store_true", help="nur anzeigen, nichts schreiben")
    ap.add_argument("--vortest", action="store_true", help="nach dem Bauen den Vortest (winziges Zufallsmodell, Seed 959) im gebauten Bündel laufen lassen")
    a = ap.parse_args()
    if a.liste or not a.jobname:
        for k, v in JOBS.items():
            print(f"{k}: {v['beschreibung']}")
        return
    ordner = baue(a.jobname, a.gpu, a.zeit, a.stufen, a.seeds, a.trocken, nach=a.nach)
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
