"""I-053 Rauchtest (KEIN BEFUND): Zeit je Epoche und Arm, nur Tuning-Seed 3390, CPU, 1 Thread.
Aufruf (aus INSTITUT): OMP_NUM_THREADS=1 python3 phase2/flaggschiff/I-053_rauchtest.py
Schreibt phase2/flaggschiff/I-053_rauchtest.json; die .md wird daraus von Hand/Skript ergänzt (siehe I-053_rauchtest.md).
Misst je (Datensatz, Arm): (a) 1 Epoche auf kleiner Teilmenge (2560 Bilder), (b) 1 Epoche auf dem vollen Training (zur Eichung der Hochrechnung)."""
import json
import math
import os
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER.parent.parent))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402

from abteilungen import struktur_kopf_fair as kf  # noqa: E402
from abteilungen.struktur_gross import daten  # noqa: E402

SEED = kf.TUNING_SEED_V5          # 3390: Tuning-Seed, nie ein Mess-Seed
LR = 3e-3
AUS = HIER / "I-053_rauchtest.json"


def main(voll=True):
    out = {"hinweis": "Rauchtest, kein Befund. Seed 3390 (Tuning). Genauigkeiten ohne Aussagekraft.", "seed": SEED, "lr": LR,
           "threads": 1, "torch": torch.__version__, "last_start": os.getloadavg(), "je": {}}
    for ds in kf.DS_V5:
        t0 = time.time()
        xtr, ytr, xte, yte = daten(ds, False)
        n_voll = len(ytr)
        t_laden = time.time() - t0
        out["je"][ds] = {"n_train": n_voll, "n_test": len(yte), "K": kf.KLASSEN_V5[ds], "laden_sekunden": round(t_laden, 1), "arme": {}}
        print(f"{ds}: {n_voll} Bilder, laden {t_laden:.1f} s", flush=True)
        for arm in kf.ARME_V5:
            e = {}
            r = kf.trainiere_v5(ds, arm, LR, SEED, 1, klein=True)
            nb = math.ceil(2560 / 256)
            e["klein"] = {"epoche_s": r["epochen_sekunden"][0], "batches": nb, "s_je_batch": r["epochen_sekunden"][0] / nb, "acc": r["acc"]}
            if voll:
                r = kf.trainiere_v5(ds, arm, LR, SEED, 1, klein=False)
                e["voll"] = {"epoche_s": r["epochen_sekunden"][0], "batches": math.ceil(n_voll / 256), "acc": r["acc"], "instabil": r["instabil"]}
            e["hochgerechnet_aus_klein_s"] = e["klein"]["s_je_batch"] * math.ceil(n_voll / 256)
            out["je"][ds]["arme"][arm] = e
            print(f"  {arm}: klein {e['klein']['epoche_s']:.2f} s, voll {e.get('voll', {}).get('epoche_s', float('nan')):.1f} s, "
                  f"hochgerechnet {e['hochgerechnet_aus_klein_s']:.1f} s", flush=True)
            AUS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    out["last_ende"] = os.getloadavg()
    out["hochrechnung"] = hochrechnung(out)
    AUS.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def hochrechnung(out):
    """Kernstunden aus den GEMESSENEN Vollepochen (Eichung) und, zum Vergleich, aus der kleinen Teilmenge.
    Messung: je (Datensatz, Arm) Σ Epochenzahlen x 10 Seeds; NK: 12 Epochen x 10 Seeds nur Ks; Tuning: 3 bis 4,5 Lernraten je (Arm, Epochenzahl) mit 90 % der Daten
    (Gitter wächst beidseitig; untere Grenze 3 Raten, obere 4,5), Seed 3390 einmal; CIFAR-10 zusätzlich Ks@12 (NK-Rate)."""
    erg = {}
    for quelle, schl in (("voll", "epoche_s"), ("klein_hochgerechnet", None)):
        mess = nk = tun_lo = tun_hi = 0.0
        je_ds = {}
        for ds in kf.DS_V5:
            m = n = tl = th = 0.0
            for arm in kf.ARME_V5:
                a = out["je"][ds]["arme"][arm]
                t = a["voll"]["epoche_s"] if quelle == "voll" and "voll" in a else a["hochgerechnet_aus_klein_s"]
                eps = sum(kf.EPOCHEN_V5[ds])
                m += eps * 10 * t
                tl += eps * 3 * 0.9 * t
                th += eps * 4.5 * 0.9 * t
                if arm == "Ks":
                    n += kf.NK_EPOCHEN_V5 * 10 * t
                    if kf.NK_EPOCHEN_V5 not in kf.EPOCHEN_V5[ds]:
                        tl += kf.NK_EPOCHEN_V5 * 3 * 0.9 * t
                        th += kf.NK_EPOCHEN_V5 * 4.5 * 0.9 * t
            je_ds[ds] = {"messung_h": m / 3600, "nk_h": n / 3600, "tuning_h_unten": tl / 3600, "tuning_h_oben": th / 3600}
            mess, nk, tun_lo, tun_hi = mess + m, nk + n, tun_lo + tl, tun_hi + th
        erg[quelle] = {"je_datensatz": je_ds, "messung_h": mess / 3600, "nk_h": nk / 3600, "tuning_h_unten": tun_lo / 3600, "tuning_h_oben": tun_hi / 3600,
                       "gesamt_h_unten": (mess + nk + tun_lo) / 3600, "gesamt_h_oben": (mess + nk + tun_hi) / 3600}
    erg["entwurf_h"] = 370
    return erg


if __name__ == "__main__":
    main(voll="--ohne-voll" not in sys.argv)
