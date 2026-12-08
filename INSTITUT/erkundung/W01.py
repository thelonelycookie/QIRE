"""W01 Strukturkopf auf eingefrorenen vortrainierten Merkmalen (Erkundung Welle 3, kein Befund).
Idee: Ein ImageNet-ResNet-18 (torchvision, eingefroren) liefert 512-d-Merkmale (einmal berechnet, Cache daten/merkmale_resnet18_<ds>.npz). Darauf sitzt ein Strukturkopf:
Fastfood 512 -> 2048 (Diagonalen D1, D2 trainiert) -> z² -> LayerNorm -> linear (Ks, wie I-044). Frage: trägt der Strukturkopf auch auf guten Merkmalen (I-044: auf CNN-Merkmalen ja)?
Quanten-Bild: Messung nach Mischung (Mischung H D H D, dann Betragsquadrat, dann Auslesen).
Arme je Datensatz (CIFAR-10, CIFAR-100, SVHN):
  Ks (Idee)   Fastfood trainiert + z² + LayerNorm + linear
  Kklein      dichter Kopf (Linear 512->h, ReLU, LayerNorm, linear), h so, dass gelernte Parameter ±1 % gleich Ks (härteste Kontrolle)
  Kklein_z2   dasselbe mit z² statt ReLU (Kontrolle: liegt der Vorteil nur an z²?)
  Klin        linearer Kopf direkt auf den 512 Merkmalen
  Nebenarm Ks_fest: Fastfood mit festen Diagonalen (0 gelernte Mischparameter).
Hauptvergleich: Ks gegen max(Kklein, Kklein_z2, Klin), Test-Genauigkeit %, Mittel über die 3 Datensätze (je Datensatz haupt_<ds>). Schwelle 0,5 pp. Vorab-P 45 %.
Gleiche Epochenzahl (30); Lernrate je Arm aus (3e-4,1e-3,3e-3,1e-2) auf Validierung (letzte 2000 Trainingsmerkmale), berichtet wird Test.
Daten: je Datensatz die ersten 20000 (gemischten) Trainingsbilder, davon 2000 Validierung, und die ersten 5000 Testbilder. Merkmale: Bilder 32x32 -> 224x224 bilinear, ImageNet-Normierung,
  Gewichte aus $QIRE_RESNET18 (state_dict-Datei; Rechenknoten offline) sonst Download (IMAGENET1K_V1, resnet18-f37072fd.pth, ~45 MB, https://download.pytorch.org/models/resnet18-f37072fd.pth).
  Cache vorab: python3 erkundung/W01.py --merkmale   (alle Datensätze; $QIRE_FEAT_THREADS = Threads, $QIRE_W01_RES = Auflösung, Standard 224).
Rechenzeit: Merkmale einmalig ca. 25000 Bilder x 3 Datensätze, auf 1 Kern gemessen ca. 35-45 Bilder/s, also ca. 30-40 Minuten; besser vorab mit allen Kernen (QIRE_FEAT_THREADS). Je Seed danach ca. 8 Minuten.
--schnell: nur CIFAR-10, 600 Trainings-/300 Testbilder (Cache *_klein), 3 Epochen.
Aufruf: python3 erkundung/W01.py --seed 950 [--schnell]   ->   erkundung/roh/W01_s<seed>.json"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W01"
DATENSAETZE = ("cifar10", "cifar100", "svhn")
N = 2048


def arme_fuer(ds, seed, ep, lrs, schnell):
    d = W.merkmale_split(ds, schnell)
    c = W.KLASSEN[ds]
    din = d[0].shape[1]
    ks = lambda tr=True: W.FastfoodNetz(din, N, c, tr, seed)
    ps = W.zaehle(ks())
    h = W.dichte_breite(din, c, ps)
    res = {"Ks": W.kopf_trainiere(ks, d, seed, ep, lrs),
           "Kklein": W.kopf_trainiere(lambda: W.DichtNetz(din, h, c, "relu"), d, seed, ep, lrs),
           "Kklein_z2": W.kopf_trainiere(lambda: W.DichtNetz(din, h, c, "z2"), d, seed, ep, lrs),
           "Klin": W.kopf_trainiere(lambda: torch.nn.Linear(din, c), d, seed, ep, lrs),
           "Ks_fest": W.kopf_trainiere(lambda: ks(False), d, seed, ep, lrs)}
    pk = W.zaehle(W.DichtNetz(din, h, c, "relu"))
    res["Ks"]["flops"] = W.flops_fastfood(din, N, c)
    res["Ks_fest"]["flops"] = res["Ks"]["flops"]
    res["Kklein"].update(breite=h, flops=W.flops_dicht(din, h, c), param=pk)
    res["Kklein_z2"].update(breite=h, flops=W.flops_dicht(din, h, c))
    res["Klin"].update(flops=2 * din * c, param=din * c + c)
    res["Ks"]["param_verhaeltnis_kklein"] = pk / ps
    return res


def main(seed: int, schnell: bool = False) -> dict:
    ep = 3 if schnell else 30
    lrs = (1e-3, 1e-2) if schnell else W.LR_GITTER
    dss = ("cifar10",) if schnell else DATENSAETZE
    je = {ds: arme_fuer(ds, seed, ep, lrs, schnell) for ds in dss}
    KO = ("Kklein", "Kklein_z2", "Klin")
    mw = lambda k: sum(je[ds][k]["acc_test"] for ds in je) / len(je)
    out = {"beschreibung": __doc__, "arme": je, "epochen": ep, "breite_N": N,
           "haupt": W.haupt(mw("Ks"), {k: mw(k) for k in KO}, varianten={"Ks_fest": mw("Ks_fest")}, datensaetze=list(dss))}
    for ds in dss:
        out[f"haupt_{ds}"] = W.haupt(je[ds]["Ks"]["acc_test"], {k: je[ds][k]["acc_test"] for k in KO}, varianten={"Ks_fest": je[ds]["Ks_fest"]["acc_test"]})
    return out


if __name__ == "__main__":
    if "--merkmale" in sys.argv:          # nur den Merkmals-Cache füllen (vor den Seeds, mit allen Kernen: QIRE_FEAT_THREADS=6)
        for ds in DATENSAETZE:
            W.resnet_merkmale(ds, False)
            print("Cache", W.resnet_pfad(ds, False), flush=True)
    else:
        B.rahmen(KID, main)
