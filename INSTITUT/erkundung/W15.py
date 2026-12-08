"""W15 Walsh-komprimiertes Training (Erkundung Welle 3, kein Befund).
Idee: Statt der vollen Eingabe (D Pixel/Merkmale) bekommt das MLP nur die k stärksten Walsh-Koeffizienten (orthonormale Walsh-Hadamard-Transformation, Rangfolge nach mittlerer
Energie E[c²] auf den Trainingsdaten, einmal vorab; k in {32, 64, 128}). Der erste Layer wird kleiner (k x h statt D x h), das Training billiger.
Quanten-Bild: Tomografie mit wenigen Messungen -- ein Zustand wird aus den k informativsten Basis-Messungen rekonstruiert, nicht aus allen D.
Arme (gleiches MLP k-256-256-c, ReLU, nur die Eingangsdimension k wechselt; alle Eingaben mit EINER skalaren Skala der Trainingsdaten skaliert, keine Merkmals-Normierung):
  walsh           Walsh-Top-k nach Trainings-Energie (Idee)
  pca             PCA-Top-k (Kontrolle; hart, weil datenangepasste lineare Projektion; Vorverarbeitung 2·D·k statt D·log D)
  pixel_klein     herunterskalierte Pixel gleicher Dimension k (Flächenmittel auf 4x8 / 8x8 / 8x16; bei ResNet-Merkmalen Mittel über benachbarte Gruppen D/k) (Kontrolle)
  zufall          Zufallsprojektion auf k orthonormale Haar-Richtungen (Kontrolle)
  Nebenarme (nicht in kontrollen): walsh_zufall (k zufällig gewählte Walsh-Koeffizienten, zeigt den Nutzen der Rangfolge), voll (volle Eingabe D, ohne Kompression).
Datensätze: MNIST und Fashion 16x16 (D = 256), Fashion 32x32 (D = 1024, 'fashion32'), dazu ResNet-18-Merkmale (D = 512) aus dem W01-Cache für CIFAR-10, CIFAR-100, SVHN,
  soweit der Cache (daten/merkmale_resnet18_<ds>.npz) vorhanden ist (er wird hier nie neu berechnet; steht in `datensaetze`). 10000 Train / 2000 Val / 5000 Test (Bildsätze);
  ResNet-Merkmale 18000/2000/5000.
Hauptvergleich: walsh gegen max(pca, pixel_klein, zufall), Test-Genauigkeit %, Mittel über alle Datensätze und k (`haupt`); je Datensatz `haupt_<ds>`, je k `haupt_k<k>`.
Schwelle 0,5 pp. Vorab-P 35 %.
Ausgewiesen je Arm/k: Parameter, Trainings-FLOPs (3 x 2 x (k·h + h² + h·c) x N x Epochen; Rückwärts ≈ 2 x Vorwärts) und Vorverarbeitung je Bild (Walsh algorithmisch D·log2 D Additionen, PCA/Zufall 2·D·k, Pixel D).
Training: 20 Epochen Adam, Batch 128, Lernrate je Arm aus (1e-3, 3e-3, 1e-2) auf der Validierung; berichtet wird Test.
Rechenzeit je Seed auf 1 Kern: ca. 16 Minuten (gemessen ca. 9 s je Arm mit 3 Lernraten; 96 Arme, ResNet-Sätze größer).
Aufruf: python3 erkundung/W15.py --seed 950 [--schnell]   ->   erkundung/roh/W15_s<seed>.json"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3b2 as X  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W15"
KS = (32, 64, 128)
H = 256
KONTR = ("pca", "pixel_klein", "zufall")
NEBEN = ("walsh_zufall", "voll")


def datensaetze(seed, schnell):
    """{name: (daten, hoehe oder None, Klassen, D)}; ResNet-Sätze nur, wenn der Cache existiert."""
    out = {}
    for ds, nm in (("mnist", "mnist16"), ("fashion_mnist", "fashion16")):
        out[nm] = (W.bild16(ds, seed, schnell), 16, 10, 256)
    nt, nv, ne = (1500, 500, 1000) if schnell else (10_000, 2_000, 5_000)
    out["fashion32"] = (W.bild32("fashion32", schnell, n_train=nt, n_val=nv, n_test=ne), 32, 10, 1024)
    for ds in ("cifar10", "cifar100", "svhn"):
        if W.resnet_pfad(ds, schnell).exists():
            out[f"resnet_{ds}"] = (W.merkmale_split(ds, schnell), None, W.KLASSEN[ds], 512)
        if schnell:
            break
    return out


def merkmale(arm, k, d, hoehe, D, seed, rang_cache):
    """Gibt (Daten mit transformierten Merkmalen, Vorverarbeitungs-FLOPs je Bild) für einen Arm zurück."""
    xtr, ytr, xva, yva, xte, yte = d
    xs = (xtr, xva, xte)
    if arm in ("walsh", "walsh_zufall"):
        if "rang" not in rang_cache:
            rang_cache["rang"] = X.walsh_rang(xtr)[0]
        if arm == "walsh":
            idx = rang_cache["rang"][:k]
        else:
            idx = torch.randperm(D, generator=torch.Generator().manual_seed(seed * 17 + k))[:k]
        f = tuple(B.fwht(x)[:, idx] for x in xs)
        vor = int(D * math.log2(D))
    elif arm == "pca":
        if ("pca", k) not in rang_cache:
            rang_cache[("pca", k)] = X.pca_basis(xtr, k)
        mu, V = rang_cache[("pca", k)]
        f = tuple((x - mu) @ V.T for x in xs)
        vor = 2 * D * k
    elif arm == "pixel_klein":
        f = tuple(X.flaeche_dim(x, k, hoehe) for x in xs)
        vor = D
    elif arm == "zufall":
        Q = X.zufall_basis(D, k, torch.Generator().manual_seed(seed * 19 + k))
        f = tuple(x @ Q.T for x in xs)
        vor = 2 * D * k
    elif arm == "voll":
        f, vor = xs, 0
    else:
        raise ValueError(arm)
    f = tuple(X.skala_global(a, f[0]) for a in f)
    return (f[0], ytr, f[1], yva, f[2], yte), vor


def main(seed: int, schnell: bool = False) -> dict:
    ep = 3 if schnell else 20
    lrs = (1e-3, 1e-2) if schnell else (1e-3, 3e-3, 1e-2)
    ds_all = datensaetze(seed, schnell)
    arme = {}
    for nm, (d, hoehe, c, D) in ds_all.items():
        je, rc, n = {}, {}, len(d[0])
        for k in KS:
            je[k] = {}
            for arm in ("walsh", "pca", "pixel_klein", "zufall", "walsh_zufall"):
                z, vor = merkmale(arm, k, d, hoehe, D, seed, rc)
                r = W.kopf_trainiere(lambda: X.MLPk(k, H, c), z, seed, ep, lrs)
                r.pop("lr_tabelle", None)
                r.update(k=k, flops_training=X.mlp_train_flops(k, H, c, n, ep), flops_vorverarbeitung_je_bild=vor)
                je[k][arm] = r
        z, _ = merkmale("voll", D, d, hoehe, D, seed, rc)
        voll = W.kopf_trainiere(lambda: X.MLPk(D, H, c), z, seed, ep, lrs)
        voll.pop("lr_tabelle", None)
        voll.update(k=D, flops_training=X.mlp_train_flops(D, H, c, n, ep), flops_vorverarbeitung_je_bild=0)
        for k in KS:
            je[k]["voll"] = voll
        arme[nm] = {str(k): v for k, v in je.items()}
    dss = list(arme)
    acc = lambda nm, k, a: arme[nm][str(k)][a]["acc_test"]
    mw = lambda a, nms=dss, ks=KS: sum(acc(nm, k, a) for nm in nms for k in ks) / (len(nms) * len(ks))
    var = lambda nms, ks: {a: mw(a, nms, ks) for a in NEBEN}
    out = {"beschreibung": __doc__, "arme": arme, "datensaetze": dss, "k": list(KS), "epochen": ep, "versteckt": H,
           "haupt": W.haupt(mw("walsh"), {a: mw(a) for a in KONTR}, varianten=var(dss, KS))}
    for nm in dss:
        out[f"haupt_{nm}"] = W.haupt(mw("walsh", [nm]), {a: mw(a, [nm]) for a in KONTR}, varianten=var([nm], KS))
    for k in KS:
        out[f"haupt_k{k}"] = W.haupt(mw("walsh", dss, (k,)), {a: mw(a, dss, (k,)) for a in KONTR}, varianten=var(dss, (k,)))
    return out


if __name__ == "__main__":
    B.rahmen(KID, main)
