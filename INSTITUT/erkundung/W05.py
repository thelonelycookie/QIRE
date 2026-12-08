"""W05 Walsh-Spektrum sagt vorher, wo Struktur hilft (Erkundung Welle 3, kein Befund; keine Netze trainiert).
Idee: Je Datensatz die Energie der Walsh-Hadamard-Koeffizienten E_k = Mittel_i (H x_i)_k² (x je Merkmal zentriert) messen und daraus die "Flachheit" des Spektrums:
  flach_entropie = H(p)/log D mit p = E/ΣE (1 = alle Koeffizienten gleich wichtig), top1 = Energieanteil der größten 1 % der Koeffizienten.
Hypothese: Ist das Spektrum in der Walsh-Basis nicht flacher als in einer beliebigen Basis, bringt die feste Walsh-Mischung nichts Besonderes; ist es auffällig (un)flach, sagt das voraus,
wo Struktur (Fastfood + z²) gegen dicht gewinnt oder verliert (I-042-r: Fashion +0,23 pp, CIFAR-10 -6,33 pp Struktur minus dicht).
Quanten-Bild: Spektrum des Zustands im Hadamard-Raum (Verteilung der Messwahrscheinlichkeiten in der X-Basis).
Datensätze: MNIST, Fashion 16x16 (wie W02), Fashion 32x32 (wie I-042-r), CIFAR-10 32x32 je Kanal (Mittel über Kanäle; zusätzlich grau), CIFAR-100/SVHN je Kanal (falls geladen),
ResNet-18-Merkmale (W01-Cache, 512-d; je Datensatz vorhanden). Je 5000 Bilder (Seed: Auswahl).
Kontrolle: dieselben Größen in R = 5 Haar-Zufallsorthogonalbasen (Seed), Mittel. Zusatz: Differenz Walsh minus Zufallsbasis.
Bekannte Struktur-minus-dicht-Differenzen (pp): aus INSTITUT/ergebnisse per `lade` (JUGEND_FORSCHT/arbeit/abbildungen/erzeuge.py; Rückfall: eigene Suche der neuesten Datei):
  I-042-r (N = 16384, Arm B minus A, Mittel über Seeds): fashion32, cifar10 | I-044-v4 (e48, Ks minus Kklein, CIFAR-10-CNN-Merkmale; ohne eigenes Spektrum, nur ausgewiesen) | W01-Rohdateien roh/W01_s95?.json (Ks minus Kklein je Datensatz, falls vorhanden).
Hauptvergleich: Spearman-Rangkorrelation zwischen Flachheit (Entropie) und bekannter Differenz über die Datensätze mit beidem: haupt.idee = |rho| (Walsh) gegen kontrollen.zufallsbasis = |rho| (Zufallsbasis);
einheit "rho", Schwelle 0,3. ACHTUNG: Mit 2-4 Datenpunkten ist rho nur Vorzeichen-/Ordnungsprüfung (n = 2 liefert immer ±1); belastbar erst mit W01 (+3 Punkte) und weiteren Vorregistrierungen. Vorab-P 40 %.
Rechenzeit je Seed auf 1 Kern: ca. 3 Minuten (nur FWHT und QR bis 1024x1024).
Aufruf: python3 erkundung/W05.py --seed 950 [--schnell]   ->   erkundung/roh/W05_s<seed>.json"""
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W05"
HIER = Path(__file__).resolve().parent
ERG = HIER.parent / "ergebnisse"


def lade(karte):
    try:
        sys.path.insert(0, str(HIER.parents[1] / "JUGEND_FORSCHT" / "arbeit" / "abbildungen"))
        from erzeuge import lade as l  # noqa: E402
        return l(karte)
    except Exception:
        p = sorted(glob.glob(str(ERG / f"{karte}__*.json")))
        return json.loads(Path(p[-1]).read_text())


def spektrum_mass(c):
    """c (n,D) Koeffizienten -> (Entropie-Flachheit, top1 %-Anteil)."""
    E = (c ** 2).mean(0)
    p = (E / E.sum()).clamp_min(1e-30)
    D = len(p)
    ent = float(-(p * p.log()).sum() / math.log(D))
    k = max(1, math.ceil(0.01 * D))
    return ent, float(p.sort(descending=True).values[:k].sum())


def mass(x, seed, R=5):
    """x (n,D), D Zweierpotenz. Walsh gegen Mittel über R Zufallsbasen."""
    x = x - x.mean(0, keepdim=True)
    w = spektrum_mass(B.fwht(x))
    D = x.shape[1]
    zs = []
    for r in range(R):
        Q = torch.linalg.qr(torch.randn(D, D, generator=torch.Generator().manual_seed(seed * 53 + r)))[0]
        zs.append(spektrum_mass(x @ Q))
    z = tuple(float(np.mean([a[i] for a in zs])) for i in range(2))
    return {"walsh_entropie": w[0], "walsh_top1": w[1], "zufall_entropie": z[0], "zufall_top1": z[1], "diff_entropie": w[0] - z[0]}


def stichprobe(x, n, seed):
    return x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:n]]


def kanalmittel(x3, n, seed, kanaele):
    """x3 flach (N, C*1024): Maße je Kanal, gemittelt."""
    x3 = stichprobe(x3, n, seed).reshape(len(x3) if len(x3) < n else n, kanaele, -1)
    r = [mass(x3[:, c], seed) for c in range(kanaele)]
    o = {k: float(np.mean([a[k] for a in r])) for k in r[0]}
    o["kanaele"] = kanaele
    return o


def bekannt():
    b = {}
    r = lade("I-042-r")["zeilen"]
    for ds, k in (("fashion32", "fashion32"), ("cifar10", "cifar10")):
        zz = r[ds]["16384"]
        b[k + "_roh"] = 100 * float(np.mean([row["B"] - row["A"] for row in zz]))
    try:
        v = lade("I-044-v4")["zeilen"]
        g = lambda arm: np.mean([row["acc"] for row in v if row.get("teil") == "e48" and row.get("arm") == arm])
        b["cifar10_cnnmerkmale_(ohne_spektrum)"] = 100 * float(g("Ks") - g("Kklein"))
    except Exception as e:
        b["I-044-v4"] = repr(e)[:80]
    ps = sorted(glob.glob(str(HIER / "roh" / "W01_s9[5-8]?.json")))
    acc = {}
    for p in ps:
        j = json.loads(Path(p).read_text())
        if j.get("schnell"):
            continue
        for ds, a in j["arme"].items():
            acc.setdefault(ds, []).append(a["Ks"]["acc_test"] - a["Kklein"]["acc_test"])
    for ds, v in acc.items():
        b[f"{ds}_resnet"] = float(np.mean(v))
    return b


def spearman(a, b):
    if len(a) < 2:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main(seed: int, schnell: bool = False) -> dict:
    n = 400 if schnell else 5000
    res = {}
    for ds in ("mnist", "fashion_mnist"):
        res[f"{ds}_16"] = mass(stichprobe(W.bild16(ds, seed, schnell)[0], n, seed), seed)
    for ds, key, kan in (("fashion32", "fashion32_roh", 1), ("cifar10", "cifar10_roh", 3), ("cifar100", "cifar100_roh", 3), ("svhn", "svhn_roh", 3)):
        try:
            if ds in ("cifar100", "svhn") and not (W.DATEN / f"{ds}.npz").exists():
                raise FileNotFoundError(f"daten/{ds}.npz fehlt (Download nötig: W01-Vorbereitung); übersprungen")
            x = W.sg.daten(ds, schnell)[0]
            res[key] = kanalmittel(x, n, seed, kan)
        except Exception as e:
            res[key] = {"fehler": repr(e)[:150]}
        if ds == "cifar10" and "fehler" not in res[key]:
            g = stichprobe(x, n, seed).reshape(-1, 3, 1024).mean(1)
            res["cifar10_grau"] = mass(g, seed)
    for ds in ("cifar10", "cifar100", "svhn"):
        r = W.resnet_merkmale(ds, schnell, nur_cache=True)
        if r is not None:
            res[f"{ds}_resnet"] = mass(stichprobe(r[0], n, seed), seed)
    kn = bekannt()
    paare = [(k, res[k]) for k in kn if k in res and "fehler" not in res[k]]
    d = [kn[k] for k, _ in paare]
    rho = lambda f: spearman([r[f] for _, r in paare], d)
    rw, rz, rt = rho("walsh_entropie"), rho("zufall_entropie"), rho("walsh_top1")
    ab = lambda v: abs(v) if v == v else 0.0
    return {"beschreibung": __doc__, "spektren": res, "bekannte_differenzen_pp": kn, "paare": [k for k, _ in paare], "n_paare": len(paare),
            "rho": {"walsh_entropie": rw, "zufall_entropie": rz, "walsh_top1": rt, "diff_walsh_minus_zufall": rho("diff_entropie")},
            "haupt": W.haupt(ab(rw), {"zufallsbasis": ab(rz)}, einheit="rho", schwelle=0.3, n_paare=len(paare), vorzeichen_rho_walsh=rw,
                             hinweis="n_paare <= 3: nur Ordnungsprüfung, kein Befund")}


if __name__ == "__main__":
    B.rahmen(KID, main)
