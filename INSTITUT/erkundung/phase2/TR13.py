"""TR13 (Phase 2, Cluster 2): Kernmenge (Coreset) per Gradienten-Skizze, MLP 784-128-10 auf MNIST und Fashion-MNIST. Erkundung, kein Befund.
Pool: 4000 zufällige Trainingsbeispiele je Seed. Aus ihnen werden r = 10 % (400) bzw. 30 % (1200) gewählt, ein MLP wird auf der Auswahl trainiert (600 Schritte, Batch 32, Adam,
Kosinus; gewichteter Verlust bei Kernmengen mit Gewichten), Auswertung Test-Genauigkeit. Auswahlmodell: nach 150 Schritten Vor-Training auf dem Pool.
Beispiel-Gradient = Gradient der Ausgabeschicht (softmax - onehot) x (Hidden, 1) -> 1290 Einträge (ein Beispiel). Skizze = Zufallsvorzeichen + Hadamard (auf 2048) + 64 zufällige Koordinaten (SRHT), 20x kleiner.
Arme (stärkste Kontrolle zuerst):
  zufall            Zufallsauswahl, 5 Ziehungen gemittelt (Kontrolle laut Folie)
  verlust_top       die r Beispiele mit größtem Verlust (Auswahl nach Verlust)
  born_statisch     Ziehen mit p ~ ||Skizze||^2, Gewichte 1/(r p) normiert
  kern_voll         Greedy-Facility-Location (CRAIG, Mirzasoleiman 2020) auf den VOLLEN Gradienten, Gewichte = Clustergröße
  kern_skizze       dasselbe auf den Skizzen (Idee)
  kern_skizze_ungew dasselbe ohne Gewichte
  voll_pool         alle 4000 Beispiele (Obergrenze)
Zählung: Skizzenspeicher 64 statt 1290 Zahlen je Beispiel; Auswahlkosten Greedy ~ n^2 r Vergleiche (nicht in den Trainings-FLOPs); Trainings-FLOPs ∝ Schritte*Batch gleich für alle Arme.
Lernrate: Gitter (1e-3, 3e-3, 1e-2) je Arm (Val), Randwarnung gespeichert. Aufruf: python3 erkundung/phase2/TR13.py --seed 950 [--schnell]"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gemeinsam2 as G  # noqa: E402

KID = "TR13"
LRS = (1e-3, 3e-3, 1e-2)
POOL = 4000
SK = 64


def netz(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def trainiere(x, y, w, lr, seed, T, bs=32):
    m = netz(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 5)
    n = len(x)
    for t in range(T):
        i = torch.randint(0, n, (min(bs, n),), generator=g)
        l = (F.cross_entropy(m(x[i]), y[i], reduction="none") * w[i]).sum() / w[i].sum()
        opt.zero_grad(set_to_none=True)
        l.backward()
        opt.step()
        sched.step()
    return m


def acc(m, x, y):
    with torch.no_grad():
        return float(np.mean([G.genauigkeit(m(x[i:i + 2500]), y[i:i + 2500]) for i in range(0, len(x), 2500)]))


def beispiel_grads(m, x, y):
    with torch.no_grad():
        h = F.relu(m[0](x))
        p = m(x).softmax(1)
        loss = F.cross_entropy(m(x), y, reduction="none")
        p[torch.arange(len(y)), y] -= 1
        h1 = torch.cat([h, torch.ones(len(x), 1)], 1)
        g = (p[:, :, None] * h1[:, None, :]).reshape(len(x), -1)
    return g, loss


def skizze(g, seed):
    n = g.shape[1]
    N = 1 << (n - 1).bit_length()
    gen = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (n,), generator=gen) * 2 - 1).float()
    z = G.bs._fwht(F.pad(g * s, (0, N - n)))
    idx = torch.randperm(N, generator=gen)[:SK]
    return z[:, idx] * (N / SK) ** 0.5


def facility_location(f, r):
    """Greedy-Facility-Location auf Merkmalen f (n,d): wählt r, Gewichte = Anzahl nächster Nachbarn je gewähltem."""
    n = f.shape[0]
    D = torch.cdist(f, f)
    S = D.max() - D
    cur = torch.zeros(n)
    gew = []
    sel = []
    for _ in range(r):
        gain = (S - cur[:, None]).clamp_min(0).sum(0)
        if sel:
            gain[torch.tensor(sel)] = -1
        j = int(gain.argmax())
        sel.append(j)
        cur = torch.maximum(cur, S[:, j])
    sel_t = torch.tensor(sel)
    nn_ = D[:, sel_t].argmin(1)
    w = torch.bincount(nn_, minlength=r).float()
    return sel_t, w


def main(seed, schnell=False):
    G.threads()
    pool = 600 if schnell else POOL
    T = 100 if schnell else 600
    teil = G.lade_teil(KID, seed, schnell)
    out = {"kid": KID, "seed": seed, "schnell": schnell, "beschreibung": __doc__}
    for dname in ("mnist", "fashion_mnist"):
        xtr, ytr, xva, yva, xte, yte = G.bilder(dname, seed, schnell)
        gen = torch.Generator().manual_seed(seed + 77)
        pi = torch.randperm(len(xtr), generator=gen)[:pool]
        x, y = xtr[pi], ytr[pi]
        warm = trainiere(x, y, torch.ones(pool), 3e-3, seed, 30 if schnell else 150, 64)
        g, loss = beispiel_grads(warm, x, y)
        sk = skizze(g, seed)
        auswahl = {}
        zeit = {}

        def bewerte(sel, w, nm):
            tun, best = {}, None
            for lr in LRS:
                m = trainiere(x[sel], y[sel], w, lr, seed, T)
                v = acc(m, xva, yva)
                tun[str(lr)] = v
                if best is None or v > best[0]:
                    best = (v, lr, m)
            return dict(val=best[0], test=acc(best[2], xte, yte), lr=best[1], tuning=tun, randwarnung=best[1] in (min(LRS), max(LRS)))
        for frac in (0.1, 0.3):
            r = int(frac * pool)
            # voll_pool nur einmal
            if frac == 0.1:
                G.zelle(KID, seed, schnell, teil, f"{dname}/voll_pool", lambda: bewerte(torch.arange(pool), torch.ones(pool), "voll"))
            def zuf():
                res = []
                for j in range(5):
                    sel = torch.randperm(pool, generator=torch.Generator().manual_seed(seed * 7 + j))[:r]
                    res.append(bewerte(sel, torch.ones(r), "zufall"))
                return dict(val=float(np.mean([a["val"] for a in res])), test=float(np.mean([a["test"] for a in res])), test_std=float(np.std([a["test"] for a in res], ddof=1)),
                            test_alle=[a["test"] for a in res], randwarnung=any(a["randwarnung"] for a in res), r=r)
            G.zelle(KID, seed, schnell, teil, f"{dname}/f{frac}_zufall", zuf)
            G.zelle(KID, seed, schnell, teil, f"{dname}/f{frac}_verlust_top", lambda: dict(bewerte(loss.topk(r).indices, torch.ones(r), "v"), r=r))

            def born():
                p = (sk ** 2).sum(1)
                p = p / p.sum()
                sel = torch.multinomial(p, r, replacement=True, generator=torch.Generator().manual_seed(seed + 3))
                w = 1.0 / (r * p[sel])
                return dict(bewerte(sel, w / w.mean(), "b"), r=r)
            G.zelle(KID, seed, schnell, teil, f"{dname}/f{frac}_born_statisch", born)
            for nm, f in (("kern_voll", g), ("kern_skizze", sk)):
                def kern(f=f):
                    t0 = time.time()
                    sel, w = facility_location(f, r)
                    ts = time.time() - t0
                    gew = w / w.mean()
                    res = bewerte(sel, gew, nm)
                    res.update(r=r, sekunden_auswahl=ts, dim=int(f.shape[1]), gewicht_max=float(gew.max()))
                    if nm == "kern_skizze":
                        res2 = bewerte(sel, torch.ones(r), nm)
                        res["ungewichtet_val"], res["ungewichtet_test"] = res2["val"], res2["test"]
                    return res
                G.zelle(KID, seed, schnell, teil, f"{dname}/f{frac}_{nm}", kern)
    haupt = {"einheit": "Genauigkeit (Test)", "kleiner_besser": False, "schwelle": 0.005}
    for dname in ("mnist", "fashion_mnist"):
        for frac in (0.1, 0.3):
            ar = {k.split("/", 1)[1][len(f"f{frac}_"):]: v for k, v in teil.items() if k.startswith(f"{dname}/f{frac}_")}
            kon = {a: ar[a]["test"] for a in ("zufall", "verlust_top", "born_statisch", "kern_voll")}
            bk = max(kon, key=kon.get)
            haupt[f"{dname}_f{frac}"] = dict(idee="kern_skizze", idee_test=ar["kern_skizze"]["test"], kontrollen=kon, staerkste_kontrolle=bk,
                                            differenz_A_minus_B=ar["kern_skizze"]["test"] - kon[bk], differenz_zu_zufall=ar["kern_skizze"]["test"] - kon["zufall"],
                                            zufall_std=ar["zufall"]["test_std"], voll_pool=teil[f"{dname}/voll_pool"]["test"])
    out["zellen"], out["haupt"] = teil, haupt
    G.speichere(KID, seed, schnell, out)
    return out


if __name__ == "__main__":
    G.cli(KID, main)
