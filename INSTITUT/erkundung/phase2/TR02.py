"""TR02 (Phase 2, Cluster 2): Beispielauswahl nach Born-Wichtigkeit, MLP 784-256-256-10 auf MNIST und Fashion-MNIST. Erkundung, kein Befund.
Je Schritt werden m=64 Beispiele aus N=50000 gezogen (mit Zurücklegen, Werkbank `beispiel_auswahl`, Gewichte 1/(N m p) -> unverzerrter Mittelwert-Gradient), p = 0,5/N + 0,5 * Wichtigkeit
(Needell 2014: Mischung mit Gleichverteilung begrenzt die Gewichte). Wichtigkeit w_i = Gradientenlängen-Proxy ||softmax - onehot|| des Beispiels (Katharopoulos/Fleuret 2018).
Arme:
  uniform                  gleichverteilt (Kontrolle; Gewicht 1/m)
  verlust                  p ~ Verlust (Auswahl nach Verlust, mit Gewichten; stärkste Kontrolle bei gleichem Aufwand)
  born_alt  / opt_alt      p ~ w^2 (Born) bzw. p ~ w (varianz-optimal), Wichtigkeit aus der zuletzt gesehenen Tabelle (veraltet, KEIN Zusatzaufwand)
  verlust_pool / born_pool / opt_pool   Pool von 3m gleichverteilt gezogenen Beispielen wird exakt bewertet (3m Vorwärtsläufe), daraus m gezogen (Zusatzaufwand 3m Vorwärts).
  uniform_2m               uniform mit Batch 2m (gleicher Gesamt-FLOP wie die Pool-Arme: 3m Training + 3m Pool = 6m = 2*3m)
Zählung: Vorwärts = 1, Rückwärts = 2 Einheiten je Beispiel; Gesamt-Einheiten = Schritte * (3 * Batch + Pool-Vorwärts). 2000 Schritte, Kosinus-Lernrate.
Lernrate: Gitter (1e-3, 3e-3, 1e-2) je Arm (Val-Genauigkeit am Ende), Randwarnung gespeichert.
Metrik: Test-Genauigkeit am Ende, Val-Kurve alle 100 Schritte; Schritte bis zur Zielgenauigkeit (MNIST 0,965, Fashion 0,83 auf Val).
Aufruf: python3 erkundung/phase2/TR02.py --seed 950 [--schnell]"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gemeinsam2 as G  # noqa: E402

KID = "TR02"
LRS = (1e-3, 3e-3, 1e-2)
M = 64
MIX = 0.5


def netz(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 10))


def acc(m, x, y):
    m.eval()
    with torch.no_grad():
        a = np.mean([G.genauigkeit(m(x[i:i + 2500]), y[i:i + 2500]) for i in range(0, len(x), 2500)])
    m.train()
    return float(a)


def wichtig(m, x, y):
    with torch.no_grad():
        lg = m(x)
        p = lg.softmax(1)
        p[torch.arange(len(y)), y] -= 1
        return p.norm(dim=1), F.cross_entropy(lg, y, reduction="none")


def lauf(dat, arm, lr, seed, T, ziel):
    xtr, ytr, xva, yva = dat
    N = len(xtr)
    m = netz(seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    sw = torch.ones(N)          # Gradientenlängen-Tabelle (veraltet)
    sl = torch.ones(N)          # Verlust-Tabelle
    pool = arm.endswith("_pool")
    batch = 2 * M if arm == "uniform_2m" else M
    kurve, erreicht = [], None
    for t in range(T):
        s = seed * 100000 + t
        if pool:
            cand = torch.randint(0, N, (3 * M,), generator=torch.Generator().manual_seed(s))
            w, l = wichtig(m, xtr[cand], ytr[cand])
            pot, wert = (1.0, l) if arm == "verlust_pool" else ((2.0 if arm == "born_pool" else 1.0), w)
            i, g = G.bs.beispiel_auswahl(wert, M, potenz=pot, mischung=MIX, seed=s + 1)
            idx, gew = cand[i], g.float()
        elif arm in ("uniform", "uniform_2m"):
            idx = torch.randint(0, N, (batch,), generator=torch.Generator().manual_seed(s))
            gew = torch.full((batch,), 1.0 / batch)
        else:
            wert, pot = {"verlust": (sl, 1.0), "born_alt": (sw, 2.0), "opt_alt": (sw, 1.0)}[arm]
            i, g = G.bs.beispiel_auswahl(wert, M, potenz=pot, mischung=MIX, seed=s + 1)
            idx, gew = torch.as_tensor(i), g.float()
        lg = m(xtr[idx])
        li = F.cross_entropy(lg, ytr[idx], reduction="none")
        loss = (li * gew).sum()          # Gewichte 1/(N m p): unverzerrter Mittelwert-Gradient
        if not torch.isfinite(loss):
            return None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if not pool and arm not in ("uniform", "uniform_2m"):
            with torch.no_grad():
                p = lg.detach().softmax(1)
                p[torch.arange(len(idx)), ytr[idx]] -= 1
                sw[idx], sl[idx] = p.norm(dim=1), li.detach()
        if (t + 1) % 100 == 0 or t + 1 == T:
            a = acc(m, xva, yva)
            kurve.append((t + 1, a))
            if erreicht is None and a >= ziel:
                erreicht = t + 1
    return m, kurve, erreicht


def main(seed, schnell=False):
    G.threads()
    T = 200 if schnell else 2000
    teil = G.lade_teil(KID, seed, schnell)
    out = {"kid": KID, "seed": seed, "schnell": schnell, "beschreibung": __doc__}
    for dname, ziel in (("mnist", 0.965), ("fashion_mnist", 0.83)):
        xtr, ytr, xva, yva, xte, yte = G.bilder(dname, seed, schnell)
        dat = (xtr, ytr, xva, yva)
        for arm in ("uniform", "uniform_2m", "verlust", "born_alt", "opt_alt", "verlust_pool", "born_pool", "opt_pool"):
            def f(arm=arm):
                tun, best = {}, None
                for lr in LRS:
                    r = lauf(dat, arm, lr, seed, T, ziel)
                    v = r[1][-1][1] if r else 0.0
                    tun[str(lr)] = v
                    if r and (best is None or v > best[0]):
                        best = (v, lr, r)
                v, lr, (m, kurve, erreicht) = best
                batch = 2 * M if arm == "uniform_2m" else M
                vor_pool = 3 * M if arm.endswith("_pool") else 0
                return dict(val=v, test=acc(m, xte, yte), lr=lr, tuning=tun, randwarnung=lr in (min(LRS), max(LRS)), kurve_val=kurve,
                            schritte_bis_ziel=erreicht, ziel=ziel, einheiten_gesamt=T * (3 * batch + vor_pool), batch=batch, pool=vor_pool)
            G.zelle(KID, seed, schnell, teil, f"{dname}/{arm}", f)
    haupt = {"einheit": "Genauigkeit (Test) bei gleichem Rechenaufwand", "kleiner_besser": False, "schwelle": 0.003}
    for dname in ("mnist", "fashion_mnist"):
        ar = {k.split("/", 1)[1]: v for k, v in teil.items() if k.startswith(dname + "/")}
        # gleicher Aufwand: alt-Arme gegen uniform und verlust; Pool-Arme gegen uniform_2m und verlust_pool
        for grp, ide, kon in (("alt", ("born_alt", "opt_alt"), ("uniform", "verlust")), ("pool", ("born_pool", "opt_pool"), ("uniform_2m", "verlust_pool"))):
            bi = max(ide, key=lambda a: ar[a]["val"])
            bk = max(kon, key=lambda a: ar[a]["val"])
            haupt[f"{dname}_{grp}"] = dict(idee=bi, idee_test=ar[bi]["test"], kontrollen={a: ar[a]["test"] for a in kon}, staerkste_kontrolle=bk,
                                          differenz_A_minus_B=ar[bi]["test"] - ar[bk]["test"],
                                          schritte_bis_ziel={a: ar[a]["schritte_bis_ziel"] for a in ide + kon})
    out["zellen"], out["haupt"] = teil, haupt
    G.speichere(KID, seed, schnell, out)
    return out


if __name__ == "__main__":
    G.cli(KID, main)
