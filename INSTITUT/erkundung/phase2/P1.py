"""P1 (Phase 2, Cluster 2): Born-Sampling-Matmul (Tang) als Inferenz-Näherung im MLP, MNIST und Fashion-MNIST. Erkundung, kein Befund.
Netz 784-256-256-10 (ReLU). Die ersten beiden Matmuls werden je Zeile (je Bild) nur über k von n inneren Termen gerechnet, k=n/4 (Hauptfall), n/8 und n/2; die letzte (256x10) bleibt exakt.
A) Nachträglich (Post-hoc) am dicht trainierten Netz: Verfahren born | optimal (DKM) | uniform | topk (größte |a|, verzerrt) | topk_opt (größte |a|*||W_j||), je ohne und mit Hadamard-Rotation.
B) Mit Training (K10-Stil): gleiche Verfahren im Vorwärtslauf beim Training (Auswertung ebenfalls gezogen), k=n/4.
Kontrolle (stärkste): kleineres DICHTES Netz 784-H'-H'-10 mit GLEICHEN Multiplikationen (inkl. Normen-/Vorzeichen-Aufwand des Ziehens), selbe Trainingsregel.
Zählung je Bild: Multiplikationen (Kern, Normen, Vorzeichen, Gesamt) und Additionen der Rotation; Parameter; Bytes der Gewichte (fp16) die gelesen werden (Anteil k/n an W1/W2 + volle W3).
Diagnose an echten Aktivierungen/Gewichten: Zusammenfall der Ausreißerkanäle (Spearman Kanalenergie a vs. ||W_j||^2, Top-5%-Überlapp), Kohärenz, Matrixfehler je Verfahren.
Lernrate: Gitter (1e-3, 3e-3, 1e-2) je Arm auf Val, Randwarnung wird gespeichert.
Aufruf: python3 erkundung/phase2/P1.py --seed 950 [--schnell]"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gemeinsam2 as G  # noqa: E402

KID = "P1"
LRS = (1e-3, 3e-3, 1e-2)
VERF = ("born", "optimal", "uniform", "topk", "topk_opt")


def npow2(n):
    return 1 << (n - 1).bit_length()


class SLinear(nn.Module):
    """Linear mit gezogenem Matmul je Zeile. rot: Hadamard-Drehung der inneren Dimension (Gewichte in jedem Schritt mitgedreht = vorab berechenbar)."""

    def __init__(self, n, p, k, modus, rot, seed):
        super().__init__()
        self.lin = nn.Linear(n, p)
        self.n, self.p, self.k, self.modus, self.rot, self.dicht = n, p, k, modus, rot, False
        N = npow2(n)
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("vz", (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float())
        if rot:
            self.register_buffer("Hm", G.bs._fwht(torch.eye(N)))
            self.N = N

    def forward(self, x):
        W = self.lin.weight.T
        if self.dicht:
            return self.lin(x)
        if self.rot:
            a = F.pad(x * self.vz, (0, self.N - self.n)) @ self.Hm
            W = self.Hm @ F.pad(W * self.vz[:, None], (0, 0, 0, self.N - self.n))
        else:
            a = x
        m = {"topk": "topk"}.get(self.modus, self.modus)
        V = G.zeilen_koeffizienten(a, self.k, m, W.detach().norm(dim=1), None, mix=0.01 if m in ("born", "optimal") else 0.0)
        return V @ W + self.lin.bias


class MLP(nn.Module):
    def __init__(self, H, ks=None, modus=None, rot=False, seed=0):
        super().__init__()
        n1, n2 = 784, H
        if ks is None:
            self.l1, self.l2 = nn.Linear(n1, H), nn.Linear(H, H)
        else:
            self.l1, self.l2 = SLinear(n1, H, ks[0], modus, rot, seed), SLinear(H, H, ks[1], modus, rot, seed + 1)
        self.l3 = nn.Linear(H, 10)

    def forward(self, x):
        return self.l3(F.relu(self.l2(F.relu(self.l1(x)))))


def setze_dicht(m, an):
    for l in (m.l1, m.l2):
        if isinstance(l, SLinear):
            l.dicht = an


def evaluiere(m, x, y, wiederholungen=1, seed=0):
    m.eval()
    acc = []
    with torch.no_grad():
        for r in range(wiederholungen):
            torch.manual_seed(seed + 31 * r)
            acc.append(np.mean([G.genauigkeit(m(x[i:i + 2500]), y[i:i + 2500]) for i in range(0, len(x), 2500)]))
    return float(np.mean(acc))


def trainiere(daten, lr, seed, epochen, H, ks=None, modus=None, rot=False):
    xtr, ytr, xva, yva = daten[:4]
    torch.manual_seed(seed)
    m = MLP(H, ks, modus, rot, seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(xtr)
    schritte = epochen * (n // 128)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, schritte)
    g = torch.Generator().manual_seed(seed + 5)
    m.train()
    for ep in range(epochen):
        perm = torch.randperm(n, generator=g)
        for i in range(n // 128):
            b = perm[i * 128:(i + 1) * 128]
            l = F.cross_entropy(m(xtr[b]), ytr[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sched.step()
    return m, evaluiere(m, xva, yva, 1, seed)


def lr_wahl(daten, seed, epochen, H, **kw):
    res = {}
    best = None
    for lr in LRS:
        m, v = trainiere(daten, lr, seed, epochen, H, **kw)
        res[lr] = v
        if best is None or v > best[1]:
            best = (m, v, lr)
    m, v, lr = best
    return m, v, lr, {str(k): x for k, x in res.items()}, lr in (min(LRS), max(LRS))


def kerne(H, f):
    return max(1, round(784 * f)), max(1, round(H * f))


def zaehlung(H, k1, k2, verf, rot):
    """Je Bild. Normen: born/topk n; optimal/topk_opt n Mult (|a_j|*wn_j). uniform 0. Rotation: n Vorzeichen-Mult + N log2 N Add."""
    kern = k1 * H + k2 * H + H * 10
    nm = (784 + H) if verf in ("born", "optimal", "topk_opt") else 0   # Quadrate bzw. |a_j|*||W_j||; topk: |a| ohne Mult.
    vz = (784 + H) if rot else 0
    add = (npow2(784) * int(math.log2(npow2(784))) + npow2(H) * int(math.log2(npow2(H)))) if rot else 0
    return dict(mult_kern=kern, mult_normen=nm, mult_vorzeichen=vz, mult_gesamt=kern + nm + vz, add_rotation=add)


def H_gleiche_mult(budget):
    # 784H + H^2 + 10H = budget
    return max(4, int((-794 + math.sqrt(794 ** 2 + 4 * budget)) / 2))


def diagnose(m, x, seed):
    """Echte Aktivierungen/Gewichte des dichten Netzes: je Schicht (l1: Pixel, l2: Hidden-1)."""
    m.eval()
    out = {}
    with torch.no_grad():
        a1 = x[:2000]
        a2 = F.relu(m.l1(a1))
        for nm, a, lin in (("l1", a1, m.l1), ("l2", a2, m.l2)):
            W = lin.weight.T
            ex = a @ W
            en_a, en_w = (a ** 2).mean(0), (W ** 2).sum(1)
            nz = (en_a > 0)
            ra, rw = en_a.argsort().argsort().double().numpy(), en_w.argsort().argsort().double().numpy()
            n = a.shape[1]
            top = max(1, n // 20)
            e = dict(spearman_a_W=float(np.corrcoef(ra, rw)[0, 1]),
                     ueberlapp_top5=len(set(en_a.topk(top).indices.tolist()) & set(en_w.topk(top).indices.tolist())) / top,
                     zufall_ueberlapp=top / n, kohaerenz_a=G.bs.kohaerenz(a), kohaerenz_W=float(n * (en_w / en_w.sum()).max()),
                     anteil_aktive_kanaele=float(nz.float().mean()))
            gen = torch.Generator().manual_seed(seed)
            for f in (0.25,):
                k = max(1, round(n * f))
                for rot in (None, "hadamard"):
                    for v in VERF:
                        e[f"fehler_{v}{'_rot' if rot else ''}_f{f}"] = float(np.mean([G.rel_fehler(G.matmul_ziehen(a, W, k, v, rot, seed + r, gen), ex) for r in range(3)]))
            out[nm] = e
    return out


def posthoc(m, x, y, f, verf, rot, seed, wh=3):
    """Dicht trainiertes Netz, l1/l2 gezogen (je Bild), l3 exakt."""
    W1, b1, W2, b2 = m.l1.weight.T, m.l1.bias, m.l2.weight.T, m.l2.bias
    H = W2.shape[0]
    k1, k2 = kerne(H, f)
    acc = []
    with torch.no_grad():
        for r in range(wh):
            gen = torch.Generator().manual_seed(seed * 100 + r)
            a = F.relu(G.matmul_ziehen(x, W1, k1, verf, rot, seed + r, gen) + b1)
            a = F.relu(G.matmul_ziehen(a, W2, k2, verf, rot, seed + 10 + r, gen) + b2)
            acc.append(G.genauigkeit(m.l3(a), y))
    return float(np.mean(acc))


def main(seed, schnell=False):
    G.threads()
    ep = 1 if schnell else 5
    H = 256
    teil = G.lade_teil(KID, seed, schnell)
    out = {"kid": KID, "seed": seed, "schnell": schnell, "beschreibung": __doc__, "daten": {}}
    for dname in ("mnist", "fashion_mnist"):
        xtr, ytr, xva, yva, xte, yte = G.bilder(dname, seed, schnell)
        dat = (xtr, ytr, xva, yva)
        D = {}

        def dicht():
            m, v, lr, tun, rw = lr_wahl(dat, seed, ep, H)
            torch.save(m.state_dict(), G.ROH / f"_tmp_P1_{dname}_{seed}.pt")
            return dict(val=v, test=evaluiere(m, xte, yte), lr=lr, tuning=tun, randwarnung=rw,
                        param=sum(p.numel() for p in m.parameters()), mult_gesamt=784 * H + H * H + H * 10, diagnose=diagnose(m, xte, seed))
        D["dicht_voll"] = G.zelle(KID, seed, schnell, teil, f"{dname}/dicht_voll", dicht)
        m = MLP(H)
        m.load_state_dict(torch.load(G.ROH / f"_tmp_P1_{dname}_{seed}.pt"))
        # Nachträglich
        for f in (0.25, 0.125, 0.5):
            k1, k2 = kerne(H, f)
            for rot in (None, "hadamard"):
                for v in VERF:
                    nm = f"{dname}/posthoc_f{f}_{v}{'_rot' if rot else ''}"
                    def ph(v=v, rot=rot, f=f, k1=k1, k2=k2):
                        z = zaehlung(H, k1, k2, v, bool(rot))
                        return dict(val=posthoc(m, xva, yva, f, v, rot, seed), test=posthoc(m, xte, yte, f, v, rot, seed), k1=k1, k2=k2, **z)
                    G.zelle(KID, seed, schnell, teil, nm, ph)
            # Kontrolle: dichtes kleines Netz mit gleichen Mult. (am Budget des Born-Arms ohne Rotation)
            bud = zaehlung(H, k1, k2, "born", False)["mult_gesamt"]
            Hs = H_gleiche_mult(bud)
            def klein(Hs=Hs, bud=bud):
                mk, v, lr, tun, rw = lr_wahl(dat, seed, ep, Hs)
                return dict(val=v, test=evaluiere(mk, xte, yte), lr=lr, tuning=tun, randwarnung=rw, H=Hs, param=sum(p.numel() for p in mk.parameters()),
                            mult_gesamt=784 * Hs + Hs * Hs + Hs * 10, budget=bud)
            G.zelle(KID, seed, schnell, teil, f"{dname}/dicht_klein_f{f}", klein)
        # Mit Training (f=1/4)
        k1, k2 = kerne(H, 0.25)
        for modus, rot in (("topk_opt", False), ("uniform", False), ("born", False), ("born", True), ("optimal", True), ("topk_opt", True)):
            nm = f"{dname}/train_f0.25_{modus}{'_rot' if rot else ''}"
            def tr(modus=modus, rot=rot):
                mm, v, lr, tun, rw = lr_wahl(dat, seed, ep, H, ks=(k1, k2), modus=modus, rot=rot)
                t = evaluiere(mm, xte, yte, 3, seed)
                setze_dicht(mm, True)
                td = evaluiere(mm, xte, yte)
                return dict(val=v, test=t, test_dicht_ausgewertet=td, lr=lr, tuning=tun, randwarnung=rw, **zaehlung(H, k1, k2, modus, rot))
            G.zelle(KID, seed, schnell, teil, nm, tr)
    # Verdichtung
    z = teil
    haupt = {"einheit": "Genauigkeit (Test, f=1/4)", "kleiner_besser": False, "schwelle": 0.005}
    for dname in ("mnist", "fashion_mnist"):
        arme = {k.split("/", 1)[1]: v for k, v in z.items() if k.startswith(dname + "/")}
        ph = {k: v for k, v in arme.items() if k.startswith("posthoc_f0.25")}
        tr = {k: v for k, v in arme.items() if k.startswith("train_f0.25")}
        ide = {k: v for k, v in {**ph, **tr}.items() if ("born" in k or "optimal" in k)}
        kon = {k: v["test"] for k, v in {**ph, **tr}.items() if ("topk" in k or "uniform" in k)}
        kon["dicht_klein_f0.25"] = arme["dicht_klein_f0.25"]["test"]
        bi = max(ide, key=lambda k: ide[k]["val"])
        bk = max(kon, key=kon.get)
        haupt[dname] = dict(idee=bi, idee_test=ide[bi]["test"], kontrollen=kon, staerkste_kontrolle=bk, differenz_A_minus_B=ide[bi]["test"] - kon[bk],
                            dicht_voll=arme["dicht_voll"]["test"])
    out["zellen"] = z
    out["haupt"] = haupt
    G.speichere(KID, seed, schnell, out)
    return out


if __name__ == "__main__":
    G.cli(KID, main)
