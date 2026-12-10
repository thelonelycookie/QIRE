"""TR17 (Phase 2, Cluster 2): Rückwärts-Matmul per Born-Ziehen beim Training, MLP 784-256-256-10 auf MNIST und Fashion-MNIST. Erkundung, kein Befund.
Vorwärtslauf exakt. Im Rückwärtslauf werden gx = G W (innere Dimension = Ausgabekanäle) und gW = G^T X (innere Dimension = Batch, also Beispielwahl) nur über
s = f*n Terme gerechnet (Werkbank approx_matmul, 1/(s p)-Gewichte). Gezogen wird für Schicht 1 und 2; die Ausgabeschicht (256x10) bleibt exakt.
Arme: born | optimal (DKM) | uniform | topk (Werkbank, p~|G_j|^2 verzerrt) | topk_opt (größte ||G_j||*||W_j||, verzerrt, stärkste Ziehkontrolle), je ohne/mit Hadamard-Rotation.
Kontrollen bei GLEICHEN Trainings-Mult.: dicht_wenig (volles Netz, entsprechend weniger Schritte) und dicht_klein (Breite H' angepasst, gleiche Schrittzahl).
Training-Mult. je Beispiel: dicht = Vorwärts + gx (Schicht 2,3) + gW (alle); gezogen: Vorwärts + f*(gx2 + gW1 + gW2) + Normen + Rotation + Schicht 3 exakt.
Lernrate: Gitter (1e-3, 3e-3, 1e-2) je Arm (Val), Randwarnung gespeichert. 3 Epochen, Batch 128, Adam, Kosinus.
Aufruf: python3 erkundung/phase2/TR17.py --seed 950 [--schnell]"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gemeinsam2 as G  # noqa: E402

KID = "TR17"
LRS = (1e-3, 3e-3, 1e-2)
BATCH = 128


def approx(A, B, s, verf, rot, seed):
    """Näherung von A@B über s von n inneren Termen (Werkbank; topk_opt zusätzlich: größte ||A_j||*||B_j||)."""
    s = max(1, min(int(s), A.shape[1]))
    if verf == "topk_opt":
        if rot:
            A, B = G.bs.rotieren_paar(A, B, "hadamard", seed)
        sc = A.norm(dim=0) * B.norm(dim=1)
        idx = sc.topk(min(s, len(sc))).indices
        return A[:, idx] @ B[idx]
    return G.bs.approx_matmul(A, B, s, verf, "hadamard" if rot else None, seed)


class RueckLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, b, f, verf, rot, seed, braucht_gx):
        ctx.save_for_backward(x, W)
        ctx.cfg = (f, verf, rot, seed, braucht_gx)
        return x @ W.T + b

    @staticmethod
    def backward(ctx, g):
        x, W = ctx.saved_tensors
        f, verf, rot, seed, braucht_gx = ctx.cfg
        gb = g.sum(0)
        gW = approx(g.T, x, f * g.shape[0], verf, rot, seed).contiguous()          # (out,B)@(B,in), innere Dim = Batch
        gx = approx(g, W, f * W.shape[0], verf, rot, seed + 1) if braucht_gx else None   # (B,out)@(out,in), innere Dim = out
        return gx, gW, gb, None, None, None, None, None


class Netz(nn.Module):
    def __init__(self, H, f=None, verf=None, rot=False, seed=0):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(784, H), nn.Linear(H, H), nn.Linear(H, 10)
        self.f, self.verf, self.rot, self.seed, self.t = f, verf, rot, seed, 0

    def forward(self, x):
        if self.f is None or not self.training:
            return self.l3(F.relu(self.l2(F.relu(self.l1(x)))))
        self.t += 1
        s = self.seed * 1000 + self.t * 7
        h = F.relu(RueckLinear.apply(x, self.l1.weight, self.l1.bias, self.f, self.verf, self.rot, s, False))
        h = F.relu(RueckLinear.apply(h, self.l2.weight, self.l2.bias, self.f, self.verf, self.rot, s + 3, True))
        return self.l3(h)


def kosten(H, f=None, verf=None, rot=False):
    """Mult. je Beispiel (Training). Gezogen: Normen n je gezogenem Matmul (born: Quadrate; optimal/topk_opt: auch Gewichtsnormen), Rotation: Vorzeichen+Additionen."""
    w1, w2, w3 = 784 * H, H * H, H * 10
    fwd = w1 + w2 + w3
    if f is None:
        return dict(mult=fwd + w1 + w2 + w3 + w2 + w3, add=0, fwd=fwd)
    kern = f * (w1 + w2 + w2)
    norm = 0
    if verf in ("born", "topk", "optimal", "topk_opt"):
        norm = (H + 1) * 2 + (H + 784 + 1) * 1   # grobe Obergrenze je Beispiel (Spaltennormen G: out, Zeilen X: in, W: in*out/B vernachlässigt)
    rot_add = rot_mult = 0
    if rot:
        rot_mult = 784 + H + 256
        rot_add = 1024 * 10 + 256 * 8 + 128 * 7
    return dict(mult=fwd + kern + w3 + w3 + norm + rot_mult, add=rot_add, fwd=fwd)


def H_fuer_kosten(ziel):
    lo, hi = 4, 256
    while lo < hi:
        mid = (lo + hi) // 2
        if kosten(mid)["mult"] < ziel:
            lo = mid + 1
        else:
            hi = mid
    return lo


def evaluiere(m, x, y):
    m.eval()
    with torch.no_grad():
        return float(np.mean([G.genauigkeit(m(x[i:i + 2500]), y[i:i + 2500]) for i in range(0, len(x), 2500)]))


def trainiere(dat, lr, seed, ep, H, f=None, verf=None, rot=False):
    xtr, ytr, xva, yva = dat
    torch.manual_seed(seed)
    m = Netz(H, f, verf, rot, seed)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(xtr)
    T = max(1, int(ep * (n // BATCH)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T)
    g = torch.Generator().manual_seed(seed + 5)
    m.train()
    t = 0
    while t < T:
        perm = torch.randperm(n, generator=g)
        for i in range(n // BATCH):
            if t >= T:
                break
            b = perm[i * BATCH:(i + 1) * BATCH]
            l = F.cross_entropy(m(xtr[b]), ytr[b])
            if not torch.isfinite(l):
                return m, 0.0, T
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sched.step()
            t += 1
    return m, evaluiere(m, xva, yva), T


def lr_wahl(dat, seed, ep, H, **kw):
    res, best = {}, None
    for lr in LRS:
        m, v, T = trainiere(dat, lr, seed, ep, H, **kw)
        res[str(lr)] = v
        if best is None or v > best[1]:
            best = (m, v, lr, T)
    return best[0], best[1], best[2], res, best[2] in (min(LRS), max(LRS)), best[3]


def main(seed, schnell=False):
    G.threads()
    ep = 0.4 if schnell else 3
    H = 256
    teil = G.lade_teil(KID, seed, schnell)
    out = {"kid": KID, "seed": seed, "schnell": schnell, "beschreibung": __doc__}
    for dname in ("mnist", "fashion_mnist"):
        xtr, ytr, xva, yva, xte, yte = G.bilder(dname, seed, schnell)
        dat = (xtr, ytr, xva, yva)

        def lauf(name, ep_, Hh, **kw):
            def f():
                m, v, lr, tun, rw, T = lr_wahl(dat, seed, ep_, Hh, **kw)
                k = kosten(Hh, kw.get("f"), kw.get("verf"), kw.get("rot", False))
                return dict(val=v, test=evaluiere(m, xte, yte), lr=lr, tuning=tun, randwarnung=bool(rw), schritte=T, H=Hh,
                            param=sum(p.numel() for p in m.parameters()), mult_je_beispiel=k["mult"], add_je_beispiel=k["add"],
                            mult_gesamt_training=k["mult"] * T * BATCH)
            return G.zelle(KID, seed, schnell, teil, f"{dname}/{name}", f)
        voll = lauf("dicht_voll", ep, H)
        for fr in (0.25, 0.5):
            # stärkste Kontrollen zuerst
            ziel = kosten(H, fr, "born")["mult"] / kosten(H)["mult"]
            lauf(f"f{fr}_dicht_wenig", ep * ziel, H)
            lauf(f"f{fr}_dicht_klein", ep, H_fuer_kosten(kosten(H)["mult"] * ziel))
            arme = [("topk_opt", False), ("uniform", False), ("born", False), ("optimal", False), ("born", True), ("optimal", True), ("uniform", True), ("topk_opt", True)]
            if fr == 0.5:
                arme = [("topk_opt", False), ("born", False), ("optimal", False), ("born", True)]
            for v, r in arme:
                lauf(f"f{fr}_{v}{'_rot' if r else ''}", ep, H, f=fr, verf=v, rot=r)
    z = teil
    haupt = {"einheit": "Genauigkeit (Test)", "kleiner_besser": False, "schwelle": 0.005}
    for dname in ("mnist", "fashion_mnist"):
        for fr in (0.25, 0.5):
            ar = {k.split("/", 1)[1]: v for k, v in z.items() if k.startswith(dname + "/f%s_" % fr)}
            ide = {k: v for k, v in ar.items() if ("born" in k or "optimal" in k)}
            kon = {k: v["test"] for k, v in ar.items() if not ("born" in k or "optimal" in k)}
            bi, bk = max(ide, key=lambda k: ide[k]["val"]), max(kon, key=kon.get)
            haupt[f"{dname}_f{fr}"] = dict(idee=bi, idee_test=ide[bi]["test"], kontrollen=kon, staerkste_kontrolle=bk, differenz_A_minus_B=ide[bi]["test"] - kon[bk],
                                           dicht_voll=z[f"{dname}/dicht_voll"]["test"])
    out["zellen"], out["haupt"] = z, haupt
    G.speichere(KID, seed, schnell, out)
    return out


if __name__ == "__main__":
    G.cli(KID, main)
