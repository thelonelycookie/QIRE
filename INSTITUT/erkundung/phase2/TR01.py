"""TR01 (Phase 2, Cluster 2): Gradientenkompression Hadamard + Born-Ziehen, MLP 784-64-10 (N=50.890 Parameter) auf MNIST und Fashion-MNIST. Erkundung, kein Befund.
Je Schritt wird der volle Gradient (Batch 128) flach gelegt und komprimiert (Werkbank `gradienten_komprimieren`: Zufallsvorzeichen + Hadamard auf 2^16, k Ziehungen mit p ~ Eintrag^2, Gewicht 1/(k p)),
der Empfänger entpackt (unverzerrt) und macht einen SGD-Schritt (Momentum 0,9). Eingesparte Größe = übertragene Bytes je Schritt: (2 B Wert + 3 B Index) je Eintrag + 8 B Seed.
Arme (stärkste Kontrolle zuerst), Rate r = k/N in {2 %, 10 %}:
  topk_ef      Top-k mit Fehlerrückführung (Stich 2018/Lin 2018; stärkste Kontrolle)
  qsgd1        QSGD ternär (Alistarh 2017), unverzerrt, Bytes = min(dünn, dicht 1,58 Bit) + 4 B Norm (nur bei einer Rate-gleichen Bytes-Einordnung)
  uniform      k gleichverteilt gezogen, Gewicht N/k (unverzerrt, ohne Rotation)
  uniform_rot  wie uniform nach Rotation
  born         p ~ g_i^2 ohne Rotation
  born_rot     Hadamard + Born (die Idee)
  dicht        unkomprimiert (Obergrenze; Bytes 2 B * N)
Lernrate: Gitter (0,02, 0,06, 0,2) je Arm auf Val, Randwarnung gespeichert. 800 Schritte.
Metrik: Test-Genauigkeit gegen insgesamt übertragene Bytes.
Aufruf: python3 erkundung/phase2/TR01.py --seed 950 [--schnell]"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gemeinsam2 as G  # noqa: E402

KID = "TR01"
LRS = (0.02, 0.06, 0.2)
HID = 64
BATCH = 128


def vorwaerts(P, x):
    W1, b1, W2, b2 = P
    return F.relu(x @ W1 + b1) @ W2 + b2


def komprimiere(arm, g, k, e, seed):
    """-> (entpackter Gradient, Bytes, neuer Fehlerspeicher)"""
    N = g.numel()
    if arm == "dicht":
        return g, 2 * N, e
    if arm == "topk_ef":
        v = g + e
        idx = v.abs().topk(k).indices
        d = torch.zeros_like(v)
        d[idx] = v[idx]
        return d, k * 5 + 8, v - d
    if arm == "qsgd1":
        nrm = g.norm()
        xi = (torch.rand(g.shape, generator=torch.Generator().manual_seed(seed)) < g.abs() / nrm).float()
        d = nrm * torch.sign(g) * xi
        nnz = int(xi.sum())
        return d, int(min(nnz * 3 + nnz / 8, N * 1.585 / 8)) + 4, e
    verf = "uniform" if arm.startswith("uniform") else "born"
    rot = "hadamard" if arm.endswith("_rot") else None
    c = G.bs.gradienten_komprimieren(g, k, rot, verf, seed)
    return c.entpacken(), c.bytes(2, 3), e


def lauf(arm, dat, lr, seed, T, k):
    xtr, ytr, xva, yva = dat
    torch.manual_seed(seed)
    P = [(torch.randn(784, HID) * (2 / 784) ** 0.5).requires_grad_(), torch.zeros(HID, requires_grad=True),
         (torch.randn(HID, 10) * (2 / HID) ** 0.5).requires_grad_(), torch.zeros(10, requires_grad=True)]
    N = sum(p.numel() for p in P)
    mom = torch.zeros(N)
    e = torch.zeros(N)
    g_ = torch.Generator().manual_seed(seed + 5)
    n = len(xtr)
    byt = 0
    for t in range(T):
        b = torch.randint(0, n, (BATCH,), generator=g_)
        l = F.cross_entropy(vorwaerts(P, xtr[b]), ytr[b])
        gr = torch.autograd.grad(l, P)
        g = torch.cat([x.flatten() for x in gr])
        d, nb, e = komprimiere(arm, g, k, e, seed * 100003 + t)
        byt += nb
        mom = 0.9 * mom + d
        if not torch.isfinite(mom).all():
            return None
        with torch.no_grad():
            step = lr * mom
            o = 0
            for p in P:
                p -= step[o:o + p.numel()].reshape(p.shape)
                o += p.numel()
    return P, byt, N


def acc(P, x, y):
    with torch.no_grad():
        return G.genauigkeit(vorwaerts(P, x), y)


def main(seed, schnell=False):
    G.threads()
    T = 60 if schnell else 800
    teil = G.lade_teil(KID, seed, schnell)
    out = {"kid": KID, "seed": seed, "schnell": schnell, "beschreibung": __doc__}
    N = 784 * HID + HID + HID * 10 + 10
    for dname in ("mnist", "fashion_mnist"):
        xtr, ytr, xva, yva, xte, yte = G.bilder(dname, seed, schnell)
        dat = (xtr, ytr, xva, yva)
        arme = [("dicht", None), ("qsgd1", None)] + [(a, r) for r in (0.1, 0.02) for a in ("topk_ef", "uniform", "uniform_rot", "born", "born_rot")]
        for arm, rate in arme:
            nm = f"{dname}/{arm}" + (f"_r{rate}" if rate else "")
            def f(arm=arm, rate=rate):
                k = int(rate * N) if rate else 0
                tun, best = {}, None
                for lr in LRS:
                    r = lauf(arm, dat, lr, seed, T, k)
                    v = acc(r[0], xva, yva) if r else 0.0
                    tun[str(lr)] = v
                    if r and (best is None or v > best[0]):
                        best = (v, lr, r)
                v, lr, (P, byt, _) = best
                return dict(val=v, test=acc(P, xte, yte), lr=lr, tuning=tun, randwarnung=lr in (min(LRS), max(LRS)), bytes_gesamt=int(byt),
                            bytes_je_schritt=byt / T, k=k, rate=rate or 1.0, N=N)
            G.zelle(KID, seed, schnell, teil, nm, f)
    haupt = {"einheit": "Genauigkeit (Test) bei gleicher Rate/Bytes", "kleiner_besser": False, "schwelle": 0.005}
    for dname in ("mnist", "fashion_mnist"):
        ar = {k.split("/", 1)[1]: v for k, v in teil.items() if k.startswith(dname + "/")}
        for r in (0.1, 0.02):
            ide = [a for a in (f"born_rot_r{r}",)]
            kon = {a: ar[a]["test"] for a in (f"topk_ef_r{r}", f"uniform_r{r}", f"uniform_rot_r{r}", f"born_r{r}")}
            kon["qsgd1(Bytes %d)" % ar["qsgd1"]["bytes_je_schritt"]] = ar["qsgd1"]["test"]
            bk = max(kon, key=kon.get)
            haupt[f"{dname}_r{r}"] = dict(idee=ide[0], idee_test=ar[ide[0]]["test"], kontrollen=kon, staerkste_kontrolle=bk, differenz_A_minus_B=ar[ide[0]]["test"] - kon[bk],
                                          dicht=ar["dicht"]["test"], bytes_je_schritt_idee=ar[ide[0]]["bytes_je_schritt"], bytes_je_schritt_dicht=ar["dicht"]["bytes_je_schritt"])
    out["zellen"], out["haupt"] = teil, haupt
    G.speichere(KID, seed, schnell, out)
    return out


if __name__ == "__main__":
    G.cli(KID, main)
