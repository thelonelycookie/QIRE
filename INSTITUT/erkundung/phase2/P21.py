"""P21 (Phase-2-Rauchtest, Erkundung, kein Befund): Schumacher-Bitbudget fuer Aktivierungen = reverse water-filling in PCA-Basis (Rate-Distortion).
Byte-LM d=128, 4 Lagen (normal trainiert, T=4000), Gewichte fp32, die EINGABE-Aktivierung jeder nn.Linear (qkv/proj/a/b je Lage, Breiten 128 und 512) wird auf im Mittel b Bit je Wert
quantisiert (b = 2, 3, 4), STATISCHE Skalen aus 4096 Eichtokens (Eichdaten sind Teil des Verfahrens, in allen Armen gleich). Quantisierer: Gauss-optimales gleichmaessiges Gitter
(Max 1960) je Richtung/Kanal, Skala = Standardabweichung der Richtung, Klemmung an den Gitterenden; 0 Bit = Richtung wird durch ihren Eichmittelwert ersetzt.
Arme (alle mit mittlerem b Bit, ganzzahlige Bits 0..8 je Richtung):
  roh_gleich        Rohbasis, b Bit je Kanal                                                          (Basis, ohne Wissen)
  had_gleich        Hadamard + Zufallsvorzeichen, b Bit je Kanal                                     (Rotations-Kontrolle)
  hess_mp           Rohbasis, Bits je Kanal nach Hesse-Empfindlichkeit s_j = E[x_j^2]*||W[:,j]||^2 (gieriges Wasserfuellen)  <- STAERKSTE Kontrolle (Mixed Precision nach Hesse)
  pca_gleich        PCA-Basis (Eichdaten), b Bit je Richtung
  pca_wf            PCA-Basis, Bits je Richtung nach reverse water-filling auf den Eigenwerten lambda_k                          <- Idee (Schumacher)
  pca_hess          PCA-Basis, Bits nach Hesse-Empfindlichkeit der Richtung (v_k^T-gedrehtes W)                                 (Kontrolle: Hesse in der PCA-Basis)
Kosten: Zusatz-MACs je Token und Linear: PCA = n^2 (dicht!), Hadamard = n*log2 n Additionen, roh = 0; Basis-Bytes (PCA fp16 n^2, Bitkarte n*4 Bit) ausgewiesen.
Mass: Val-bpc; Differenz A - B, positiv = A besser.   Aufruf: python3 erkundung/phase2/P21.py --seed 950 [--schnell]"""
import sys, math, copy, heapq
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F, rq, nn

# Max (1960): optimale Schrittweite des gleichmaessigen Quantisierers fuer N(0,1), 2^b Stufen
DELTA = {1: 1.596, 2: 0.9957, 3: 0.5860, 4: 0.3352, 5: 0.1881, 6: 0.1041, 7: 0.0569, 8: 0.0308}
MAXB = 8


def alloc(gewicht, bmittel, n, maxb=MAXB):
    """Gieriges Wasserfuellen: minimiert sum gewicht_j * 2^(-2 b_j) unter sum b_j = n * bmittel, b_j in 0..maxb (ganzzahlig)."""
    b = np.zeros(n, dtype=int)
    g = np.asarray(gewicht, np.float64).clip(1e-30)
    h = [(-(g[j] * (1 - 0.25)), j) for j in range(n)]       # Gewinn der ersten Bit: g*(2^0 - 2^-2)
    heapq.heapify(h)
    total = int(round(n * bmittel))
    for _ in range(total):
        if not h:
            break
        _, j = heapq.heappop(h)
        b[j] += 1
        if b[j] < maxb:
            gain = g[j] * (4.0 ** (-b[j]) - 4.0 ** (-(b[j] + 1)))
            heapq.heappush(h, (-gain, j))
    return b


def quant_dir(y, sigma, mu, bits):
    """y (N, n) pro Richtung gleichmaessig quantisieren: Schritt DELTA[b]*sigma, 2^b Stufen um mu; b = 0 -> mu."""
    mu = mu.reshape(-1)
    out = mu[None].expand_as(y).clone()
    for b in np.unique(bits.numpy()):
        b = int(b)
        if b == 0:
            continue
        m = (bits == b)
        s = sigma[m] * DELTA[b]
        z = (y[:, m] - mu[m]) / s
        L = 2 ** b
        q = torch.clamp(torch.floor(z) + 0.5, -L / 2 + 0.5, L / 2 - 0.5)
        out[:, m] = q * s + mu[m]
    return out


class QAkt(nn.Module):
    def __init__(self, lin, X, art, bmittel, seed):
        super().__init__()
        self.lin = lin
        n = lin.in_features
        W = lin.weight.data.float()
        self.art = art
        Xc = X.float()
        mu = Xc.mean(0)
        self.c = torch.zeros(1, n)
        if art.startswith("pca"):
            C = torch.cov(Xc.T.double())
            ev, V = torch.linalg.eigh(C)
            V = V[:, ev.argsort(descending=True)].float()
            ev = ev.sort(descending=True).values.float().clamp_min(1e-12)
            self.V = V
            self.c = mu[None].clone()
            Y = (Xc - mu) @ V
            self.mu = torch.zeros(1, n)
            self.sigma = Y.std(0).clamp_min(1e-6)
            Wd = W @ V                                    # Ausgangsfehler-Gewicht je Richtung
            lam = Y.pow(2).mean(0)
            hess = lam * Wd.pow(2).sum(0)
            self.extra_macs = n * n
        elif art.startswith("had"):
            dr = rq.Drehung(n, "hadamard", seed)
            self.V = dr.matrix().float().T
            Y = Xc @ self.V
            self.mu = Y.mean(0, keepdim=True)
            self.sigma = Y.std(0).clamp_min(1e-6)
            lam = Y.var(0)
            hess = lam * (W @ self.V).pow(2).sum(0)
            self.extra_macs = int(n * math.log2(n))
        else:
            self.V = None
            Y = Xc
            self.mu = mu[None]
            self.sigma = Xc.std(0).clamp_min(1e-6)
            lam = Xc.var(0)
            hess = Xc.pow(2).mean(0) * W.pow(2).sum(0)
            self.extra_macs = 0
        if art.endswith("gleich"):
            bits = np.full(n, int(round(bmittel)))
        elif art.endswith("wf"):
            bits = alloc(lam.numpy(), bmittel, n)
        elif art.endswith("hess") or art == "hess_mp":
            bits = alloc(hess.numpy(), bmittel, n)
        else:
            raise ValueError(art)
        self.bits = torch.tensor(bits)
        self.bits_mittel = float(self.bits.float().mean())

    def forward(self, x):
        sh = x.shape
        y = x.reshape(-1, sh[-1])
        if self.V is not None:
            y = (y - self.c) @ self.V
        y = quant_dir(y, self.sigma, self.mu, self.bits)
        if self.V is not None:
            y = y @ self.V.T + self.c
        return self.lin(y.reshape(sh))


def baue(netz, kalib, art, b, seed):
    nq = copy.deepcopy(netz)
    ex, bm = 0, []
    for k, (name, m) in enumerate(P.lm_linears(nq)):
        q = QAkt(m, kalib[name], art, b, seed * 131 + k)
        ex += q.extra_macs
        bm.append(q.bits_mittel)
        parent = nq
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], q)
    return nq, ex, float(np.mean(bm))


def main(seed, schnell=False):
    T = 60 if schnell else P.T_LM
    netz = P.lm_fp(seed, T, schnell)
    kalib = P.lm_kalib(netz, seed, 32, schnell)
    out = dict(T=T, fp32=P.val_bpc(netz, schnell), arme={})
    arme = ("roh_gleich", "had_gleich", "hess_mp", "pca_gleich", "pca_wf", "pca_hess")
    for b in (2, 3, 4):
        for a in arme:
            t = P.time.time()
            nq, ex, bm = baue(netz, kalib, a, b, seed)
            out["arme"][f"{a}@{b}"] = dict(bpc=P.val_bpc(nq, schnell), bits_mittel=bm, zusatz_macs_je_token=ex, sek=round(P.time.time() - t, 1))
    return out


def haupt_fn(r):
    a = r["arme"]
    je = {}
    for b in (2, 3, 4):
        k = {c: a[f"{c}@{b}"]["bpc"] for c in ("roh_gleich", "had_gleich", "hess_mp", "pca_gleich", "pca_hess")}
        n = min(k, key=k.get)
        je[b] = dict(pca_wf=a[f"pca_wf@{b}"]["bpc"], kontrolle=k[n], kontrolle_name=n, alle={c: a[f"{c}@{b}"]["bpc"] for c in ("roh_gleich", "had_gleich", "hess_mp", "pca_gleich", "pca_wf", "pca_hess")})
    b = 3
    return P.haupt("PCA-Wasserfuellen der Aktivierungs-Bits (3 Bit im Mittel)", ["roh gleich", "Hadamard gleich", "Hesse-Mixed-Precision", "PCA gleich", "PCA + Hesse"], "bpc", True, 0.02,
                   je[b]["pca_wf"], je[b]["kontrolle"], je[b]["kontrolle_name"], fp32=r["fp32"], je_bits=je,
                   zusatz_macs_je_token_pca={a2: a[f"pca_wf@3"]["zusatz_macs_je_token"] for a2 in ("pca_wf",)})


if __name__ == "__main__":
    P.lauf("P21", main, haupt_fn)
