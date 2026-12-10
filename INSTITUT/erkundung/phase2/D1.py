"""D1 (Phase-2-Rauchtest, Erkundung, kein Befund): Unitaere Integer-Netze -- Schichten nur aus Drehungen (Givens-Schmetterling) und MaxMin (norm-erhaltend);
der Zahlenbereich der Aktivierungen ist durch die erhaltene Norm vorab bekannt, daher Aktivierungs-Quantisierung ohne Kalibrierdaten.
Modell UNI: Eingang 784 -> 1024 (Nullen), 3 Schichten [Vorzeichen S, Schmetterling aus 10 Stufen je 512 Givens-Drehungen (trainierte Winkel), MaxMin (Paare sortieren)], Kopf Linear 1024->10.
  Parameter: 3*(1024 + 10*512) Winkel/Vorzeichen + Kopf; Winkel nach dem Training auf 2^k Pythagoras-Winkel (siehe D10) bzw. Gleichgitter gerundet (nicht hier: D10).
Aktivierungsregel von UNI: jede Schicht-Eingabe wird auf `a` Bit (4/8) quantisiert mit Skala aus der erhaltenen Norm des Eingabebilds, s = r*||x0||/sqrt(n)/(2^(a-1)-0,5) (r = 4 fest, KEINE Eichdaten).
Kontrollen (gleiche Bytes ~ UNI mit 4-Bit-Gewichten; Aktivierung ebenfalls a Bit):
  dicht_kalib   dichtes MLP 784-h-h-10 (ReLU), Gewichte 4 Bit (Zeilenskala, MSE), Aktivierungen a Bit statisch, Skala = 99,9-%-Perzentil auf 5000 Eichbildern (normales Netz MIT Kalibrierung)
  dicht_dyn     dasselbe, Skala dynamisch je Bild (absmax, ohne Eichdaten)                       (stark: auch ohne Kalibrierung)
  dicht_fp      dasselbe fp32 (Obergrenze der Breite h)
  uni_fp        UNI ohne Quantisierung
Breite h so, dass Gewichts-Bytes (4 Bit + Zeilenskala) <= Bytes(UNI) mit 4-Bit-Winkeln. Datensaetze: MNIST und Fashion-MNIST. Epochen 10 (schnell 2).
Zaehlung: Parameter, Gewichts-Bytes, Matmul-FLOPs (UNI: 0 dichte Matmuls, Givens = 4 Mult. + 2 Add. je Paar, 5120 Paare je Schicht), MACs dicht.
Mass: Val-Acc (pp); Differenz A - B, positiv = A besser.   Aufruf: python3 erkundung/phase2/D1.py --seed 950 [--schnell]"""
import sys, math, copy
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F, rq, nn

N = 1024
STUFEN = 10
LAGEN = 3


class Schmetterling(nn.Module):
    """Orthogonales Q = Produkt aus 10 Stufen; Stufe s dreht Paare (i, i xor 2^s) mit eigenem Winkel (Givens). Dazu Vorzeichen ±1 (fest)."""

    def __init__(self, seed, n=N, winkel=None):
        super().__init__()
        self.n = n
        g = torch.Generator().manual_seed(seed)
        self.theta = nn.Parameter(torch.rand(STUFEN, n // 2, generator=g) * 2 * math.pi) if winkel is None else nn.Parameter(winkel.clone())
        self.register_buffer("vz", (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float())
        i = torch.arange(n)
        self.stufen_idx = []
        for s in range(STUFEN):
            h = 1 << s
            lo = i[(i & h) == 0]
            self.stufen_idx.append((lo, lo | h))
        self.cs = None            # optional feste (cos, sin) statt theta (D10)

    def forward(self, x):
        x = x * self.vz
        for s, (lo, hi) in enumerate(self.stufen_idx):
            if self.cs is None:
                c, sn = torch.cos(self.theta[s]), torch.sin(self.theta[s])
            else:
                c, sn = self.cs[0][s], self.cs[1][s]
            a, b = x[..., lo], x[..., hi]
            y = torch.empty_like(x)
            y[..., lo] = c * a - sn * b
            y[..., hi] = sn * a + c * b
            x = y
        return x


def maxmin(x):
    a, b = x[..., 0::2], x[..., 1::2]
    mx, mn = torch.maximum(a, b), torch.minimum(a, b)
    return torch.stack([mx, mn], -1).reshape(x.shape)


class UNI(nn.Module):
    def __init__(self, seed, a_bits=None, r=4.0):
        super().__init__()
        self.q = nn.ModuleList([Schmetterling(seed * 31 + k) for k in range(LAGEN)])
        self.kopf = nn.Linear(N, 10)
        self.a_bits, self.r = a_bits, r

    def aq(self, x, norm):
        if not self.a_bits:
            return x
        L = 2 ** self.a_bits
        s = (self.r * norm / math.sqrt(N) / (L / 2 - 0.5)).clamp_min(1e-8)
        j = torch.clamp(torch.floor(x / s) + 0.5, -(L / 2 - 0.5), L / 2 - 0.5)
        return x + (j * s - x).detach()

    def forward(self, x):
        x = F.pad(x, (0, N - x.shape[1]))
        nrm = x.norm(dim=1, keepdim=True)
        for q in self.q:
            x = self.aq(x, nrm)
            x = maxmin(q(x))
        x = self.aq(x, nrm)
        return self.kopf(x)


class DichtQ(nn.Module):
    """Dichtes MLP mit fake-quantisierten Aktivierungen (statisch aus Eichdaten oder dynamisch je Bild)."""

    def __init__(self, netz, a_bits, modus, eich=None):
        super().__init__()
        self.netz, self.a_bits, self.modus = netz, a_bits, modus
        self.lins = [m for m in netz.modules() if isinstance(m, nn.Linear)]
        self.skalen = None
        if modus == "kalib":
            self.skalen = []
            h = eich
            with torch.no_grad():
                for k, l in enumerate(self.lins):
                    self.skalen.append(float(torch.quantile(h.abs().reshape(-1)[:2_000_000], 0.999)))
                    h = l(h)
                    if k < len(self.lins) - 1:
                        h = F.relu(h)

    def q(self, x, k):
        L = 2 ** self.a_bits
        am = x.abs().amax(1, keepdim=True).clamp_min(1e-8) if self.modus == "dyn" else torch.full((1, 1), self.skalen[k])
        s = am / (L / 2 - 0.5)
        return torch.clamp(torch.floor(x / s) + 0.5, -(L / 2 - 0.5), L / 2 - 0.5) * s

    def forward(self, x):
        h = x
        for k, l in enumerate(self.lins):
            h = l(self.q(h, k))
            if k < len(self.lins) - 1:
                h = F.relu(h)
        return h


def trainiere(netz, X, Y, seed, ep, lr, bs=128):
    import _basis as B
    return B.mlp_trainiere(netz, None, seed, ep, lr=lr, daten=(X, Y), bs=bs)


def quant_gewichte(netz, bits):
    n = copy.deepcopy(netz)
    with torch.no_grad():
        for m in n.modules():
            if isinstance(m, nn.Linear):
                m.weight.data = kb.quant_rows(m.weight.data, bits)
    return n


def bytes_uni(w_bits=4):
    wink = LAGEN * STUFEN * (N // 2) * w_bits / 8
    vz = LAGEN * N / 8
    kopf = 10 * N * w_bits / 8 + 10 * 2 + 10 * 2
    return float(wink + vz + kopf)


def bytes_dicht(h, bits=4, tiefe=2):
    dims = [784] + [h] * tiefe + [10]
    return float(sum(o * i * bits / 8 + 4 * o for i, o in zip(dims[:-1], dims[1:])))


def breite_fuer(ziel):
    h = 8
    while bytes_dicht(h + 1) <= ziel:
        h += 1
    return h


def acc(netz, X, Y):
    netz.eval()
    with torch.no_grad():
        return float((netz(X).argmax(1) == Y).float().mean())



def hole_uni(ds, seed, schnell):
    """UNI trainiert (Lernrate aus Gitter, Randwarnung), mit Cache. Rueckgabe (netz, lr, tabelle, randwarnung)."""
    pf = P.CACHE / f"uni_{ds}_s{seed}{'_k' if schnell else ''}.pt"
    P.CACHE.mkdir(parents=True, exist_ok=True)
    xtr, ytr, xva, yva = kb.bild_daten(ds, schnell)[:4]
    ep = 2 if schnell else 10
    gitter = (3e-3, 1e-2, 3e-2)
    if pf.exists():
        z = torch.load(pf)
        u = UNI(seed)
        u.load_state_dict(z["sd"])
        return u, z["lr"], z["tab"], z["rand"]
    tab = {}
    for lr in gitter:
        torch.manual_seed(seed)
        n = UNI(seed)
        trainiere(n, xtr, ytr, seed, max(1, ep // 3), lr)
        tab[lr] = acc(n, xva, yva)
    lr = max(tab, key=tab.get)
    torch.manual_seed(seed)
    u = UNI(seed)
    trainiere(u, xtr, ytr, seed, ep, lr)
    torch.save(dict(sd=u.state_dict(), lr=lr, tab=tab, rand=lr in (gitter[0], gitter[-1])), pf)
    return u, lr, tab, lr in (gitter[0], gitter[-1])


def eine_ds(ds, seed, schnell):
    xtr, ytr, xva, yva = kb.bild_daten(ds, schnell)[:4]
    ep = 2 if schnell else 10
    out = dict(ep=ep)
    ziel = bytes_uni(4)
    h = breite_fuer(ziel)
    out["bytes_uni_4bit"] = ziel
    out["breite_dicht"] = h
    torch.manual_seed(seed)
    d = kb.baue_bild([h, h])
    # Lernraten je Arm: kleines Gitter (Randwarnung)
    def waehle(bauer, gitter, kurz):
        best = {}
        for lr in gitter:
            torch.manual_seed(seed)
            n = bauer()
            trainiere(n, xtr, ytr, seed, kurz, lr)
            best[lr] = acc(n, xva, yva)
        lr = max(best, key=best.get)
        return lr, best, (lr in (gitter[0], gitter[-1]))
    lr_d, tab_d, rand_d = waehle(lambda: kb.baue_bild([h, h]), (3e-4, 1e-3, 3e-3), max(1, ep // 3))
    u, lr_u, tab_u, rand_u = hole_uni(ds, seed, schnell)
    out["lr"] = dict(dicht=lr_d, uni=lr_u, rand_dicht=rand_d, rand_uni=rand_u, tab_dicht=tab_d, tab_uni=tab_u)
    torch.manual_seed(seed)
    d = kb.baue_bild([h, h])
    trainiere(d, xtr, ytr, seed, ep, lr_d)
    out["dicht_fp"] = acc(d, xva, yva)
    out["uni_fp"] = acc(u, xva, yva)
    out["param"] = dict(dicht=sum(p.numel() for p in d.parameters()), uni=sum(p.numel() for p in u.parameters()))
    out["macs_dicht"] = 784 * h + h * h + 10 * h
    out["givens_paare"] = LAGEN * STUFEN * N // 2
    eich = xtr[:5000]
    # uni: Gewichte (Kopf) 4 Bit; Winkel fp32 (Winkel-Grid: D10)
    uq = quant_gewichte(u, 4)
    for a in (8, 4):
        uq.a_bits = a
        out[f"uni_w4_a{a}_norm"] = acc(uq, xva, yva)
        uq.a_bits = None
        dq = quant_gewichte(d, 4)
        out[f"dicht_w4_a{a}_kalib"] = acc(DichtQ(dq, a, "kalib", eich), xva, yva)
        out[f"dicht_w4_a{a}_dyn"] = acc(DichtQ(dq, a, "dyn"), xva, yva)
    uq.a_bits = None
    out["uni_w4_afp"] = acc(uq, xva, yva)
    out["dicht_w4_afp"] = acc(quant_gewichte(d, 4), xva, yva)
    return out


def main(seed, schnell=False):
    out = {}
    for ds in ("mnist", "fashion"):
        out[ds] = eine_ds(ds, seed, schnell)
        print(ds, {k: v for k, v in out[ds].items() if "acc" in k or "uni" in k and isinstance(v, float)}, flush=True)
    return out


def haupt_fn(r):
    # Hauptzahl: Mittel ueber beide Datensaetze, a = 4: UNI (norm, ohne Eichdaten) gegen beste dichte Kontrolle (kalib oder dyn)
    w = {}
    for ds in ("mnist", "fashion"):
        d = r[ds]
        idee = d["uni_w4_a4_norm"]
        k = {"dicht_kalib": d["dicht_w4_a4_kalib"], "dicht_dyn": d["dicht_w4_a4_dyn"]}
        n = max(k, key=k.get)
        w[ds] = (idee, k[n], n)
    idee = float(np.mean([100 * v[0] for v in w.values()]))
    kon = float(np.mean([100 * v[1] for v in w.values()]))
    return P.haupt("Unitaeres Integer-Netz UNI (W4A4 ohne Kalibrierung)", ["dichtes MLP gleiche Bytes mit Kalibrierung", "dichtes MLP dynamisch"], "Val-Acc pp (Mittel MNIST/Fashion)", False, 1.0,
                   idee, kon, "bestes dichtes W4A4", je_datensatz={ds: dict(uni=100 * v[0], dicht=100 * v[1], kontrolle=v[2], uni_fp=100 * r[ds]["uni_fp"], dicht_fp=100 * r[ds]["dicht_fp"]) for ds, v in w.items()})


if __name__ == "__main__":
    P.lauf("D1", main, haupt_fn)
