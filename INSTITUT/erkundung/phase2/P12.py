"""P12 (Phase-2-Rauchtest, Erkundung, kein Befund): Codewort-Gewichte (Stabilisator-/Hamming-Code) gegen Bitfehler im Speicher.
Modell: MLP 784-256-256-10 (MNIST und Fashion-MNIST), Gewichte 4 Bit (Zeilenskala, 16 Stufen, Binaercode), 10 Epochen. Bitfehler im Gewichtsspeicher: jedes gespeicherte Bit kippt unabhaengig mit Rate p.
Arme (alle mit demselben fp32-Training bzw. QAT; Bytes je Arm ausgewiesen):
  roh4            4-Bit-QAT-Gewichte, ungeschuetzt (1,0 x Bytes)                                       (Basis)
  robust4_p       4-Bit-QAT mit Bitfehler-Injektion im Training (RandBET-artig, Stutz et al. 2022), p_train in {1e-3, 1e-2}, je Eval-Rate bestes p_train (1,0 x Bytes)  <- STAERKSTE Kontrolle
  hamming74       roh4-Gewichte, je 4-Bit-Gewicht ein Hamming(7,4)-Codewort (korrigiert 1 Fehler je Wort) (1,75 x Bytes)       <- Idee (Stabilisatorcode klassisch)
  hamming74_rob   robust4-Gewichte zusaetzlich im Hamming-Code (1,75 x Bytes)
  wdh3            3-fach-Wiederholung mit Mehrheitsentscheid je Bit (3,0 x Bytes)                         (einfachster Code)
  roh_gross7      (Gleichbyte-Kontrolle zu Hamming) 7-Bit-Gewichte ungeschuetzt (1,75 x Bytes), QAT
Eval: p in {1e-4, 1e-3, 1e-2, 3e-2, 1e-1}, 5 Zufallsziehungen je Rate, Val-Genauigkeit (Mittel). Energie wird NICHT gemessen (nur Hardware): berichtet wird, bei welcher Bitfehlerrate
die Genauigkeit haelt und was der Code an Bytes kostet.  Differenz A - B, positiv = A besser.   Aufruf: python3 erkundung/phase2/P12.py --seed 950 [--schnell]"""
import sys, math, copy
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F, rq, nn

PS = (1e-4, 1e-3, 1e-2, 3e-2, 1e-1)

# ---- Hamming(7,4)
_G = np.array([[1, 0, 0, 0, 1, 1, 0], [0, 1, 0, 0, 1, 0, 1], [0, 0, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]])
_CW = np.array([[(np.array([(v >> k) & 1 for k in range(4)]) @ _G) % 2][0] for v in range(16)])   # (16, 7), Daten = Bit k von v
_DEC = np.zeros(128, dtype=np.int64)
for _w in range(128):
    bits = np.array([(_w >> k) & 1 for k in range(7)])
    d = (_CW != bits).sum(1)
    _DEC[_w] = int(d.argmin())
_CWI = np.array([sum(int(b) << k for k, b in enumerate(row)) for row in _CW])


class QLinB(nn.Module):
    """Linear mit QAT-4-Bit (STE), optional Bitfehler-Injektion im Training (auf den Codes)."""

    def __init__(self, lin, bits, p_train=0.0):
        super().__init__()
        self.weight, self.bias = nn.Parameter(lin.weight.data.clone()), nn.Parameter(lin.bias.data.clone())
        self.bits, self.p_train = bits, p_train
        self.L = 2 ** bits
        self.mode = "train"

    def scale(self, W):
        return (W.abs().amax(1, keepdim=True).clamp_min(1e-8) * 0.85 / (self.L / 2 - 0.5))

    def codes(self, W):
        s = self.scale(W)
        return torch.clamp(torch.floor(W / s) + self.L / 2, 0, self.L - 1).long(), s

    def deq(self, c, s):
        return (c.float() - self.L / 2 + 0.5) * s

    def forward(self, x):
        if self.mode == "fp":
            return F.linear(x, self.weight, self.bias)
        W = self.weight
        c, s = self.codes(W.detach())
        if self.training and self.p_train > 0:
            c = flip(c, self.bits, self.p_train)
        Wq = self.deq(c, s)
        Wq = W + (Wq - W).detach()
        return F.linear(x, Wq, self.bias)


def flip(c, bits, p, gen=None):
    m = (torch.rand(*c.shape, bits, generator=gen) < p).long()
    mask = sum(m[..., k] << k for k in range(bits))
    return c ^ mask


def flip_hamming(c, p, gen=None):
    """c (4-Bit-Codes) -> Hamming(7,4)-Codewort, 7 Bit kippen, dekodieren."""
    cw = torch.tensor(_CWI)[c]
    m = (torch.rand(*c.shape, 7, generator=gen) < p).long()
    mask = sum(m[..., k] << k for k in range(7))
    return torch.tensor(_DEC)[cw ^ mask]


def flip_wdh3(c, bits, p, gen=None):
    ms = []
    for _ in range(3):
        m = (torch.rand(*c.shape, bits, generator=gen) < p).long()
        ms.append(m)
    maj = (ms[0] + ms[1] + ms[2] >= 2).long()           # Mehrheit der drei gekippten Kopien; Kopie = Bit XOR m -> Mehrheit der Kopien ist Bit XOR (Mehrheit der m)
    mask = sum(maj[..., k] << k for k in range(bits))
    return c ^ mask


def bauen(h, seed, bits, p_train):
    torch.manual_seed(seed)
    base = kb.baue_bild([h, h])
    return kb.Netz([QLinB(l, bits, p_train) for l in base.ls])


def trainiere(netz, xtr, ytr, seed, ep, lr):
    import _basis as B
    B.mlp_trainiere(netz, None, seed, ep, lr=lr, daten=(xtr, ytr))


def acc_mit_fehler(netz, xva, yva, art, p, bits, gen, n_zieh=5):
    """art: 'roh' | 'hamming' | 'wdh3'. Gewichte aus Codes mit Bitfehlern rekonstruieren, Val-Genauigkeit (Mittel)."""
    netz.eval()
    accs = []
    for _ in range(n_zieh):
        with torch.no_grad():
            ws = []
            for m in netz.ls:
                c, s = m.codes(m.weight.data)
                if art == "roh":
                    c2 = flip(c, bits, p, gen)
                elif art == "hamming":
                    c2 = flip_hamming(c, p, gen)
                else:
                    c2 = flip_wdh3(c, bits, p, gen)
                ws.append(m.deq(c2, s))
            h = xva
            for k, (m, W) in enumerate(zip(netz.ls, ws)):
                h = F.linear(h, W, m.bias)
                if k < len(netz.ls) - 1:
                    h = F.relu(h)
            accs.append(float((h.argmax(1) == yva).float().mean()))
    return float(np.mean(accs))


def eine_ds(ds, seed, schnell):
    xtr, ytr, xva, yva = kb.bild_daten(ds, schnell)[:4]
    ep = 2 if schnell else 10
    h = 256
    out = dict(ep=ep, h=h, param=784 * h + h * h + 10 * h, bytes={}, acc={})
    gen = torch.Generator().manual_seed(seed + 31)
    modelle = {}
    for name, bits, pt in (("roh4", 4, 0.0), ("robust4_1e-3", 4, 1e-3), ("robust4_1e-2", 4, 1e-2), ("roh_gross7", 7, 0.0)):
        # Lernrate je Arm aus kleinem Gitter (Kurzlauf), Randwarnung
        best = None
        tab = {}
        for lr in (3e-4, 1e-3, 3e-3):
            n = bauen(h, seed, bits, pt)
            trainiere(n, xtr, ytr, seed, max(1, ep // 3), lr)
            n.eval()
            tab[lr] = float((n(xva).argmax(1) == yva).float().mean())
        lr = max(tab, key=tab.get)
        n = bauen(h, seed, bits, pt)
        trainiere(n, xtr, ytr, seed, ep, lr)
        modelle[name] = n
        out.setdefault("lr", {})[name] = dict(lr=lr, rand=lr in (3e-4, 3e-3), tab=tab)
    by4 = sum(m.weight.numel() * 4 / 8 + 2 * m.weight.shape[0] for m in modelle["roh4"].ls)
    out["bytes"] = dict(roh4=by4, robust4=by4, hamming74=by4 * 7 / 4, hamming74_rob=by4 * 7 / 4, wdh3=by4 * 3, roh_gross7=sum(m.weight.numel() * 7 / 8 + 2 * m.weight.shape[0] for m in modelle["roh_gross7"].ls))
    for p in PS:
        a = {}
        a["roh4"] = acc_mit_fehler(modelle["roh4"], xva, yva, "roh", p, 4, gen)
        a["robust4_1e-3"] = acc_mit_fehler(modelle["robust4_1e-3"], xva, yva, "roh", p, 4, gen)
        a["robust4_1e-2"] = acc_mit_fehler(modelle["robust4_1e-2"], xva, yva, "roh", p, 4, gen)
        a["robust4"] = max(a["robust4_1e-3"], a["robust4_1e-2"])
        a["hamming74"] = acc_mit_fehler(modelle["roh4"], xva, yva, "hamming", p, 4, gen)
        a["hamming74_rob"] = max(acc_mit_fehler(modelle[k], xva, yva, "hamming", p, 4, gen) for k in ("robust4_1e-3", "robust4_1e-2"))
        a["wdh3"] = acc_mit_fehler(modelle["roh4"], xva, yva, "roh" if False else "wdh3", p, 4, gen)
        a["roh_gross7"] = acc_mit_fehler(modelle["roh_gross7"], xva, yva, "roh", p, 7, gen)
        out["acc"][str(p)] = a
    netz = modelle["roh4"]
    out["acc_ohne_fehler"] = dict(roh4=acc_mit_fehler(netz, xva, yva, "roh", 0.0, 4, gen, 1), roh_gross7=acc_mit_fehler(modelle["roh_gross7"], xva, yva, "roh", 0.0, 7, gen, 1))
    return out


def main(seed, schnell=False):
    return {ds: eine_ds(ds, seed, schnell) for ds in ("mnist", "fashion")}


def haupt_fn(r):
    # Hauptzahl: p = 1e-2, Mittel beider Datensaetze, hamming74 gegen staerkste Kontrolle robust4 (gleiche Bytes wie roh4; Hamming kostet 1,75x)
    je = {}
    for p in ("0.01", "0.001", "0.03"):
        e = [100 * r[ds]["acc"][p]["hamming74"] for ds in ("mnist", "fashion")]
        k = {c: [100 * r[ds]["acc"][p][c] for ds in ("mnist", "fashion")] for c in ("roh4", "robust4", "roh_gross7")}
        je[p] = dict(hamming74=float(np.mean(e)), **{c: float(np.mean(v)) for c, v in k.items()}, wdh3=float(np.mean([100 * r[ds]["acc"][p]["wdh3"] for ds in ("mnist", "fashion")])),
                     hamming74_rob=float(np.mean([100 * r[ds]["acc"][p]["hamming74_rob"] for ds in ("mnist", "fashion")])))
    z = je["0.01"]
    kn = {c: z[c] for c in ("roh4", "robust4", "roh_gross7")}
    n = max(kn, key=kn.get)
    return P.haupt("Hamming(7,4)-Codewort-Gewichte bei Bitfehlerrate 1e-2 (1,75x Bytes)", ["ungeschuetzt 4 Bit", "bitfehler-robust trainiert (gleiche Bytes)", "7-Bit ungeschuetzt (gleiche Bytes wie Code)"],
                   "Val-Acc pp (Mittel MNIST/Fashion)", False, 1.0, z["hamming74"], kn[n], n, je_rate=je, bytes_faktor_hamming=1.75, hinweis="Energie nicht gemessen; staerkste faire Kontrolle bei GLEICHEN Bytes ist roh_gross7/robust4")


if __name__ == "__main__":
    P.lauf("P12", main, haupt_fn)
