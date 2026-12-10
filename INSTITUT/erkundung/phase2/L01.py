"""L01 (Phase-2-Rauchtest, Erkundung, kein Befund): gedrehte 4-Bit-Aktivierungen (W4A4) im Byte-LM gegen SmoothQuant.
Byte-LM d=128, 4 Lagen (normal trainiert, T=4000). Alle nn.Linear: Gewichte 4 Bit (Gruppe 64, symmetrisch, MSE-Skala), Eingabe-Aktivierungen je Token symmetrisch auf `bits` Bit (Simulation).
Arme (A-Bits 4; Clip 1,0 bzw. 0,9, je Arm beste Wahl auf der Val-Teilmenge, gleiche Chance fuer alle):
  fp32                     Bezug
  w4                       nur Gewichte 4 Bit (Aktivierung fp)
  a8_roh                   W4A8 ohne Drehung (Basis fuer 8 Bit)
  roh_pro_token            W4A4, keine Drehung, Skala je Token                          (Kontrolle: ungedreht)
  smooth                   W4A4 + SmoothQuant (Xiao 2023): s_j = max|x_j|^a / max|w_j|^(1-a), a in {0,5; 0,75}, Eichdaten 4096 Token  (STAERKSTE Kontrolle)
  zufall_orth              W4A4, dichte Zufallsdrehung (QuIP-Stil)                       (Kontrolle: dichte Drehung)
  had                      W4A4, Hadamard mit Zufallsvorzeichen (QuaRot-Stil)           <- Idee
  had_a8                   W4A8 gedreht (Referenz)
Weiter: kleines dichtes fp16-LM mit den Linear-Bytes von W4 (d=96/80) als Gleichbyte-Kontrolle (nur Gewichts-Bytes).
Zaehlungen: Parameter, Gewichts-Bytes (Codes+Skalen+Vorzeichen bzw. +2 B je Eingangskanal fuer smooth), Aktivierungs-Bits je Wert, Matmul-FLOPs unveraendert, Zusatz-Ops der Drehung je Token (had: n*log2(n)).
Mass: Val-bpc; Differenz A - B, positiv = A besser.   Aufruf: python3 erkundung/phase2/L01.py --seed 950 [--schnell]"""
import sys, copy
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F, rq, nn


class QALin(nn.Module):
    """Linear mit Fake-Quant: x -> (smooth) -> (Drehung) -> Aktivierungsquantisierung je Token -> x @ Wq^T + b."""

    def __init__(self, lin, w_bits, a_bits, rot, seed, clip, smooth=None, gruppe=64):
        super().__init__()
        W = lin.weight.data.float()
        o, i = W.shape
        self.a_bits, self.clip = a_bits, clip
        self.b = lin.bias.data.clone() if lin.bias is not None else None
        self.s = None
        self.Q = None
        if smooth is not None:
            self.s = smooth.float()
            W = W * self.s[None, :]
        if rot != "keine":
            dr = rq.Drehung(i, rot, seed)
            self.Q = dr.matrix().float()
            Wr = W @ self.Q.T
            self.vz = dr.vorzeichen_bytes()
            self.dflops = dr.flops(1)
        else:
            Wr, self.vz, self.dflops = W, 0, 0
        q = rq.quantisieren(Wr, w_bits, gruppe, True, "rtn") if w_bits else None
        self.W = q.Wq.float() if q is not None else Wr
        self.wbytes = rq.bytes_matrix(o, i, w_bits, gruppe, True, rot != "keine")["gesamt"] if w_bits else 2 * o * i
        if smooth is not None:
            self.wbytes += 2 * i
        self.shape = (o, i)

    def forward(self, x):
        if self.s is not None:
            x = x / self.s
        if self.Q is not None:
            x = x @ self.Q.T
        if self.a_bits:
            x, _, _ = rq.aktivierungen_quantisieren(x, self.a_bits, "token", True, None, self.clip)
        y = x @ self.W.T
        return y + self.b if self.b is not None else y


def baue(netz, kalib, seed, w_bits, a_bits, rot, clip, alpha=None):
    nq = copy.deepcopy(netz)
    by = 0
    dfl = 0
    k = 0
    with torch.no_grad():
        for name, m in P.lm_linears(nq):
            sm = None
            if alpha is not None:
                X = kalib[name]
                ax = X.abs().amax(0).clamp_min(1e-5)
                aw = m.weight.data.abs().amax(0).clamp_min(1e-5)
                sm = (ax ** alpha) / (aw ** (1 - alpha))
            ql = QALin(m, w_bits, a_bits, rot, seed * 131 + k, clip, sm)
            k += 1
            by += ql.wbytes
            dfl += ql.dflops
            parent = nq
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], ql)
    return nq, by, dfl


def main(seed, schnell=False):
    T = 60 if schnell else P.T_LM
    netz = P.lm_fp(seed, T, schnell)
    kalib = P.lm_kalib(netz, seed, 32, schnell)
    out = dict(T=T, fp32=P.val_bpc(netz, schnell), param=P.zaehle_param(netz), arme={})
    rest = P.lm_rest_bytes(netz) - sum(2 * m.bias.numel() for _, m in P.lm_linears(netz))
    plan = [("w4", "keine", 0, None), ("a8_roh", "keine", 8, None), ("roh_pro_token", "keine", 4, None),
            ("smooth", "keine", 4, (0.5, 0.75)), ("zufall_orth", "zufall_orth", 4, None), ("had", "hadamard", 4, None), ("had_a8", "hadamard", 8, None)]
    for name, rot, ab, alphas in plan:
        best = None
        for clip in ((1.0,) if ab in (0, 8) else (1.0, 0.9)):
            for al in (alphas or (None,)):
                t = P.time.time()
                nq, by, dfl = baue(netz, kalib, seed, 4, ab, rot, clip, al)
                v = P.val_bpc(nq, schnell)
                z = dict(bpc=v, clip=clip, alpha=al, bytes_gewichte=by, bytes_gesamt=by + rest + 2 * 0, zusatz_ops_je_token=dfl, sek=round(P.time.time() - t, 1))
                if best is None or v < best["bpc"]:
                    best = z
        out["arme"][name] = best
    kl, info = P.klein_lm(seed, kb.ziel_bytes("lm", 4), formen=((96, 4), (80, 4)), schnell=schnell, T=T)
    out["klein_fp16"] = info
    return out


def haupt_fn(r):
    a = r["arme"]
    kontr = {k: a[k]["bpc"] for k in ("smooth", "roh_pro_token", "zufall_orth")}
    kontr["klein_fp16(W16A16)"] = r["klein_fp16"]["val_bpc"]
    name = min(kontr, key=kontr.get)
    return P.haupt("Hadamard-gedrehtes W4A4", ["SmoothQuant", "ungedreht pro Token", "dichte Zufallsdrehung", "klein fp16 gleiche Gewichts-Bytes"],
                   "bpc", True, 0.02, a["had"]["bpc"], kontr[name], name, fp32=r["fp32"], w4=a["w4"]["bpc"],
                   differenzen_pos_besser={k: v - a["had"]["bpc"] for k, v in kontr.items()},
                   a8_had=a["had_a8"]["bpc"], a8_roh=a["a8_roh"]["bpc"])


if __name__ == "__main__":
    P.lauf("L01", main, haupt_fn)
