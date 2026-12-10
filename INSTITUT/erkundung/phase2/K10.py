"""K10 (Phase 2, Cluster 2): Born-Stichprobe der FFN-Spalten, Byte-LM. Erkundung auf Tuning-Seeds, kein Befund.
Aufbau: relu^2-FFN (d=96, h=512, 4 Lagen). Die ZWEITE Matrix wird je Token nur auf S=h/4 gezogenen Spalten gerechnet (Tang: Matrix x Vektor).
Arme (stärkste Kontrollen zuerst):
  dicht_voll        h=512, volle zweite Matrix (Obergrenze)
  schmal            dichtes kleineres Netz mit GLEICHEN Multiplikationen: h'=(h+S)/2=320 (4*d*h' = 2*d*h + 2*d*S)
  topk_opt, top     deterministisch die S größten |a_j|*||W2_j|| bzw. |a_j| (verzerrt)
  uniform           Gleichverteilt (Gewicht h/S)
  born              p ~ a_j^2 (Werkbank-Regel, 1 % Gleichverteilung beigemischt)
  optimal           p ~ |a_j| * ||W2_j|| (DKM-Optimum)
  *_rot             wie oben, aber nach fester Zufallsvorzeichen+Hadamard-Drehung der Aktivierung (W2 liegt im gedrehten Basis; Kosten h*log2 h Additionen)
Gleiche Multiplikationen: FFN je Token 2*d*h + 2*d*S (Auswahl/Normen O(h) nicht in den Matmul-FLOPs, aber separat ausgewiesen).
Lernrate je Arm: Gitter (1e-3, 2,5e-3, 6e-3), bei Randtreffer bis zu 2x um 2,4 verlängert, Randwarnung wird gespeichert.
Zusatz (nur Arm dicht_voll): Diagnose an echten Aktivierungen/Gewichten der trainierten Netze: Matrixfehler je Verfahren und Kohärenz/Zusammenfall der Ausreißerkanäle.
Aufruf: python3 erkundung/phase2/K10.py --seed 950 [--schnell]"""
import functools
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gemeinsam2 as G  # noqa: E402
import _lm2 as L  # noqa: E402
from _bytelm import LM, FFNDicht, KONTEXT, daten  # noqa: E402

KID = "K10"
D, H = 96, 512
S = H // 4


class FFNSpalten(nn.Module):
    def __init__(self, d, h, S, modus, rot, seed):
        super().__init__()
        self.a = nn.Linear(d, h)
        self.W2 = nn.Parameter(torch.empty(h, d))
        nn.init.kaiming_uniform_(self.W2, a=5 ** 0.5)
        self.b2 = nn.Parameter(torch.zeros(d))
        self.h, self.S, self.modus, self.rot, self.dicht = h, S, modus, rot, False
        self.flops = 2 * d * h + 2 * d * S
        g = torch.Generator().manual_seed(seed * 7 + 13)
        self.register_buffer("vz", (torch.randint(0, 2, (h,), generator=g) * 2 - 1).float())
        self.register_buffer("Hm", G.bs._fwht(torch.eye(h)))      # dichte Hadamard-Matrix (nur Trainingssimulation; Kosten FWHT: h*log2 h Add.)
        self.letzte = None

    def aktiv(self, x):
        a = F.relu(self.a(x.reshape(-1, x.shape[-1]))) ** 2
        if self.rot:
            a = (a * self.vz) @ self.Hm
        return a

    def forward(self, x):
        sh = x.shape
        a = self.aktiv(x)
        if self.dicht:
            out = a @ self.W2 + self.b2
        else:
            wn = self.W2.detach().norm(dim=1)
            m = {"born": "born", "optimal": "optimal", "uniform": "uniform", "top": "topk", "topk_opt": "topk_opt"}[self.modus]
            V = G.zeilen_koeffizienten(a, self.S, m, wn, None, mix=0.01 if m in ("born", "optimal") else 0.0)
            out = V @ self.W2 + self.b2
        return out.reshape(sh)


def bauer(arm, seed):
    if arm == "dicht_voll":
        return LM(D, lambda d, i: FFNDicht(d, H, "relu2"))
    if arm == "schmal":
        return LM(D, lambda d, i: FFNDicht(d, (H + S) // 2, "relu2"))
    modus, rot = (arm[:-4], True) if arm.endswith("_rot") else (arm, False)
    return LM(D, lambda d, i: FFNSpalten(d, H, S, modus, rot, seed * 10 + i))


def setze_dicht(netz, an):
    for b in netz.bl:
        if isinstance(b.ffn, FFNSpalten):
            b.ffn.dicht = an


def extra_dicht(netz):
    if not any(isinstance(b.ffn, FFNSpalten) for b in netz.bl):
        return {}
    setze_dicht(netz, True)
    tr, va, te = daten(False)
    out = {"bpc_test_dicht_ausgewertet": L.bpc(netz, te)}
    setze_dicht(netz, False)
    return out


def diagnose(netz, seed):
    """Echte Aktivierungen a (relu^2) und W2 des trainierten dichten Netzes, je Lage. Matrixfehler (rel. Frobenius) bei k=S je Verfahren,
    Kohärenz n*max p, Zusammenfall der Ausreißerkanäle (Spearman-Rang von Kanalenergie in a und W2-Zeilennorm, Überlapp der oberen 5 %)."""
    tr, va, te = daten(False)
    x = va[:KONTEXT * 16].long().reshape(16, KONTEXT)
    netz.eval()
    erg = []
    with torch.no_grad():
        h = netz.emb(x) + netz.pos(torch.arange(KONTEXT))
        for b in netz.bl:
            hh = _attn_res(b, h)
            f = b.ffn
            a = F.relu(f.a(b.ln2(hh).reshape(-1, D))) ** 2
            W2 = f.b.weight.T            # (h,d)
            ex = a @ W2
            e = {}
            en_a, en_w = (a ** 2).mean(0), (W2 ** 2).sum(1)
            ra, rw = en_a.argsort().argsort().double(), en_w.argsort().argsort().double()
            sp = float(np.corrcoef(ra.numpy(), rw.numpy())[0, 1])
            top = max(1, H // 20)
            ov = len(set(en_a.topk(top).indices.tolist()) & set(en_w.topk(top).indices.tolist())) / top
            e.update(spearman_kanalenergie_a_W2=sp, ueberlapp_top5=ov, zufalls_ueberlapp=top / H,
                     kohaerenz_a=G.bs.kohaerenz(a), kohaerenz_W2zeilen=float(H * (en_w / en_w.sum()).max()))
            gen = torch.Generator().manual_seed(seed)
            for rot in (None, "hadamard"):
                for v in ("born", "optimal", "uniform", "topk", "topk_opt"):
                    fe = [G.rel_fehler(G.matmul_ziehen(a, W2, S, v, rot, seed=seed + r, gen=gen), ex) for r in range(3)]
                    e[f"fehler_{v}{'_rot' if rot else ''}"] = float(np.mean(fe))
            erg.append(e)
            h = hh + f(b.ln2(hh))
    return {"diagnose": erg}


def _attn_res(b, x):
    B, T, C = x.shape
    q, k, v = b.qkv(b.ln1(x)).reshape(B, T, 3, b.heads, C // b.heads).permute(2, 0, 3, 1, 4)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C)
    return x + b.proj(a)


def main(seed, schnell=False):
    G.threads()
    tt, tf = (20, 40) if schnell else (80, 500)
    arme = ["dicht_voll", "schmal", "topk_opt", "top", "uniform", "born", "optimal",
            "born_rot", "optimal_rot", "uniform_rot", "topk_opt_rot"]
    if schnell:
        arme = ["dicht_voll", "schmal", "top", "born", "born_rot"]
    teil = G.lade_teil(KID, seed, schnell)
    for arm in arme:
        def f(arm=arm):
            nach = (lambda n: {**extra_dicht(n), **(diagnose(n, seed) if arm == "dicht_voll" else {})})
            r, _ = L.arm_lauf(functools.partial(bauer, arm), seed, tt, tf, klein=schnell, nachher=nach)
            r["arm"] = arm
            return r
        G.zelle(KID, seed, schnell, teil, arm, f)
    z = teil
    val = lambda a: z[a]["bpc_val"]
    test = lambda a: z[a]["bpc_test"]
    kandidaten_born = [a for a in ("born", "born_rot") if a in z]
    idee = min(kandidaten_born, key=val)                       # Wahl auf Validierung
    kontr = {a: test(a) for a in ("schmal", "top", "topk_opt", "uniform", "uniform_rot", "topk_opt_rot") if a in z}
    best_k = min(kontr, key=kontr.get)
    out = {"kid": KID, "seed": seed, "schnell": schnell, "beschreibung": __doc__, "zellen": z,
           "zaehlung": {"S": S, "h": H, "d": D, "flops_ffn_je_token_voll": 4 * D * H, "flops_ffn_je_token_ziehen": 2 * D * H + 2 * D * S,
                        "bytes_w2_anteil": S / H, "rotation_zusatz_add_je_token": H * int(math.log2(H))},
           "haupt": {"idee": idee, "idee_bpc_test": test(idee), "kontrollen": kontr, "staerkste_kontrolle": best_k,
                     "differenz_A_minus_B": kontr[best_k] - test(idee), "einheit": "bpc (Test)", "kleiner_besser": True,
                     "schwelle": 0.02, "dicht_voll_bpc": test("dicht_voll"), "optimal_best": min([test(a) for a in ("optimal", "optimal_rot") if a in z] or [None])}}
    G.speichere(KID, seed, schnell, out)
    return out


if __name__ == "__main__":
    G.cli(KID, main)
