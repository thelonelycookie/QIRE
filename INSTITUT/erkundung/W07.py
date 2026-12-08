"""W07 Mischung aus Basen: MoE aus Drehungen (Erkundung Welle 3, kein Befund).
Idee: Vor der FFN wird x durch eine von K = 4 festen Drehungen R_k = H * D_k geschickt (H = normierte Walsh-Hadamard-Matrix, D_k feste Zufallsvorzeichen,
orthogonal, ohne Parameter). Ein winziger Router (linear d -> K, 516 Parameter je Lage) wählt je Token eine Drehung (Gumbel-Softmax, hart, Straight-Through
beim Training, Argmax bei der Auswertung). Die FFN-Gewichte (d -> 4d -> d, GELU) sind für alle K Drehungen geteilt; die FFN sieht dasselbe Token in verschiedenen Basen.
Quanten-Bild: Superposition von Basen; Messung in einer vom Zustand abhängigen Basis.
Arme (d = 128, 4 Lagen, deutscher Byte-Text, 4000 Schritte, Lernrate je Arm auf der Validierung gewählt):
  router   Drehung per gelerntem Router                                           <- Idee
  zufall   Drehung zufällig je Token (ohne Router, gleiche Drehungen)              <- Kontrolle 1
  keine    gewöhnliche FFN ohne Drehung und ohne Router (K = 1, Identität)         <- Kontrolle 2
  dicht    gewöhnliche FFN mit gleicher Parameterzahl wie `router` (Mitte 4d + 2)  <- Kontrolle 3
Ausgewiesen: Parameter, FLOPs (Matmuls + Router 2dK + FWHT d*log2(d) Additionen je Token und Lage), Router-Nutzung (Anteil je Drehung, Entropie).
Hauptvergleich: router gegen beste der drei Kontrollen (bpc, kleiner besser). Schwelle 0,010 bpc. Vorab-P 25 %. Wirkung klassisch (I-038).
Rechenzeit je Seed auf 1 Kern: ca. 25 Minuten (router und zufall je ca. 7, keine und dicht je ca. 5 Min inkl. Lernratenwahl).
Aufruf: python3 erkundung/W07.py --seed 950 [--schnell]   ->   erkundung/roh/W07_s<seed>.json"""
import functools
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
from _bytelm import FFNDicht, LM, lauf_zellen  # noqa: E402

KID = "W07"
K = 4
ARME = ("router", "zufall", "keine", "dicht")


class FFNDrehung(nn.Module):
    """FFN d -> h -> d (GELU) mit Vorzeichen-Hadamard-Drehung des Eingangs. modus: 'router' | 'zufall'."""

    def __init__(self, d, h, modus, seed):
        super().__init__()
        assert d & (d - 1) == 0
        self.modus, self.d = modus, d
        self.a, self.b = nn.Linear(d, h), nn.Linear(h, d)
        g = torch.Generator().manual_seed(1000 + seed)
        self.register_buffer("D", torch.randint(0, 2, (K, d), generator=g).float() * 2 - 1)      # feste Zufallsvorzeichen
        self.router = nn.Linear(d, K) if modus == "router" else None
        self.zaehl = torch.zeros(K)
        self.flops = 4 * d * h + d * int(math.log2(d)) + (2 * d * K if modus == "router" else 0)

    def forward(self, x):
        if self.router is not None:
            lg = self.router(x)
            w = F.gumbel_softmax(lg, tau=1.0, hard=True) if self.training else F.one_hot(lg.argmax(-1), K).float()
        else:
            w = F.one_hot(torch.randint(0, K, x.shape[:-1]), K).float()
        if not self.training:
            self.zaehl += w.reshape(-1, K).sum(0).detach()
        xr = B.fwht(x * (w @ self.D))             # R_k x = H (D_k x), die Auswahl wirkt über w (Straight-Through-Gradient zum Router)
        return self.b(F.gelu(self.a(xr)))


def bauer(d, arm, seed):
    torch.manual_seed(seed)
    if arm == "router":
        fn = lambda dd, i: FFNDrehung(dd, 4 * dd, "router", seed + i)
    elif arm == "zufall":
        fn = lambda dd, i: FFNDrehung(dd, 4 * dd, "zufall", seed + i)
    elif arm == "keine":
        fn = lambda dd, i: FFNDicht(dd, 4 * dd, "gelu")
    else:                                           # dicht: Mitte so, dass Parameter ≈ router (516 Router-Parameter = 2 Mitteneinheiten à 2d+1)
        h = 4 * d + max(1, round((d * K + K) / (2 * d + 1)))
        fn = lambda dd, i: FFNDicht(dd, h, "gelu")
    m = LM(d, fn)
    if arm == "router":
        m.param_router = sum(p.numel() for b in m.bl for p in b.ffn.router.parameters())
    return m


def router_nutzung(netz, va, te, mess):
    """Anteil je Drehung auf den Validierungsfenstern (im Auswertungsmodus gezählt) und Entropie in Bit."""
    ffns = [b.ffn for b in netz.bl if isinstance(b.ffn, FFNDrehung)]
    if not ffns:
        return {}
    for f in ffns:
        f.zaehl.zero_()
    from _bytelm import bpc
    bpc(netz, va[:16384])
    out = []
    for f in ffns:
        p = f.zaehl / f.zaehl.sum()
        out.append({"anteile": [float(a) for a in p], "entropie_bit": float(-(p * torch.log2(p + 1e-12)).sum())})
    return {"router_nutzung_je_lage": out}


def main(seed: int, schnell: bool = False) -> dict:
    d, tt, tf = (64, 40, 80) if schnell else (128, 250, 4000)
    zellen = [(a, functools.partial(bauer, d, a), tt, tf, router_nutzung if a != "dicht" and a != "keine" else None) for a in ARME]
    z = lauf_zellen(KID, seed, schnell, zellen, __doc__)["zellen"]
    bp = {a: z[a]["bpc_val"] for a in ARME}
    return {"beschreibung": __doc__, "zellen": z, "arme": ARME,
            "haupt": {"idee": bp["router"], "kontrollen": {"zufall": bp["zufall"], "keine": bp["keine"], "dicht": bp["dicht"]},
                      "einheit": "bpc", "kleiner_besser": True, "schwelle": 0.010}}


if __name__ == "__main__":
    B.rahmen(KID, main)
