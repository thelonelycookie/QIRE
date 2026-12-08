"""W12 Unitäre Fastfood-Rekurrenz im Byte-Sprachmodell (Erkundung Welle 3, kein Befund).
Idee: Eine rekurrente Schicht mit Zustandsupdate h_t = tanh(H·D·h_{t-1} + W_x x_t). H = normierte Walsh-Hadamard-Matrix (fest, orthogonal, ohne Parameter, Anwendung in
O(d log d) per schneller Transformation), D = gelernte Diagonale (d Parameter). Die dichte Übergangsmatrix (d^2 Parameter, O(d^2) je Schritt) wird durch H·D ersetzt.
Variante 'ff_unit': |D| = 1 erzwungen (D = sign(a), Straight-Through), dann ist H·D exakt orthogonal und die Zustandsnorm vor tanh bleibt erhalten.
Im Training wird H als dichte 128x128-Matrix angewandt (mathematisch identisch zur schnellen Transformation, aber auf der CPU schneller); gezählt werden die FLOPs
der schnellen Transformation (d·log2(d) Additionen). Das Modell: Einbettung (gebunden an die Ausgabe) -> 2 Blöcke [LN, Rekurrenz-Mischer, Residual; LN, FFN (GELU), Residual] -> LN -> Ausgabe,
d = 128, Kontext 256, Batch 8x256, Adam, Kosinus, kein Attention-Anteil: die Rekurrenz ist die einzige Mischung über die Zeit.
Quanten-Bild: unitäre Zeitentwicklung (Norm erhaltende Drehung des Zustands je Schritt, dazwischen die Nichtlinearität als „Messung“).
Arme (alle mit gleicher Gesamtparameterzahl wie `ff`, ausgeglichen über die Breite der FFN; Lernrate je Arm per kleiner Gittersuche auf der Validierung):
  ff       h_t = tanh(H D h_{t-1} + W x_t), D frei gelernt (init ±1)               <- Idee (Hauptvergleich)
  ff_unit  wie ff, aber |D| = 1 (Vorzeichen, Straight-Through)                     <- beschreibend (Norm erhaltend)
  lru      diagonale komplexe Rekurrenz nach Orvieto et al. 2023 (aus abteilungen/multiskala_lru.py, FFT-Faltung), Zustandsdimension d   <- Kontrolle 1
  gru      nn.GRU(d, d)                                                            <- Kontrolle 2
  dicht    h_t = tanh(W_h h_{t-1} + W x_t) mit dichter gelernter Matrix W_h (orthogonal initialisiert)  <- Kontrolle 3 (dieselbe Rekurrenz, dicht)
Ausgewiesen: Parameter, FLOPs je Token (Matmuls 2·MAC; FWHT d·log2 d), Sekunden je Schritt.
Hauptvergleich: ff gegen die beste der drei Kontrollen (Val-bpc, kleiner besser). Schwelle 0,010 bpc. Vorab-P 25 %. Wirkung klassisch (I-038), formuliert wird „quanten-inspiriert“.
Rechenzeit je Seed auf 1 Kern: ZEIT_PLATZHALTER Minuten (fünf Arme mit je 3 Lernraten x 300 Schritten Wahl + 4000 Schritte Endlauf).
Optional d = 256: Umgebungsvariable W12_D=256 (dann die Zeit grob verdoppelt bis vervierfacht).
Aufruf: python3 erkundung/W12.py --seed 950 [--schnell]   ->   erkundung/roh/W12_s<seed>.json"""
import functools
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3lm2 as W  # noqa: E402

KID = "W12"
ARME = ("ff", "ff_unit", "lru", "gru", "dicht")
LAGEN = 2
LRS = (1.5e-3, 4e-3, 1e-2)


class VorzeichenSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        return torch.where(a >= 0, torch.ones_like(a), -torch.ones_like(a))

    @staticmethod
    def backward(ctx, g):
        return g


def rekurrenz(u, D, H):
    """h_t = tanh((h_{t-1} * D) @ H + u_t); H symmetrisch, also entspricht (h*D) @ H genau H (D h)."""
    h = torch.zeros_like(u[:, 0])
    aus = []
    for t in range(u.shape[1]):
        h = torch.tanh(torch.addmm(u[:, t], h * D, H))
        aus.append(h)
    return torch.stack(aus, 1)


def rekurrenz_dicht(u, Wh):
    h = torch.zeros_like(u[:, 0])
    aus = []
    for t in range(u.shape[1]):
        h = torch.tanh(torch.addmm(u[:, t], h, Wh))
        aus.append(h)
    return torch.stack(aus, 1)


class Mischer(nn.Module):
    def __init__(self, d, art):
        super().__init__()
        self.art, self.d = art, d
        if art in ("ff", "ff_unit", "dicht"):
            self.win, self.out = nn.Linear(d, d), nn.Linear(d, d)
            if art == "dicht":
                w = torch.empty(d, d)
                nn.init.orthogonal_(w)
                self.wh = nn.Parameter(w)
            else:
                g = torch.Generator().manual_seed(7)
                self.a = nn.Parameter(torch.randint(0, 2, (d,), generator=g).float() * 2 - 1)
                self.register_buffer("H", W.hadamard_matrix(d))
        elif art == "gru":
            self.gru = nn.GRU(d, d, batch_first=True)
        elif art == "lru":
            from abteilungen.multiskala_lru import BlockML
            b = BlockML(d, lru=True)
            del b.f1, b.f2, b.ln1, b.ln2          # nur der LRU-Mischer (nu, th, B, C) wird benutzt
            self.lru = b

    def forward(self, x):
        if self.art == "gru":
            return self.gru(x)[0]
        if self.art == "lru":
            return self.lru.mixer(x)
        u = self.win(x)
        if self.art == "dicht":
            h = rekurrenz_dicht(u, self.wh)
        else:
            D = VorzeichenSTE.apply(self.a) if self.art == "ff_unit" else self.a
            h = rekurrenz(u, D, self.H)
        return self.out(h)


class Block(nn.Module):
    def __init__(self, d, art, ffn_h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mix = Mischer(d, art)
        self.f1, self.f2 = nn.Linear(d, ffn_h), nn.Linear(ffn_h, d)

    def forward(self, x):
        x = x + self.mix(self.ln1(x))
        return x + self.f2(F.gelu(self.f1(self.ln2(x))))


class RekLM(nn.Module):
    def __init__(self, d, art, ffn_h, lagen=LAGEN):
        super().__init__()
        self.d, self.art, self.ffn_h, self.lagen = d, art, ffn_h, lagen
        self.emb = nn.Embedding(256, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.bl = nn.ModuleList([Block(d, art, ffn_h) for _ in range(lagen)])
        self.ln = nn.LayerNorm(d)

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.bl:
            x = b(x)
        return self.ln(x) @ self.emb.weight.T

    def zahlen(self) -> dict:
        d, h = self.d, self.ffn_h
        mix = {"ff": 4 * d * d + d * int(math.log2(d)) + d, "ff_unit": 4 * d * d + d * int(math.log2(d)),
               "dicht": 6 * d * d, "gru": 12 * d * d, "lru": 16 * d * d}[self.art]          # lru: B, C je zwei reelle Matmuls auf d Zuständen (komplex)
        return {"param_gesamt": int(sum(p.numel() for p in self.parameters())),
                "param_mischer": int(sum(p.numel() for b in self.bl for p in b.mix.parameters())),
                "ffn_breite": h, "flops_mischer": int(self.lagen * mix), "flops_ffn": int(self.lagen * 4 * d * h),
                "flops_kopf": 2 * 256 * d, "flops_gesamt": int(self.lagen * (mix + 4 * d * h) + 2 * 256 * d)}


def param(d, art, h):
    return sum(p.numel() for p in RekLM(d, art, h).parameters())


def ffn_breite(d, art, ziel):
    """FFN-Breite, so dass Gesamtparameter von `art` möglichst nahe an `ziel` liegen (Parameter linear in h mit Steigung lagen·(2d+1))."""
    p0, p1 = param(d, art, 8), param(d, art, 16)
    steig = (p1 - p0) / 8
    return max(8, round(8 + (ziel - p0) / steig))


def bauer(d, art, h, seed):
    torch.manual_seed(seed * 31 + 11)
    return RekLM(d, art, h)


def main(seed: int, schnell: bool = False) -> dict:
    d = int(os.environ.get("W12_D", "128")) if not schnell else 64
    tt, tf = (30, 60) if schnell else (300, 4000)
    ziel = param(d, "ff", 4 * d)
    hs = {a: (4 * d if a == "ff" else ffn_breite(d, a, ziel)) for a in ARME}
    strom = W.byte_strom(schnell, ctx=256, batch=8)
    zellen = [(a, functools.partial(bauer, d, a, hs[a]), tt, tf, strom, LRS, lambda n: n.zahlen()) for a in ARME]
    z = W.lauf_zellen2(KID, seed, schnell, zellen, __doc__)["zellen"]
    bp = {a: z[a]["bpc_val"] for a in ARME}
    return {"beschreibung": __doc__, "zellen": z, "arme": ARME, "d": d, "ffn_breiten": hs,
            "haupt": {"idee": bp["ff"], "kontrollen": {"lru": bp["lru"], "gru": bp["gru"], "dicht": bp["dicht"]},
                      "einheit": "bpc", "kleiner_besser": True, "schwelle": 0.010, "beschreibend": {"ff_unit": bp["ff_unit"]}}}


if __name__ == "__main__":
    B.rahmen(KID, main)
