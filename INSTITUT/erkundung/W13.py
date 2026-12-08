"""W13 Verschränkte Einbettung (Kronecker, word2ket) im Byte-Paar-Sprachmodell (Erkundung Welle 3, kein Befund).
Idee: Nach word2ket (Panahi, Saeedi, Arodz 2020, „word2ket: Space-efficient Word Embeddings inspired by Quantum Entanglement“) wird die Einbettungstabelle eines Vokabulars von
V = 4096 Token nicht gespeichert, sondern als Tensorprodukt kleiner Faktoren erzeugt. Token t = 64 i + j -> Paar (i, j), 64 x 64; e(t) = Summe_{k<=r} a_k(i) (x) b_k(j)
mit a_k(i) in R^p, b_k(j) in R^q, p q = d (d = 128: p = 8, q = 16; Rauchtest d = 64: p = q = 8). Parameter: r·64·(p+q) statt 4096·d. Rang r = Verschränkungsrang.
Die Ausgabeschicht ist an dieselbe (erzeugte) Tabelle gebunden: logits = LN(h) E^T, also ebenfalls Kronecker-strukturiert (Ausgabe-Dimension d = 128).
Vokabular: einfaches BPE (Byte-Paar-Kodierung) mit 4096 Token, auf dem Trainingstext gelernt und in INSTITUT/daten/bpe4096_de_gsd.npz gespeichert (_w3lm2.py);
bpc wird auf Bytes umgerechnet (Summe der Token-Verluste in Bit / Anzahl der Bytes der Zielsymbole), damit alle Arme vergleichbar sind (rund 3,6 Bytes je Token).
Quanten-Bild: Verschränkter Produktzustand; ein Token-Zustand im Raum R^p (x) R^q, Rang r = Schmidt-Rang.
Modell: 2 Lagen Transformer (Pre-LN, 2 Köpfe, FFN 4d, GELU), d = 128, gelernte Positionen, Kontext 128 Token, Batch 6x128, Adam, Kosinus, 4000 Schritte.
Arme in zwei Größen (klein: r = 4, 6 144 Parameter bei d = 128; groß: r = 16, 24 576 Parameter), Kontrollen mit gleicher Zahl an Einbettungsparametern:
  kron_*    word2ket, Rang r                                                                              <- Idee
  rang_*    niedriger Rang: e(t) = U[t] P mit U (4096 x r'), P (r' x d), r' = Rundung(Parameter/(4096+d))   <- Kontrolle 1
  klein_*   kleinere dichte Einbettung: E_s (4096 x d_s), mit Nullen auf d aufgefüllt, d_s = Rundung(Parameter/4096)   <- Kontrolle 2
  voll      volle dichte Einbettung 4096 x d (524 288 Parameter, Obergrenze)                              <- nur Bezugspunkt
Alle Einbettungen sind gebunden an die Ausgabe. Lernrate je Arm per kleiner Gittersuche auf der Validierung.
Ausgewiesen: Einbettungsparameter und Einbettungs-Bytes (fp32, 4 Byte je Parameter), Gesamtparameter, Val- und Test-bpc.
Hauptvergleich (vorab festgelegt): Größe „groß“ (r = 16): kron_gross gegen die beste von rang_gross und klein_gross (Val-bpc, kleiner besser). Schwelle 0,010 bpc. Vorab-P 40 %.
Beschreibend: Größe „klein“, voll (Obergrenze), Lücke zur Obergrenze. Wirkung klassisch (I-038), formuliert wird „quanten-inspiriert“.
Rechenzeit je Seed auf 1 Kern: ca. 33 Minuten (im Container gemessen) (sieben Arme je 2 Lernraten x 150 Schritte Wahl + 4000 Schritte Endlauf; BPE-Aufbau einmalig ca. 1 Minute).
Aufruf: python3 erkundung/W13.py --seed 950 [--schnell]   ->   erkundung/roh/W13_s<seed>.json"""
import functools
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3lm2 as W  # noqa: E402

KID = "W13"
V = 4096
SIDE = 64                                  # t = SIDE * i + j
GROESSEN = {"klein": 4, "gross": 16}       # Rang r der Kronecker-Einbettung
LRS = (2e-3, 6e-3)
STD = 0.02


def faktoren(d):
    p = 1 << (int(math.log2(d)) // 2)
    return p, d // p


class EmbKron(nn.Module):
    def __init__(self, d, r):
        super().__init__()
        p, q = faktoren(d)
        s = math.sqrt(STD) / r ** 0.25
        self.a = nn.Parameter(torch.randn(r, SIDE, p) * s)
        self.b = nn.Parameter(torch.randn(r, SIDE, q) * s)
        self.d = d

    def tabelle(self):
        return torch.einsum("kip,kjq->ijpq", self.a, self.b).reshape(SIDE * SIDE, self.d)


class EmbRang(nn.Module):
    def __init__(self, d, r):
        super().__init__()
        s = math.sqrt(STD) / r ** 0.25
        self.u, self.p = nn.Parameter(torch.randn(V, r) * s), nn.Parameter(torch.randn(r, d) * s)

    def tabelle(self):
        return self.u @ self.p


class EmbKlein(nn.Module):
    def __init__(self, d, ds):
        super().__init__()
        self.e, self.d = nn.Parameter(torch.randn(V, ds) * STD), d

    def tabelle(self):
        return F.pad(self.e, (0, self.d - self.e.shape[1]))


class EmbVoll(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.e = nn.Parameter(torch.randn(V, d) * STD)

    def tabelle(self):
        return self.e


def emb_bauen(art, d, pk):
    """pk = Zielparameter der Einbettung (für rang/klein)."""
    if art == "kron":
        return EmbKron(d, pk[1])
    if art == "rang":
        return EmbRang(d, max(1, round(pk[0] / (V + d))))
    if art == "klein":
        return EmbKlein(d, max(1, min(d, round(pk[0] / V))))
    return EmbVoll(d)


class Lage(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        Bb, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(Bb, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(Bb, T, C))
        return x + self.f2(F.gelu(self.f1(self.ln2(x))))


class TokLM(nn.Module):
    def __init__(self, d, emb, ctx=128, lagen=2):
        super().__init__()
        self.d, self.emb = d, emb
        self.pos = nn.Embedding(ctx, d)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.bl = nn.ModuleList([Lage(d, max(1, d // 64)) for _ in range(lagen)])
        self.ln = nn.LayerNorm(d)

    def forward(self, idx):
        E = self.emb.tabelle()
        x = E[idx] + self.pos(torch.arange(idx.shape[1]))
        for b in self.bl:
            x = b(x)
        return self.ln(x) @ E.T

    def zahlen(self) -> dict:
        pe = int(sum(p.numel() for p in self.emb.parameters()))
        return {"param_emb": pe, "emb_bytes_fp32": 4 * pe, "param_gesamt": int(sum(p.numel() for p in self.parameters())),
                "emb_art": type(self.emb).__name__}


def bauer(art, d, pk, seed):
    torch.manual_seed(seed * 31 + 11)
    return TokLM(d, emb_bauen(art, d, pk))


def main(seed: int, schnell: bool = False) -> dict:
    d = 64 if schnell else 128
    tt, tf = (30, 60) if schnell else (150, 4000)
    strom = W.bpe_strom(schnell, ctx=128, batch=6)
    p, q = faktoren(d)
    zellen, pks = [], {}
    for gname, r in GROESSEN.items():
        pk = r * SIDE * (p + q)
        for art in ("kron", "rang", "klein"):
            name = f"{art}_{gname}"
            pks[name] = pk
            zellen.append((name, functools.partial(bauer, art, d, (pk, r)), tt, tf, strom, LRS, lambda n: n.zahlen()))
    zellen.append(("voll", functools.partial(bauer, "voll", d, (0, 0)), tt, tf, strom, LRS, lambda n: n.zahlen()))
    z = W.lauf_zellen2(KID, seed, schnell, zellen, __doc__)["zellen"]
    bp = {n: z[n]["bpc_val"] for n in z}
    return {"beschreibung": __doc__, "zellen": z, "d": d, "bpe_bytes_je_token": float(strom.laengen[strom.va].mean()),
            "emb_bytes_fp32": {n: z[n]["emb_bytes_fp32"] for n in z}, "bpc_val": bp,
            "haupt": {"idee": bp["kron_gross"], "kontrollen": {"rang_gross": bp["rang_gross"], "klein_gross": bp["klein_gross"]},
                      "einheit": "bpc", "kleiner_besser": True, "schwelle": 0.010,
                      "beschreibend": {"kron_klein": bp["kron_klein"], "rang_klein": bp["rang_klein"], "klein_klein": bp["klein_klein"], "voll": bp["voll"]}}}


if __name__ == "__main__":
    B.rahmen(KID, main)
