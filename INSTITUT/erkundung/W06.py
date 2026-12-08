"""W06 Born-Kaskade: frühes Aussteigen im Byte-LM nach Born-Sicherheit (Erkundung Welle 3, kein Befund).
Idee: 4 Lagen, nach JEDER Lage derselbe geteilte Ausgabekopf (LayerNorm + gebundene Einbettung). Training: Summe der Verluste aller 4 Ausgänge.
Auswertung: ein Token steigt an der ersten Lage aus, deren größte Wahrscheinlichkeit max p >= tau ist (sonst Lage 4). tau-Reihe von 0 bis 0,9999.
Quanten-Bild: Die Messung bricht ab, sobald das Ergebnis sicher genug ist (Born-Wahrscheinlichkeit des wahrscheinlichsten Ausgangs).
Arme (alle d = 128, 4000 Schritte, Lernrate je Arm auf der Validierung gewählt):
  kask_born     Kaskade mit Born-Köpfen p = (z^2+eps)/Summe (wie W03)           <- Idee
  kask_softmax  Kaskade mit Softmax-Köpfen, gleiches Aussteigen nach max p      <- Kontrolle 1
  klein2, klein3, voll4  gewöhnliche Modelle mit 2, 3, 4 Lagen (Softmax, ein Kopf)  <- Kontrolle 2: Modell mit gleichen mittleren FLOPs
                         (Interpolation der bpc über die FLOPs-Anteile 0,52 / 0,76 / 1,0; die 2-Lagen-Zelle ist die in der Aufgabe genannte)
FLOPs je Token (wie _bytelm: Matmuls, Attention bei mittlerem Kontext 64): Lage 8d^2+2*64*2d..., Kopf 2*256*d; beim Aussteigen in Lage l zählen l Lagen
plus l Kopfauswertungen (jeder geprüfte Ausgang kostet seinen Kopf). Bezug (Anteil 1,0) = voll4 (4 Lagen + 1 Kopf).
Ehrlichkeit: Ausgesetzte Lagen werden in der Auswertung dennoch gerechnet (Schlüssel/Werte der späteren Token kommen aus den tiefen Lagen) = optimistisch;
echtes Aussteigen müsste Zustände kopieren. Wird als `kv_hinweis` ausgewiesen.
Hauptwert: bpc bei 30 % FLOP-Ersparnis (Anteil 0,70, linear interpoliert). idee = kask_born, Kontrollen = kask_softmax und klein_interp (Modell gleicher FLOPs).
Schwelle 0,010 bpc. Vorab-P 35 %. Wirkung klassisch (I-038).
Rechenzeit je Seed auf 1 Kern: ca. 40 Minuten (zwei Kaskaden je ca. 9, drei Kontrollen zusammen ca. 14; Lernratenwahl eingeschlossen).
Aufruf: python3 erkundung/W06.py --seed 950 [--schnell]   ->   erkundung/roh/W06_s<seed>.json"""
import functools
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
from _bytelm import KONTEXT, VAL_BYTES, LM, FFNDicht, Lage, lauf_zellen  # noqa: E402
from _w3lm import KopfAusgabe, interp, lage_flops  # noqa: E402

KID = "W06"
TAUS = (0.0, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999, 2.0)     # 2.0 = nie früh aussteigen
ZIEL = 0.70                                                                                        # 30 % Ersparnis


class Kaskade(nn.Module):
    """4 Lagen, geteilter Kopf (LayerNorm + KopfAusgabe) nach jeder Lage. Training: Summe der 4 Verluste; Auswertung (eval): Verlust des letzten Ausgangs."""

    def __init__(self, d, art, lagen=4, ctx=KONTEXT):
        super().__init__()
        self.d, self.art, self.nl = d, art, lagen
        self.emb, self.pos = nn.Embedding(256, d), nn.Embedding(ctx, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.bl = nn.ModuleList([Lage(d, max(1, d // 64), FFNDicht(d, 4 * d, "gelu")) for _ in range(lagen)])
        self.ln = nn.LayerNorm(d)
        self.kopf = KopfAusgabe(d, self.emb, art)

    def ausgaenge(self, idx):
        x = self.emb(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.bl:
            x = b(x)
            yield self.ln(x)

    def nll(self, x, y):
        yf = y.reshape(-1)
        hs = list(self.ausgaenge(x))
        if self.training:
            return sum(self.kopf.nll(h.reshape(-1, self.d), yf) for h in hs)
        return self.kopf.nll(hs[-1].reshape(-1, self.d), yf)

    def flops_lage(self):
        return lage_flops(self.d) + 4 * self.d * 4 * self.d

    def zahlen(self):
        fl, fk = self.flops_lage(), self.kopf.flops
        return {"param_gesamt": int(sum(p.numel() for p in self.parameters())), "flops_lage": int(fl), "flops_kopf": int(fk),
                "flops_gesamt": int(self.nl * fl + fk), "flops_kaskade_volle_pruefung": int(self.nl * (fl + fk)),
                "param_kopf_effektiv": int(self.kopf.eff_param), "param_ffn": int(sum(p.numel() for b in self.bl for p in b.ffn.parameters())),
                "param_kopf_eigen": int(sum(p.numel() for p in self.kopf.parameters())), "flops_ffn": int(self.nl * 4 * self.d * 4 * self.d),
                "flops_attn": int(self.nl * lage_flops(self.d)),}


def kaskade_auswertung(netz, va, te, mess):
    """Pro Token je Ausgang: max p und log p(wahres Byte); daraus die tau-Reihe (Anteil FLOPs relativ zu voll4, bpc, Ausstiegsverteilung)."""
    netz.eval()
    n = (len(va) - 1) // KONTEXT
    x = va[:n * KONTEXT].long().reshape(n, KONTEXT)
    y = va[1:n * KONTEXT + 1].long().reshape(n, KONTEXT)
    mp, lp = [[] for _ in range(netz.nl)], [[] for _ in range(netz.nl)]
    with torch.no_grad():
        for i in range(0, n, 16):
            for l, h in enumerate(netz.ausgaenge(x[i:i + 16])):
                lg = netz.kopf.logp(h.reshape(-1, netz.d))
                mp[l].append(lg.max(-1).values.exp())
                lp[l].append(lg.gather(1, y[i:i + 16].reshape(-1, 1)).squeeze(1))
    mp = torch.stack([torch.cat(a) for a in mp])           # (L, N)
    lp = torch.stack([torch.cat(a) for a in lp])
    N = mp.shape[1]
    fl, fk, nl = netz.flops_lage(), netz.kopf.flops, netz.nl
    ref = nl * fl + fk
    punkte = []
    for tau in TAUS:
        sicher = mp >= tau
        sicher[-1] = True
        ex = sicher.float().argmax(0)                       # erste sichere Lage
        bits = -lp.gather(0, ex[None]).squeeze(0).mean().item() / math.log(2)
        rel = float(((ex + 1) * (fl + fk)).float().mean()) / ref
        punkte.append({"tau": tau, "bpc": bits, "flops_anteil": rel,
                       "ausstieg_anteil": [float((ex == l).float().mean()) for l in range(nl)]})
    exit_bpc = [float(-lp[l].mean() / math.log(2)) for l in range(nl)]
    return {"kaskade": punkte, "exit_bpc": exit_bpc, "flops_ref_voll4": int(ref), "n_token_val": int(N),
            "bpc_bei_30pct": interp([(p["flops_anteil"], p["bpc"]) for p in punkte], ZIEL)}


def bauer_k(d, art, seed):
    torch.manual_seed(seed)
    return Kaskade(d, art)


def bauer_gewoehnlich(d, lagen, seed):
    torch.manual_seed(seed)
    return LM(d, lambda dd, i: FFNDicht(dd, 4 * dd, "gelu"), None, lagen=lagen)


def main(seed: int, schnell: bool = False) -> dict:
    d, tt, tf = (64, 40, 80) if schnell else (128, 250, 4000)
    zellen = [("kask_born", functools.partial(bauer_k, d, "born"), tt, tf, kaskade_auswertung),
              ("kask_softmax", functools.partial(bauer_k, d, "softmax"), tt, tf, kaskade_auswertung),
              ("voll4", functools.partial(bauer_gewoehnlich, d, 4), tt, tf, None),
              ("klein3", functools.partial(bauer_gewoehnlich, d, 3), tt, tf, None),
              ("klein2", functools.partial(bauer_gewoehnlich, d, 2), tt, tf, None)]
    z = lauf_zellen(KID, seed, schnell, zellen, __doc__)["zellen"]
    ref = z["voll4"]["flops_gesamt"]
    ctrl_punkte = [(z[k]["flops_gesamt"] / ref, z[k]["bpc_val"]) for k in ("klein2", "klein3", "voll4")]
    klein_interp = interp(ctrl_punkte, ZIEL)
    kb_, ks_ = z["kask_born"]["bpc_bei_30pct"], z["kask_softmax"]["bpc_bei_30pct"]
    # Kaskaden-Ausgang 4 und Gesamtbild
    return {"beschreibung": __doc__, "zellen": z, "kontroll_punkte_flops_anteil_bpc": ctrl_punkte, "ziel_flops_anteil": ZIEL,
            "kv_hinweis": "Auswertung rechnet übersprungene Lagen mit (optimistisch); echte Ersparnis bräuchte Zustandskopie.",
            "haupt": {"idee": kb_, "kontrollen": {"kask_softmax": ks_, "klein_interp": klein_interp}, "einheit": "bpc", "kleiner_besser": True,
                      "ziel": "bpc bei 30 % FLOP-Ersparnis (interpoliert)", "schwelle": 0.010}}


if __name__ == "__main__":
    B.rahmen(KID, main)
