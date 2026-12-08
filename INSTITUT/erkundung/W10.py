"""W10 Tensornetz-Born-Maschine als Sprachmodell (verrückt, darf schlecht ausgehen; Erkundung Welle 3, kein Befund).
Idee: Matrix-Produkt-Zustand (MPS) über die letzten L = 8 Bytes. Je Position i und Byte c eine Matrix A_i[c] (chi x chi), links ein Randvektor l,
rechts ein Ausgabetensor O (256 x chi). Amplitude des nächsten Bytes y:  psi(y | c_1..c_8) = l^T A_1[c_1] ... A_8[c_8] O[y].
Bedingte Wahrscheinlichkeit nach der Born-Regel  p(y | c) = psi(y)^2 / Summe_y' psi(y')^2,  trainiert mit Adam auf -log p.
Numerik: Vektor-Matrix-Kette (nie die volle Matrix), nach jedem Schritt auf Länge 1 normiert (kürzt sich in p heraus), Ausgabe im Log-Raum
(log(psi^2 + 1e-10), dann Kreuzentropie).
Quanten-Bild: Tensornetz-Zustand, Wahrscheinlichkeit = Betragsquadrat der Amplitude (Born-Maschine, Han et al. 2018).
Arme: mps_chi16 (ca. 0,53 M Parameter), mps_chi32 (ca. 2,1 M)                              <- Idee
  tf_chi16, tf_chi32: Decoder-Transformer (4 Lagen, 4 Köpfe, FFN 4d GELU, gebundene Ausgabe), Kontext 8, Breite d so gewählt, dass die Parameterzahl der des
                      jeweiligen MPS möglichst nahe kommt                                  <- Kontrolle 1
  ngramm_k1 (Bigramm), ngramm_k2..k8: interpolierte Witten-Bell-Glättung über alle Ordnungen bis k (Unigramm mit Laplace-Glättung) <- Kontrolle 2
Gleiche Aufgabe für alle: vorhersage des 9. Bytes aus genau den 8 vorherigen (gleitende Fenster über die ersten 65536 Validierungsbytes), bpc.
Der Transformer wird auf allen 8 Positionen eines Fensters trainiert (mehr Signal, die härtere Kontrolle) und nur am letzten Ausgang bewertet.
Lernrate je Arm gewählt (kurzes Gitter, Validierung). Bewertet wird die beste Validierungsmarke (alle T/8 Schritte geprüft), ebenso für die Kontrollen.
Hauptvergleich: bestes MPS gegen die besten Kontrollen (Transformer gleicher Parameter, bestes n-Gramm), bpc. Schwelle 0,010 bpc. Vorab-P 10 %.
Wirkung klassisch (I-038). FLOPs je vorhergesagtes Byte ausgewiesen (MPS: 8 * 2 chi^2 + 2 * 256 chi).
Rechenzeit je Seed auf 1 Kern: ca. 25 Minuten (4000 Schritte; MPS chi16 ca. 3, chi32 ca. 5, Transformer ca. 3 und 13 Min, n-Gramme Sekunden).
Batch: MPS 1024 Fenster, Transformer 128 Fenster x 8 Positionen (gleich viele Zielbytes).
Aufruf: python3 erkundung/W10.py --seed 950 [--schnell]   ->   erkundung/roh/W10_s<seed>.json"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
from _bytelm import FFNDicht, Lage  # noqa: E402

KID = "W10"
L = 8
VAL_N = 65536


# ------------------------------------------------------------------ Modelle
class MPS(nn.Module):
    def __init__(self, chi, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.chi = chi
        eye = torch.eye(chi)[None, None].expand(L, 256, chi, chi)
        self.A = nn.Parameter(eye + 0.3 / math.sqrt(chi) * torch.randn(L, 256, chi, chi, generator=g))
        self.l = nn.Parameter(torch.randn(chi, generator=g) / math.sqrt(chi))
        self.O = nn.Parameter(torch.randn(256, chi, generator=g) / math.sqrt(chi))
        self.flops = L * 2 * chi * chi + 2 * 256 * chi

    def logits(self, c):
        """c: (N, 8) Bytes (älteste zuerst). Rückgabe log(psi^2 + eps): softmax davon = Born-Verteilung."""
        v = self.l.expand(c.shape[0], self.chi)
        for i in range(L):
            v = torch.bmm(v[:, None, :], self.A[i][c[:, i]]).squeeze(1)
            v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
        psi = v @ self.O.T
        return torch.log(psi * psi + 1e-10)

    def loss(self, w):                      # w: (N, 9)
        return F.cross_entropy(self.logits(w[:, :L]), w[:, L])

    def vorhersage(self, w):
        return self.logits(w[:, :L])


class TF(nn.Module):
    def __init__(self, d, lagen=4):
        super().__init__()
        self.d = d
        self.emb, self.pos = nn.Embedding(256, d), nn.Embedding(L, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.bl = nn.ModuleList([Lage(d, 4, FFNDicht(d, 4 * d, "gelu")) for _ in range(lagen)])
        self.ln = nn.LayerNorm(d)
        self.flops = lagen * (8 * d * d + 4 * L * d + 16 * d * d) + 2 * 256 * d

    def alle(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))
        for b in self.bl:
            h = b(h)
        return self.ln(h) @ self.emb.weight.T

    def loss(self, w):                      # alle 8 Positionen: Eingang w[:, :8], Ziele w[:, 1:9]
        return F.cross_entropy(self.alle(w[:, :L]).reshape(-1, 256), w[:, 1:].reshape(-1))

    def vorhersage(self, w):
        return self.alle(w[:, :L])[:, -1]


def tf_breite(ziel_param):
    """Breite d (Vielfaches von 8), deren 4-Lagen-Transformer die Parameterzahl am nächsten an ziel_param liegt."""
    best = None
    for d in range(32, 400, 8):
        n = sum(p.numel() for p in TF(d).parameters())
        if best is None or abs(n - ziel_param) < abs(best[1] - ziel_param):
            best = (d, n)
    return best[0]


# ------------------------------------------------------------------ Training / Bewertung
def fenster(text, idx):
    return text[idx[:, None] + torch.arange(L + 1)].long()


def val_fenster(va):
    n = min(VAL_N, len(va) - L - 1)
    return va.long().unfold(0, L + 1, 1)[:n]


def bpc_modell(m, W):
    m.eval()
    s = 0.0
    with torch.no_grad():
        for i in range(0, len(W), 4096):
            w = W[i:i + 4096]
            s += float(F.cross_entropy(m.vorhersage(w), w[:, L], reduction="sum"))
    m.train()
    return s / len(W) / math.log(2)


def trainiere(bau, lr, seed, T, batch, tr, W, evals=8):
    torch.manual_seed(seed)
    m = bau()
    g = torch.Generator().manual_seed(seed + 5)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    warm = max(1, T // 20)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, T - warm))))
    t0 = time.time()
    verlauf = []
    m.train()
    for s in range(T):
        w = fenster(tr, torch.randint(0, len(tr) - L - 1, (batch,), generator=g))
        l = m.loss(w)
        if not torch.isfinite(l):
            return {"bpc_val_best": 8.0, "bpc_val_final": 8.0, "instabil": True}, m
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        if (s + 1) % max(1, T // evals) == 0:
            verlauf.append((s + 1, bpc_modell(m, W)))
    return {"bpc_val_best": min(b for _, b in verlauf), "bpc_val_final": verlauf[-1][1], "verlauf": verlauf, "instabil": False,
            "sekunden_training": time.time() - t0}, m


def arm(name, bau, gitter, seed, tt, tf, batch, tr, W):
    tun = {}
    for lr in gitter:
        r, _ = trainiere(bau, lr, seed, tt, batch, tr, W, evals=1)
        tun[lr] = r["bpc_val_final"]
    lr = min(tun, key=tun.get)
    r, m = trainiere(bau, lr, seed, tf, batch, tr, W)
    r.update(lr=lr, tuning_val_bpc={str(k): v for k, v in tun.items()}, param=int(sum(p.numel() for p in m.parameters())),
             flops_je_byte=int(m.flops), T_tune=tt, T_fin=tf, batch=batch)
    print(f"[{KID} s{seed}] {name}: lr={lr} best={r['bpc_val_best']:.4f} final={r['bpc_val_final']:.4f} ({r.get('sekunden_training', 0):.0f}s)", flush=True)
    return r


# ------------------------------------------------------------------ n-Gramm (Witten-Bell, interpoliert)
@np.errstate(over="ignore")
def ngramm(tr, W, K):
    """bpc des Ziels W[:, 8] unter der interpolierten Witten-Bell-Verteilung mit Kontextlängen 0..K. Gibt Liste bpc je k = 0..K zurück."""
    M = np.uint64(0x9E3779B97F4A7C15)
    t = tr.numpy().astype(np.uint64)
    n = len(t)
    cnt = np.bincount(t.astype(np.int64), minlength=256).astype(np.float64)
    p = (cnt + 1) / (cnt.sum() + 256)
    Wn = W.numpy().astype(np.uint64)
    y = Wn[:, L].astype(np.int64)
    prob = p[y]
    ergebnis = [float(-np.log2(prob).mean())]
    Ht = np.zeros(n, np.uint64)           # Hash der k Bytes vor Position t
    He = np.zeros(len(W), np.uint64)
    mk = np.uint64(1)
    for k in range(1, K + 1):
        mk = mk * M
        Ht[k:] += (t[:n - k] + np.uint64(1)) * mk                       # Byte im Abstand k
        He += (Wn[:, L - k] + np.uint64(1)) * mk
        key = Ht[k:]                                                     # Kontexte der Positionen t >= k
        ty = t[k:]
        uk, ukc = np.unique(key, return_counts=True)                     # c(h)
        pk = key * np.uint64(256) + ty
        pu, pidx, pc = np.unique(pk, return_index=True, return_counts=True)
        uh, uhc = np.unique(key[pidx], return_counts=True)               # u(h) = verschiedene Nachfolger

        def nachschlag(keys, werte, q):
            i = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
            return np.where(keys[i] == q, werte[i], 0).astype(np.float64)
        c, u = nachschlag(uk, ukc, He), nachschlag(uh, uhc, He)
        cy = nachschlag(pu, pc, He * np.uint64(256) + y.astype(np.uint64))
        prob = np.where(c > 0, (cy + u * prob) / np.maximum(c + u, 1), prob)
        ergebnis.append(float(-np.log2(prob).mean()))
    return ergebnis


def main(seed: int, schnell: bool = False) -> dict:
    tr, va, _ = B.ss.daten(schnell)
    W = val_fenster(va)
    if schnell:
        chis, tt, tf, bm, bt = (16,), 20, 60, 256, 64
        mps_gitter, tf_gitter = (3e-3, 1e-2), (2.5e-3, 6e-3)
    else:
        chis, tt, tf, bm, bt = (16, 32), 300, 4000, 1024, 128
        mps_gitter, tf_gitter = (1e-3, 3e-3, 1e-2, 3e-2), (1e-3, 2.5e-3, 6e-3)
    arme = {}
    for chi in chis:
        arme[f"mps_chi{chi}"] = arm(f"mps_chi{chi}", lambda chi=chi: MPS(chi, seed), mps_gitter, seed, tt, tf, bm, tr, W)
        ziel = arme[f"mps_chi{chi}"]["param"]
        d = tf_breite(ziel)
        arme[f"tf_chi{chi}"] = arm(f"tf_chi{chi}", lambda d=d: TF(d), tf_gitter, seed, tt, tf, bt, tr, W)
        arme[f"tf_chi{chi}"]["breite_d"] = d
    ng = ngramm(tr, W, 8)
    arme["ngramm"] = {f"k{k}": ng[k] for k in range(len(ng))}
    best_ng_k = min(range(1, len(ng)), key=lambda k: ng[k])
    mps = {a: arme[a]["bpc_val_best"] for a in arme if a.startswith("mps")}
    kon = {a: arme[a]["bpc_val_best"] for a in arme if a.startswith("tf")}
    kon.update({"ngramm_bigramm": ng[1], f"ngramm_beste_k{best_ng_k}": ng[best_ng_k]})
    return {"beschreibung": __doc__, "arme": arme, "unigramm_bpc": ng[0], "n_val_fenster": len(W),
            "haupt": {"idee": min(mps.values()), "idee_arm": min(mps, key=mps.get), "kontrollen": kon, "einheit": "bpc", "kleiner_besser": True,
                      "schwelle": 0.010}}


if __name__ == "__main__":
    B.rahmen(KID, main)
