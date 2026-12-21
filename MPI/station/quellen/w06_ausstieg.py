# -*- coding: utf-8 -*-
"""Job w06_ausstieg: Born-Sicherheit Σp² NUR als Ausstiegskriterium an einem softmax-trainierten Netz (Nachtest W06, Audit Welle 3; Protokoll v2). Tuning-Seeds, kein Befund.

VORHERSAGE: Bei gleichem Netz liefert Σp² (Born-Kollisionswahrscheinlichkeit) eine bessere bpc-FLOP-Front als max p. Widerlegt, wenn gleichauf oder schlechter (Grenze 0,010 bpc).

LITERATUR (bekannte Kriterien; Σp² ist die Kollisionswahrscheinlichkeit = exp(-Rényi-2-Entropie) bzw. 1 - Gini-Unreinheit):
  - Teerapittayanon et al. 2016, BranchyNet (arXiv:1709.01686): Entropie-Schwelle.   - Huang et al. 2018, MSDNet (ICLR): max p.
  - Xin et al. 2020, DeeBERT (ACL): Entropie.   - Schwartz et al. 2020 (ACL): kalibriertes max p.   - Guo et al. 2017 (ICML): Temperatur-Kalibrierung.
  - Feng et al. 2020, DeepGini (ISSTA): 1 - Σp² als Unsicherheitsmaß.   - Rényi 1961: Entropie der Ordnung 2.

NETZ (ein Netz, nur Auswertung der Kriterien): Byte-LM, 4 Lagen, eigener Kopf je Lage (LayerNorm + Linear), Verluste gewichtet 1:2:3:4, mit Softmax trainiert. Größen d = 64 und 128.
KRITERIEN (größer = sicherer, Ausstieg an der ersten Lage mit Wert >= tau): maxp | sp2 (Idee) | entropie (-H) | z2 (max z²/Σz² der Logits) | zufall | orakel (log p_l(y) - log p_4(y), obere Schranke);
  maxp_T / sp2_T / entropie_T: dieselben mit je Lage auf der Validierung angepasster Temperatur.
KONTROLLEN: Modelle mit 2, 3, 4 Lagen und einem Kopf (FLOP-Interpolation); PLACEBO: zweite Kaskade mit anderem Seed (max p) = Rauschniveau.
BETRIEBSPUNKTE: 10/20/30/40/50 % Ersparnis (tau-Reihe fein, linear interpoliert; FLOPs inkl. jeder Kopfauswertung).
TUNING-PARITÄT: Lernrate je Netz auf Seed 950 aus demselben Gitter {1e-3, 3e-3, 1e-2}, Verlängerung bei Randwahl; die Kriterien selbst haben keine Hyperparameter.
Wiederaufnahme je Netz und Seed.
Aufruf: python code/w06_ausstieg.py --daten <ordner> --aus ergebnisse [--stufen d64,d128] | --vortest
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import station_gemeinsam as G  # noqa: E402

CTX, BATCH = 128, 8
GITTER = (1e-3, 3e-3, 1e-2)
GROESSEN = (64, 128)
NETZE = ("kask", "kask_b", "klein2", "klein3", "voll4")          # kask_b = Placebo (anderer Seed)
KRITERIEN = ("maxp", "sp2", "entropie", "z2", "zufall", "orakel", "maxp_T", "sp2_T", "entropie_T")
ERSPARNIS = (0.10, 0.20, 0.30, 0.40, 0.50)
TEMPERATUREN = tuple(float(t) for t in np.exp(np.linspace(math.log(0.5), math.log(3.0), 25)))


class Lage(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, 4, C // 4).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C))
        return x + self.f2(F.gelu(self.f1(self.ln2(x))))


class Netz(nn.Module):
    """lagen Lagen; koepfe = 'alle' (eigener Kopf je Lage) oder 'letzter'."""

    def __init__(self, d, lagen, alle):
        super().__init__()
        self.d, self.nl, self.alle = d, lagen, alle
        self.emb, self.pos = nn.Embedding(256, d), nn.Embedding(CTX, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.bl = nn.ModuleList([Lage(d) for _ in range(lagen)])
        k = lagen if alle else 1
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(k)])
        self.kopf = nn.ModuleList([nn.Linear(d, 256) for _ in range(k)])
        for m in self.kopf:
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.emb(idx) + self.pos(torch.arange(idx.shape[1]))
        aus = []
        for i, b in enumerate(self.bl):
            x = b(x)
            if self.alle:
                aus.append(self.kopf[i](self.ln[i](x)))
        return aus if self.alle else [self.kopf[0](self.ln[0](x))]


def flops(d):
    """(je Lage, je Kopfprüfung): qkv 6d², proj 2d², Attention 4·(ctx/2)·d, FFN 16d²; Kopf 2·256·d."""
    return 8 * d * d + 4 * (CTX // 2) * d + 16 * d * d, 2 * 256 * d


def kriterium_ops():
    """Zusätzliche Rechenoperationen je Prüfung über die Kopf-Logits hinaus (V = 256): exp, Add, Mul, log."""
    V = 256
    return {"maxp": 3 * V, "sp2": 5 * V, "entropie": 6 * V, "z2": 3 * V, "zufall": 1}


def fenster(t):
    n = (len(t) - 1) // CTX
    return t[:n * CTX].long().reshape(n, CTX), t[1:n * CTX + 1].long().reshape(n, CTX)


def trainiere(netz, tr, seed, T, lr):
    g = torch.Generator().manual_seed(seed + 5)
    opt = torch.optim.Adam(netz.parameters(), lr=lr)
    warm = max(1, T // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, T - warm))))
    gew = [i + 1 for i in range(netz.nl)] if netz.alle else [1]
    off = torch.arange(CTX)
    netz.train()
    for _ in range(T):
        i = torch.randint(0, len(tr) - CTX - 1, (BATCH,), generator=g)
        x, y = tr[i[:, None] + off].long(), tr[i[:, None] + off + 1].long().reshape(-1)
        l = sum(w * F.cross_entropy(z.reshape(-1, 256), y) for w, z in zip(gew, netz(x))) / sum(gew)
        if not torch.isfinite(l):
            return False
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
        opt.step()
        sched.step()
    return True


@torch.no_grad()
def logits_aller(netz, t):
    """(Köpfe, N, 256) und Ziele (N,)."""
    netz.eval()
    x, y = fenster(t)
    teile = [netz(x[i:i + 16]) for i in range(0, len(x), 16)]
    L = torch.stack([torch.cat([a[l].reshape(-1, 256) for a in teile]) for l in range(len(teile[0]))])
    return L, y.reshape(-1)


def bpc_letzter(netz, t):
    L, y = logits_aller(netz, t)
    return float(F.cross_entropy(L[-1], y)) / math.log(2)


def werte(L, y, temps, seed):
    """Sicherheitswerte je Kriterium (Lagen, N) und log p(y) je Lage (aus den unveränderten Softmax-Ausgaben)."""
    lp = F.log_softmax(L, -1)
    p = lp.exp()
    lpy = lp.gather(2, y.expand(L.shape[0], -1)[..., None]).squeeze(-1)
    q = F.log_softmax(L / torch.tensor(temps)[:, None, None], -1)
    qe = q.exp()
    z2 = L * L
    g = torch.Generator().manual_seed(seed + 99)
    W = {"maxp": p.amax(-1), "sp2": (p * p).sum(-1), "entropie": (p * lp).sum(-1), "z2": z2.amax(-1) / z2.sum(-1).clamp(min=1e-12),
         "zufall": torch.rand(lpy.shape, generator=g), "orakel": lpy - lpy[-1], "maxp_T": qe.amax(-1), "sp2_T": (qe * qe).sum(-1), "entropie_T": (qe * q).sum(-1)}
    return W, lpy


def kurve(wert, lpy, d, n_tau=400):
    """Punkte (FLOP-Anteil relativ zu 4 Lagen + 1 Kopf, bpc) über tau = Quantile der Werte."""
    fl, fk = flops(d)
    ref = len(wert) * fl + fk
    v = wert[:-1].reshape(-1)
    q = np.quantile(v.numpy(), np.linspace(0, 1, n_tau))
    punkte = []
    for tau in [-math.inf] + list(q) + [math.inf]:
        sicher = wert >= float(tau)
        sicher[-1] = True
        ex = sicher.float().argmax(0)
        punkte.append((float((ex + 1).float().mean()) * (fl + fk) / ref, float(-lpy.gather(0, ex[None]).mean()) / math.log(2)))
    return sorted(set(punkte))


def bei(punkte, anteil):
    """Lineare Interpolation; None außerhalb."""
    if anteil < punkte[0][0] - 1e-9 or anteil > punkte[-1][0] + 1e-9:
        return None
    xs, ys = zip(*punkte)
    return float(np.interp(anteil, xs, ys))


def temperaturen(netz, va):
    L, y = logits_aller(netz, va)
    return [min(TEMPERATUREN, key=lambda t: float(F.cross_entropy(L[l] / t, y))) for l in range(L.shape[0])]


def cfg(klein):
    return dict(T=40) if klein else dict(T=8000)


def aufgabe(sp):
    d, art, seed = sp["d"], sp["netz"], sp["seed"]
    tr, va, te = G.text(sp["daten"], sp["klein"])
    lagen = {"kask": 4, "kask_b": 4, "klein2": 2, "klein3": 3, "voll4": 4}[art]
    alle = art.startswith("kask")
    s_netz = seed + (500 if art == "kask_b" else 0)
    lr = sp["lr"]
    torch.manual_seed(s_netz)
    n = Netz(d, lagen, alle)
    ok = trainiere(n, tr, s_netz, cfg(sp["klein"])["T"], lr)
    score = bpc_letzter(n, va) if ok else 1e9
    score = score if math.isfinite(score) else 1e9
    fl, fk = flops(d)
    out = {"lr": lr, "score": score, "bpc_test": bpc_letzter(n, te), "param": sum(p.numel() for p in n.parameters()),
           "flops_voll": lagen * fl + fk, "flops_anteil_voll4": (lagen * fl + fk) / (4 * fl + fk)}
    if alle:
        temps = temperaturen(n, va)
        L, y = logits_aller(n, te)
        W, lpy = werte(L, y, temps, seed)
        out["bpc_je_lage"] = [float(-lpy[l].mean()) / math.log(2) for l in range(4)]
        out["temperaturen"] = temps
        out["kriterien"] = {}
        for k in (("maxp",) if art == "kask_b" else KRITERIEN):
            pk = kurve(W[k], lpy, d)
            out["kriterien"][k] = {f"{int(s * 100)}": bei(pk, 1 - s) for s in ERSPARNIS}
        out["kriterium_ops"] = kriterium_ops()
    return out


def lauf_alles(aus, daten, seeds, prozesse, klein, teile):
    aus = Path(aus)
    groessen = [d for d in GROESSEN if not teile or f"d{d}" in teile]
    if klein:
        groessen = [32]
    erste = seeds[0]
    G.text(daten, klein)
    sp = lambda d, a, s, lr=None: dict(d=d, netz=a, seed=s, daten=str(daten), klein=klein, lr=lr)
    n = G.suche_parallel(aufgabe, [(f"d{d}_{a}_s{erste}", sp(d, a, erste)) for d in groessen for a in NETZE], GITTER, aus, prozesse, "suche", 0 if klein else 2)
    rest = []
    for d in groessen:
        for a in NETZE:
            lr = G.lies(aus / "zwischen" / f"d{d}_{a}_s{erste}.json")["lr"]
            rest += [(f"d{d}_{a}_s{s}", sp(d, a, s, lr)) for s in seeds[1:]]
    return n + G.lauf(aufgabe, rest, aus, prozesse, "rest")


def vortest_pruefungen(aus, pruefe):
    r = G.lies(Path(aus) / "zwischen" / "d32_kask_s959.json")
    k = r["kriterien"]
    pruefe("Kurve liefert Werte für alle Kriterien", all(k[c]["20"] is not None for c in KRITERIEN), str({c: k[c]["20"] for c in ("maxp", "sp2", "orakel")}))
    pruefe("Orakel nicht schlechter als Zufall", k["orakel"]["30"] <= k["zufall"]["30"] + 1e-6)
    # Nie früh aussteigen = letzte Lage
    wert = torch.zeros(4, 7)
    lpy = -torch.arange(1, 29, dtype=torch.float32).reshape(4, 7) / 10
    pk = kurve(wert - 1, lpy, 32)
    fl, fk = flops(32)
    pruefe("Kurve: Endpunkt 'nie früh' = volle Tiefe", abs(pk[-1][0] - 4 * (fl + fk) / (4 * fl + fk)) < 1e-9)


def main():
    a = G.standard_argumente(__doc__.split("\n")[0])
    G.signale()
    torch.set_num_threads(1)
    if a.vortest:
        sys.exit(0 if G.vortest_rahmen("w06", lauf_alles, "auswerten_w06.py", vortest_pruefungen) else 1)
    G.log(f"Start w06_ausstieg: Prozesse {a.prozesse}, Seeds {a.seeds}")
    lauf_alles(Path(a.aus), Path(a.daten), a.seeds, a.prozesse, False, a.stufen.split(",") if a.stufen else None)
    G.schreibe(Path(a.aus) / "fertig.json", {"seeds": a.seeds})
    G.log("FERTIG")


if __name__ == "__main__":
    main()
