# -*- coding: utf-8 -*-
"""Job w12_rekurrenz: Fastfood-Rekurrenz h_t = tanh(H·D·h_{t-1} + W x_t) gegen dichte Rekurrenz, GRU, LRU (Nachtest W12, Audit Welle 3; Protokoll v2). Tuning-Seeds, kein Befund.

VORHERSAGE: H·D ist auf Gedächtnisaufgaben mindestens so gut wie die dichte Matrix, bei O(d log d) statt O(d²). Widerlegt, wenn es bei langen Lücken klar verliert.
LITERATUR: Arjovsky et al. 2016 (unitäre RNN, Kopier- und Additionsaufgabe), Hochreiter & Schmidhuber 1997 (Addition), Jing et al. 2017 (EUNN), Le et al. 2013 (Fastfood),
  Orvieto et al. 2023 (LRU), Cho et al. 2014 (GRU). Die Wirkung ist klassisch („quanten-inspiriert“).

STUFE A (Heimregime): Kopieraufgabe (10 Symbole aus 8 Klassen, Lücke T, dann wiedergeben; Maß: Genauigkeit der 10 Ausgaben) und Additionsaufgabe (Summe zweier markierter Werte;
  Maß: MSE, Ratenniveau 0,167), T = 50/100/200/400, d = 128. Alle Arme: gleicher Kodierer und Ausleser.
  Arme: ff | ff_unit (|D| = 1) | dicht (orthogonal) | tanh_zufall (Zufallsmatrix) | gru | lru | dicht_klein (dicht, Parameter wie ff) | dicht_b (Placebo, anderer Seed).
  4000 Schritte, Batch 32 (Literaturläufe sind länger: ein Scheitern bei langen Lücken heißt nur „in diesem Budget“; Lernkurven werden mitgespeichert).
  POSITIVKONTROLLE: orthogonale dichte Matrix schlägt tanh-RNN mit Zufallsmatrix.
STUFE B: Byte-LM (2 Blöcke [Rekurrenz, FFN], Kontext 256), d = 64/128/256, gleiche Gesamtparameterzahl über die FFN-Breite. Arme: ff, ff_unit, dicht, lru, gru, dicht_b.
TUNING-PARITÄT: Lernrate je (Arm, Zelle) auf Seed 950 aus demselben Gitter (A: {1e-3, 3e-3, 1e-2}; B: {3e-3, 7e-3, 2e-2}, Wahl nach 800 Schritten), Verlängerung bei Randwahl.
Wiederaufnahme je Lauf.
Aufruf: python code/w12_rekurrenz.py --daten <ordner> --aus ergebnisse [--stufen a,b] | --vortest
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

ARME_A = ("ff", "ff_unit", "dicht", "tanh_zufall", "gru", "lru", "dicht_klein", "dicht_b")
ARME_B = ("ff", "ff_unit", "dicht", "lru", "gru", "dicht_b")
AUFGABEN = ("kopie", "addition")
LUECKEN = (50, 100, 200, 400)
GROESSEN_B = (64, 128, 256)
GITTER_A, GITTER_B = (1e-3, 3e-3, 1e-2), (3e-3, 7e-3, 2e-2)
CTX, BATCH_LM, BATCH_A = 256, 8, 32
K_KOPIE, N_SYM = 10, 8


def cfg(klein):
    if klein:
        return dict(d=32, T_a=20, T_wahl=6, T_b=10, n_eval=64, luecken=(10, 20), groessen=(16,))
    return dict(d=128, T_a=4000, T_wahl=800, T_b=4000, n_eval=1000, luecken=LUECKEN, groessen=GROESSEN_B)


# ------------------------------------------------------------------ Modelle
class VorzeichenSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        return torch.where(a >= 0, torch.ones_like(a), -torch.ones_like(a))

    @staticmethod
    def backward(ctx, g):
        return g


def hadamard(d):
    H = torch.ones(1, 1)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(d)


class Mischer(nn.Module):
    def __init__(self, d, art, lru_r):
        super().__init__()
        self.d = d
        self.art = art = "dicht" if art in ("dicht_klein", "dicht_b") else art
        if art in ("ff", "ff_unit", "dicht", "tanh_zufall"):
            self.win, self.out = nn.Linear(d, d), nn.Linear(d, d)
            if art in ("dicht", "tanh_zufall"):
                w = torch.empty(d, d)
                if art == "dicht":
                    nn.init.orthogonal_(w)
                else:
                    nn.init.normal_(w, std=1 / math.sqrt(d))
                self.wh = nn.Parameter(w)
            else:
                g = torch.Generator().manual_seed(7)
                self.a = nn.Parameter(torch.randint(0, 2, (d,), generator=g).float() * 2 - 1)
                self.register_buffer("H", hadamard(d))          # als dichte Matrix angewandt (= schnelle Transformation); gezählt wird d·log2 d
        elif art == "gru":
            self.gru = nn.GRU(d, d, batch_first=True)
        elif art == "lru":
            r = torch.empty(d).uniform_(*lru_r)
            self.nu = nn.Parameter(torch.log(-torch.log(r)))
            self.th = nn.Parameter(torch.log(torch.empty(d).uniform_(0, 2 * math.pi / 10) + 1e-4))
            self.bre, self.bim = nn.Parameter(torch.randn(d, d) / math.sqrt(2 * d)), nn.Parameter(torch.randn(d, d) / math.sqrt(2 * d))
            self.cre, self.cim = nn.Parameter(torch.randn(d, d) / math.sqrt(d)), nn.Parameter(torch.randn(d, d) / math.sqrt(d))
        else:
            raise ValueError(art)

    def forward(self, x):
        if self.art == "gru":
            return self.gru(x)[0]
        if self.art == "lru":
            T = x.shape[1]
            ll = torch.complex(-torch.exp(self.nu), torch.exp(self.th))
            gam = torch.sqrt(1 - torch.exp(2 * ll.real))
            u = torch.complex(x @ self.bre.T, x @ self.bim.T) * gam
            kern = torch.exp(torch.arange(T, dtype=torch.float32)[:, None] * ll[None, :])
            h = torch.fft.ifft(torch.fft.fft(u, n=2 * T, dim=1) * torch.fft.fft(kern, n=2 * T, dim=0)[None], dim=1)[:, :T]
            return h.real @ self.cre.T - h.imag @ self.cim.T
        u = self.win(x)
        if self.art in ("dicht", "tanh_zufall"):
            Wh = self.wh
        else:
            D = VorzeichenSTE.apply(self.a) if self.art == "ff_unit" else self.a
            Wh = D[:, None] * self.H                              # (h·D) @ H
        h = torch.zeros_like(u[:, 0])
        aus = []
        for t in range(u.shape[1]):
            h = torch.tanh(torch.addmm(u[:, t], h, Wh))
            aus.append(h)
        return self.out(torch.stack(aus, 1))


class AufgabenNetz(nn.Module):
    def __init__(self, k_ein, k_aus, d, art):
        super().__init__()
        self.enc = nn.Linear(k_ein, d)
        self.mix = Mischer(d, art, (0.99, 0.9999))
        self.r1, self.r2 = nn.Linear(d, d), nn.Linear(d, k_aus)

    def forward(self, x):
        return self.r2(F.gelu(self.r1(self.mix(F.gelu(self.enc(x))))))


class Block(nn.Module):
    def __init__(self, d, art, h):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mix = Mischer(d, art, (0.9, 0.999))
        self.f1, self.f2 = nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        x = x + self.mix(self.ln1(x))
        return x + self.f2(F.gelu(self.f1(self.ln2(x))))


class RekLM(nn.Module):
    def __init__(self, d, art, h, lagen=2):
        super().__init__()
        self.d, self.art, self.h, self.lagen = d, art, h, lagen
        self.emb = nn.Embedding(256, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.bl = nn.ModuleList([Block(d, art, h) for _ in range(lagen)])
        self.ln = nn.LayerNorm(d)

    def forward(self, idx):
        x = self.emb(idx)
        for b in self.bl:
            x = b(x)
        return self.ln(x) @ self.emb.weight.T


def nparam(m):
    return int(sum(p.numel() for p in m.parameters()))


def flops_mischer(art, d):
    """FLOPs je Zeitschritt: ff: 2 Matmuls + H (d·log2 d) + D (d); dicht: 3 Matmuls; gru: 6; lru: B, C je 2 reelle Matmuls + 8d (komplexe Rekurrenz)."""
    art = "dicht" if art in ("dicht_klein", "dicht_b", "tanh_zufall") else art
    return {"ff": 4 * d * d + int(d * math.log2(d)) + d, "ff_unit": 4 * d * d + int(d * math.log2(d)), "dicht": 6 * d * d, "gru": 12 * d * d, "lru": 8 * d * d + 8 * d}[art]


def d_fuer(art, d, k_ein, k_aus):
    """dicht_klein: Breite so, dass die Parameterzahl der von ff (Breite d) entspricht."""
    if art != "dicht_klein":
        return d
    ziel = nparam(AufgabenNetz(k_ein, k_aus, d, "ff"))
    return min(range(4, d + 1), key=lambda k: abs(nparam(AufgabenNetz(k_ein, k_aus, k, "dicht")) - ziel))


def ffn_breite(d, art, ziel):
    p0, p1 = nparam(RekLM(d, art, 8)), nparam(RekLM(d, art, 16))
    return max(8, round(8 + (ziel - p0) / ((p1 - p0) / 8)))


# ------------------------------------------------------------------ Aufgaben (Stufe A)
def kopie_batch(g, n, T):
    """Eingabe-Symbole: 0..7 Daten, 8 leer, 9 Marke. Länge T + 2·10. Ziel: am Ende die 10 Symbole."""
    sym = torch.randint(0, N_SYM, (n, K_KOPIE), generator=g)
    L = T + 2 * K_KOPIE
    x = torch.full((n, L), N_SYM, dtype=torch.long)
    x[:, :K_KOPIE] = sym
    x[:, K_KOPIE + T - 1] = N_SYM + 1
    return F.one_hot(x, N_SYM + 2).float(), sym


def addition_batch(g, n, T):
    L = T + 1
    w = torch.rand(n, L, generator=g)
    m = torch.zeros(n, L)
    i = torch.randint(0, L // 2, (n,), generator=g)
    j = torch.randint(L // 2, L, (n,), generator=g)
    m[torch.arange(n), i] = 1
    m[torch.arange(n), j] = 1
    return torch.stack([w, m], 2), (w * m).sum(1)


def verlust(netz, aufgabe, x, y):
    z = netz(x)
    if aufgabe == "kopie":
        return F.cross_entropy(z[:, -K_KOPIE:].reshape(-1, N_SYM), y.reshape(-1))
    return F.mse_loss(z[:, -1, 0] + 1.0, y)


@torch.no_grad()
def bewerte_a(netz, aufgabe, T, n, seed):
    netz.eval()
    g = torch.Generator().manual_seed(seed)
    teil = []
    for _ in range(max(1, n // 100)):
        x, y = (kopie_batch if aufgabe == "kopie" else addition_batch)(g, min(n, 100), T)
        z = netz(x)
        if aufgabe == "kopie":
            teil.append(float((z[:, -K_KOPIE:].argmax(-1) == y).float().mean()))
        else:
            teil.append(float(F.mse_loss(z[:, -1, 0] + 1.0, y)))
    return float(np.mean(teil))


def lauf_a(sp):
    c = cfg(sp["klein"])
    auf, T, art, seed = sp["aufgabe"], sp["T"], sp["arm"], sp["seed"]
    k_ein, k_aus = (N_SYM + 2, N_SYM) if auf == "kopie" else (2, 1)
    d = d_fuer(art, c["d"], k_ein, k_aus)
    s_netz = seed + (500 if art == "dicht_b" else 0)
    lr = sp["lr"]
    torch.manual_seed(s_netz * 31 + 11)
    netz = AufgabenNetz(k_ein, k_aus, d, art)
    opt = torch.optim.Adam(netz.parameters(), lr=lr)
    g = torch.Generator().manual_seed(s_netz + 5)
    lern = []
    netz.train()
    for s in range(c["T_a"]):
        x, y = (kopie_batch if auf == "kopie" else addition_batch)(g, BATCH_A, T)
        l = verlust(netz, auf, x, y)
        if not torch.isfinite(l):
            break
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
        opt.step()
        if (s + 1) % max(1, c["T_a"] // 8) == 0:
            lern.append([s + 1, float(l.detach())])
    v = bewerte_a(netz, auf, T, c["n_eval"], 100000 + seed)              # Validierungs-Stichprobe
    score = 1 - v if auf == "kopie" else v
    return {"lr": lr, "score": score if math.isfinite(score) else 1e9, "test": bewerte_a(netz, auf, T, c["n_eval"], 200000 + seed), "lernkurve": lern, "d": d,
            "param": nparam(netz), "flops_mischer_je_schritt": flops_mischer(art, d)}


# ------------------------------------------------------------------ Stufe B
def lm_netz(d, art, seed):
    ziel = nparam(RekLM(d, "ff", 4 * d))
    h = 4 * d if art == "ff" else ffn_breite(d, art, ziel)
    torch.manual_seed(seed * 31 + 11)
    return RekLM(d, art, h)


def lm_train(netz, tr, seed, T, lr):
    g = torch.Generator().manual_seed(seed + 5)
    opt = torch.optim.Adam(netz.parameters(), lr=lr)
    warm = max(1, T // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, T - warm))))
    off = torch.arange(CTX)
    netz.train()
    for _ in range(T):
        i = torch.randint(0, len(tr) - CTX - 1, (BATCH_LM,), generator=g)
        x, y = tr[i[:, None] + off].long(), tr[i[:, None] + off + 1].long()
        l = F.cross_entropy(netz(x).reshape(-1, 256), y.reshape(-1))
        if not torch.isfinite(l):
            return False
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
        opt.step()
        sched.step()
    return True


@torch.no_grad()
def lm_bpc(netz, t):
    netz.eval()
    n = (len(t) - 1) // CTX
    x, y = t[:n * CTX].long().reshape(n, CTX), t[1:n * CTX + 1].long().reshape(n, CTX)
    s = sum(float(F.cross_entropy(netz(x[i:i + 16]).reshape(-1, 256), y[i:i + 16].reshape(-1), reduction="sum")) for i in range(0, n, 16))
    return s / math.log(2) / y.numel()


def lauf_b(sp):
    c = cfg(sp["klein"])
    d, art, seed = sp["d"], sp["arm"], sp["seed"]
    tr, va, te = G.text(sp["daten"], sp["klein"])
    s_netz = seed + (500 if art == "dicht_b" else 0)
    wahl = sp.get("wahl", False)                          # Lernratenwahl (kurz) oder Messlauf
    netz = lm_netz(d, art, s_netz)
    ok = lm_train(netz, tr, s_netz, c["T_wahl"] if wahl else c["T_b"], sp["lr"])
    score = lm_bpc(netz, va) if ok else 1e9
    score = score if math.isfinite(score) else 1e9
    if wahl:
        return {"lr": sp["lr"], "score": score}
    return {"lr": sp["lr"], "score": score, "test": lm_bpc(netz, te), "val": score, "param": nparam(netz), "ffn_breite": netz.h,
            "flops_mischer_je_token": netz.lagen * flops_mischer(art, d), "flops_gesamt_je_token": netz.lagen * (flops_mischer(art, d) + 4 * d * netz.h) + 2 * 256 * d}


def lauf_alles(aus, daten, seeds, prozesse, klein, teile):
    aus = Path(aus)
    c = cfg(klein)
    teile = teile or ["a", "b"]
    erste, n = seeds[0], 0
    pf = lambda k: aus / "zwischen" / f"{k}.json"
    if "a" in teile:
        zellen = [(a, T) for a in AUFGABEN for T in c["luecken"]]
        name = lambda auf, T, arm, s: f"a_{auf}_T{T}_{arm}_s{s}"
        sp = lambda auf, T, arm, s, lr=None: dict(aufgabe=auf, T=T, arm=arm, seed=s, klein=klein, lr=lr)
        n += G.suche_parallel(lauf_a, [(name(a, T, arm, erste), sp(a, T, arm, erste)) for a, T in zellen for arm in ARME_A], GITTER_A, aus, prozesse, "A-suche", 0 if klein else 2)
        rest = []
        for a, T in zellen:
            for arm in ARME_A:
                lr = G.lies(pf(name(a, T, arm, erste)))["lr"]
                rest += [(name(a, T, arm, s), sp(a, T, arm, s, lr)) for s in seeds[1:]]
        n += G.lauf(lauf_a, rest, aus, prozesse, "A-rest")
    if "b" in teile:
        G.text(daten, klein)
        sp = lambda d, arm, s, lr=None, **kw: dict(d=d, arm=arm, seed=s, daten=str(daten), klein=klein, lr=lr, **kw)
        n += G.suche_parallel(lauf_b, [(f"bwahl_d{d}_{arm}", sp(d, arm, erste, wahl=True)) for d in c["groessen"] for arm in ARME_B], GITTER_B, aus, prozesse, "B-wahl", 0 if klein else 2)
        rest = []
        for d in c["groessen"]:
            for arm in ARME_B:
                lr = G.lies(pf(f"bwahl_d{d}_{arm}"))["lr"]
                rest += [(f"b_d{d}_{arm}_s{s}", sp(d, arm, s, lr)) for s in seeds]
        n += G.lauf(lauf_b, rest, aus, prozesse, "B-lauf")
    return n


def vortest_pruefungen(aus, pruefe):
    g = torch.Generator().manual_seed(1)
    x, y = kopie_batch(g, 4, 10)
    pruefe("Kopieraufgabe: Form und Marke", x.shape == (4, 30, 10) and bool((x[:, 19, 9] == 1).all()) and bool((x[0, :10].argmax(-1) == y[0]).all()))
    x, y = addition_batch(g, 4, 20)
    pruefe("Addition: zwei Marken, Ziel = Summe", bool((x[..., 1].sum(1) == 2).all()) and torch.allclose(y, (x[..., 0] * x[..., 1]).sum(1)))
    torch.manual_seed(1)
    m = Mischer(16, "lru", (0.9, 0.99))
    u = torch.randn(2, 12, 16)
    ll = torch.complex(-torch.exp(m.nu), torch.exp(m.th))
    lam, gam = torch.exp(ll), torch.sqrt(1 - torch.exp(2 * ll.real))
    ui = torch.complex(u @ m.bre.T, u @ m.bim.T) * gam
    h = torch.zeros(2, 16, dtype=torch.complex64)
    aus_ = []
    for t in range(12):
        h = lam * h + ui[:, t]
        aus_.append(h.real @ m.cre.T - h.imag @ m.cim.T)
    pruefe("LRU: FFT-Faltung = Rekurrenz", torch.allclose(m(u), torch.stack(aus_, 1), atol=1e-4))
    r = G.lies(Path(aus) / "zwischen" / "a_kopie_T10_dicht_klein_s959.json")
    rf = G.lies(Path(aus) / "zwischen" / "a_kopie_T10_ff_s959.json")
    pruefe("dicht_klein: Parameter nahe ff", abs(r["param"] - rf["param"]) / rf["param"] < 0.15, f"({r['param']} vs {rf['param']}, d={r['d']})")
    p = [G.lies(Path(aus) / "zwischen" / f"b_d16_{a}_s959.json")["param"] for a in ARME_B]
    pruefe("Stufe B: parametergleich", (max(p) - min(p)) / min(p) < 0.06, str(p))


def main():
    a = G.standard_argumente(__doc__.split("\n")[0])
    G.signale()
    torch.set_num_threads(1)
    if a.vortest:
        sys.exit(0 if G.vortest_rahmen("w12", lauf_alles, "auswerten_w12.py", vortest_pruefungen) else 1)
    G.log(f"Start w12_rekurrenz: Prozesse {a.prozesse}, Seeds {a.seeds}")
    lauf_alles(Path(a.aus), Path(a.daten), a.seeds, a.prozesse, False, a.stufen.split(",") if a.stufen else None)
    G.schreibe(Path(a.aus) / "fertig.json", {"seeds": a.seeds})
    G.log("FERTIG")


if __name__ == "__main__":
    main()
