# -*- coding: utf-8 -*-
"""Job w14_ausduennen: Ausdünnen nach Born-Beitrag a²·‖w_aus‖² gegen bekannte Kriterien (Nachtest W14, Audit Welle 3; Bewertungsprotokoll v2). Tuning-Seeds, kein Befund.

VORHERSAGE (vor dem Lauf): a²·‖w_aus‖² schlägt Betrag, Gewicht, Zufall und die bekannten Kriterien bei jeder Stufe, mit und ohne Nachtraining.
Widerlegt, wenn er nach Nachtraining gleichauf mit der besten bekannten Methode ist (Grenze 0,5 pp bzw. 0,010 bpc).

LITERATUR (das Kriterium ist klassisch bekannt, „quanten-inspiriert“ ist nur die Lesart als Born-Gewicht mal ausgehende Energie):
  - Molchanov et al. 2017, „Pruning Convolutional Neural Networks for Resource Efficient Inference“ (ICLR; arXiv:1611.06440): Taylor 1. Ordnung |a·dL/da|.
  - Molchanov et al. 2019, „Importance Estimation for Neural Network Pruning“ (CVPR; arXiv:1906.10771): quadrierte Taylor-Wichtigkeit.
  - a²·‖w_aus‖² = E‖w_aus·a‖² ist der erwartete quadratische Beitrag des Neurons zur Eingabe der nächsten Schicht (Rekonstruktionsfehler beim Entfernen);
    verwandt: Jiang et al. 2018 (IJCAI, nichtlinearer Rekonstruktionsfehler je Schicht), Luo et al. 2017 (ThiNet), Sun et al. 2023 (Wanda: |w| x Aktivierungsnorm, je Gewicht).
  - Gewichtsnormen: Li et al. 2017, „Pruning Filters for Efficient ConvNets“ (arXiv:1608.08710).

ARME (je Schicht einmalig geschnitten, Statistik am unausgedünnten Netz): a2_w2 (Idee) | a2 | aktiv_betrag |a| | betrag_ein (L1 eingehend, Li 2017) |
  gewicht_ein_aus (‖w_ein‖·‖w_aus‖) | a_w (|a|·‖w_aus‖) | taylor (|a·dL/da|) | zufall | taylor_placebo (taylor mit anderer Statistik-Stichprobe und anderem Nachtrainings-Zufall:
  Rauschniveau) | klein_neu (gleich kleines Netz von Grund auf, gleiche Trainingsdauer).
STUFEN 25/50/62,5/75/87,5 %, ohne und mit Nachtraining (MLP 2 Epochen, LM 500 Schritte). AUFGABEN: MNIST und Fashion (MLP 784-512-512-10), FFN des Byte-LM (d = 64 und 128).
TUNING-PARITÄT: Basis-Lernrate und je (Arm, Stufe) die Nachtrainings-Lernrate auf Seed 950 (Validierung) aus DEMSELBEN Gitter, Verlängerung bei Randwahl; andere Seeds nutzen die Wahl.
POSITIVKONTROLLE: 25 % zusätzliche Neuronen mit Ausgangsgewichten 0 (Funktion unverändert) müssen von Kriterien mit w_aus bzw. Taylor zuerst fallen (schon tote Neuronen zählen als gleich nutzlos).
KOSTEN: FLOPs, Parameter, Bytes (fp32) je Stufe; die Auswahl-Statistik (ein Durchlauf über 10 000 Bilder bzw. 64 Fenster) kostet bei a2/a2_w2/a_w nur vorwärts, bei taylor zusätzlich rückwärts.

Phasen: basis (Netze je Aufgabe/Seed) -> suche (Seed 950: je Arm/Stufe Lernratensuche) -> rest (übrige Seeds). Wiederaufnahme je Aufgabe.
Aufruf: python code/w14_ausduennen.py --daten <ordner> --aus ergebnisse [--seeds ...] [--stufen mnist,fashion_mnist,lm64,lm128] [--prozesse 72] | --vortest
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

AUFGABEN = ("mnist", "fashion_mnist", "lm64", "lm128")
STUFEN = (0.25, 0.5, 0.625, 0.75, 0.875)
ARME = ("a2_w2", "a2", "aktiv_betrag", "betrag_ein", "gewicht_ein_aus", "a_w", "taylor", "zufall", "taylor_placebo")
BASIS_GITTER = {"mlp": (3e-4, 1e-3, 3e-3), "lm": (1e-3, 3e-3, 1e-2)}
NACH_GITTER = (1e-4, 3e-4, 1e-3, 3e-3)
CTX, BATCH = 128, 8


def cfg(klein):
    if klein:
        return dict(h=64, ep=1, ep_nach=1, lm_T=40, lm_nach=10, stufen=(0.25, 0.75), stat_n=300, stat_f=2, val_b=4096)
    return dict(h=512, ep=15, ep_nach=2, lm_T=4000, lm_nach=500, stufen=STUFEN, stat_n=10000, stat_f=8, val_b=65536)


# ------------------------------------------------------------------ Modelle
class MLP(nn.Module):
    def __init__(self, h1, h2, din=784):
        super().__init__()
        self.l = nn.ModuleList([nn.Linear(din, h1), nn.Linear(h1, h2), nn.Linear(h2, 10)])
        self.masken = [torch.ones(h1), torch.ones(h2)]
        self.merk = None

    def forward(self, x):
        for i in range(2):
            a = F.relu(self.l[i](x))
            if self.merk is not None:
                a.retain_grad()
                self.merk.append(a)
            x = a * self.masken[i]
        return self.l[2](x)

    def schichten(self):
        return [(self.l[0].weight, self.l[1].weight), (self.l[1].weight, self.l[2].weight)]


class FFN(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.a, self.b = nn.Linear(d, f), nn.Linear(f, d)
        self.maske = torch.ones(f)
        self.merk = None

    def forward(self, x):
        a = F.gelu(self.a(x))
        if self.merk is not None:
            a.retain_grad()
            self.merk.append(a)
        return self.b(a * self.maske)


class Block(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = FFN(d, f)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(B, T, 3, 4, C // 4).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, C))
        return x + self.ffn(self.ln2(x))


class LM(nn.Module):
    def __init__(self, d, f, lagen=4):
        super().__init__()
        self.d, self.f = d, f
        self.emb, self.pos = nn.Embedding(256, d), nn.Embedding(CTX, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.bl = nn.ModuleList([Block(d, f) for _ in range(lagen)])
        self.ln = nn.LayerNorm(d)

    def forward(self, idx):
        x = self.emb(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.bl:
            x = b(x)
        return self.ln(x) @ self.emb.weight.T

    def ffns(self):
        return [b.ffn for b in self.bl]


# ------------------------------------------------------------------ Training / Auswertung
def _plan(opt, n):
    warm = max(1, n // 20)
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, n - warm))))


def train_mlp(netz, x, y, seed, ep, lr, bs=128):
    n = ep * math.ceil(len(x) / bs)
    opt = torch.optim.Adam(netz.parameters(), lr=lr)
    sched = _plan(opt, n)
    netz.train()
    for e in range(ep):
        p = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed * 7919 + e))
        for k in range(math.ceil(len(x) / bs)):
            b = p[k * bs:(k + 1) * bs]
            l = F.cross_entropy(netz(x[b]), y[b])
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
            sched.step()


@torch.no_grad()
def acc(netz, x, y):
    netz.eval()
    return float((netz(x).argmax(1) == y).float().mean())


def train_lm(netz, tr, seed, T, lr):
    g = torch.Generator().manual_seed(seed + 5)
    opt = torch.optim.Adam(netz.parameters(), lr=lr)
    sched = _plan(opt, T)
    netz.train()
    off = torch.arange(CTX)
    for _ in range(T):
        i = torch.randint(0, len(tr) - CTX - 1, (BATCH,), generator=g)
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
def bpc(netz, t):
    netz.eval()
    n = (len(t) - 1) // CTX
    x, y = t[:n * CTX].long().reshape(n, CTX), t[1:n * CTX + 1].long().reshape(n, CTX)
    s = sum(float(F.cross_entropy(netz(x[i:i + 16]).reshape(-1, 256), y[i:i + 16].reshape(-1), reduction="sum")) for i in range(0, n, 16))
    return s / math.log(2) / y.numel()


# ------------------------------------------------------------------ Statistik und Wichtigkeit
def statistik(netz, art, daten, sp, c, variante):
    """Sammelt je ausdünnbarer Schicht: sum |a|, a², |a·dL/da| je Neuron. variante verschiebt die Stichprobe (Placebo)."""
    netz.eval()
    merks = []
    if art == "mlp":
        x, y = G.bilder(daten, sp["aufgabe"], sp["klein"])[:2]
        n, bs = min(c["stat_n"], len(x) // 2), 1000
        start = variante * n
        netz.merk = []
        for i in range(start, start + n, bs):
            F.cross_entropy(netz(x[i:i + bs][:start + n - i]), y[i:i + bs][:start + n - i], reduction="sum").backward()
            merks.append(netz.merk)
            netz.merk = []
        netz.merk = None
    else:
        tr = G.text(daten, sp["klein"])[0]
        g = torch.Generator().manual_seed(sp["seed"] + 77 + 1000 * variante)
        for f in netz.ffns():
            f.merk = []
        for _ in range(c["stat_f"]):
            i = torch.randint(0, len(tr) - CTX - 1, (8,), generator=g)
            x, y = tr[i[:, None] + torch.arange(CTX)].long(), tr[i[:, None] + torch.arange(CTX) + 1].long()
            F.cross_entropy(netz(x).reshape(-1, 256), y.reshape(-1), reduction="sum").backward()
            merks.append([f.merk.pop() for f in netz.ffns()])
        for f in netz.ffns():
            f.merk = None
    stats = []
    for i in range(len(merks[0])):
        ab = a2 = ta = 0.0
        n = 0
        for m in merks:
            a = m[i]
            g_ = a.grad.reshape(-1, a.shape[-1])
            a = a.detach().reshape(-1, a.shape[-1])
            ab, a2, ta, n = ab + a.abs().sum(0), a2 + (a * a).sum(0), ta + (a * g_).abs().sum(0), n + len(a)
        stats.append({"abs": ab / n, "a2": a2 / n, "taylor": ta / n})
    netz.zero_grad(set_to_none=True)
    return stats


def schichten(netz, art):
    return netz.schichten() if art == "mlp" else [(f.a.weight, f.b.weight) for f in netz.ffns()]


def wichtigkeit(arm, st, w_ein, w_aus, gen):
    """Je Neuron, größer = wichtiger. w_ein (f, din), w_aus (dout, f)."""
    wa = w_aus.detach().norm(dim=0)
    if arm == "a2_w2":
        return st["a2"] * wa ** 2
    if arm == "a2":
        return st["a2"]
    if arm == "aktiv_betrag":
        return st["abs"]
    if arm == "betrag_ein":
        return w_ein.detach().abs().sum(1)
    if arm == "gewicht_ein_aus":
        return w_ein.detach().norm(dim=1) * wa
    if arm == "a_w":
        return st["abs"] * wa
    if arm in ("taylor", "taylor_placebo"):
        return st["taylor"]
    if arm == "zufall":
        return torch.rand(len(st["a2"]), generator=gen)
    raise ValueError(arm)


def maske_aus(w, anteil):
    m = torch.ones(len(w))
    m[torch.argsort(w, stable=True)[:int(round(anteil * len(w)))]] = 0.0
    return m


def setze_masken(netz, art, masken):
    if art == "mlp":
        netz.masken = masken
    else:
        for f, m in zip(netz.ffns(), masken):
            f.maske = m


def kosten(art, sp, c, k):
    """FLOPs (Vorwärts, 2 je MAC) und Parameter mit k verbleibenden Neuronen je Schicht."""
    if art == "mlp":
        h1, h2 = k
        return {"flops": 2 * (784 * h1 + h1 * h2 + h2 * 10), "param": 785 * h1 + (h1 + 1) * h2 + (h2 + 1) * 10}
    d = sp["d"]
    rest = sum(k)
    n_lm = sum(p.numel() for p in LM(d, 1).parameters()) - 4 * (2 * d + 1 + d)
    return {"flops": 2 * (4 * (4 * d * d) + 2 * d * rest + 256 * d), "param": n_lm + 4 * d + rest * (2 * d + 1)}


def art_von(aufgabe):
    return "lm" if aufgabe.startswith("lm") else "mlp"


def neues_netz(sp, c, k=None):
    if art_von(sp["aufgabe"]) == "mlp":
        return MLP(*(k or (c["h"], c["h"])))
    d = sp["d"]
    return LM(d, k or 4 * d)


def messe_netz(netz, sp, teil):
    """score (kleiner besser) auf Validierung/Test; MLP: 1-acc, LM: bpc."""
    if art_von(sp["aufgabe"]) == "mlp":
        _, _, xv, yv, xt, yt = G.bilder(sp["daten"], sp["aufgabe"], sp["klein"])
        return 1 - acc(netz, *((xv, yv) if teil == "val" else (xt, yt)))
    _, va, te = G.text(sp["daten"], sp["klein"])
    return bpc(netz, va if teil == "val" else te)


def guete(sp, score):
    return 1 - score if art_von(sp["aufgabe"]) == "mlp" else score


def trainiere(netz, sp, c, lr, T_voll, seed):
    if art_von(sp["aufgabe"]) == "mlp":
        x, y = G.bilder(sp["daten"], sp["aufgabe"], sp["klein"])[:2]
        train_mlp(netz, x, y, seed, c["ep"] if T_voll else c["ep_nach"], lr)
    else:
        train_lm(netz, G.text(sp["daten"], sp["klein"])[0], seed, c["lm_T"] if T_voll else c["lm_nach"], lr)


def modellpfad(sp):
    return Path(sp["aus"]).parent / "modelle_w14" / f"{sp['aufgabe']}_s{sp['seed']}.pt"


# ------------------------------------------------------------------ Aufgaben
def aufgabe_basis(sp):
    c = cfg(sp["klein"])
    art = art_von(sp["aufgabe"])
    netze = {}

    def lauf_lr(lr):
        torch.manual_seed(sp["seed"])
        n = neues_netz(sp, c)
        trainiere(n, sp, c, lr, True, sp["seed"])
        netze[lr] = n
        s = messe_netz(n, sp, "val")
        return (s if math.isfinite(s) else 1e9), None
    if sp["lr"] is None:
        r = G.suche_lr(lauf_lr, BASIS_GITTER[art], 0 if sp["klein"] else 2)
        lr, tab, rand = r["lr"], r["tabelle"], r["am_rand"]
    else:
        lr, tab, rand = sp["lr"], None, False
        lauf_lr(lr)
    n = netze[lr]
    G.speichere_modell(modellpfad(sp), n.state_dict())
    k = (c["h"], c["h"]) if art == "mlp" else [4 * sp["d"]] * 4
    out = {"lr": lr, "tabelle": tab, "am_rand": rand, "test": guete(sp, messe_netz(n, sp, "test")), "val": guete(sp, messe_netz(n, sp, "val")), **kosten(art, sp, c, k)}
    # Positivkontrolle: 25 % Neuronen ohne Ausgang anhängen
    out["positivkontrolle"] = positivkontrolle(n, sp, c)
    return out


def positivkontrolle(netz, sp, c):
    art = art_von(sp["aufgabe"])
    g = torch.Generator().manual_seed(sp["seed"] + 4)
    if art == "mlp":
        h = c["h"]
        z = h // 4
        gross = MLP(h + z, h + z)
        with torch.no_grad():
            for i in range(2):
                alt = netz.l[i]
                n_in = alt.weight.shape[1]
                gross.l[i].weight.zero_()
                gross.l[i].weight[:h, :n_in] = alt.weight
                gross.l[i].bias[:h] = alt.bias
                j = torch.randint(0, h, (z,), generator=g)             # eingefügte Neuronen: Eingänge wie vorhandene, aber Ausgang 0
                gross.l[i].weight[h:, :n_in] = alt.weight[j]
                gross.l[i].bias[h:] = alt.bias[j]
            gross.l[1].weight[:, h:] = 0
            gross.l[2].weight.zero_()
            gross.l[2].weight[:, :h] = netz.l[2].weight
            gross.l[2].bias[:] = netz.l[2].bias
        anz = [(h, z), (h, z)]
    else:
        d, f = sp["d"], 4 * sp["d"]
        z = f // 4
        gross = LM(d, f + z)
        sd = netz.state_dict()
        neu = gross.state_dict()
        for k, v in sd.items():
            if ".ffn.a." in k:
                neu[k][:f] = v
                neu[k][f:] = v[torch.randint(0, f, (z,), generator=g)]
            elif ".ffn.b.weight" in k:
                neu[k][:] = 0
                neu[k][:, :f] = v
            else:
                neu[k] = v
        gross.load_state_dict(neu)
        anz = [(f, z)] * 4
    unterschied = abs(guete(sp, messe_netz(gross, sp, "val")) - guete(sp, messe_netz(netz, sp, "val")))
    st = statistik(gross, art, sp["daten"], sp, c, 0)
    res = {"funktion_unveraendert_diff": unterschied, "recall": {}}
    for arm in ARME[:-1]:
        gen = torch.Generator().manual_seed(sp["seed"])
        rec = []
        for (w_ein, w_aus), s, (alt, z_) in zip(schichten(gross, art), st, anz):
            w = wichtigkeit(arm, s, w_ein, w_aus, gen)
            tot = int((s["a2"][:alt] == 0).sum())               # schon vorher tote Neuronen sind gleich nutzlos und zählen mit
            weg = torch.argsort(w, stable=True)[:z_ + tot]
            rec.append(float((weg >= alt).sum()) / z_)
        res["recall"][arm] = float(np.mean(rec))
    return res


def aufgabe_stufe(sp):
    """Ein Arm, eine Stufe: ausdünnen, ohne und (mit Lernratensuche auf Seed 950 bzw. vorgegebener lr) mit Nachtraining."""
    c = cfg(sp["klein"])
    art = art_von(sp["aufgabe"])
    arm, stufe = sp["arm"], sp["stufe"]
    netz = neues_netz(sp, c)
    netz.load_state_dict(torch.load(modellpfad(sp), weights_only=True))
    out = {}
    seed_nach = sp["seed"] + (333 if arm == "taylor_placebo" else 0)
    if arm == "klein_neu":
        k = int(round((1 - stufe) * (c["h"] if art == "mlp" else 4 * sp["d"])))
        netze = {}

        def lauf_lr(lr):
            torch.manual_seed(sp["seed"] + 1)
            n = neues_netz(sp, c, (k, k) if art == "mlp" else max(1, k))
            trainiere(n, sp, c, lr, True, sp["seed"])
            netze[lr] = n
            s = messe_netz(n, sp, "val")
            return (s if math.isfinite(s) else 1e9), None
        gitter = BASIS_GITTER[art]
        ks = [k, k] if art == "mlp" else [k] * 4
    else:
        st = statistik(netz, art, sp["daten"], sp, c, 1 if arm == "taylor_placebo" else 0)
        gen = torch.Generator().manual_seed(sp["seed"] * 13)
        masken = [maske_aus(wichtigkeit(arm, s, we, wa, gen), stufe) for (we, wa), s in zip(schichten(netz, art), st)]
        setze_masken(netz, art, masken)
        out["ohne"] = {"test": guete(sp, messe_netz(netz, sp, "test")), "val": guete(sp, messe_netz(netz, sp, "val"))}
        ks = [int(m.sum()) for m in masken]
        start = {k: v.clone() for k, v in netz.state_dict().items()}
        netze = {}

        def lauf_lr(lr):
            netz.load_state_dict(start)
            torch.manual_seed(seed_nach + 2)
            trainiere(netz, sp, c, lr, False, seed_nach)
            netze[lr] = {k: v.clone() for k, v in netz.state_dict().items()}
            s = messe_netz(netz, sp, "val")
            return (s if math.isfinite(s) else 1e9), None
        gitter = NACH_GITTER
    out.update(kosten(art, sp, c, ks))
    out["neuronen"] = ks
    if sp["lr"] is None:
        r = G.suche_lr(lauf_lr, gitter, 0 if sp["klein"] else 2)
        lr, tab, rand = r["lr"], r["tabelle"], r["am_rand"]
    else:
        lr, tab, rand = sp["lr"], None, False
        lauf_lr(lr)
    if arm == "klein_neu":
        n = netze[lr]
    else:
        netz.load_state_dict(netze[lr])
        n = netz
    out["mit"] = {"test": guete(sp, messe_netz(n, sp, "test")), "val": guete(sp, messe_netz(n, sp, "val")), "lr": lr, "tabelle": tab, "am_rand": rand}
    return out


def lauf_alles(aus, daten, seeds, prozesse, klein, teile):
    aus = Path(aus)
    c = cfg(klein)
    aufgaben = [a for a in AUFGABEN if not teile or a in teile]
    if klein:
        aufgaben = ["mnist", "lm64"]
    erste = seeds[0]
    for a in aufgaben:
        if art_von(a) == "mlp":
            G.bilder(daten, a, klein)
        else:
            G.text(daten, klein)

    def sp(a, s, **kw):
        d = dict(aufgabe=a, seed=s, daten=str(daten), klein=klein, aus=str(aus), lr=None)
        if a.startswith("lm"):
            d["d"] = 32 if klein else int(a[2:])
        d.update(kw)
        return d
    n = G.lauf(aufgabe_basis, [(f"basis_{a}_s{erste}", sp(a, erste)) for a in aufgaben], aus, prozesse, "basis-suche")
    lrs = {a: G.lies(aus / "zwischen" / f"basis_{a}_s{erste}.json")["lr"] for a in aufgaben}
    n += G.lauf(aufgabe_basis, [(f"basis_{a}_s{s}", sp(a, s, lr=lrs[a])) for a in aufgaben for s in seeds[1:]], aus, prozesse, "basis")
    arme = list(ARME) + ["klein_neu"]
    name = lambda a, s, st, arm: f"{a}_s{s}_p{int(st * 1000):03d}_{arm}"
    n += G.lauf(aufgabe_stufe, [(name(a, erste, st, arm), sp(a, erste, stufe=st, arm=arm)) for a in aufgaben for st in c["stufen"] for arm in arme], aus, prozesse, "suche")
    rest = []
    for a in aufgaben:
        for st in c["stufen"]:
            for arm in arme:
                p = aus / "zwischen" / f"{name(a, erste, st, arm)}.json"
                lr = G.lies(p)["mit"]["lr"]
                rest += [(name(a, s, st, arm), sp(a, s, stufe=st, arm=arm, lr=lr)) for s in seeds[1:]]
    n += G.lauf(aufgabe_stufe, rest, aus, prozesse, "rest")
    return n


def vortest_pruefungen(aus, pruefe):
    b = G.lies(Path(aus) / "zwischen" / "basis_mnist_s959.json")["positivkontrolle"]
    pruefe("Positivkontrolle: Netz mit angehängten Neuronen rechnet gleich", b["funktion_unveraendert_diff"] < 1e-6, f"({b['funktion_unveraendert_diff']})")
    pruefe("Positivkontrolle: a2_w2 und taylor entfernen die nutzlosen Neuronen zuerst", b["recall"]["a2_w2"] > 0.99 and b["recall"]["taylor"] > 0.99, str(b["recall"]))
    b = G.lies(Path(aus) / "zwischen" / "basis_lm64_s959.json")["positivkontrolle"]
    pruefe("Positivkontrolle LM: Funktion gleich, a2_w2 findet sie", b["funktion_unveraendert_diff"] < 1e-4 and b["recall"]["a2_w2"] > 0.99, str(b))
    r = G.lies(Path(aus) / "zwischen" / "mnist_s959_p750_a2_w2.json")
    pruefe("Stufe 75 %: ohne und mit Nachtraining vorhanden", "ohne" in r and "mit" in r and r["neuronen"] == [16, 16], str(r["neuronen"]))


def main():
    a = G.standard_argumente(__doc__.split("\n")[0])
    G.signale()
    torch.set_num_threads(1)
    if a.vortest:
        sys.exit(0 if G.vortest_rahmen("w14", lauf_alles, "auswerten_w14.py", vortest_pruefungen) else 1)
    G.log(f"Start w14_ausduennen: Prozesse {a.prozesse}, Seeds {a.seeds}, Teile {a.stufen or 'alle'}")
    lauf_alles(Path(a.aus), Path(a.daten), a.seeds, a.prozesse, False, a.stufen.split(",") if a.stufen else None)
    G.schreibe(Path(a.aus) / "fertig.json", {"seeds": a.seeds})
    G.log("FERTIG")


if __name__ == "__main__":
    main()
