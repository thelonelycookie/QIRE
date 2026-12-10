"""Gemeinsame Hilfen der Phase-2-Rauchtests (Cluster 2, Born-Sampling). Erkundung, kein Befund.
Nur Tuning-Seeds 950-989, höchstens 2 Threads, Rohdaten nach erkundung/roh/phase2_<ID>_s<seed>.json.
Enthält: Daten (MNIST/Fashion), zeilenweises Ziehen (Tang: Matrix x Vektor je Zeile), Hilfen für Ablage und Aufruf."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HIER = Path(__file__).resolve().parent
INSTITUT = HIER.parent.parent
ROH = HIER.parent / "roh"
for _p in (str(INSTITUT), str(INSTITUT.parent), str(HIER.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from labor.qire_bausteine import born_sampling as bs  # noqa: E402

TUNING_SEEDS = tuple(range(950, 990))
THREADS = 2


def threads():
    torch.set_num_threads(int(os.environ.get("P2_THREADS", THREADS)))


def pfad(kid, seed, schnell, teil=False):
    ROH.mkdir(exist_ok=True)
    return ROH / f"phase2_{kid}_s{seed}{'_schnell' if schnell else ''}{'.partial' if teil else ''}.json"


def lade_teil(kid, seed, schnell):
    p = pfad(kid, seed, schnell, True)
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        return {}


def speichere_teil(kid, seed, schnell, d):
    p = pfad(kid, seed, schnell, True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, p)


def speichere(kid, seed, schnell, inhalt):
    p = pfad(kid, seed, schnell)
    p.write_text(json.dumps(inhalt, indent=1))
    t = pfad(kid, seed, schnell, True)
    if t.exists():
        t.unlink()
    return p


def zelle(kid, seed, schnell, teil, name, fn, log=print):
    """Wiederaufnahme je Zelle: fn() -> dict; Ergebnis in .partial gesichert."""
    if name in teil:
        return teil[name]
    t0 = time.time()
    r = fn()
    r["sekunden"] = round(time.time() - t0, 1)
    teil[name] = r
    speichere_teil(kid, seed, schnell, teil)
    log(f"[{kid} s{seed}] {name}: " + ", ".join(f"{k}={v:.4g}" for k, v in r.items() if isinstance(v, float)))
    return r


def cli(kid, main):
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=950)
    a.add_argument("--schnell", action="store_true")
    o = a.parse_args()
    assert o.seed in TUNING_SEEDS, "Erkundung nur auf Tuning-Seeds 950-989"
    threads()
    t = time.time()
    r = main(o.seed, o.schnell)
    print(f"{kid} s{o.seed}{' schnell' if o.schnell else ''}: fertig in {(time.time() - t) / 60:.1f} min", flush=True)
    return r


# ------------------------------------------------------------------ Daten
_BILD = {}


def bilder(name, seed, schnell=False):
    """(xtr, ytr, xva, yva, xte, yte). Fester Split: Train 50k / Val 10k (aus den ersten 60k), Test = letzte 10k."""
    if name not in _BILD:
        d = np.load(INSTITUT / "daten" / f"{name}.npz")
        x, y = torch.tensor(d["x"]), torch.tensor(d["y"])
        _BILD[name] = (x, y)
    x, y = _BILD[name]
    xtr, ytr, xva, yva, xte, yte = x[:50000], y[:50000], x[50000:60000], y[50000:60000], x[60000:], y[60000:]
    if schnell:
        xtr, ytr, xva, yva, xte, yte = xtr[:5000], ytr[:5000], xva[:2000], yva[:2000], xte[:2000], yte[:2000]
    return xtr, ytr, xva, yva, xte, yte


def genauigkeit(logits, y):
    return float((logits.argmax(1) == y).float().mean())


# ------------------------------------------------------------------ zeilenweises Ziehen (Matrix x Vektor je Zeile)
def zeilen_koeffizienten(a, k, verfahren, wn=None, gen=None, mix=0.0):
    """a: (N,n) Aktivierungen. Liefert V (N,n) mit  out = V @ W  als unverzerrter Schätzer von a @ W (außer topk).
    verfahren: born (p~a^2) | optimal (p~|a_j|*wn_j, DKM) | uniform | topk (die k größten |a_j|, Gewicht 1, verzerrt)
               | topk_opt (die k größten |a_j|*wn_j, verzerrt; stärkste deterministische Kontrolle).
    wn: (n,) Zeilennormen von W (nur optimal/topk_opt). mix: Anteil Gleichverteilung (begrenzt Gewichte beim Training).
    Es werden nur k Terme je Zeile gerechnet (Simulation als dichte Matrix mit Nullen; Zählung analytisch k*p Mult.)."""
    N, n = a.shape
    k = min(int(k), n)
    if verfahren in ("topk", "topk_opt"):
        s = a.detach().abs() * (wn[None, :] if verfahren == "topk_opt" else 1.0)
        idx = s.topk(k, dim=1).indices
        return torch.zeros_like(a).scatter(1, idx, a.gather(1, idx))
    with torch.no_grad():
        ad = a.detach()
        if verfahren == "uniform":
            idx = torch.randint(0, n, (N, k), generator=gen)
            gew = torch.full((N, k), float(n) / k, dtype=a.dtype)
        else:
            w = ad ** 2 if verfahren == "born" else ad.abs() * wn[None, :]
            s = w.sum(1, keepdim=True)
            p = torch.where(s > 0, w / s.clamp_min(1e-30), torch.full_like(w, 1.0 / n))
            if mix:
                p = (1 - mix) * p + mix / n
            c = p.cumsum(1)
            idx = torch.searchsorted(c, torch.rand(N, k, generator=gen, dtype=a.dtype) * c[:, -1:]).clamp(max=n - 1)
            gew = 1.0 / (k * p.gather(1, idx).clamp_min(1e-30))
    return torch.zeros_like(a).scatter_add(1, idx, a.gather(1, idx) * gew)


def rotiere_paar(a, W, seed):
    """Hadamard-Rotation der inneren Dimension (Werkbank): (a Q^T, Q W). Für Inferenz: Q W vorab, a-Drehung kostet n log n Add."""
    return bs.rotieren_paar(a, W, "hadamard", seed)


def matmul_ziehen(a, W, k, verfahren, rotation=None, seed=0, gen=None, wn=None, mix=0.0):
    """Zeilenweises Näherungsprodukt a @ W (a: (N,n), W: (n,p)); rotation None | 'hadamard'."""
    if rotation == "hadamard":
        a, W = rotiere_paar(a, W, seed)
    if wn is None and verfahren in ("optimal", "topk_opt"):
        wn = W.norm(dim=1)
    V = zeilen_koeffizienten(a, k, verfahren, wn, gen, mix)
    return V @ W


def rel_fehler(C, Cex):
    return float((C - Cex).norm() / Cex.norm().clamp_min(1e-12))


def mult_ziehen(N, n, p, k, rotation, verfahren):
    """Multiplikationen insgesamt (Kern + Rotation + Normen), Werkbank-Zählung für m=N Zeilen."""
    return bs.zaehle_multiplikationen(N, n, p, k, rotation, "born" if verfahren in ("born", "topk", "uniform") else "optimal")


def mittel_std(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0
