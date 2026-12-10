"""Byte-LM-Training für K10 und L15 (Phase 2): _bytelm.LM, aber mit 2 Threads und freiem Auswerteteil. Erkundung, kein Befund."""
from __future__ import annotations

import math
import time

import torch

import _gemeinsam2 as G
from _bytelm import KONTEXT, BATCH, LM, bpc, daten  # noqa: E402,F401

LR_GITTER = (1e-3, 2.5e-3, 6e-3)
LR_FAKTOR = 2.4


def trainiere(bauer, lr, seed, T, klein=False, val_bytes=32768, netz=None):
    G.threads()
    tr, va, te = daten(klein)
    g = torch.Generator().manual_seed(seed + 5)
    torch.manual_seed(seed)
    netz = bauer(seed) if netz is None else netz
    opt = torch.optim.Adam(netz.parameters(), lr=lr)
    warm = max(1, T // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, T - warm))))
    offs = torch.arange(KONTEXT)
    t0 = time.time()
    netz.train()
    for _ in range(T):
        i = torch.randint(0, len(tr) - KONTEXT - 1, (BATCH,), generator=g)
        x = tr[i[:, None] + offs].long()
        y = tr[i[:, None] + offs + 1].long()
        l = netz.nll(x, y).mean()
        if not torch.isfinite(l):
            return netz, {"instabil": True, "bpc_val": float("inf")}
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.manual_seed(seed + 999)
    return netz, {"instabil": False, "sek_je_schritt": (time.time() - t0) / max(1, T), "bpc_val": bpc(netz, va[:val_bytes])}


def arm_lauf(bauer, seed, T_tune, T_fin, klein=False, lrs=LR_GITTER, nachher=None):
    """Lernrate je Arm (Val, T_tune Schritte, Gitter bei Randtreffer bis zu 2x um 2,4 verlängert), dann langer Lauf.
    nachher(netz) -> dict wird nach dem langen Lauf aufgerufen (z. B. dichte Auswertung)."""
    tun = {}

    def ev(lr):
        lr = float(f"{lr:.6g}")
        if lr not in tun:
            tun[lr] = trainiere(bauer, lr, seed, T_tune, klein)[1]["bpc_val"]
        return lr
    for lr in lrs:
        ev(lr)
    for _ in range(2):
        best = min(tun, key=tun.get)
        if best == min(tun) and tun[best] < float("inf"):
            ev(best / LR_FAKTOR)
        elif best == max(tun):
            ev(best * LR_FAKTOR)
        else:
            break
    best = min(tun, key=tun.get)
    randtreffer = best in (min(tun), max(tun))
    netz, r = trainiere(bauer, best, seed, T_fin, klein)
    tr, va, te = daten(klein)
    r["bpc_test"] = bpc(netz, te) if not r["instabil"] else float("inf")
    r.update(lr=best, tuning_val_bpc={str(k): v for k, v in tun.items()}, randwarnung=bool(randtreffer), T_tune=T_tune, T_fin=T_fin)
    r.update(netz.zahlen())
    if nachher is not None and not r["instabil"]:
        r.update(nachher(netz))
    return r, netz
