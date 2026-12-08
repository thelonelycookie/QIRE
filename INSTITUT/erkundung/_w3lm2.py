"""Gemeinsame Hilfen der Welle-3-Skripte W12/W13 (08.12.2026). Erkundung, kein Befund.
Allgemeiner Trainings- und Auswertungsrahmen für Sprachmodelle über beliebigen Symbolströmen (Bytes oder BPE-Token):
  - Daten: Klasse Strom (Trainings-, Validierungs-, Teststrom, Bytelängen je Symbol, Kontext, Batch),
  - trainiere / auswerten (bpc = Summe der Token-Verluste in Bit / Anzahl der abgedeckten Bytes, also auf Bytes umgerechnet),
  - arm_lauf2 (Lernratenwahl auf der Validierung, dann langer Lauf) und lauf_zellen2 (Wiederaufnahme je Zelle über .partial),
  - normierte Walsh-Hadamard-Matrix, einfaches BPE (Byte-Paar-Kodierung, auf dem Trainingstext gebaut, in INSTITUT/daten/ zwischengespeichert).
Baut auf _bytelm.py (Ablage, Wiederaufnahme) und abteilungen/struktur_sprache.py (Daten) auf."""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bytelm as BL  # noqa: E402
from abteilungen.struktur_sprache import daten  # noqa: E402

DATEN_DIR = BL.INSTITUT / "daten"
VAL_BYTES = BL.VAL_BYTES


# ------------------------------------------------------------------ Datenstrom
class Strom:
    """tr/va/te: Symbolfolgen (LongTensor). laengen: Bytes je Symbol (Tensor, Länge Vokabular). va/te decken die ersten VAL_BYTES bzw. alle Test-Bytes ab."""

    def __init__(self, tr, va, te, laengen, ctx, batch, vokabular):
        self.tr, self.va, self.te, self.laengen = tr, va, te, laengen
        self.ctx, self.batch, self.V = ctx, batch, vokabular


def byte_strom(klein, ctx=256, batch=8):
    tr, va, te = daten(klein)
    return Strom(tr.long(), va[:VAL_BYTES].long(), te.long(), torch.ones(256), ctx, batch, 256)


def auswerten(netz, sym, laengen, ctx, bs=16) -> float:
    """bpc auf Bytes umgerechnet: Summe -log2 p(Symbol) über alle Ziele der nicht überlappenden Fenster / Summe der Bytelängen der Ziele."""
    n = (len(sym) - 1) // ctx
    x = sym[:n * ctx].reshape(n, ctx)
    y = sym[1:n * ctx + 1].reshape(n, ctx)
    netz.eval()
    s = 0.0
    with torch.no_grad():
        for i in range(0, n, bs):
            lg = netz(x[i:i + bs])
            s += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[i:i + bs].reshape(-1), reduction="sum"))
    return s / math.log(2) / float(laengen[y.reshape(-1)].sum())


def trainiere(bauer, lr, seed, T, strom, mess=("val",)):
    """bauer(seed) -> Netz mit forward(idx) -> Logits (B,T,V). Adam, 5 % Aufwärmen, Kosinus, Clip 1,0 (wie I-045/_bytelm). Gleicher Datenstrom je Seed."""
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed + 5)
    torch.manual_seed(seed)
    netz = bauer(seed)
    opt = torch.optim.Adam(netz.parameters(), lr=lr)
    warm = max(1, T // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, T - warm))))
    offs = torch.arange(strom.ctx)
    t0 = time.time()
    netz.train()
    for _ in range(T):
        i = torch.randint(0, len(strom.tr) - strom.ctx - 1, (strom.batch,), generator=g)
        x, y = strom.tr[i[:, None] + offs], strom.tr[i[:, None] + offs + 1]
        lg = netz(x)
        l = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        if not torch.isfinite(l):
            return {"instabil": True, "bpc_val": float("inf"), "bpc_test": float("inf")}
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(netz.parameters(), 1.0)
        opt.step()
        sched.step()
    out = {"instabil": False, "sekunden_training": time.time() - t0, "sek_je_schritt": (time.time() - t0) / max(1, T)}
    if "val" in mess:
        out["bpc_val"] = auswerten(netz, strom.va, strom.laengen, strom.ctx)
    if "test" in mess:
        out["bpc_test"] = auswerten(netz, strom.te, strom.laengen, strom.ctx)
    return out


def arm_lauf2(bauer, seed, T_tune, T_fin, strom, lrs, zahlen=None, log=None) -> dict:
    """Lernrate wählen (Validierung nach T_tune Schritten, Gitter lrs), dann langer Lauf mit Val- und Test-bpc. zahlen(netz) -> dict (Parameter, FLOPs, ...)."""
    tun = {}
    for lr in lrs:
        r = trainiere(bauer, lr, seed, T_tune, strom, ("val",))
        tun[lr] = r["bpc_val"]
    best = min(tun, key=tun.get)
    r = trainiere(bauer, best, seed, T_fin, strom, ("val", "test"))
    r["lr"] = best
    r["tuning_val_bpc"] = {str(k): v for k, v in tun.items()}
    if zahlen is not None:
        r.update(zahlen(bauer(seed)))
    r["T_tune"], r["T_fin"] = T_tune, T_fin
    if log and not r["instabil"]:
        log(f"   lr={best} val={r['bpc_val']:.4f} test={r['bpc_test']:.4f} ({r['sekunden_training']:.0f}s)")
    return r


def lauf_zellen2(kid, seed, schnell, zellen_def, kopf_text=""):
    """zellen_def: Liste (name, bauer, T_tune, T_fin, strom, lrs, zahlen). Wiederaufnahme je Zelle über die .partial-Datei."""
    t0 = time.time()
    teil = BL.lade_teil(kid, seed, schnell)
    log = lambda s: print(s, flush=True)
    for name, bauer, tt, tf, strom, lrs, zahlen in zellen_def:
        if name in teil:
            continue
        log(f"[{kid} s{seed}] {name} ...")
        teil[name] = arm_lauf2(bauer, seed, tt, tf, strom, lrs, zahlen, log)
        BL.speichere_teil(kid, seed, schnell, teil)
    out = {"kid": kid, "seed": seed, "schnell": schnell, "beschreibung": kopf_text, "zellen": teil,
           "sekunden_gesamt_dieser_aufruf": time.time() - t0}
    BL.speichere(kid, seed, schnell, out)
    return out


# ------------------------------------------------------------------ Hadamard
def hadamard_matrix(d) -> torch.Tensor:
    """Normierte Walsh-Hadamard-Matrix (symmetrisch, orthogonal, H H = I), d = 2^k."""
    assert d & (d - 1) == 0
    H = torch.ones(1, 1)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / math.sqrt(d)


# ------------------------------------------------------------------ BPE (Byte-Paar-Kodierung)
BPE_DATEI = DATEN_DIR / "bpe4096_de_gsd.npz"


def _zusammenfuegen(s, a, b, neu):
    """Ersetzt in s (int32-Array) jedes (a, b) von links nach rechts durch neu (bei a == b ohne Überlappung)."""
    m = (s[:-1] == a) & (s[1:] == b)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return s
    if a == b and len(idx) > 1:
        start = np.concatenate([[True], np.diff(idx) != 1])
        lauf_start = np.maximum.accumulate(np.where(start, idx, -1))
        idx = idx[((idx - lauf_start) % 2) == 0]
    s = s.copy()
    s[idx] = neu
    keep = np.ones(len(s), bool)
    keep[idx + 1] = False
    return s[keep]


def bpe_bauen(vokabular=4096, log=print) -> np.ndarray:
    """Lernt vokabular-256 Verschmelzungen auf dem Trainingstext (UD_German-GSD train). Rückgabe: Array (M, 2) der Paare in Reihenfolge."""
    tr = BL.daten(False)[0].numpy().astype(np.int32)
    s = tr
    paare = []
    t0 = time.time()
    for k in range(vokabular - 256):
        V = 256 + k
        c = np.bincount(s[:-1].astype(np.int64) * V + s[1:], minlength=V * V)
        j = int(c.argmax())
        a, b = divmod(j, V)
        paare.append((a, b))
        s = _zusammenfuegen(s, a, b, V)
        if k % 500 == 0:
            log(f"  BPE {k}/{vokabular - 256}, Länge {len(s)}, {time.time() - t0:.0f}s")
    np.savez_compressed(BPE_DATEI, paare=np.array(paare, np.int32), train=s.astype(np.int16))
    return np.array(paare, np.int32)


def bpe_laden(vokabular=4096):
    """(paare, trainiertes Token-Strom der vollen Trainingsdaten). Baut und speichert beim ersten Aufruf."""
    if not BPE_DATEI.exists():
        bpe_bauen(vokabular)
    z = np.load(BPE_DATEI)
    return z["paare"], z["train"].astype(np.int64)


def bpe_kodiere(bytes_arr, paare) -> np.ndarray:
    s = np.asarray(bytes_arr, np.int32)
    for k, (a, b) in enumerate(paare):
        s = _zusammenfuegen(s, int(a), int(b), 256 + k)
    return s.astype(np.int64)


def bpe_laengen(paare) -> torch.Tensor:
    """Bytes je Token."""
    L = np.ones(256 + len(paare))
    for k, (a, b) in enumerate(paare):
        L[256 + k] = L[a] + L[b]
    return torch.tensor(L, dtype=torch.float32)


def bpe_strom(klein, ctx=128, batch=4, vokabular=4096):
    """Token-Strom: Training = BPE der Trainingsbytes (klein: erste 100 kB), Val = erste 65536 Bytes von dev (klein: 8192), Test = alle Test-Bytes (klein: 8192)."""
    paare, tr_voll = bpe_laden(vokabular)
    tr, va, te = daten(klein)
    if klein:
        tr_t = bpe_kodiere(tr.numpy(), paare)
    else:
        tr_t = tr_voll
    va_t = bpe_kodiere(va[:VAL_BYTES].numpy(), paare)
    te_t = bpe_kodiere(te.numpy(), paare)
    return Strom(torch.from_numpy(tr_t), torch.from_numpy(va_t), torch.from_numpy(te_t), bpe_laengen(paare), ctx, batch, 256 + len(paare))
