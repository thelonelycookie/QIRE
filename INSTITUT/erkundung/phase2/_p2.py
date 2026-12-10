"""Gemeinsame Hilfen der Phase-2-Rauchtests (Cluster 1). Erkundung, KEIN Befund, nur Tuning-Seeds 950-989.
- 2 Threads (Rechenbudget), `torch.set_num_threads` wird danach gesperrt, damit alte Skripte nicht auf 1 zurueckschalten.
- `lauf(kid, main, haupt_fn)`: CLI (--seed, --schnell), Speichern nach roh/phase2_<ID>_s<seed>.json, Feld `haupt`.
- `lm_fp(seed, T)`: Byte-LM (kb.LM d=128, 4 Lagen) normal trainiert, auf Platte zwischengespeichert (Wiederaufnahme).
- Quantisierung eines LM ueber `labor/qire_bausteine/rotation_quant` mit exakter Bytezaehlung."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
HIER = Path(__file__).resolve().parent
ERK = HIER.parent
INST = ERK.parent
for p in (str(ERK), str(INST), str(INST / "labor")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import abteilungen.kompression_bytes as kb
import abteilungen.struktur_sprache as ss
from qire_bausteine import rotation_quant as rq

torch.set_num_threads(2)
_orig_set = torch.set_num_threads
torch.set_num_threads = lambda n: None        # alte Skripte duerfen nicht auf 1 Thread zurueckschalten

TUNING_SEEDS = tuple(range(950, 990))
ROH = ERK / "roh"
CACHE = ROH / "phase2_cache"
T_LM = 4000
LR_LM = 2e-3


def _js(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, torch.Tensor):
        return x.tolist()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return str(x)


def lauf(kid: str, main, haupt_fn=None):
    """CLI: --seed, --schnell. Schreibt roh/phase2_<kid>_s<seed>.json (mit Feld haupt)."""
    a = argparse.ArgumentParser(description=f"Phase 2 {kid} (Tuning-Seeds 950-989)")
    a.add_argument("--seed", type=int, default=950)
    a.add_argument("--schnell", action="store_true")
    o = a.parse_args()
    if o.seed not in TUNING_SEEDS:
        raise SystemExit(f"Seed {o.seed} ist kein Tuning-Seed (950-989).")
    t = time.time()
    r = main(o.seed, schnell=o.schnell)
    if haupt_fn is not None:
        r["haupt"] = haupt_fn(r)
    r["kandidat"], r["seed"], r["schnell"], r["minuten"] = kid, o.seed, o.schnell, round((time.time() - t) / 60, 2)
    ROH.mkdir(exist_ok=True)
    pfad = ROH / f"phase2_{kid}_s{o.seed}{'_schnell' if o.schnell else ''}.json"
    tmp = str(pfad) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(r, f, indent=1, default=_js, ensure_ascii=False)
    os.replace(tmp, pfad)
    print(f"{kid} s{o.seed}: {r['minuten']} min -> {pfad}", flush=True)
    if "haupt" in r:
        print(json.dumps(r["haupt"], default=_js, ensure_ascii=False), flush=True)
    return r


# ------------------------------------------------------------------ Byte-LM
def lm_fp(seed: int, T: int = T_LM, schnell: bool = False, d: int = 128, lagen: int = 4, f: int | None = None, lr: float = LR_LM, tag: str = ""):
    """Normales fp32-Byte-LM (kb.LM), Adam/Kosinus wie kb.trainiere_lm. Cache pro (seed, T, d, lagen, f)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    pf = CACHE / f"lm_s{seed}_T{T}_d{d}_L{lagen}_f{f or 4 * d}{'_k' if schnell else ''}{tag}.pt"
    torch.manual_seed(seed)
    netz = kb.LM(d, lagen, f)
    if pf.exists():
        netz.load_state_dict(torch.load(pf))
        netz.eval()
        return netz
    kb.trainiere_lm(netz, seed, lr, T, klein=schnell)
    torch.save(netz.state_dict(), pf)
    netz.eval()
    return netz


def val_bpc(netz, schnell: bool = False) -> float:
    """Validierungs-bpc (Tuning; nie Test) auf den ersten VAL_BYTES Bytes."""
    _, va, _ = ss.daten(schnell)
    netz.eval()
    with torch.no_grad():
        return float(ss.bpc_auswerten(netz, va[: ss.VAL_BYTES]))


def lm_linears(netz):
    """Alle nn.Linear der Bloecke (qkv, proj, a, b je Lage) mit Namen."""
    return [(n, m) for n, m in netz.named_modules() if isinstance(m, nn.Linear)]


def lm_rest_bytes(netz) -> int:
    """fp16-Bytes aller Nicht-Gewichts-Parameter (Einbettung, Position, Norm, Bias) -- in allen Armen gleich."""
    wg = {id(m.weight) for _, m in lm_linears(netz)}
    return int(sum(2 * p.numel() for p in netz.parameters() if id(p) not in wg))


def lm_kalib(netz, seed: int, n_fenster: int = 32, schnell: bool = False):
    """Eingaben je nn.Linear (Eich-Fenster aus Trainingsdaten): dict name -> X (N, i). Fuer Hessian/Aktivierungsstatistik."""
    tr, _, _ = ss.daten(schnell)
    g = torch.Generator().manual_seed(seed + 777)
    i = torch.randint(0, len(tr) - ss.KONTEXT - 1, (n_fenster,), generator=g)
    x = tr[i[:, None] + torch.arange(ss.KONTEXT)].long()
    out, hk = {}, []
    for n, m in lm_linears(netz):
        hk.append(m.register_forward_hook(lambda mod, inp, o, n=n: out.__setitem__(n, inp[0].detach().reshape(-1, inp[0].shape[-1]).clone())))
    with torch.no_grad():
        netz(x)
    for h in hk:
        h.remove()
    return out


def quant_matrix(W, bits, rot: str, seed: int, gruppe=64, verfahren="rtn", X=None, symmetrisch=True):
    """Gewichte W (o x i) in gedrehter Basis quantisieren und zurueckdrehen (Simulation). Rueckgabe (W_hat, Quantisiert, Drehung)."""
    dr = rq.Drehung(W.shape[1], rot, seed)
    Wr = dr.vor(W.double()).float() if rot != "keine" else W.float()
    H = None
    if verfahren == "gptq_light":
        Xr = dr.vor(X.double()).float() if rot != "keine" else X.float()
        H = (Xr.T @ Xr) / len(Xr)
    q = rq.quantisieren(Wr, bits, gruppe, symmetrisch, verfahren, H)
    Wh = q.Wq.float()
    if rot != "keine":
        Wh = dr.zurueck(Wh.double()).float()
    return Wh, q, dr


def quant_lm(netz, bits, rot: str, seed: int, gruppe=64, verfahren="rtn", kalib=None, symmetrisch=True, emb_bits=None):
    """Kopie des LM mit quantisierten Linears. Rueckgabe (netz_q, bytes_dict). Bytes = Codes+Skalen(+Nullpunkte)+Vorzeichen
    + fp16-Rest (Bias, Norm, Einbettung; bei emb_bits wird die Einbettung ersetzt, siehe L17)."""
    import copy
    nq = copy.deepcopy(netz)
    tot = dict(codes=0, skalen=0, nullpunkte=0, vorzeichen=0)
    with torch.no_grad():
        for k, (n, m) in enumerate(lm_linears(nq)):
            X = kalib[n] if kalib is not None else None
            Wh, q, dr = quant_matrix(m.weight.data, bits, rot, seed * 131 + k, gruppe, verfahren, X, symmetrisch)
            m.weight.data = Wh
            b = q.bytes(dr)
            for key in tot:
                tot[key] += b[key]
    tot["rest_fp16"] = lm_rest_bytes(netz)
    tot["gesamt"] = sum(tot.values())
    return nq, tot


def bytes_fp16(netz) -> int:
    return int(2 * sum(p.numel() for p in netz.parameters()))


def zaehle_param(netz) -> int:
    return int(sum(p.numel() for p in netz.parameters()))


def lm_macs(netz) -> int:
    d, lag = netz.d, netz.lagen
    return int(kb.lm_macs_gesamt(d, lag, kb.macs_linear(netz)))


def haupt(idee, kontrollen, einheit, kleiner_besser, schwelle, idee_wert, kontrolle_wert, kontrolle_name, **extra):
    """Standard-Hauptfeld. differenz = A - B, POSITIV = Idee besser (METHODIK 7)."""
    d = (kontrolle_wert - idee_wert) if kleiner_besser else (idee_wert - kontrolle_wert)
    out = dict(idee=idee, kontrollen=kontrollen, einheit=einheit, kleiner_besser=kleiner_besser, schwelle=schwelle,
               idee_wert=float(idee_wert), kontrolle_wert=float(kontrolle_wert), kontrolle_name=kontrolle_name, differenz_pos_besser=float(d))
    out.update(extra)
    return out


def klein_lm(seed, ziel_bytes_linear: int, formen=((64, 4), (48, 4)), schnell=False, T=T_LM):
    """Kleines DICHTES fp16-LM gleicher Linear-Bytes (kb-Konvention): groesste FFN-Breite je Form, beste Form nach Val.
    Rueckgabe (netz, info)."""
    best = None
    for d, lag in formen:
        f = kb.lm_f_fit(d, lag, ziel_bytes_linear)
        n = lm_fp(seed, T, schnell, d, lag, f)
        v = val_bpc(n, schnell)
        if best is None or v < best[1]:
            best = (n, v, dict(d=d, lagen=lag, f=f))
    n, v, info = best
    info.update(val_bpc=v, bytes_linear=kb.bytes_fp16_linear(n), param=zaehle_param(n))
    return n, info


def alt_lauf(kid: str, modname: str, haupt_fn):
    """Wrapper fuer bestehende Erkundungsskripte (erkundung/<modname>.py mit main(seed, schnell)): 2 Threads, Phase-2-Ausgabe, Feld haupt."""
    import importlib
    m = importlib.import_module(modname)
    def main(seed, schnell=False):
        r = m.main(seed, schnell) if schnell else m.main(seed)
        return r
    return lauf(kid, main, haupt_fn)
