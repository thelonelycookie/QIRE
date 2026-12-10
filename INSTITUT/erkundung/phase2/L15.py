"""L15 (Phase 2, Cluster 2): Cache-Verdrängung nach Born-Gewicht im Byte-LM (KV-Cache), Perplexität (bpc) gegen Cache-Bytes. Erkundung, kein Befund.
Modell: _bytelm.LM d=128, h=512, 4 Lagen, 2 Köpfe (Kopfdimension 64), Kontext 128 (gelernte Positionen), GELU-FFN, dicht trainiert (Lernrate Gitter auf Val).
Simulation des Cache-Betriebs (Verdrängung je Lage und Kopf, Token für Token, Anfrage t sieht den Cache inkl. des neuen Eintrags, danach wird bei Überschreitung des Budgets B EIN Eintrag verdrängt):
  fenster   die B jüngsten (Gleitfenster)            sink      die 4 ersten + die B-4 jüngsten (StreamingLLM)
  zufall    zufällig verdrängen (die jüngsten B/2 geschützt)
  h2o       Verdrängen des kleinsten Σ α (kumulierte Aufmerksamkeit, jüngste B/2 geschützt; Zhang 2023)
  born      Verdrängen des kleinsten Σ α² (Betrag² des Gewichts; jüngste B/2 geschützt)  [die Idee]
Ablage der behaltenen Einträge in fp16, 4 oder 2 Bit (Min-Max je Vektor, fp16-Skala+Nullpunkt), jeweils ohne und mit Rotation (Zufallsvorzeichen + Hadamard der Kopfdimension).
Cache-Bytes je Lage und Kopf: B * 2 (K und V) * (64*bits/8 + 4 B Skala/Nullpunkt bei bits<16). Kontrollen: kein Verdrängen, nur Quantisierung (stärkste Quantisierungs-Kontrolle) und Fenster/Sink.
Diagnose an echten K/V: Kurtosis der Kanäle, rel. Quantisierfehler 2 Bit mit/ohne Rotation, Spitzenkanal-Zusammenfall.
Bewertet auf Val-Bytes (Tuning), 128 Fenster à 128. Aufruf: python3 erkundung/phase2/L15.py --seed 950 [--schnell]"""
import functools
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _gemeinsam2 as G  # noqa: E402
import _lm2 as L  # noqa: E402
from _bytelm import LM, FFNDicht, KONTEXT, daten  # noqa: E402

KID = "L15"
D, H = 128, 512
HD = 64
SINK = 4


def had_matrix(n):
    return G.bs._fwht(torch.eye(n))


def quant(x, bits, rot, vz, Hm):
    """x (...,hd). Min-Max je Vektor, bits<16; rot: Rotation vor, Rückdrehung nach dem Quantisieren (Dequantisierung)."""
    if bits >= 16:
        return x
    y = (x * vz) @ Hm if rot else x
    lo, hi = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True)
    sc = ((hi - lo) / (2 ** bits - 1)).clamp_min(1e-8)
    y = torch.round((y - lo) / sc) * sc + lo
    return (y @ Hm) * vz if rot else y


def forward_cache(netz, x, y, politik, bud, bits=16, rot=False, seed=0):
    """NLL je Position (B,T) bei Cache-Budget bud (None = kein Verdrängen)."""
    B, T = x.shape
    heads, hd = netz.bl[0].heads, D // netz.bl[0].heads
    g = torch.Generator().manual_seed(seed)
    vz = (torch.randint(0, 2, (hd,), generator=g) * 2 - 1).float()
    Hm = had_matrix(hd)
    pos = torch.arange(T)
    h = netz.emb(x) + netz.pos(pos)
    for b in netz.bl:
        q, k, v = b.qkv(b.ln1(h)).reshape(B, T, 3, heads, hd).permute(2, 0, 3, 1, 4)
        k, v = quant(k, bits, rot, vz, Hm), quant(v, bits, rot, vz, Hm)
        S = (q @ k.transpose(-1, -2)) / math.sqrt(hd)
        if bud is None or bud >= T:
            a = S.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf")).softmax(-1)
            o = a @ v
        else:
            keep = torch.zeros(B, heads, T, dtype=torch.bool)
            acc = torch.zeros(B, heads, T)
            o = torch.zeros(B, heads, T, hd)
            R = bud // 2
            for t in range(T):
                keep[:, :, t] = True
                a = S[:, :, t, :].masked_fill(~keep, float("-inf")).softmax(-1)
                o[:, :, t] = torch.einsum("bhj,bhjd->bhd", a, v)
                if politik == "h2o":
                    acc += a
                elif politik == "born":
                    acc += a * a
                if t + 1 > bud:
                    if politik == "fenster":
                        sc = pos.float().expand(B, heads, T).clone()
                        cand = keep
                    elif politik == "sink":
                        sc = pos.float().expand(B, heads, T).clone()
                        cand = keep & (pos >= SINK)
                    else:
                        sc = acc if politik in ("h2o", "born") else torch.rand(B, heads, T, generator=g)
                        cand = keep & (pos <= t - R)
                    sc = sc.masked_fill(~cand, float("inf"))
                    ev = sc.argmin(-1, keepdim=True)
                    keep.scatter_(2, ev, False)
                    acc.scatter_(2, ev, 0.0)
        h = h + b.proj(o.transpose(1, 2).reshape(B, T, D))
        h = h + b.ffn(b.ln2(h))
    h = netz.ln(h)
    return netz.kopf.nll(h.reshape(-1, D), y.reshape(-1)).reshape(B, T)


def bpc_cache(netz, text, nwin, **kw):
    x = text[:nwin * KONTEXT].long().reshape(nwin, KONTEXT)
    y = text[1:nwin * KONTEXT + 1].long().reshape(nwin, KONTEXT)
    s = 0.0
    with torch.no_grad():
        for i in range(0, nwin, 32):
            s += float(forward_cache(netz, x[i:i + 32], y[i:i + 32], **kw).sum())
    return s / (nwin * KONTEXT) / math.log(2)


def cache_bytes(bud, bits):
    eintrag = 2 * (HD * bits / 8 + (4 if bits < 16 else 0))
    return bud * eintrag


def diagnose(netz, text, seed):
    x = text[:KONTEXT * 16].long().reshape(16, KONTEXT)
    out = []
    hd = HD
    g = torch.Generator().manual_seed(seed)
    vz = (torch.randint(0, 2, (hd,), generator=g) * 2 - 1).float()
    Hm = had_matrix(hd)
    with torch.no_grad():
        h = netz.emb(x) + netz.pos(torch.arange(KONTEXT))
        for b in netz.bl:
            heads = b.heads
            q, k, v = b.qkv(b.ln1(h)).reshape(16, KONTEXT, 3, heads, hd).permute(2, 0, 3, 1, 4)
            e = {}
            for nm, t in (("K", k), ("V", v)):
                z = t.reshape(-1, hd)
                zr = (z * vz) @ Hm
                kurt = lambda m: float((((m - m.mean(0)) ** 4).mean(0) / ((m - m.mean(0)) ** 2).mean(0) ** 2).mean())
                e[f"kurtosis_{nm}"], e[f"kurtosis_{nm}_rot"] = kurt(z), kurt(zr)
                e[f"kanal_spitze_{nm}"] = float((z ** 2).mean(0).max() / (z ** 2).mean())
                e[f"kanal_spitze_{nm}_rot"] = float((zr ** 2).mean(0).max() / (zr ** 2).mean())
                for r in (False, True):
                    zq = quant(z, 2, r, vz, Hm)
                    e[f"relfehler_2bit_{nm}{'_rot' if r else ''}"] = float((zq - z).norm() / z.norm())
            # Zusammenfall der Ausreißerkanäle von Q und K (für Score-Fehler bei Rotation)
            qe, ke = (q.reshape(-1, hd) ** 2).mean(0), (k.reshape(-1, hd) ** 2).mean(0)
            top = 4
            e["ueberlapp_top4_Q_K"] = len(set(qe.topk(top).indices.tolist()) & set(ke.topk(top).indices.tolist())) / top
            out.append(e)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(16, KONTEXT, D)
            h = h + b.proj(a)
            h = h + b.ffn(b.ln2(h))
    return out


def main(seed, schnell=False):
    G.threads()
    tt, tf = (20, 60) if schnell else (150, 1200)
    nwin = 32 if schnell else 128
    teil = G.lade_teil(KID, seed, schnell)
    tr, va, te = daten(schnell)
    bau = lambda s: LM(D, lambda d, i: FFNDicht(d, H, "gelu"))
    r0, netz = L.arm_lauf(bau, seed, tt, tf, klein=schnell)
    netz.eval()
    r0.pop("tuning_val_bpc", None)
    teil.setdefault("_lm", r0)
    G.speichere_teil(KID, seed, schnell, teil)
    x = va[:KONTEXT * 4].long().reshape(4, KONTEXT)
    y = va[1:KONTEXT * 4 + 1].long().reshape(4, KONTEXT)
    with torch.no_grad():
        ref = netz.nll(x, y).reshape(4, KONTEXT)
        chk = float((forward_cache(netz, x, y, "fenster", None) - ref).abs().max())
    assert chk < 1e-4, f"Cache-Simulation weicht von Modell ab: {chk}"
    teil.setdefault("_diagnose", diagnose(netz, va, seed))
    budgets = (16, 32, 64) if not schnell else (32,)

    def z(name, **kw):
        def f():
            b = kw.get("bud")
            bits = kw.get("bits", 16)
            return dict(bpc=bpc_cache(netz, va, nwin, **kw), cache_bytes_je_lage_kopf=cache_bytes(b if b else KONTEXT, bits), bud=b or KONTEXT, bits=bits, rot=kw.get("rot", False), politik=kw.get("politik"))
        return G.zelle(KID, seed, schnell, teil, name, f)
    # Stärkste Kontrollen zuerst: nur Quantisierung ohne Verdrängen, dann Fenster/Sink
    z("voll_16", politik="fenster", bud=None, bits=16)
    for bits in (4, 2):
        for rot in (False, True):
            z(f"voll_{bits}{'_rot' if rot else ''}", politik="fenster", bud=None, bits=bits, rot=rot)
    politiken = ("fenster", "sink", "zufall", "h2o", "born")
    for pol in politiken:
        for bud in budgets:
            z(f"{pol}_B{bud}_16", politik=pol, bud=bud, bits=16, seed=seed)
            for bits in (4, 2):
                for rot in (False, True):
                    z(f"{pol}_B{bud}_{bits}{'_rot' if rot else ''}", politik=pol, bud=bud, bits=bits, rot=rot, seed=seed)
    zz = {k: v for k, v in teil.items() if not k.startswith("_")}
    # Haupturteil: bei jeweils gleichem Byte-Budget (nächstes Paar) – Rahmen: bpc je Cache-Bytes. Idee = born_*, Kontrolle = Rest.
    def paretomin(pred):
        pts = sorted((v["cache_bytes_je_lage_kopf"], v["bpc"], k) for k, v in zz.items() if pred(v))
        return pts
    ide = [(b, p, k) for b, p, k in paretomin(lambda v: v["politik"] == "born" and v["bud"] < KONTEXT)]
    kon = [(b, p, k) for b, p, k in paretomin(lambda v: not (v["politik"] == "born" and v["bud"] < KONTEXT))]
    vergl = []
    for b, p, k in ide:
        # beste Kontrolle mit höchstens gleichen Bytes
        c = [(pp, kk) for bb, pp, kk in kon if bb <= b * 1.0001]
        if c:
            pp, kk = min(c)
            vergl.append(dict(idee=k, bytes=b, idee_bpc=p, beste_kontrolle=kk, kontrolle_bpc=pp, differenz_A_minus_B=pp - p))
    d = [v["differenz_A_minus_B"] for v in vergl]
    out = {"kid": KID, "seed": seed, "schnell": schnell, "beschreibung": __doc__, "zellen": teil, "vergleich_gleiche_bytes": vergl,
           "haupt": {"idee": "born-Verdrängung (Σα²)", "kontrollen": "beste Kontrolle (Fenster/Sink/Zufall/H2O/nur-Quantisierung) mit ≤ gleichen Bytes",
                     "einheit": "bpc", "kleiner_besser": True, "schwelle": 0.02, "mittel_differenz_A_minus_B": float(np.mean(d)) if d else None,
                     "anzahl_siege": int(sum(x > 0.02 for x in d)), "anzahl_vergleiche": len(d),
                     "born_minus_h2o": {k: zz[k.replace('born', 'h2o')]['bpc'] - zz[k]['bpc'] for k in zz if k.startswith("born_")}}}
    G.speichere(KID, seed, schnell, out)
    return out


if __name__ == "__main__":
    G.cli(KID, main)
