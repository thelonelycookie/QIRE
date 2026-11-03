#!/usr/bin/env python3
"""I-051 (vorregistriert, INSTITUT/vorreg_entwurf/I-051.md): byte-faire Rate-Guete-Messreihe im Byte-LM (W2).
Mess-Seeds 3100-3104, T in {2000, 4000, 8000, 16000}, Arme A1-A11 wie W2_entwurf.md §3, Test-bpc gegen Bytes gesamt + Wortvervollstaendigung.

Start:  OMP_NUM_THREADS=4 python3 i051_lauf.py rauchtest            (nur Tuning-Seed 950, T=200, verworfen)
        python3 i051_lauf.py lrwahl <breite> <lr>                   (Tuning-Seed 950, T=8000, eine Lernrate einer Mittelmodell-Breite)
        python3 i051_lauf.py wortpruefung                           (Tuning-Seed 950, T=8000: fp16-Referenz muss >= 5 % Woerter treffen)
        python3 i051_lauf.py lrwahl_fest                            (sammelt -> ergebnisse/I-051/lr_wahl.json; VOR den Mess-Seeds committen)
        OMP_NUM_THREADS=7 python3 i051_lauf.py einheit <seed> <T>   (Wiederaufnahme: Checkpoints je Modell, jeder Punkt einzeln)
        python3 i051_lauf.py auswertung

Arme (Schluessel arm_variante_bBits): A1 lloyd_row, A2 had_lloyd, A3 g16s8, A4 g32s8, A5 g16s16/g32s16 (Quantisierer aus w2_vortest.quant_matrix),
  A6 gptq_g32s8 / gptq_had_g32s8 (GPTQ-artig: OBS-Fehlerrueckgabe, Hessian aus 64 Kalibrierfenstern der Trainingsdaten, Eingaben aus dem fp-Modell,
  statische 8-Bit-Gruppenskalen g32 und Lloyd-Buch je Matrix), A7 had_e8 (w6_vortest2.run_arm), A8 Orbit-8D NUR Anschluss an I-050 (nicht gerechnet),
  A9 msb (Volltext arXiv:2509.03054: je 64-Zeilen-Block Betraege sortieren, Windowed Greedy Merging mit Fenster k=1 bis 2^(b-1) Gruppen,
  Kosten sum_i (|A_i|/|A|) Var(|A_i|) + lambda/|A_i|, lambda = l_min + 0,75 (l_max - l_min); Code = Vorzeichen + Gruppenindex (b Bit), Skalen bf16 je
  Gruppe und Block. Ohne die lokale Suche WGM-LO, deren Abbruchregel im Text nicht vollstaendig angegeben ist), A10 Mittelmodell fp16 und 4 Bit
  (Lloyd-1D Zeilenskala), groesste Breite d (8er-Schritte, f=4d, d durch Kopfzahl teilbar) innerhalb der Bytes von 2/3/4 bpw, Lernrate aus lr_wahl.json,
  A11 fp16-Referenz. Bytes gesamt = Indizes + Skalen + Codebuch + Vorzeichen + fp16-Rest (Einbettung, Positionen, LayerNorm, Biases).
"""
import os, sys, json, time, math, re, heapq
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(INST, "erkundung"), INST, os.path.join(HERE, "..", "runde1"), HERE): sys.path.insert(0, p)
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats
import w6_vortest2 as W6V
import w2_vortest as W2V
from w6_vortest2 import f16, rot, unrot, vorz, lloyd_q, snr_db, run_arm
from Z3_bytegleich import lm_bauen2, lm_trainiere, lm_val
import abteilungen.struktur_sprache as ss
import abteilungen.kompression_bytes as kb
from labor import statistik as S
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

ID = "I-051"
SEEDS = (3100, 3101, 3102, 3103, 3104)
TS = (2000, 4000, 8000, 16000)
TUNING_SEED = 950
LR_GROSS = 2e-3
LR_GITTER = (1e-3, 2e-3, 4e-3)
AUS = os.path.join(INST, "ergebnisse", ID)
CKD = os.path.join(INST, "ergebnisse", f"_ckpt_{ID}")
N_GEW = 786432
REST_GROSS = 112128
ZIEL_BPW = (2, 3, 4)
def ziel_bytes(b): return b * N_GEW / 8 + REST_GROSS
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def atomar(pfad, obj):
    tmp = pfad + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, pfad)


def lins(n): return [(nm, m) for nm, m in n.named_modules() if isinstance(m, nn.Linear)]
def rest_bytes(n):
    lw = {id(m.weight) for _, m in lins(n)}
    return 2 * sum(p.numel() for p in n.parameters() if id(p) not in lw)


# ------------------------------------------------------------------ Mittelmodell-Breiten
def breite_ok(d): return d % kb.koepfe(d) == 0

def bytes_mittel(d, variante):
    n = lm_bauen2(d, 4 * d)
    if variante == "fp16": return 2 * sum(p.numel() for p in n.parameters())
    L = lins(n); idx = sum(4 * m.weight.numel() for _, m in L); sk = sum(16 * m.weight.shape[0] for _, m in L); cb = 16 * 16 * len(L)
    return (idx + sk + cb) / 8 + rest_bytes(n)

def breiten():
    """{(variante, ziel_bpw): d} -- groesste zulaessige Breite (8er-Schritte) mit Bytes <= Ziel."""
    out = {}
    for v in ("fp16", "q4"):
        for z in ZIEL_BPW:
            ok = [d for d in range(16, 129, 8) if breite_ok(d) and bytes_mittel(d, v) <= ziel_bytes(z)]
            out[(v, z)] = max(ok)
    return out


# ------------------------------------------------------------------ Daten fuer die Wortmetrik (fest, Seed 0, vor dem Lauf)
BUCHST = re.compile(r"[^\W\d_]{5,}")
def ist_buchstabe(b): return (65 <= b <= 90) or (97 <= b <= 122) or b >= 128

def woerter(te, n=2000, ctx=None):
    ctx = ctx or ss.KONTEXT
    roh = bytes(te.numpy().tolist()); txt = roh.decode("utf-8", errors="strict")
    off = np.cumsum([0] + [len(c.encode("utf-8")) for c in txt])        # Zeichen -> Byte-Offset
    kand = []
    for m in BUCHST.finditer(txt):
        s, e = off[m.start()], off[m.end()]; p = off[m.start() + 3]
        if p - ctx < 0 or e - p > 20 or e >= len(roh) or ist_buchstabe(roh[e]): continue
        kand.append((int(p), int(e)))
    rng = np.random.default_rng(0)
    w = [kand[i] for i in sorted(rng.choice(len(kand), min(n, len(kand)), replace=False))]
    return w, len(kand)

_WORT = {}
def wortdaten():
    if "w" not in _WORT:
        te = ss.daten(False)[2]; w, nk = woerter(te)
        X = torch.stack([te[p - ss.KONTEXT:p].long() for p, e in w]); Z = [te[p:e].tolist() for p, e in w]
        _WORT.update(w=w, X=X, Z=Z, n_kand=nk, te=te)
    return _WORT


@torch.no_grad()
def bewerte(netz, mit_wort=True, bs=64):
    """Test-bpc (wie ss.bpc_auswerten: nicht ueberlappende Fenster), bpc auf wortinternen Positionen, Anteil exakt vervollstaendigter Woerter."""
    netz.eval(); te = ss.daten(False)[2]; ctx = ss.KONTEXT
    n = (len(te) - 1) // ctx; x = te[:n * ctx].long().reshape(n, ctx); y = te[1:n * ctx + 1].long().reshape(n, ctx)
    if "maske" not in _WORT:
        lt = torch.tensor([ist_buchstabe(b) for b in range(256)])
        _WORT["maske"] = lt[x] & lt[y]                     # wortintern: Vorgaenger und Ziel sind Buchstaben-Bytes
    mask = _WORT["maske"]; s = sw = 0.0
    for i in range(0, n, 8):
        l = F.cross_entropy(netz(x[i:i + 8]).reshape(-1, 256), y[i:i + 8].reshape(-1), reduction="none")
        s += float(l.sum()); sw += float(l[mask[i:i + 8].reshape(-1)].sum())
    out = dict(test_bpc=s / (n * ctx) / math.log(2), wort_intern_bpc=sw / float(mask.sum()) / math.log(2))
    if mit_wort:
        W = wortdaten(); X = W["X"].clone(); Z = W["Z"]; N = len(Z)
        gen = [[] for _ in range(N)]; offen = list(range(N)); beendet = [False] * N
        for schritt in range(20):            # gierig bis zum ersten Nicht-Buchstaben (Leerzeichen, Satzzeichen) oder 20 Bytes
            if not offen: break
            nxt = []
            for i in range(0, len(offen), bs):
                idx = offen[i:i + bs]; b = netz(X[idx])[:, -1].argmax(-1)
                for j, k in enumerate(idx):
                    c = int(b[j])
                    if ist_buchstabe(c):
                        gen[k].append(c); nxt.append(k); X[k] = torch.cat([X[k, 1:], b[j:j + 1]])
                    else: beendet[k] = True
            offen = nxt
        ok = [beendet[k] and gen[k] == Z[k] for k in range(N)]
        out.update(wort_acc=float(np.mean(ok)), wort_n=N)
    return out


# ------------------------------------------------------------------ A6 GPTQ-artig
def kalib_hessians(netz, seed, n_fen=64):
    tr = ss.daten(False)[0]; g = torch.Generator().manual_seed(seed + 7)
    i = torch.randint(0, len(tr) - ss.KONTEXT - 1, (n_fen,), generator=g)
    x = tr[i[:, None] + torch.arange(ss.KONTEXT)].long()
    H = {}; hooks = []
    for nm, m in lins(netz):
        def hk(mod, inp, out, nm=nm):
            a = inp[0].reshape(-1, inp[0].shape[-1]).double()
            H[nm] = H.get(nm, 0) + (a.T @ a).numpy()
        hooks.append(m.register_forward_hook(hk))
    with torch.no_grad(): netz(x)
    for h in hooks: h.remove()
    return {k: v / (n_fen * ss.KONTEXT) for k, v in H.items()}

def gptq_matrix(W, H, bits, rotiert, s, rng, g=32, damp=0.01):
    o, i = W.shape
    if rotiert:
        W = rot(W, s); Hr = rot(H.astype(np.float32), s); H = rot(Hr.T.copy(), s).T.astype(np.float64)
    sc = np.sqrt((W.reshape(o, i // g, g) ** 2).mean(2)) + 1e-12
    sc = W2V.q_s8(sc).reshape(o, i // g); scf = np.repeat(sc, g, axis=1)
    _, cb = lloyd_q(W / scf, bits, rng); t = (cb[1:] + cb[:-1]) / 2
    H = H.copy(); tot = np.diag(H) == 0; H[tot, tot] = 1; H += damp * np.mean(np.diag(H)) * np.eye(i)
    Hinv = np.linalg.cholesky(np.linalg.inv(H)).T          # obere Dreiecksmatrix
    Wc = W.astype(np.float64).copy(); Q = np.zeros_like(Wc)
    for j in range(i):
        w = Wc[:, j]; q = cb[np.searchsorted(t, w / scf[:, j])] * scf[:, j]; Q[:, j] = q
        err = (w - q) / Hinv[j, j]; Wc[:, j + 1:] -= np.outer(err, Hinv[j, j + 1:])
    Q = Q.astype(np.float32)
    a = dict(index=bits * W.size, scale=8 * sc.size + 32, cb=16 * len(cb), sign=i if rotiert else 0)
    return (unrot(Q, s) if rotiert else Q).astype(np.float32), a


# ------------------------------------------------------------------ A9 MSB (Windowed Greedy Merging, k = 1)
def bf16(x): return torch.tensor(x, dtype=torch.float32).to(torch.bfloat16).float().numpy()

def msb_gruppen(a, G):
    """a: sortierte Betraege (aufsteigend). Gibt Grenzen [0, ..., n] von G zusammenhaengenden Gruppen zurueck."""
    n = len(a); S1 = np.concatenate([[0.], np.cumsum(a)]); S2 = np.concatenate([[0.], np.cumsum(a * a)])
    h = n // 2; mu1, mu2 = a[:h].mean(), a[h:].mean()
    lmin = (a[0] - a[1]) ** 2 / (3 * n); lmax = n * (mu1 - mu2) ** 2 / 12; lam = lmin + 0.75 * (lmax - lmin)
    def c(s, e): m = e - s; return (S2[e] - S2[s] - (S1[e] - S1[s]) ** 2 / m) / n + lam / m
    st = list(range(n)); en = list(range(1, n + 1)); nx = list(range(1, n + 1)); pv = list(range(-1, n - 1)); ver = [0] * n; leb = [True] * n
    nx[-1] = -1; hp = [(c(k, k + 2) - c(k, k + 1) - c(k + 1, k + 2), k, 0) for k in range(n - 1)]; heapq.heapify(hp); anz = n
    while anz > G and hp:
        d, k, v = heapq.heappop(hp)
        if not leb[k] or v != ver[k] or nx[k] < 0: continue
        r = nx[k]; en[k] = en[r]; leb[r] = False; nx[k] = nx[r]
        if nx[k] >= 0: pv[nx[k]] = k
        anz -= 1; ver[k] += 1
        if nx[k] >= 0:
            r2 = nx[k]; heapq.heappush(hp, (c(st[k], en[r2]) - c(st[k], en[k]) - c(st[r2], en[r2]), k, ver[k]))
        p = pv[k]
        if p >= 0:
            ver[p] += 1; heapq.heappush(hp, (c(st[p], en[k]) - c(st[p], en[p]) - c(st[k], en[k]), p, ver[p]))
    gr = [0]; k = 0
    while k >= 0: gr.append(en[k]); k = nx[k]
    return gr

def msb_matrix(W, bits, blk=64):
    o, i = W.shape; Q = np.empty_like(W); G = 2 ** (bits - 1); nsk = 0
    for r0 in range(0, o, blk):
        B = W[r0:r0 + blk]; a = np.abs(B).ravel(); ordn = np.argsort(a, kind="stable"); asrt = a[ordn]
        gr = msb_gruppen(asrt.astype(np.float64), G); q = np.empty_like(asrt)
        for s, e in zip(gr[:-1], gr[1:]): q[s:e] = bf16(asrt[s:e].mean())
        mag = np.empty_like(a); mag[ordn] = q; Q[r0:r0 + blk] = (np.sign(B).ravel() * mag).reshape(B.shape); nsk += len(gr) - 1
    return Q.astype(np.float32), dict(index=bits * W.size, scale=16 * nsk, cb=0, sign=0)


# ------------------------------------------------------------------ Punkte (PTQ)
PTQ = [("A1", "lloyd_row", b) for b in (2, 3, 4)] + [("A2", "had_lloyd", b) for b in (2, 3, 4)] + \
      [("A3", "g16s8", b) for b in (1, 2, 3)] + [("A4", "g32s8", b) for b in (1, 2, 3)] + \
      [("A5", "g16s16", b) for b in (1, 2, 3)] + [("A5", "g32s16", b) for b in (1, 2, 3)] + \
      [("A6", "gptq_g32s8", b) for b in (2, 3, 4)] + [("A6", "gptq_had_g32s8", b) for b in (2, 3, 4)] + \
      [("A7", "had_e8", b) for b in (2, 3)] + [("A9", "msb", b) for b in (2, 3, 4)]
EINFACH = {"lloyd_row": (None, 16, False), "had_lloyd": (None, 16, True), "g16s8": (16, 8, False), "g32s8": (32, 8, False),
           "g16s16": (16, 16, False), "g32s16": (32, 16, False)}

def quantisiere(var, bits, orig, seed, ctxH):
    rng = np.random.default_rng(seed * 10 + bits); acc = dict(index=0, scale=0, cb=0, sign=0); Wq = []; t = time.time()
    if var == "had_e8":
        W6V.SEED = seed; Wq, a, tm, _ = run_arm("had_e8", bits, orig, None, rng, {"e8tab_cached": None})
        acc = dict(index=a["index_bits"], scale=a["scale_bits"], cb=a["cb_bits"], sign=a["sign_bits"])
    else:
        for k, W in enumerate(orig):
            if var in EINFACH:
                g, sb, rotd = EINFACH[var]; W2V.SEED = seed; q, a = W2V.quant_matrix(W, bits, g, sb, rotd, k, rng)
            elif var.startswith("gptq"):
                rotd = "had" in var; s = vorz(W.shape[1], seed * 101 + k + 1) if rotd else None
                q, a = gptq_matrix(W, ctxH["H"][k], bits, rotd, s, rng)
            elif var == "msb":
                q, a = msb_matrix(W, bits)
            Wq.append(q)
            for kk in acc: acc[kk] += a[kk]
    return Wq, acc, time.time() - t


# ------------------------------------------------------------------ Modelle
def modell(seed, T, d=128, lr=LR_GROSS, schnell=False):
    os.makedirs(CKD, exist_ok=True)
    ck = os.path.join(CKD, f"s{seed}_T{T}_d{d}_lr{lr:g}" + ("_schnell" if schnell else "") + ".pt")
    n = lm_bauen2(d, 4 * d)
    if os.path.exists(ck):
        c = torch.load(ck); n.load_state_dict(c["sd"]); n.eval(); return n, c
    torch.manual_seed(seed if d == 128 else seed + d); n = lm_bauen2(d, 4 * d)
    r = lm_trainiere(n, seed, T, lr=lr, schnell=schnell)
    c = dict(sd=n.state_dict(), val_bpc=r["bpc"], sek=r["sekunden"], instabil=r["instabil"], T=T, d=d, lr=lr)
    torch.save(c, ck + ".tmp"); os.replace(ck + ".tmp", ck); n.eval()
    log(f"trainiert s{seed} T{T} d{d} lr{lr:g}: val {r['bpc']:.4f} ({r['sekunden']:.0f}s)")
    return n, c

def mit_gewichten(n, Wq):
    for (_, m), w in zip(lins(n), Wq): m.weight.data = torch.from_numpy(np.asarray(w, np.float32))
    return n


def einheit(seed, T, schnell=False, lr_tab=None):
    os.makedirs(AUS, exist_ok=True)
    tag = f"s{seed}_T{T}" + ("_schnell" if schnell else "")
    pfad = os.path.join(CKD if schnell else AUS, f"roh_{tag}.json"); os.makedirs(os.path.dirname(pfad), exist_ok=True)
    res = json.load(open(pfad)) if os.path.exists(pfad) else dict(id=ID, seed=seed, T=T, punkte={}, fertig=False)
    if res.get("fertig"): log(tag, "schon fertig"); return res
    if lr_tab is None:
        lr_tab = {int(k): v for k, v in json.load(open(os.path.join(AUS, "lr_wahl.json")))["lr_je_breite"].items()}
    net, c = modell(seed, T, schnell=schnell)
    orig = [m.weight.data.numpy().astype(np.float32).copy() for _, m in lins(net)]; rb = rest_bytes(net)
    def ablegen(key, info, n_eval, bytes_ges, extra):
        t = time.time(); r = bewerte(n_eval)
        res["punkte"][key] = dict(**info, bytes_gesamt=float(bytes_ges), **r, eval_s=time.time() - t, **extra); atomar(pfad, res)
        log(tag, f"{key:22s} B {bytes_ges/1e3:7.1f}k bpc {r['test_bpc']:.4f} wort {r.get('wort_acc', float('nan')):.3f} intern {r['wort_intern_bpc']:.4f}")
    if "A11_fp16" not in res["punkte"]:
        ablegen("A11_fp16", dict(arm="A11", variante="fp16", bits=16, bpw=16.0), mit_gewichten(modell(seed, T, schnell=schnell)[0], [f16(w) for w in orig]),
                2 * N_GEW + rb, dict(fp32_val_bpc=float(c["val_bpc"]), train_s=c["sek"], instabil=c["instabil"]))
    ctxH = {}
    for arm, var, bits in PTQ:
        key = f"{arm}_{var}_b{bits}"
        if key in res["punkte"]: continue
        if var.startswith("gptq") and "H" not in ctxH:
            Hd = kalib_hessians(modell(seed, T, schnell=schnell)[0], seed); ctxH["H"] = [Hd[nm] for nm, _ in lins(net)]
        Wq, acc, tq = quantisiere(var, bits, orig, seed, ctxH); tot = sum(acc.values())
        ablegen(key, dict(arm=arm, variante=var, bits=bits, bpw=tot / N_GEW, bpw_skala=acc["scale"] / N_GEW), mit_gewichten(modell(seed, T, schnell=schnell)[0], Wq),
                tot / 8 + rb, dict(snr_db=snr_db(np.concatenate([w.ravel() for w in orig]), np.concatenate([w.ravel() for w in Wq])), quant_s=tq))
    for (v, z), d in breiten().items():
        key = f"A10_mittel_{v}_z{z}"
        if key in res["punkte"]: continue
        lr = lr_tab[d]; n2, c2 = modell(seed, T, d=d, lr=lr, schnell=schnell)
        if v == "fp16":
            W2 = [f16(m.weight.data.numpy()) for _, m in lins(n2)]; acc = None; by = bytes_mittel(d, "fp16")
        else:
            rng = np.random.default_rng(seed * 10 + 4); W2 = []; acc = dict(index=0, scale=0, cb=0, sign=0); W2V.SEED = seed
            for k, (_, m) in enumerate(lins(n2)):
                q, a = W2V.quant_matrix(m.weight.data.numpy().astype(np.float32), 4, None, 16, False, k, rng); W2.append(q)
                for kk in acc: acc[kk] += a[kk]
            by = sum(acc.values()) / 8 + rest_bytes(n2)
        ablegen(key, dict(arm="A10", variante=f"mittel_{v}", ziel_bpw=z, d=d, lr=lr), mit_gewichten(n2, W2), by,
                dict(val_bpc_fp32=float(c2["val_bpc"]), train_s=c2["sek"], instabil=c2["instabil"]))
    res["fertig"] = True; res["laufzeit_s"] = time.time() - T0; atomar(pfad, res); log(tag, "fertig")
    return res


# ------------------------------------------------------------------ Lernratenwahl und Wortpruefung (nur Tuning-Seed 950)
def lrwahl(d, lr):
    n, c = modell(TUNING_SEED, 8000, d=d, lr=lr)
    p = os.path.join(CKD, f"lrwahl_d{d}_lr{lr:g}.json"); atomar(p, dict(d=d, lr=lr, val_bpc=float(c["val_bpc"]), instabil=c["instabil"], sek=c["sek"]))

def wortpruefung():
    n, c = modell(TUNING_SEED, 8000)
    r = bewerte(mit_gewichten(n, [f16(m.weight.data.numpy()) for _, m in lins(n)]))
    W = wortdaten(); atomar(os.path.join(CKD, "wortpruefung.json"), dict(**r, n_kandidaten=W["n_kand"], val_bpc=float(c["val_bpc"])))
    log("Wortpruefung", r)

def lrwahl_fest():
    tab, roh = {}, {}
    for (v, z), d in breiten().items():
        if d in tab: continue
        werte = {lr: json.load(open(os.path.join(CKD, f"lrwahl_d{d}_lr{lr:g}.json")))["val_bpc"] for lr in LR_GITTER}
        roh[d] = werte; tab[d] = min(werte, key=werte.get)
    wp = json.load(open(os.path.join(CKD, "wortpruefung.json")))
    out = dict(id=ID, tuning_seed=TUNING_SEED, T=8000, kriterium="Val-bpc (dev), Gitter 1e-3/2e-3/4e-3 je Breite",
               breiten={f"{v}_z{z}": d for (v, z), d in breiten().items()}, lr_je_breite=tab, val_bpc_je_breite_und_lr=roh,
               rand={d: tab[d] in (LR_GITTER[0], LR_GITTER[-1]) for d in tab}, lr_gross=LR_GROSS,
               wortpruefung=dict(fp16_wort_acc_T8000=wp["wort_acc"], schwelle=0.05, pruefbar=wp["wort_acc"] >= 0.05, n_woerter=wp["wort_n"],
                                 n_kandidaten=wp["n_kandidaten"], test_bpc=wp["test_bpc"]))
    os.makedirs(AUS, exist_ok=True); atomar(os.path.join(AUS, "lr_wahl.json"), out); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ Auswertung (vorregistriert)
def interpol(pkte, ziel, tol=0.05):
    """pkte: [(bytes, wert)] einer Kurve; linear in log-Bytes; ausserhalb hoechstens tol relativ (Steigung des Randsegments)."""
    p = sorted(pkte)
    if len(p) < 2: return None
    xs = np.log([a for a, _ in p]); ys = [b for _, b in p]; x = math.log(ziel)
    if x < xs[0] - math.log1p(tol) or x > xs[-1] + math.log1p(tol): return None
    j = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
    return ys[j] + (ys[j + 1] - ys[j]) * (x - xs[j]) / (xs[j + 1] - xs[j])

ROT = {"had_lloyd", "had_e8"}; ROTFREI = {"g16s8", "g32s8", "gptq_g32s8", "msb"}

def auswertung():
    lw = json.load(open(os.path.join(AUS, "lr_wahl.json")))
    roh = {}
    for s in SEEDS:
        for T in TS:
            p = os.path.join(AUS, f"roh_s{s}_T{T}.json")
            if os.path.exists(p) and json.load(open(p)).get("fertig"): roh[(s, T)] = json.load(open(p))
    out = dict(id=ID, einheiten_fertig=len(roh), einheiten_gesamt=len(SEEDS) * len(TS), wortmetrik_pruefbar=lw["wortpruefung"]["pruefbar"],
               hinweise=["A8 Orbit-8D nur als Anschluss an I-050 (andere Seeds), nicht in den gepaarten Tests.",
                         "A9 MSB ohne lokale Suche (WGM-LO), sonst nach Volltext; A6 GPTQ-artig mit Eingaben aus dem fp-Modell (nicht sequentiell).",
                         "Interpolation linear in log-Bytes, Randextrapolation hoechstens 5 % der Bytes; A10 gilt direkt fuer seinen Zielpunkt (Bytes <= Ziel).",
                         "H1: Rotationsarme A2, A7 gegen den besten rotationsfreien Arm (A3, A4, A6 ohne Hadamard, A9), einseitig, Holm ueber 2 Arme x 4 T.",
                         "H2: Mittelmodell = besseres von fp16/4 Bit je Zielpunkt und T (Mittel ueber Seeds); Vorzeichentest der Steigung je Seed, Holm ueber 3 Zielpunkte.",
                         "H3: Spearman zwischen Rang nach Test-bpc und nach Wortanteil bei 2 bpw je T (Seed-Mittel); Urteil am Mittel der vier rho.",
                         "Wirkung klassisch (I-038): quanten-inspiriert."])
    if len(roh) < out["einheiten_gesamt"]: out["warnung"] = "nicht alle Einheiten fertig"
    def kurven(r, groesse):
        k = {}
        for key, p in r["punkte"].items():
            if p["arm"] in ("A10", "A11"): continue
            k.setdefault(p["variante"], []).append((p["bytes_gesamt"], p[groesse]))
        return k
    def wert(s, T, var, z, groesse="test_bpc"):
        r = roh[(s, T)]
        if var.startswith("mittel"):
            p = r["punkte"].get(f"A10_{var}_z{z}"); return None if p is None else p[groesse]
        return interpol(kurven(r, groesse)[var], ziel_bytes(z))
    alle_var = sorted({p["variante"] for r in roh.values() for p in r["punkte"].values() if p["arm"] != "A11"})
    seeds_T = lambda T: [s for s in SEEDS if (s, T) in roh]
    tab = {}
    for z in ZIEL_BPW:
        for T in TS:
            ss_ = seeds_T(T)
            if len(ss_) < 2: continue
            V = {v: [wert(s, T, v, z) for s in ss_] for v in alle_var}
            V = {v: np.array(x) for v, x in V.items() if all(a is not None for a in x)}
            best = min(V, key=lambda v: V[v].mean()); p, info = {}, {}
            for v in V:
                if v == best: continue
                d = V[v] - V[best]; p[v] = float(stats.ttest_rel(V[v], V[best]).pvalue)
                info[v] = dict(mittel=float(V[v].mean()), diff=float(d.mean()), p_tost=S.tost_t(d, 0.02))
            ph = S.holm_adjustiert(p) if p else {}
            for v in info: info[v].update(p=p[v], p_holm=ph[v], schlechter_gesichert=bool(ph[v] < 0.05), gleichwertig=bool(info[v]["p_tost"] < 0.05))
            tab[f"z{z}_T{T}"] = dict(bester=best, bester_mittel=float(V[best].mean()), n=len(ss_), gegen_besten=info)
    out["zielpunkte"] = tab
    # H1
    p, info = {}, {}
    for T in TS:
        ss_ = seeds_T(T)
        if len(ss_) < 2: continue
        V = {v: np.array([wert(s, T, v, 2) for s in ss_]) for v in ROT | ROTFREI if all(wert(s, T, v, 2) is not None for s in ss_)}
        frei = [v for v in V if v in ROTFREI]
        if not frei: continue
        bf = min(frei, key=lambda v: V[v].mean())
        for v in [v for v in V if v in ROT]:
            k = f"{v}<{bf}@T{T}"; p[k] = float(stats.ttest_rel(V[v], V[bf], alternative="less").pvalue); info[k] = dict(diff=float((V[v] - V[bf]).mean()))
    ph = S.holm_adjustiert(p) if p else {}
    for k in info: info[k].update(p=p[k], p_holm=ph[k])
    out["H1"] = dict(tests=info, urteil=("BESTAETIGT: kein Rotationsarm signifikant besser" if not any(v["p_holm"] < 0.05 for v in info.values())
                                          else "ABGELEHNT: " + ", ".join(k for k, v in info.items() if v["p_holm"] < 0.05)))
    # H2
    p, info = {}, {}
    for z in ZIEL_BPW:
        D = {}
        for T in TS:
            ss_ = seeds_T(T)
            if len(ss_) < 2: continue
            V = {v: np.array([wert(s, T, v, z) for s in ss_]) for v in alle_var if all(wert(s, T, v, z) is not None for s in ss_)}
            ptq = [v for v in V if not v.startswith("mittel")]; mit = [v for v in V if v.startswith("mittel")]
            if not ptq or not mit: continue
            bp = min(ptq, key=lambda v: V[v].mean()); bm = min(mit, key=lambda v: V[v].mean())
            for s, dm in zip(ss_, V[bm] - V[bp]): D.setdefault(s, {})[T] = float(dm)
        steig = [float(np.polyfit(np.log(list(d.keys())), list(d.values()), 1)[0]) for d in D.values() if len(d) == len(TS)]
        if len(steig) >= 2:
            neg = sum(x < 0 for x in steig); p[f"z{z}"] = float(stats.binomtest(neg, len(steig), 0.5, alternative="greater").pvalue)
            info[f"z{z}"] = dict(steigungen=steig, negativ=neg, n=len(steig), diff_je_T={str(T): float(np.mean([d[T] for d in D.values()])) for T in TS})
    ph = S.holm_adjustiert(p) if p else {}
    for k in info: info[k].update(p_vorzeichen=p[k], p_holm=ph[k])
    out["H2"] = dict(tests=info, urteil="; ".join(f"{k}: {'JA' if v['p_holm'] < 0.05 else 'nicht gesichert'} ({v['negativ']}/{v['n']} Steigungen < 0)" for k, v in info.items()),
                     hinweis="Kleinstes moegliches p bei n = 5 Seeds im Vorzeichentest: 0,031; nach Holm ueber 3 Tests nur fuer den kleinsten erreichbar, wenn 5/5.")
    # H3
    rhos = {}
    for T in TS:
        ss_ = seeds_T(T)
        if len(ss_) < 2: continue
        V = {v: (np.mean([wert(s, T, v, 2) for s in ss_]), np.mean([wert(s, T, v, 2, "wort_acc") for s in ss_])) for v in alle_var
             if all(wert(s, T, v, 2) is not None and wert(s, T, v, 2, "wort_acc") is not None for s in ss_)}
        if len(V) >= 3: rhos[str(T)] = dict(rho=float(stats.spearmanr([a for a, _ in V.values()], [-b for _, b in V.values()]).statistic), n_arme=len(V))
    rm = float(np.mean([r["rho"] for r in rhos.values()])) if rhos else None
    out["H3"] = dict(rho_je_T=rhos, rho_mittel=rm, urteil=("NICHT PRUEFBAR (Wortmetrik < 5 % bei fp16 T=8000), nur berichtet" if not out["wortmetrik_pruefbar"] else
                                                           ("JA, Rangfolgen weichen ab (rho < 0,8)" if rm is not None and rm < 0.8 else "NEIN, Rangfolgen stimmen ueberein (rho >= 0,8)")))
    atomar(os.path.join(AUS, "auswertung.json"), out)
    md = [f"# I-051 Auswertung (automatisch, {time.strftime('%d.%m.%Y %H:%M')})", "", f"Einheiten fertig: {len(roh)}/{out['einheiten_gesamt']}. Test-bpc bei Zielbytes (2/3/4 bpw + fp16-Rest).", "",
          "| Ziel | T | bester Arm (bpc) | gesichert schlechter | gleichwertig (TOST ±0,02) |", "|---|---|---|---|---|"]
    for k, v in tab.items():
        md.append(f"| {k.split('_')[0]} | {k.split('_')[1]} | {v['bester']} ({v['bester_mittel']:.4f}) | " +
                  ", ".join(f"{a} {i['diff']:+.3f}" for a, i in v["gegen_besten"].items() if i["schlechter_gesichert"]) + " | " +
                  ", ".join(a for a, i in v["gegen_besten"].items() if i["gleichwertig"]) + " |")
    md += ["", f"**H1:** {out['H1']['urteil']}. " + "; ".join(f"{k} {v['diff']:+.4f} (p_Holm {v['p_holm']:.3g})" for k, v in out["H1"]["tests"].items()),
           f"**H2:** {out['H2']['urteil']}. " + "; ".join(f"{k}: Differenz Mittel−PTQ je T " + ", ".join(f"{T} {x:+.3f}" for T, x in v["diff_je_T"].items()) for k, v in out["H2"]["tests"].items()),
           f"**H3:** {out['H3']['urteil']}; rho je T " + ", ".join(f"{T} {r['rho']:.2f}" for T, r in rhos.items()) + (f", Mittel {rm:.2f}" if rm is not None else ""), ""] + [f"- {x}" for x in out["hinweise"]]
    open(os.path.join(AUS, "auswertung.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "einheit":
        s, T = int(sys.argv[2]), int(sys.argv[3]); assert s in SEEDS and T in TS; einheit(s, T)
    elif a == "rauchtest":
        tab = {d: LR_GROSS for d in set(breiten().values())}; einheit(TUNING_SEED, 200, schnell=True, lr_tab=tab)
    elif a == "lrwahl": lrwahl(int(sys.argv[2]), float(sys.argv[3]))
    elif a == "wortpruefung": wortpruefung()
    elif a == "lrwahl_fest": lrwahl_fest()
    elif a == "breiten": print({f"{v}_z{z}": (d, bytes_mittel(d, v), ziel_bytes(z)) for (v, z), d in breiten().items()})
    else: auswertung()
