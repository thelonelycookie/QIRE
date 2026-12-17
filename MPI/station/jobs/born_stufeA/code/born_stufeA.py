# -*- coding: utf-8 -*-
"""Born-Sampling Stufe A im Heimatregime (Bewertungsprotokoll v2 §3 und §6; Audit Phase 2: P1, K10, TR17, TR01). Job born_stufeA, nur CPU.

Tuning-Seeds 950-952 (Vortest 959), keine Mess-Seeds. Ehrlich: Die Wirkung ist klassisch (I-038), „quanten-inspiriert“.

Stufen (--stufen):
  landkarte  (a) Synthetische Matmul-Reihe A (m x n) @ B (n x p): regelbare Schiefe (Zipf-Exponent der Spaltenlängen von A, Zeilenlängen von B), Kopplung der Ausreißer
             (gleich / unabhängig / gegenläufig), Dichte (1,0 / 0,2), Budget k/n = 1/2 ... 1/64. Verfahren: born, optimal (DKM), uniform, topk (verzerrt),
             born_ohne (Horvitz-Thompson), mix25/mix50 (c: deterministisch die größten p, Rest unverzerrt per Born), born+H, uniform+H (Hadamard), uniform_b (Placebo).
             Fehler = relative Frobenius-Abweichung (RMS über Ziehungen), Verzerrung getrennt; Kosten = Multiplikationen inkl. Normen/Rotation + Auswahlvergleiche.
             Positivkontrolle: gemessene Varianz gegen DKM-Formel (`theoretische_varianz`).
  mlp        (b) MLP 784-H-H-10 auf MNIST und Fashion, Regime relu (dünn) und gelu_ln (dicht, flach), Adam, Zeitreihe bei 1000/4000/12000 Schritten.
             Arme: dicht, dicht_b (Placebo), klein@F (dichtes Netz gleicher Schritt-Kosten inkl. Auswahl), {born, optimal, uniform, topk, mix}_{fwd, bwd, fwdbwd}@F.
             fwd = Näherung nur vorwärts (P1), bwd = nur rückwärts (TR17, unverzerrter Gradient über viele Schritte), fwdbwd = beides.
  lm         (b) Byte-LM (lm_gestell.MiniLM, FFN-Matmuls genähert, UD_German-GSD) dasselbe Arm-Raster, bpc bei 3 Zeitpunkten.
Lernrate je Arm und Zelle auf Seed 950 gesucht (Gitter nach beiden Seiten verlängert bis nicht mehr am Rand, max. 2 Verlängerungen je Seite), dann Seeds 950-952.
Wiederaufnahme: je Lauf eine JSON-Datei (atomar). Rechnen mit Prozessen (--prozesse), je Prozess 1 Thread.

Aufruf (im Job-Ordner):  python code/born_stufeA.py --daten <ordner> --aus ergebnisse [--stufen landkarte,mlp,lm] [--seeds 950 951 952] [--prozesse 72]
                         python code/born_stufeA.py --vortest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import born_sampling as bs  # noqa: E402
import lm_gestell as lg  # noqa: E402

CODE_VERSION = "born_stufeA-1"
TUNING_SEEDS = tuple(range(950, 960))
STANDARD_SEEDS = (950, 951, 952)
STOP = False
FRAKTIONEN = (2, 4, 8, 16, 32)                  # k/n = 1/F (>= 5 Betriebspunkte)
VERFAHREN_T = ("born", "optimal", "uniform", "topk", "mix")
VARIANTEN = ("fwd", "bwd", "fwdbwd")
ZEITEN_MLP = (1000, 4000, 12000)
ZEITEN_LM = (500, 2000, 6000)
LR_MLP = (1e-3, 3e-3, 1e-2)
LR_LM = (1e-3, 3e-3, 1e-2)
MIX_ANTEIL = 0.5


def log(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


def _stop(signum, frame):
    global STOP
    STOP = True
    log(f"Signal {signum}: nach den laufenden Aufgaben stoppen (Wiederaufnahme beim nächsten Start).")


def schreibe(pfad: Path, obj):
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_name(pfad.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, pfad)


def lies(pfad: Path):
    return json.loads(pfad.read_text(encoding="utf-8"))


# ======================================================================================================== Näherung und Kosten
def ziehe_mix(a: torch.Tensor, b: torch.Tensor, k: int, gen: torch.Generator, anteil=MIX_ANTEIL):
    """(c) Mischung: die k1 = round(anteil*k) Spalten mit größtem p (p ~ ||a_j||^2) EXAKT (Gewicht 1), der Rest (k2) per Born unter den übrigen,
    mit Zurücklegen, Gewicht 1/(k2 p'_j). Unverzerrt: E = Summe_top + Summe_Rest = AB."""
    n = a.shape[1]
    k = min(int(k), n)
    k1 = min(int(round(anteil * k)), k)
    p = torch.linalg.vector_norm(a.double(), dim=0) ** 2
    p = p / p.sum() if float(p.sum()) > 0 else torch.full((n,), 1.0 / n, dtype=torch.float64)
    top = torch.topk(p, k1).indices if k1 > 0 else torch.zeros(0, dtype=torch.long)
    C = a[:, top] @ b[top, :] if k1 > 0 else torch.zeros(a.shape[0], b.shape[1], dtype=a.dtype)
    k2 = k - k1
    if k2 > 0 and k1 < n:
        maske = torch.ones(n, dtype=torch.bool)
        maske[top] = False
        rest = torch.nonzero(maske).squeeze(1)
        pr = p[rest]
        pr = pr / pr.sum() if float(pr.sum()) > 0 else torch.full_like(pr, 1.0 / pr.numel())
        j = torch.multinomial(pr, k2, replacement=True, generator=gen)
        w = (1.0 / (k2 * pr[j])).to(a.dtype)
        C = C + (a[:, rest[j]] * w[None, :]) @ b[rest[j], :]
    return C


def approx(a: torch.Tensor, b: torch.Tensor, k: int, verf: str, gen: torch.Generator, rotation=None):
    """Näherung von a @ b über die innere Dimension. k >= n -> exakt. verf: born, optimal, uniform, topk, born_ohne, mix, mix25, mix50."""
    n = a.shape[1]
    if k >= n:
        return a @ b
    if verf.startswith("mix"):
        anteil = {"mix": MIX_ANTEIL, "mix25": 0.25, "mix50": 0.5}[verf]
        return ziehe_mix(a, b, k, gen, anteil)
    v = {"born_ohne": "born_ohne_zuruecklegen"}.get(verf, verf)
    return bs.approx_matmul(a, b, int(k), v, rotation, seed=gen)


def auswahl_vergleiche(verf: str, n: int, k: int) -> float:
    """Vergleiche/Additionen der Auswahl (nicht in den Multiplikationen): Sortieren für topk/mix, Kumulieren für Ziehen."""
    if verf == "uniform":
        return 0.0
    if verf == "topk" or verf.startswith("mix"):
        return n * math.log2(max(k, 2)) + n
    return 2.0 * n


def kosten_matmul(rows: int, n: int, cols: int, k: int | None, verf: str | None, rotation=None) -> dict:
    """Multiplikationen (Kern + Normen + Rotation) und Auswahlvergleiche eines Produkts rows x n @ n x cols."""
    dicht = rows * n * cols
    if k is None or k >= n:
        return {"mult": dicht, "auswahl": 0.0, "dicht": dicht}
    z = bs.zaehle_multiplikationen(rows, n, cols, k, rotation, "born")
    mult = rows * k * cols
    if verf == "uniform":
        norm = 0
    elif verf == "optimal":
        norm = rows * n + n * cols
    else:
        norm = rows * n
    mult += norm + z["rotation_mult"]
    return {"mult": mult, "auswahl": auswahl_vergleiche(verf, n, k), "dicht": dicht}


def kosten_linear_schritt(batch: int, n: int, o: int, f: int | None, verf: str | None, var: str | None) -> dict:
    """Ein Trainingsschritt einer Schicht (n -> o): Vorwärts x@W^T, Rückwärts dX = G@W und dW = X^T@G. f = Nenner des Budgets (k = n/f)."""
    kf = max(1, round(n / f)) if (f and var in ("fwd", "fwdbwd")) else None
    vorw = kosten_matmul(batch, n, o, kf, verf)
    if var in ("bwd", "fwdbwd"):
        kd, kw = max(1, round(o / f)), max(1, round(batch / f))
        dx = kosten_matmul(batch, o, n, kd, verf)
        dw = kosten_matmul(n, batch, o, kw, verf)
    else:
        dx, dw = kosten_matmul(batch, o, n, None, None), kosten_matmul(n, batch, o, None, None)
    return {"mult": vorw["mult"] + dx["mult"] + dw["mult"], "auswahl": vorw["auswahl"] + dx["auswahl"] + dw["auswahl"], "dicht": vorw["dicht"] + dx["dicht"] + dw["dicht"],
            "mult_vorwaerts": vorw["mult"]}


class AMatmul(torch.autograd.Function):
    """y = x @ w_t. Vorwärts genähert (kf) oder exakt; Rückwärts dX = G @ w_t^T und dW_t = x^T @ G exakt oder genähert (kd, kw)."""

    @staticmethod
    def forward(ctx, x, w_t, kf, kd, kw, verf, gen):
        ctx.save_for_backward(x, w_t)
        ctx.kd, ctx.kw, ctx.verf, ctx.gen = kd, kw, verf, gen
        return approx(x, w_t, kf, verf, gen) if kf else x @ w_t

    @staticmethod
    def backward(ctx, G):
        x, w_t = ctx.saved_tensors
        gx = approx(G, w_t.T, ctx.kd, ctx.verf, ctx.gen) if ctx.kd else G @ w_t.T
        gw = approx(x.T, G, ctx.kw, ctx.verf, ctx.gen) if ctx.kw else x.T @ G
        return gx, gw, None, None, None, None, None


class ALinear(nn.Module):
    """Linearschicht mit genäherten Matmuls im Training (Auswertung exakt, `naeherung_eval` für die Näherung)."""

    def __init__(self, lin: nn.Linear, arm: dict | None, gen: torch.Generator):
        super().__init__()
        self.lin, self.arm, self.gen = lin, arm, gen
        self.naeherung_eval = False

    def forward(self, x):
        arm = self.arm
        if arm is None or (not self.training and not self.naeherung_eval):
            return self.lin(x)
        n, o = self.lin.in_features, self.lin.out_features
        sh = x.shape
        x2 = x.reshape(-1, n)
        f, var = arm["f"], arm["var"]
        kf = max(1, round(n / f)) if var in ("fwd", "fwdbwd") else None
        kd = max(1, round(o / f)) if (var in ("bwd", "fwdbwd") and self.training) else None
        kw = max(1, round(x2.shape[0] / f)) if (var in ("bwd", "fwdbwd") and self.training) else None
        y = AMatmul.apply(x2, self.lin.weight.T, kf, kd, kw, arm["verf"], self.gen)
        if self.lin.bias is not None:
            y = y + self.lin.bias
        return y.reshape(*sh[:-1], o)


def arm_liste():
    """Alle Arme (Name, Spezifikation). f = Nenner des Budgets."""
    arme = [("dicht", {"typ": "dicht"}), ("dicht_b", {"typ": "dicht", "seed_versatz": 500})]
    for f in FRAKTIONEN:
        arme.append((f"klein@{f}", {"typ": "klein", "f": f}))
        for v in VERFAHREN_T:
            for var in VARIANTEN:
                arme.append((f"{v}_{var}@{f}", {"typ": "approx", "verf": v, "var": var, "f": f}))
    return arme


# ======================================================================================================== (a) Landkarte
def synth(m, n, p, alpha, kopplung, dichte, seed):
    """A (m x n), B (n x p): Spaltenlängen von A ~ Rang^-alpha, Zeilenlängen von B ~ Rang^-alpha; kopplung: gleich (dieselben Ausreißer), unabh, gegen."""
    g = torch.Generator().manual_seed(seed)
    sc = torch.arange(1, n + 1, dtype=torch.float32) ** (-float(alpha))
    pa = torch.randperm(n, generator=g)
    sa = torch.empty(n)
    sa[pa] = sc
    if kopplung == "gleich":
        sb = sa.clone()
    elif kopplung == "gegen":
        sb = torch.empty(n)
        sb[pa] = sc.flip(0)
    else:
        pb = torch.randperm(n, generator=g)
        sb = torch.empty(n)
        sb[pb] = sc
    A = torch.randn(m, n, generator=g) * sa[None, :]
    if dichte < 1.0:
        A = A * (torch.rand(m, n, generator=g) < dichte).float()
    B = torch.randn(n, p, generator=g) * sb[:, None]
    return A, B


LANDKARTE_VERFAHREN = (("born", None), ("optimal", None), ("uniform", None), ("topk", None), ("born_ohne", None), ("mix25", None), ("mix50", None),
                       ("born", "hadamard"), ("uniform", "hadamard"), ("uniform_b", None))


def landkarte_zelle(args):
    seed, alpha, kopplung, dichte, f, R, m, n, p = args
    A, B = synth(m, n, p, alpha, kopplung, dichte, seed)
    C = A @ B
    cn = float(torch.linalg.matrix_norm(C.double(), "fro"))
    if cn == 0:
        return None
    k = max(1, n // f)
    zeilen = {"seed": seed, "alpha": alpha, "kopplung": kopplung, "dichte": dichte, "f": f, "k": k, "n": n, "m": m, "p": p, "kohaerenz_A": bs.kohaerenz(A, 0),
              "kohaerenz_B": bs.kohaerenz(B.T, 0), "verfahren": {}}
    for name, rot in LANDKARTE_VERFAHREN:
        verf = "uniform" if name == "uniform_b" else name
        gen = torch.Generator().manual_seed(seed * 1000 + (7 if name == "uniform_b" else 1) + (3 if rot else 0))
        summe = torch.zeros_like(C, dtype=torch.float64)
        sq = 0.0
        for _ in range(R):
            Ct = approx(A, B, k, verf, gen, rot)
            summe += Ct.double()
            sq += float(torch.sum((Ct.double() - C.double()) ** 2))
        mittel = summe / R
        bias = float(torch.linalg.matrix_norm(mittel - C.double(), "fro")) / cn
        rms = math.sqrt(sq / R) / cn
        kost = kosten_matmul(m, n, p, k, verf, rot)
        theo = None
        if verf in ("born", "optimal", "uniform") and rot is None:
            theo = math.sqrt(bs.theoretische_varianz(A, B, k, verf, None, 0)) / cn
        zeilen["verfahren"][name + ("+H" if rot else "")] = {"rms": rms, "bias_rel": bias, "mult": kost["mult"], "auswahl": kost["auswahl"], "dicht": kost["dicht"],
                                                              "rms_theorie": theo}
    return zeilen


def stufe_landkarte(aus: Path, seeds, klein=False, prozesse=1, nur_zaehlen=False):
    m, n, p = (16, 128, 16) if klein else (64, 1024, 64)
    alphas = (0.0, 1.5) if klein else (0.0, 0.5, 1.0, 1.5, 2.0)
    koppl = ("gleich", "unabh") if klein else ("gleich", "unabh", "gegen")
    dichten = (1.0,) if klein else (1.0, 0.2)
    fs = (2, 8) if klein else (2, 4, 8, 16, 32, 64)
    R = 20 if klein else 40
    n_neu = 0
    for seed in seeds:
        pfad = aus / "zwischen" / f"landkarte_s{seed}.json"
        if pfad.exists():
            continue
        n_neu += 1
        if nur_zaehlen:
            continue
        aufg = [(seed, a, kp, d, f, R, m, n, p) for a in alphas for kp in koppl for d in dichten for f in fs if not (a == 0.0 and kp != "gleich")]
        t0 = time.time()
        if prozesse > 1:
            with mp.get_context("fork").Pool(prozesse, initializer=_init_arbeiter) as pool:
                zellen = pool.map(landkarte_zelle, aufg, chunksize=1)
        else:
            zellen = [landkarte_zelle(x) for x in aufg]
        zellen = [z for z in zellen if z]
        schreibe(pfad, {"kennung": {"stufe": "landkarte", "seed": seed, "version": CODE_VERSION, "R": R, "mnp": [m, n, p]}, "zellen": zellen})
        log(f"landkarte s{seed}: {len(zellen)} Zellen, {time.time() - t0:.0f} s")
    return n_neu


def _init_arbeiter():
    torch.set_num_threads(1)
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


# ======================================================================================================== (b) MLP
_CACHE = {}


def daten_cache(art: str, daten_pfad, name: str = ""):
    """Bilder/Text einmal im Elternprozess laden (fork teilt den Speicher, sonst > 50 GB bei 72 Prozessen)."""
    k = (art, str(daten_pfad), name)
    if k not in _CACHE:
        _CACHE[k] = lade_bilder(Path(daten_pfad), name, 0) if art == "bilder" else lade_text(Path(daten_pfad))
    return _CACHE[k]


def lade_bilder(daten: Path, name: str, seed: int):
    """(xtr, ytr, xva, yva, xte, yte): 50 000 Training / 10 000 Validierung (zufällig aus den ersten 60 000, Seed) / offizielle 10 000 Test."""
    b = np.load(Path(daten) / f"{name}.npz")
    x, y = torch.tensor(b["x"], dtype=torch.float32), torch.tensor(b["y"], dtype=torch.long)
    g = torch.Generator().manual_seed(7)                      # feste Aufteilung (nicht seedabhängig, damit alle Arme dieselben Mengen sehen)
    perm = torch.randperm(60000, generator=g)
    return x[perm[:50000]], y[perm[:50000]], x[perm[50000:]], y[perm[50000:]], x[60000:], y[60000:]


class MLP(nn.Module):
    def __init__(self, H, regime, arm, gen, seed, dim_in=784):
        super().__init__()
        torch.manual_seed(seed)
        dims = [dim_in, H, H, 10]
        self.lin = nn.ModuleList([ALinear(nn.Linear(dims[i], dims[i + 1]), arm, gen) for i in range(3)])
        self.norm = nn.ModuleList([nn.LayerNorm(H) if regime == "gelu_ln" else nn.Identity() for _ in range(2)])
        self.akt = F.gelu if regime == "gelu_ln" else F.relu
        self.dims = dims

    def forward(self, x):
        for i in range(2):
            x = self.akt(self.norm[i](self.lin[i](x)))
        return self.lin[2](x)

    def naeherung_eval(self, an: bool):
        for l in self.lin:
            l.naeherung_eval = an


def kosten_mlp(H, batch, arm, dim_in=784):
    dims = [dim_in, H, H, 10]
    f, verf, var = (arm.get("f"), arm.get("verf"), arm.get("var")) if arm.get("typ") == "approx" else (None, None, None)
    t = {"mult": 0, "auswahl": 0.0, "dicht": 0}
    for i in range(3):
        c = kosten_linear_schritt(batch, dims[i], dims[i + 1], f, verf, var)
        for k in t:
            t[k] += c[k]
    return t


def breite_gleiche_kosten(ziel: float, batch: int, H_ref: int, dim_in=784):
    """H' mit Schritt-Kosten (dicht) des kleinen MLP = ziel (ganzzahlig, >= 2)."""
    lo, hi = 2, H_ref
    while lo < hi:
        mid = (lo + hi) // 2
        if kosten_mlp(mid, batch, {"typ": "dicht"}, dim_in)["mult"] < ziel:
            lo = mid + 1
        else:
            hi = mid
    return max(2, lo)


@torch.no_grad()
def acc_von(modell, x, y, bs_=2000):
    modell.eval()
    r = sum(int((modell(x[i:i + bs_]).argmax(-1) == y[i:i + bs_]).sum()) for i in range(0, len(x), bs_))
    return r / len(x)


def lauf_mlp(spec: dict):
    """Ein Trainingslauf. spec: daten, regime, arm_name, arm, seed, lr, zeiten, H, batch, daten_pfad, [tuning]."""
    torch.set_num_threads(1)
    seed, arm, zeiten = spec["seed"], spec["arm"], spec["zeiten"]
    xtr, ytr, xva, yva, xte, yte = daten_cache("bilder", spec["daten_pfad"], spec["daten"])
    if spec.get("klein_daten"):
        xtr, ytr = xtr[:spec["klein_daten"]], ytr[:spec["klein_daten"]]
    H, batch = spec["H"], spec["batch"]
    if arm["typ"] == "klein":
        H_eff = breite_gleiche_kosten(spec["klein_ziel"], batch, H)
    else:
        H_eff = H
    gen = torch.Generator().manual_seed(seed * 7919 + arm.get("seed_versatz", 0) + 13)
    mod = MLP(H_eff, spec["regime"], arm if arm["typ"] == "approx" else None, gen, seed + arm.get("seed_versatz", 0))
    opt = torch.optim.Adam(mod.parameters(), lr=spec["lr"])
    gd = torch.Generator().manual_seed(seed * 31 + arm.get("seed_versatz", 0) + 5)
    out = {"zeit": {}, "H_eff": H_eff, "kosten_schritt": kosten_mlp(H_eff, batch, arm if arm["typ"] == "approx" else {"typ": "dicht"})}
    N = len(xtr)
    t0 = time.time()
    for step in range(1, max(zeiten) + 1):
        mod.train()
        idx = torch.randint(0, N, (batch,), generator=gd)
        loss = F.cross_entropy(mod(xtr[idx]), ytr[idx])
        if not torch.isfinite(loss):
            out["divergiert"] = step
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in zeiten:
            va = acc_von(mod, xva, yva)
            z = {"val": va, "train_loss": float(loss.detach())}
            if not spec.get("tuning"):
                z["test"] = acc_von(mod, xte, yte)
                if arm["typ"] == "approx" and arm["var"] in ("fwd", "fwdbwd") and step == max(zeiten):
                    mod.naeherung_eval(True)
                    z["test_naeherung"] = float(np.mean([acc_von(mod, xte[:3000], yte[:3000]) for _ in range(3)]))
                    mod.naeherung_eval(False)
            out["zeit"][str(step)] = z
    out["sek"] = time.time() - t0
    return out


def lr_gitter_suche(lauf_fn, basis, kennung_fn):
    """Gitter nach beiden Seiten verlängern, bis die beste Rate nicht am Rand liegt (max. 2 Verlängerungen je Seite). lauf_fn(lr) -> Val-Wert (höher besser) oder None."""
    werte = {}
    gitter = sorted(basis)
    ext = {"unten": 0, "oben": 0}
    while True:
        for lr in gitter:
            if lr not in werte:
                werte[lr] = lauf_fn(lr)
        gueltig = {lr: v for lr, v in werte.items() if v is not None}
        if not gueltig:
            return None, werte, True
        best = max(gueltig, key=gueltig.get)
        if best == min(gitter) and ext["unten"] < 2:
            gitter = sorted(gitter + [min(gitter) / 3.0])
            ext["unten"] += 1
        elif best == max(gitter) and ext["oben"] < 2:
            gitter = sorted(gitter + [max(gitter) * 3.0])
            ext["oben"] += 1
        else:
            return best, werte, best in (min(gitter), max(gitter))


def tune_mlp(spec: dict):
    """Rate je (Zelle, Arm) auf Seed 950, kurze Läufe; Rückgabe {lr, am_rand, werte}."""
    spec = dict(spec, tuning=True, seed=950, zeiten=(spec["T_tune"],))

    def lauf(lr):
        r = lauf_mlp(dict(spec, lr=lr))
        z = r["zeit"].get(str(spec["T_tune"]))
        return None if z is None else z["val"]
    lr, werte, rand = lr_gitter_suche(lauf, spec["lr_basis"], None)
    return {"lr": lr, "am_rand": rand, "werte": {str(k): v for k, v in werte.items()}}


# ======================================================================================================== (b) Byte-LM
class LMKopf:
    pass


def baue_lm(cfg: dict, arm: dict | None, gen, seed, ffn_h=None):
    k = lg.MiniKonfig(d=cfg["d"], lagen=cfg["lagen"], koepfe=cfg["koepfe"], ffn_faktor=cfg["ffn_faktor"], ffn="dicht", akt="gelu", ctx=cfg["ctx"], fruehkoepfe=False, seed=seed)
    m = lg.MiniLM(k)
    d = cfg["d"]
    for i, lage in enumerate(m.lagen):
        if ffn_h is not None:
            lage.ffn = lg.DichtFFN(d, ffn_h, "dicht", "gelu", seed=seed + 100 * i)
        elif arm is not None:
            lage.ffn.auf = ALinear(lage.ffn.auf, arm, gen)
            lage.ffn.ab = ALinear(lage.ffn.ab, arm, gen)
    return m


def kosten_lm(cfg: dict, arm: dict | None, ffn_h=None):
    """Schritt-Kosten gesamt (alle Schichten + Kopf) und FFN-Anteil."""
    d, h, tok, V, L = cfg["d"], ffn_h or cfg["d"] * cfg["ffn_faktor"], cfg["batch"] * cfg["ctx"], 256, cfg["lagen"]
    f, verf, var = (arm.get("f"), arm.get("verf"), arm.get("var")) if arm and arm.get("typ") == "approx" else (None, None, None)
    ffn = {"mult": 0, "auswahl": 0.0, "dicht": 0}
    for n_, o_ in ((d, h), (h, d)):
        c = kosten_linear_schritt(tok, n_, o_, f, verf, var)
        for k in ffn:
            ffn[k] += c[k]
    rest = 3 * tok * (4 * d * d + cfg["ctx"] * d) * L + 3 * tok * V * d
    return {"mult": L * ffn["mult"] + rest, "auswahl": L * ffn["auswahl"], "dicht": L * ffn["dicht"] + rest, "ffn_mult": L * ffn["mult"], "rest": rest}


def lade_text(daten: Path):
    """UD_German-GSD (de_gsd_train/dev/test.conllu, Zeilen „# text = “) -> uint8-Tensoren (train, dev, test)."""
    aus = []
    for t in ("train", "dev", "test"):
        z = [l[9:].rstrip("\n") for l in (Path(daten) / f"de_gsd_{t}.conllu").read_text(encoding="utf-8").splitlines(True) if l.startswith("# text = ")]
        aus.append(torch.from_numpy(np.frombuffer(("\n".join(z) + "\n").encode("utf-8"), np.uint8).copy()))
    return tuple(aus)


def lauf_lm(spec: dict):
    torch.set_num_threads(1)
    seed, arm, cfg, zeiten = spec["seed"], spec["arm"], spec["cfg"], spec["zeiten"]
    tr, va, te = daten_cache("text", spec["daten_pfad"])
    gen = torch.Generator().manual_seed(seed * 7919 + arm.get("seed_versatz", 0) + 17)
    ffn_h = None
    if arm["typ"] == "klein":
        # kleinste Breite mit Schritt-Kosten <= Vergleichsarm: bisect über ffn_h
        lo, hi = 4, cfg["d"] * cfg["ffn_faktor"]
        while lo < hi:
            mid = (lo + hi) // 2
            if kosten_lm(cfg, None, mid)["mult"] < spec["klein_ziel"]:
                lo = mid + 1
            else:
                hi = mid
        ffn_h = max(4, lo)
    mod = baue_lm(cfg, arm if arm["typ"] == "approx" else None, gen, seed + arm.get("seed_versatz", 0), ffn_h)
    opt = torch.optim.AdamW(mod.parameters(), lr=spec["lr"], weight_decay=0.01)
    gd = torch.Generator().manual_seed(seed * 31 + arm.get("seed_versatz", 0) + 5)
    ctx, B = cfg["ctx"], cfg["batch"]
    offs = torch.arange(ctx)
    out = {"zeit": {}, "ffn_h": ffn_h, "kosten_schritt": kosten_lm(cfg, arm if arm["typ"] == "approx" else None, ffn_h)}
    t0 = time.time()
    for step in range(1, max(zeiten) + 1):
        mod.train()
        i = torch.randint(0, len(tr) - ctx - 1, (B,), generator=gd)
        x, y = tr[i[:, None] + offs].long(), tr[i[:, None] + offs + 1].long()
        loss = F.cross_entropy(mod(x).reshape(-1, 256), y.reshape(-1))
        if not torch.isfinite(loss):
            out["divergiert"] = step
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
        if step in zeiten:
            z = {"val_bpc": lg.bpc(mod, va, ctx, 64, 200), "train_bpc": float(loss.detach()) / math.log(2)}
            if not spec.get("tuning"):
                z["test_bpc"] = lg.bpc(mod, te, ctx, 64, 200)
            out["zeit"][str(step)] = z
    out["sek"] = time.time() - t0
    return out


def tune_lm(spec: dict):
    spec = dict(spec, tuning=True, seed=950, zeiten=(spec["T_tune"],))

    def lauf(lr):
        r = lauf_lm(dict(spec, lr=lr))
        z = r["zeit"].get(str(spec["T_tune"]))
        return None if z is None else -z["val_bpc"]
    lr, werte, rand = lr_gitter_suche(lauf, spec["lr_basis"], None)
    return {"lr": lr, "am_rand": rand, "werte": {str(k): v for k, v in werte.items()}}


# ======================================================================================================== Steuerung Training
def _ruf(args):
    fn, spec, pfad = args
    if STOP:
        return None
    r = {"spec": {k: v for k, v in spec.items() if not k.startswith("_")}, **fn(spec)}
    schreibe(pfad, r)
    return pfad.name


def _chunks(l, n):
    for i in range(0, len(l), n):
        yield l[i:i + n]


def pool_lauf(aufgaben, prozesse):
    """aufgaben: [(fn, spec, pfad)]. Läuft in Blöcken, prüft zwischen den Blöcken STOP."""
    if not aufgaben:
        return 0
    n_ok = 0
    if prozesse <= 1:
        for a in aufgaben:
            if STOP:
                break
            n_ok += _ruf(a) is not None
        return n_ok
    with mp.get_context("fork").Pool(prozesse, initializer=_init_arbeiter) as pool:
        for block in _chunks(aufgaben, prozesse * 3):
            if STOP:
                break
            n_ok += sum(r is not None for r in pool.imap_unordered(_ruf, block))
    return n_ok


def stufe_training(art: str, aus: Path, seeds, prozesse, daten: Path, klein=False, nur_zaehlen=False):
    """art: 'mlp' | 'lm'. Erst Rate je (Zelle, Arm) auf Seed 950 (Tuning), dann alle Seeds."""
    if art == "mlp":
        zellen = [(d, r) for d in (("mnist",) if klein else ("mnist", "fashion_mnist")) for r in (("relu",) if klein else ("relu", "gelu_ln"))]
        zeiten, T_tune, lr_basis, H, batch = ((60, 120, 240) if klein else ZEITEN_MLP), (60 if klein else 1500), LR_MLP, (32 if klein else 512), 128
        cfg = None
    else:
        zellen = [("gsd", "gelu")]
        cfg = dict(d=32 if klein else 128, lagen=2 if klein else 4, koepfe=2 if klein else 4, ffn_faktor=4, ctx=32 if klein else 64, batch=8 if klein else 32)
        zeiten, T_tune, lr_basis, H, batch = ((20, 40, 80) if klein else ZEITEN_LM), (20 if klein else 600), LR_LM, None, cfg["batch"]
    if not nur_zaehlen:
        for dn, _ in zellen:
            daten_cache("text", daten) if art == "lm" else daten_cache("bilder", daten, dn)
    arme = arm_liste()
    if klein:
        arme = [(n, s) for n, s in arme if n in ("dicht", "dicht_b") or n.endswith("@4") and (n.startswith(("born_", "uniform_fwdbwd", "mix_fwdbwd", "klein")))]
    ordner = aus / "zwischen" / art
    n_neu = 0
    gemeinsam = {"daten_pfad": str(daten), "zeiten": zeiten, "batch": batch, "H": H, "cfg": cfg, "T_tune": T_tune, "lr_basis": lr_basis}
    fn_lauf, fn_tune = (lauf_mlp, tune_mlp) if art == "mlp" else (lauf_lm, tune_lm)
    # 1. Tuning (Reihenfolge: Vergleichsarme der klein@-Arme brauchen die Kosten; Rate des klein-Arms wird mit eigener Suche bestimmt)
    ziel_von = {}
    for (dn, rg) in zellen:
        for name, a in arme:
            ziel_von[(dn, rg, name)] = None
    tune_aufg = []
    for (dn, rg) in zellen:
        for name, a in arme:
            pfad = ordner / f"tune_{dn}_{rg}_{name}.json"
            if pfad.exists():
                continue
            n_neu += 1
            if nur_zaehlen:
                continue
            spec = dict(gemeinsam, daten=dn, regime=rg, arm_name=name, arm=a)
            spec.update(_klein_ziel(art, spec, a, arme, cfg, H, batch))
            tune_aufg.append((fn_tune, spec, pfad))
    log(f"{art}: Tuning {len(tune_aufg)} Aufgaben")
    pool_lauf(tune_aufg, prozesse)
    if STOP or nur_zaehlen:
        return n_neu + (len(zellen) * len(arme) * len(seeds) if nur_zaehlen else 0)
    # 2. Läufe
    lauf_aufg = []
    for (dn, rg) in zellen:
        for name, a in arme:
            tp = ordner / f"tune_{dn}_{rg}_{name}.json"
            if not tp.exists():
                continue
            lr = lies(tp)["lr"]
            if lr is None:
                continue
            for seed in seeds:
                pfad = ordner / f"lauf_{dn}_{rg}_{name}_s{seed}.json"
                if pfad.exists():
                    continue
                n_neu += 1
                spec = dict(gemeinsam, daten=dn, regime=rg, arm_name=name, arm=a, seed=seed, lr=lr)
                spec.update(_klein_ziel(art, spec, a, arme, cfg, H, batch))
                lauf_aufg.append((fn_lauf, spec, pfad))
    log(f"{art}: {len(lauf_aufg)} Läufe")
    pool_lauf(lauf_aufg, prozesse)
    return n_neu


def _klein_ziel(art, spec, a, arme, cfg, H, batch):
    """klein@F: Ziel-Kosten = Schritt-Kosten (Multiplikationen + Auswahlvergleiche) des Vergleichsarms born_fwdbwd@F (der teuerste Näherungsarm der Familie: optimal wäre noch teurer)."""
    if a["typ"] != "klein":
        return {}
    ref = {"typ": "approx", "verf": "optimal", "var": "fwdbwd", "f": a["f"]}
    k = kosten_mlp(H, batch, ref) if art == "mlp" else kosten_lm(cfg, ref)
    return {"klein_ziel": k["mult"] + k["auswahl"], "klein_verf": "optimal"}


# ======================================================================================================== Meta, Vortest, main
def meta_schreiben(aus: Path, args):
    aus.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    m = {"zeit": time.strftime("%F %T"), "torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0], "args": vars(args), "code_version": CODE_VERSION,
         "code_sha": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(code.glob("*.py"))}, "host": os.uname().nodename,
         "slurm_job": os.environ.get("SLURM_JOB_ID"), "seeds_hinweis": "Tuning-Seeds 950-959, keine Mess-Seeds"}
    schreibe(aus / f"meta_{time.strftime('%Y%m%d_%H%M%S')}.json", m)


def _synthetische_daten(ziel: Path):
    """Vortest: Klassen-Prototypen (dünn) + Rauschen als 'MNIST'/'Fashion'; periodischer Text als 'GSD'."""
    g = np.random.default_rng(959)
    for nm in ("mnist", "fashion_mnist"):
        proto = (g.random((10, 784)) < 0.15) * g.random((10, 784))
        y = g.integers(0, 10, 70000)
        x = np.clip(proto[y] + 0.3 * g.standard_normal((70000, 784)), 0, 1).astype(np.float32)
        np.savez(ziel / f"{nm}.npz", x=x, y=y)
    sätze = ["Der schnelle braune Fuchs springt über den faulen Hund.", "Quanten-inspirierte Verfahren sind klassische Rechnungen.", "Heute scheint die Sonne über dem Harz."]
    for t, n in (("train", 600), ("dev", 80), ("test", 80)):
        (ziel / f"de_gsd_{t}.conllu").write_text("".join(f"# text = {sätze[int(g.integers(3))]}\n1\tx\n\n" for _ in range(n)), encoding="utf-8")


def vortest() -> bool:
    import shutil
    ok = True
    t0 = time.time()

    def pruefe(n, bed, info=""):
        nonlocal ok
        ok &= bool(bed)
        print(f"  [{'OK' if bed else 'FEHLER'}] {n} {info}", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="born_vortest_", dir=os.environ.get("PRUEFSTAND_TMP")))
    daten, aus = tmp / "daten", tmp / "ergebnisse"
    daten.mkdir()
    _synthetische_daten(daten)
    print("Vortest born_stufeA: synthetische Daten, Seed 959", flush=True)
    seed = 959
    # 1 Unverzerrtheit (Born, optimal, uniform, born_ohne, mix) und Positivkontrolle gegen DKM-Varianz
    A, B = synth(8, 64, 8, 1.0, "gleich", 1.0, seed)
    C = A @ B
    cn = float(torch.linalg.matrix_norm(C.double(), "fro"))
    gen = torch.Generator().manual_seed(seed)
    for v in ("born", "optimal", "uniform", "born_ohne", "mix"):
        S = torch.zeros_like(C, dtype=torch.float64)
        sq = 0.0
        R = 4000
        for _ in range(R):
            Ct = approx(A, B, 16, v, gen).double()
            S += Ct
            sq += float(torch.sum((Ct - C.double()) ** 2))
        bias = float(torch.linalg.matrix_norm(S / R - C.double(), "fro")) / cn
        rms = math.sqrt(sq / R) / cn
        stat = rms / math.sqrt(R)                                     # Monte-Carlo-Fehler des Mittels (grob)
        pruefe(f"{v}: unverzerrt (Verzerrung {bias:.4f} <= 5 * MC-Fehler {5 * stat:.4f})", bias <= 5 * stat + 1e-9)
        if v in ("born", "optimal", "uniform"):
            th = math.sqrt(bs.theoretische_varianz(A, B, 16, v, None, 0)) / cn
            pruefe(f"{v}: gemessene RMS = DKM-Theorie (Verhältnis {rms / th:.3f})", abs(rms / th - 1) < 0.08)
    A2, B2 = synth(8, 64, 8, 0.3, "unabh", 1.0, seed)
    C2 = (A2 @ B2).double()
    bias_top = float(torch.linalg.matrix_norm(approx(A2, B2, 8, "topk", gen).double() - C2, "fro")) / float(torch.linalg.matrix_norm(C2, "fro"))
    pruefe(f"topk ist verzerrt (Kontrolle, flacher Fall: Verzerrung {bias_top:.3f} > 0,05)", bias_top > 0.05)
    # 2 Gradienten-Unverzerrtheit (bwd/fwdbwd-Näherung): Mittel über viele Ziehungen = exakter Gradient (Netz ohne Nichtlinearität zwischen genäherten Produkten im Vorwärtsteil: bwd)
    g0 = torch.Generator().manual_seed(seed)
    lin = nn.Linear(64, 16)
    x = torch.randn(32, 64, generator=g0) * (torch.arange(1, 65, dtype=torch.float32) ** -0.5)
    t = torch.randn(32, 16, generator=g0)
    ex = ALinear(lin, None, gen)
    ((ex(x) - t) ** 2).sum().backward()
    gw0, gb0 = lin.weight.grad.clone(), lin.bias.grad.clone()
    arm = {"typ": "approx", "verf": "born", "var": "bwd", "f": 4}
    ap = ALinear(lin, arm, gen)
    ap.train()
    S = torch.zeros_like(gw0, dtype=torch.float64)
    sq = torch.zeros_like(gw0, dtype=torch.float64)
    R = 3000
    for _ in range(R):
        lin.zero_grad()
        ((ap(x) - t) ** 2).sum().backward()
        S += lin.weight.grad.double()
        sq += (lin.weight.grad.double() - gw0.double()) ** 2
    mean = S / R
    se = (sq / R).sqrt() / math.sqrt(R)
    z = float(((mean - gw0.double()).abs() / (se + 1e-12)).max())
    pruefe(f"bwd-Gradient unverzerrt über {R} Schritte (max. Abweichung {z:.1f} Standardfehler)", z < 5.5)
    # 3 Kostenbuchführung
    kd = kosten_linear_schritt(128, 784, 512, None, None, None)
    pruefe("dicht: Schritt = 3 x Vorwärts-Multiplikationen", kd["mult"] == 3 * 128 * 784 * 512)
    ka = kosten_linear_schritt(128, 784, 512, 8, "born", "fwdbwd")
    pruefe("fwdbwd@8 billiger als dicht, Normen und Auswahl gezählt", ka["mult"] < kd["mult"] and ka["auswahl"] > 0)
    ku = kosten_linear_schritt(128, 784, 512, 8, "uniform", "fwdbwd")
    pruefe("uniform hat keine Normkosten (billiger als born)", ku["mult"] < ka["mult"] and ku["auswahl"] == 0)
    ko = kosten_linear_schritt(128, 784, 512, 8, "optimal", "fwdbwd")
    pruefe("optimal zählt zusätzlich die Normen von B (teurer als born)", ko["mult"] > ka["mult"])
    Hk = breite_gleiche_kosten(kosten_mlp(512, 128, {"typ": "approx", "verf": "optimal", "var": "fwdbwd", "f": 8})["mult"], 128, 512)
    pruefe(f"klein-Arm: Breite {Hk} < 512 mit gleichen Schritt-Kosten", 2 <= Hk < 512)
    # 4 Landkarte klein, Wiederaufnahme
    n1 = stufe_landkarte(aus, (seed,), True, 2)
    n2 = stufe_landkarte(aus, (seed,), True, 2)
    pruefe("Landkarte: Lauf 1 rechnet, Lauf 2 nicht", n1 == 1 and n2 == 0)
    lk = lies(aus / "zwischen" / f"landkarte_s{seed}.json")["zellen"]
    flach = next(z for z in lk if z["alpha"] == 0.0 and z["f"] == 8)
    schief = next(z for z in lk if z["alpha"] == 1.5 and z["kopplung"] == "gleich" and z["f"] == 8)
    pruefe("Heimatregime sichtbar: bei starker Schiefe schlägt Born das gleichverteilte Ziehen",
           schief["verfahren"]["born"]["rms"] < schief["verfahren"]["uniform"]["rms"], f"({schief['verfahren']['born']['rms']:.3f} < {schief['verfahren']['uniform']['rms']:.3f})")
    pruefe("Placebo uniform_b ≈ uniform (flach, Rauschniveau < 30 %)", abs(flach["verfahren"]["uniform_b"]["rms"] / flach["verfahren"]["uniform"]["rms"] - 1) < 0.3)
    # 5 Training klein, Wiederaufnahme, Kosten im Lauf
    for art in ("mlp", "lm"):
        n1 = stufe_training(art, aus, (seed,), 2, daten, klein=True)
        n2 = stufe_training(art, aus, (seed,), 2, daten, klein=True)
        pruefe(f"{art}: Lauf 1 rechnet, Lauf 2 (Wiederaufnahme) rechnet nichts neu", n1 > 0 and n2 == 0, f"({n1}, {n2})")
    mlp = [lies(p) for p in sorted((aus / "zwischen" / "mlp").glob("lauf_*"))]
    dicht = [r for r in mlp if r["spec"]["arm_name"] == "dicht"][0]
    pruefe("MLP lernt (Genauigkeit am Ende > 0,5 auf den Prototyp-Daten)", dicht["zeit"][str(max(map(int, dicht["zeit"])))]["test"] > 0.5, str(dicht["zeit"]))
    kl = [r for r in mlp if r["spec"]["arm_name"].startswith("klein")][0]
    ap_ = [r for r in mlp if r["spec"]["arm_name"] == "mix_fwdbwd@4" or r["spec"]["arm_name"] == "born_fwdbwd@4"][0]
    pruefe("klein-Arm hat kleinere Breite als der Vergleich", kl["H_eff"] < 32, f"(H_eff {kl['H_eff']})")
    lm = [lies(p) for p in sorted((aus / "zwischen" / "lm").glob("lauf_*"))]
    pruefe("LM-Läufe vorhanden mit bpc bei 3 Zeitpunkten", len(lm) > 0 and all(len(r["zeit"]) == 3 for r in lm if "divergiert" not in r))
    # 6 Auswertung
    import subprocess
    cands = [Path(__file__).resolve().parent / "auswerten_born_stufeA.py", Path(__file__).resolve().parents[1] / "auswerten_born_stufeA.py"]
    aw = next((c for c in cands if c.exists()), None)
    if aw is None:
        print("  [--] auswerten_born_stufeA.py nicht gefunden, Prüfung übersprungen")
    else:
        r = subprocess.run([sys.executable, str(aw), str(aus), "--vortest"], capture_output=True, text=True)
        pruefe("Auswerteskript läuft", r.returncode == 0, r.stderr[-500:] if r.returncode else "")
        pruefe("Auswertung erzeugt Tabellen", (aus / "auswertung" / "tabellen.md").exists())
    print(f"Vortest {'BESTANDEN' if ok else 'FEHLGESCHLAGEN'} in {time.time() - t0:.0f} s", flush=True)
    if ok and not os.environ.get("PRUEFSTAND_TMP_BEHALTEN"):
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("  Ausgabe:", tmp)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--daten", default=None)
    ap.add_argument("--aus", default="ergebnisse")
    ap.add_argument("--stufen", default="landkarte,mlp,lm")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(STANDARD_SEEDS))
    ap.add_argument("--prozesse", type=int, default=0)
    ap.add_argument("--vortest", action="store_true")
    ap.add_argument("--klein", action="store_true", help="Rauchtest-Plan, nie für die echte Messung")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGUSR1, _stop)
    torch.set_num_threads(1)
    if a.vortest:
        sys.exit(0 if vortest() else 1)
    if any(s not in TUNING_SEEDS for s in a.seeds):
        raise SystemExit(f"FEHLER: nur Tuning-Seeds {TUNING_SEEDS[0]}-{TUNING_SEEDS[-1]} erlaubt: {a.seeds}")
    if not a.daten:
        raise SystemExit("--daten angeben")
    prozesse = a.prozesse or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or (os.cpu_count() or 4)
    aus, daten = Path(a.aus), Path(a.daten)
    stufen = [s.strip() for s in a.stufen.split(",") if s.strip()]
    log(f"Start born_stufeA: Prozesse {prozesse}, Seeds {a.seeds}, Stufen {stufen}, Ausgabe {aus}")
    meta_schreiben(aus, a)
    t0 = time.time()
    if "landkarte" in stufen:
        stufe_landkarte(aus, a.seeds, a.klein, prozesse)
    for art in ("mlp", "lm"):
        if art in stufen and not STOP:
            stufe_training(art, aus, a.seeds, prozesse, daten, a.klein)
    if STOP:
        log(f"Gestoppt nach {(time.time() - t0) / 60:.1f} min; Zwischenstände in {aus}/zwischen. Neustart setzt fort.")
        sys.exit(75)
    schreibe(aus / "fertig.json", {"zeit": time.strftime("%F %T"), "stufen": stufen, "seeds": a.seeds, "dauer_dieses_laufs_min": (time.time() - t0) / 60})
    log(f"FERTIG in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
