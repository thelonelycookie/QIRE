# -*- coding: utf-8 -*-
"""Prüfstand v2 (Bewertungsprotokoll v2, Stufe B): Rotation und Quantisierung an einem VORTRAINIERTEN Sprachmodell.

REINE MESSUNG, kein Training. Modell: LLäMmlein-120M (LSX-UniWue/LLaMmlein_120M, RAIL-M-Lizenz). CPU reicht, GPU beschleunigt nur die Auswertung.
Tuning-Seeds 950-959 (KEINE Mess-Seeds). Vorregistrierung folgt erst, wenn die Erkundung Erfolg zeigt.

Stufen (--stufen, Standard alle):
  ausreisser  Ausreißerstatistik (Kurtosis je Kanal von Gewichten, Aktivierungen, vor/nach Hadamard; Massive-Activation-Verhältnis).
              Zeigt, ob das Modell überhaupt Ausreißer hat (Dettmers 2022: bei OPT in allen Schichten ab ~6,7 Mrd.,
              teils früher; laut Autoren zählt vermutlich die Perplexität mehr als die Größe).
  gewichte    Gewichtsquantisierung {2,3,4,8,1.58} Bit, Gruppen 64 (+32/128 bei 2/3 Bit), Arme RTN, RTN+Hadamard, RTN+Zufalls-Orthogonale,
              GPTQ-light, GPTQ-light+Hadamard, GPTQ-light+Zufalls-Orthogonale; Placebo-Arme; Perplexität Val/Test auf 2 Korpora + Wortvervollständigung.
  k05         KV-Cache 2-4 Bit, gedreht/ungedreht, mit/ohne Gleitfenster (fp16-Fenster), Kontext 1024 und 2048.
  l01         W4A4: Hadamard gegen SmoothQuant gegen Zufalls-Orthogonale gegen ungedreht (jeweils Clip/Alpha auf Val abgestimmt).
  k20         Aktivierungsquantisierung 2/3/4 Bit (Gewichte fp16), Arme ungedreht/Hadamard/Zufalls-Orthogonale, Clip-Gitter.

Positivkontrolle: RTN gegen RTN+Hadamard (QuaRot/QuIP-Effekt). Placebo: identische Arme mit anderer Kalibrierstichprobe bzw. anderen Vorzeichen (Salt 1).
Wiederaufnahme je (Stufe, Seed, Konfiguration): Zwischenstände in <aus>/zwischen/*.json (atomar). Neustart überspringt Fertiges.

Aufruf (im Job-Ordner):
  python code/pruefstand_v2.py --modell <ordner> --daten <ordner> --aus ergebnisse [--stufen gewichte,k05] [--seeds 950 951 952] [--geraet cpu|cuda]
  python code/pruefstand_v2.py --vortest          (Funktionsprüfung mit winzigem Zufallsmodell, Seed 959, keine Messung)
  python code/pruefstand_v2.py ... --schaetzung   (misst Durchsatz, schätzt die Gesamtlaufzeit, rechnet nichts)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rotation_quant as rq  # noqa: E402

torch.set_grad_enabled(False)      # reine Messung, nie Gradienten
CODE_VERSION = "pruefstand_v2-1"
MODELL_NAME = "LSX-UniWue/LLaMmlein_120M"
TUNING_SEEDS = tuple(range(950, 960))
STANDARD_SEEDS = (950, 951, 952)
BITS = (2, 3, 4, 8, 1.58)
GRUPPE = 64
GRUPPEN_EXTRA = (32, 128)
BITS_EXTRA = (2, 3)
ABSCHNITT = 512
N_VAL, N_TEST, N_KAL, N_WORT = 128, 256, 128, 400
KLEIN_VAL, KLEIN_TEST = 64, 128           # kleinere Auswertemenge für l01/k20
KV_BITS = (2, 3, 4)
KV_FENSTER = (0, 128)
KV_BLOCK = 16
KV_KONTEXTE = (1024, 2048)
KV_N_SEQ = 16
CLIPS_L01 = (1.0, 0.9, 0.8, 0.7)
CLIPS_K20 = (1.0, 0.85, 0.7, 0.55)
SQ_ALPHAS = (0.4, 0.5, 0.65, 0.8)
K20_BITS = (2, 3, 4)
BUCHSTABEN = "A-Za-zÄÖÜäöüß"
LIN = (("q", "self_attn.q_proj", "attn"), ("k", "self_attn.k_proj", "attn"), ("v", "self_attn.v_proj", "attn"),
       ("o", "self_attn.o_proj", "o"), ("gate", "mlp.gate_proj", "mlp"), ("up", "mlp.up_proj", "mlp"), ("down", "mlp.down_proj", "down"))
ARME_G = {  # Name: (Verfahren, Drehung, Salt)
    "RTN": ("rtn", "keine", 0), "RTN+H": ("rtn", "hadamard", 0), "RTN+ZO": ("rtn", "zufall_orth", 0),
    "GPTQ": ("gptq_light", "keine", 0), "GPTQ+H": ("gptq_light", "hadamard", 0), "GPTQ+ZO": ("gptq_light", "zufall_orth", 0),
    "PLAC_GPTQ": ("gptq_light", "keine", 1), "PLAC_RTN+H": ("rtn", "hadamard", 1),
}
SEEDFREI = {"RTN", "F16", "F32"}          # Ergebnis hängt nicht vom Seed ab (einmal rechnen)

STOP = False


class Abbruch(Exception):
    pass


def _stop_handler(signum, frame):
    global STOP
    STOP = True
    log(f"Signal {signum}: laufende Konfiguration wird noch beendet, danach Stopp (Wiederaufnahme beim nächsten Start).")


def log(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


def pruefe_stop():
    if STOP:
        raise Abbruch()


# ============================================================================ Zwischenspeicher
class Zwischen:
    """JSON-Datei {schluessel: Zeile} mit Kennung; atomar geschrieben. Andere Kennung -> Fehler (nichts wird überschrieben)."""

    def __init__(self, pfad: Path, kennung: dict):
        self.pfad, self.kennung, self.zeilen = Path(pfad), kennung, {}
        self.pfad.parent.mkdir(parents=True, exist_ok=True)
        if self.pfad.exists():
            d = json.loads(self.pfad.read_text(encoding="utf-8"))
            if d.get("kennung") != kennung:
                raise SystemExit(f"FEHLER: {self.pfad} gehört zu anderer Kennung {d.get('kennung')} (erwartet {kennung}). Datei prüfen/verschieben.")
            self.zeilen = d["zeilen"]

    def hat(self, k):
        return k in self.zeilen

    def setze(self, k, v):
        self.zeilen[k] = v
        tmp = self.pfad.with_suffix(".tmp")
        tmp.write_text(json.dumps({"kennung": self.kennung, "zeilen": self.zeilen}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.pfad)


# ============================================================================ Modell, Daten
def lineare(model):
    """[(schicht, kurzname, gruppe, modul)] aller quantisierten Linearschichten (7 je Block)."""
    aus = []
    for li, blk in enumerate(model.model.layers):
        for kurz, pfad, gr in LIN:
            mod = blk
            for t in pfad.split("."):
                mod = getattr(mod, t)
            aus.append((li, kurz, gr, mod))
    return aus


def _gruppen_vertreter(model):
    """{(li, gruppe): erstes Modul der Gruppe} (q für attn, o, gate für mlp, down)."""
    d = {}
    for li, kurz, gr, mod in lineare(model):
        d.setdefault((li, gr), mod)
    return d


class ZeichenTok:
    """Nur für den Vortest (kein Download): Zeichen <-> Token-ID."""
    bos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [ord(c) + 2 if ord(c) < 500 else 3 for c in text]

    def decode(self, ids):
        return "".join(chr(i - 2) if i >= 2 else "" for i in ids)


class Env:
    """Alles, was ein Lauf braucht: Modell (fp16-gerundete Referenzgewichte, fp32 gerechnet), Originalgewichte, Daten, Wortliste."""

    def __init__(self, model, tok, daten: dict, geraet="cpu", n_val=N_VAL, n_test=N_TEST, n_kal=N_KAL, n_wort=N_WORT, batch=None):
        self.geraet = geraet
        self.model = model.to(geraet).eval()
        self.tok = tok
        self.n_kal = n_kal
        self.batch = batch or (16 if geraet == "cuda" else 8)
        self.unikat = {id(p): p for p in self.model.parameters()}
        self.params_gesamt = int(sum(p.numel() for p in self.unikat.values()))
        with torch.no_grad():
            self.f32 = {n: p.detach().clone().cpu() for n, p in self.model.named_parameters()}   # echter fp32-Stand (Referenz F32)
            for p in self.model.parameters():                        # Referenz F16: alle Gewichte auf fp16-Werte gerundet (Bytes: 2 je Parameter)
                p.data = p.data.half().float()
        self.lin = lineare(self.model)
        self.params_linear = int(sum(m.weight.numel() for *_, m in self.lin))
        self.orig = {(li, k): m.weight.detach().clone().cpu() for li, k, _, m in self.lin}
        self.d = {k: (torch.as_tensor(v).long() if v is not None else None) for k, v in daten.items()}
        self.n_val, self.n_test = n_val, n_test
        cfg = self.model.config
        self.cfg = cfg
        self.texte, self.woerter = waehle_woerter(tok, self.d["wiki_test"], n_wort)
        self._hess_key, self._hess, self._stat = None, None, None
        self.bos = getattr(cfg, "bos_token_id", 1)

    def menge(self, klein=False):
        """{'wiki_val': ids, 'wiki_test': ..., 'ws_val': ..., 'ws_test': ...} (ws nur wenn vorhanden)."""
        nv, nt = (KLEIN_VAL, KLEIN_TEST) if klein else (self.n_val, self.n_test)
        aus = {}
        for c in ("wiki", "ws"):
            if self.d.get(f"{c}_val") is not None:
                aus[f"{c}_val"] = self.d[f"{c}_val"][:nv]
                aus[f"{c}_test"] = self.d[f"{c}_test"][:nt]
        return aus

    def kalib(self, seed, salt=0):
        """Kalibrierstichprobe: 4 disjunkte Blöcke à n_kal aus dem Pool (feste Permutation). Seed 950/951/952 -> Block 0/1/2, Salt 1 -> Block 3."""
        pool = self.d["wiki_pool"]
        perm = np.random.default_rng(52).permutation(len(pool))
        block = 3 if salt else (int(seed) - 950) % 3
        a = block * self.n_kal
        idx = perm[a:a + self.n_kal] if a + self.n_kal <= len(pool) else perm[:self.n_kal]
        return pool[torch.as_tensor(np.sort(idx))]

    def zuruecksetzen(self):
        with torch.no_grad():
            for li, k, _, m in self.lin:
                m.weight.copy_(self.orig[(li, k)].to(m.weight.device))

    def hess(self, seed, salt=0):
        """Hessians H = Mittel(x x^T) je (Schicht, Gruppe) am UNGEQUANTELTEN Modell (Kalibrierstichprobe seed/salt); gecacht für 1 Stichprobe."""
        key = (int(seed), int(salt))
        if self._hess_key != key:
            self.zuruecksetzen()
            H, _ = kalib_pass(self, self.kalib(seed, salt), hess=True)
            self._hess_key, self._hess = key, H
        return self._hess

    def amax(self, seed, salt=0):
        """Kanalweises max|x| je (Schicht, Gruppe) auf der Kalibrierstichprobe (für SmoothQuant)."""
        key = ("amax", int(seed), int(salt))
        if self._stat is None or self._stat[0] != key:
            self.zuruecksetzen()
            _, st = kalib_pass(self, self.kalib(seed, salt), hess=False, amax=True)
            self._stat = (key, st)
        return self._stat[1]


def lade_env(modell, daten, geraet, seed_log=True):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    modell, daten = Path(modell), Path(daten)
    tok = AutoTokenizer.from_pretrained(str(modell))
    m = AutoModelForCausalLM.from_pretrained(str(modell), torch_dtype=torch.float32)
    d = {}
    for name in ("wiki_val", "wiki_test", "wiki_pool", "wiki_lang", "ws_val", "ws_test"):
        p = daten / f"{name}.npy"
        d[name] = np.load(p).astype(np.int64) if p.exists() else None
    for pflicht in ("wiki_val", "wiki_test", "wiki_pool"):
        if d[pflicht] is None:
            raise SystemExit(f"FEHLER: {daten}/{pflicht}.npy fehlt. Erst vorbereiten_login.sh auf dem Login-Knoten ausführen.")
    return Env(m, tok, d, geraet)


# ============================================================================ Auswertung (NLL, Wortvervollständigung)
@torch.no_grad()
def nll_chunks(model, ids: torch.Tensor, batch=8, geraet="cpu") -> np.ndarray:
    """Mittlerer NLL (nats/Token) je Abschnitt über alle Positionen 1..L-1 (Position 0 ist BOS)."""
    model.eval()
    aus = []
    for a in range(0, len(ids), batch):
        x = ids[a:a + batch].to(geraet)
        lg = model(x).logits[:, :-1].float()
        e = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="none").reshape(x.shape[0], -1)
        aus.append(e.mean(1).double().cpu().numpy())
    return np.concatenate(aus)


def bewerte(env: Env, klein=False, wort=False) -> dict:
    """NLL je Abschnitt für alle Mengen (Val/Test, 2 Korpora), optional Wortvervollständigung (Wikipedia-Test)."""
    out = {k: nll_chunks(env.model, v, env.batch, env.geraet).round(6).tolist() for k, v in env.menge(klein).items()}
    w = wort_genauigkeit(env) if wort else None
    return {"nll": out, "wort": w}


def _enc(tok, text):
    try:
        return tok.encode(text, add_special_tokens=False)
    except TypeError:
        return tok.encode(text)


def waehle_woerter(tok, test_ids: torch.Tensor, n: int, seed: int = 0):
    """Feste Wortliste: Wörter >= 5 Buchstaben aus dem Wikipedia-Test (Abstand zum Rand), deterministisch (Seed 0, unabhängig vom Mess-Seed)."""
    texte = [tok.decode(r[1:].tolist()) for r in test_ids]
    muster = re.compile(rf"(?<![{BUCHSTABEN}])[{BUCHSTABEN}]{{5,}}(?![{BUCHSTABEN}])")
    kand = [(si, m.start(), m.group()) for si, t in enumerate(texte) for m in muster.finditer(t) if m.start() >= 100 and m.end() < len(t) - 1]
    g = np.random.default_rng(seed)
    if len(kand) > n:
        kand = [kand[k] for k in sorted(g.choice(len(kand), n, replace=False))]
    return texte, kand


@torch.no_grad()
def wort_genauigkeit(env: Env, ctx_tokens=64, max_neu=8, batch=50):
    """Wortvervollständigung (S-009/I-051/I-052): Kontext bis zu den ersten 3 Buchstaben, gierig bis zum Wortende; Anteil exakt richtiger Wörter."""
    model, tok, dev = env.model, env.tok, env.geraet
    model.eval()
    treffer = 0
    muster = re.compile(rf"[{BUCHSTABEN}]*")
    for a in range(0, len(env.woerter), batch):
        teil = env.woerter[a:a + batch]
        prom = [[env.bos] + _enc(tok, env.texte[si][max(0, st - 400):st + 3])[-ctx_tokens:] for si, st, w in teil]
        L = max(len(p) for p in prom)
        ids = torch.zeros(len(prom), L, dtype=torch.long)
        mask = torch.zeros(len(prom), L, dtype=torch.long)
        for r, p in enumerate(prom):
            ids[r, L - len(p):] = torch.tensor(p)
            mask[r, L - len(p):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        for _ in range(max_neu):
            pos = (mask.cumsum(1) - 1).clamp_min(0)
            lg = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -1]
            ids = torch.cat([ids, lg.argmax(-1, keepdim=True)], 1)
            mask = torch.cat([mask, torch.ones(len(prom), 1, dtype=torch.long, device=dev)], 1)
        for r, (si, st, w) in enumerate(teil):
            gen = ids[r, L:].tolist()
            voll, vor = tok.decode(prom[r][1:] + gen), tok.decode(prom[r][1:])
            fort = voll[len(vor):] if voll.startswith(vor) else tok.decode(gen)
            if env.texte[si][st:st + 3] + muster.match(fort).group() == w:
                treffer += 1
    return treffer / max(1, len(env.woerter))


# ============================================================================ Kalibrierlauf: Hessian, Momente, amax
class Momente:
    """Kanalweise Momente (Summen bis 4. Potenz, double) -> Überschuss-Kurtosis je Kanal, RMS, max|x|."""

    def __init__(self, n, dev):
        self.s = [torch.zeros(n, dtype=torch.float64, device=dev) for _ in range(4)]
        self.n = 0
        self.amax = torch.zeros(n, dtype=torch.float32, device=dev)

    def add(self, x):
        xd = x.double()
        x2 = xd * xd
        self.s[0] += xd.sum(0)
        self.s[1] += x2.sum(0)
        self.s[2] += (x2 * xd).sum(0)
        self.s[3] += (x2 * x2).sum(0)
        self.amax = torch.maximum(self.amax, x.abs().amax(0))
        self.n += x.shape[0]

    def kurtosis(self):
        N = max(self.n, 1)
        m1, m2, m3, m4 = [s / N for s in self.s]
        var = (m2 - m1 ** 2).clamp_min(1e-30)
        m4c = m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4
        return (m4c / var ** 2 - 3).cpu().numpy()

    def rms(self):
        return torch.sqrt(self.s[1] / max(self.n, 1)).cpu().numpy()


def _zus(v):
    v = np.nan_to_num(np.asarray(v, dtype=np.float64))
    return {"median": float(np.median(v)), "p99": float(np.percentile(v, 99)), "max": float(v.max()), "n": int(v.size)}


@torch.no_grad()
def kalib_pass(env: Env, ids: torch.Tensor, hess=True, momente=False, rot_q: dict | None = None, amax=False, batch=None):
    """Ein Durchlauf des ungequantelten Modells über die Kalibrierabschnitte. Hooks auf dem Eingang jeder Gruppe.
    hess: H = Mittel(x x^T); momente: Kurtosis-Statistik (optional zusätzlich nach Drehung mit rot_q[n] = Q (n x n)); amax: max|x| je Kanal."""
    model = env.model
    env.zuruecksetzen()
    model.eval()
    batch = batch or env.batch
    H, anz, mom, momr, haken = {}, {}, {}, {}, []

    def mk(key):
        def vor(m, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            if hess:
                if key not in H:
                    H[key] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=x.device)
                    anz[key] = 0
                H[key] += (x.T @ x).double()
                anz[key] += x.shape[0]
            if momente or amax:
                if key not in mom:
                    mom[key] = Momente(x.shape[1], x.device)
                mom[key].add(x)
            if momente and rot_q is not None and x.shape[1] in rot_q:
                if key not in momr:
                    momr[key] = Momente(x.shape[1], x.device)
                momr[key].add(x @ rot_q[x.shape[1]].to(x.device).T)
        return vor

    for key, mod in _gruppen_vertreter(model).items():
        haken.append(mod.register_forward_pre_hook(mk(key)))
    try:
        for a in range(0, len(ids), batch):
            model(ids[a:a + batch].to(env.geraet))
    finally:
        for h in haken:
            h.remove()
    Hf = {k: (v / anz[k]).float().cpu() for k, v in H.items()}
    if momente:
        return Hf, {"mom": mom, "momr": momr}
    if amax:
        return Hf, {k: m.amax.cpu() for k, m in mom.items()}
    return Hf, None


# ============================================================================ Drehungen (gecacht), Bytes
_ROT = {}


def drehung(n: int, art: str, rseed: int):
    """(Drehung, Q float32 (n x n) CPU) mit Q x = vor(x). Eine Drehung je (n, Art, Seed) für das ganze Modell (QuaRot-artig, geteilt).
    Hadamard: Paley-Hadamard-Faktor (n = k * 2^m); fehlt der Faktor -> Kronecker mit dichtem Block (hat_voll=False)."""
    if art == "keine":
        return None, None
    key = (int(n), art, int(rseed))
    if key not in _ROT:
        D = rq.Drehung(n, "kronecker" if art == "hadamard" else art, int(rseed))
        _ROT[key] = (D, D.matrix().float().contiguous())
    return _ROT[key]


def bytes_arm(env: Env, bits, g, art):
    """Bytes (inkl. Skalen und Vorzeichen) für alle Linearschichten + Rest (fp16). Zusätzlich 'explizit': dichte Drehmatrix als fp16 mitgespeichert."""
    formen = [tuple(m.weight.shape) for *_, m in env.lin]
    rest = env.params_gesamt - env.params_linear
    b = rq.bytes_gesamt(formen, bits, g, True, art != "keine", rest)
    dims = sorted({i for _, i in formen})
    expl = 2 * sum(n * n for n in dims) if art == "zufall_orth" else 0
    b = dict(b)
    b["explizit_drehmatrix"] = int(expl)
    b["gesamt_explizit"] = int(b["gesamt"] + expl)
    b["bit_je_gewicht_linear"] = 8.0 * (b["codes"] + b["skalen"] + b["nullpunkte"] + b["vorzeichen"]) / max(env.params_linear, 1)
    return b


def bytes_fp16(env: Env):
    return {"gesamt": 2 * env.params_gesamt, "gesamt_explizit": 2 * env.params_gesamt, "rest_fp16": 2 * (env.params_gesamt - env.params_linear),
            "linear_fp16": 2 * env.params_linear, "bit_je_gewicht_linear": 16.0}


def rot_hess(H: torch.Tensor, Qm: torch.Tensor | None):
    """H' = Q H Q^T (Hessian im gedrehten Eingangsraum)."""
    if Qm is None:
        return H
    Qd = Qm.double()
    return (Qd @ H.double() @ Qd.T).float()


# ============================================================================ Stufe gewichte
def quantisiere_modell(env: Env, verf: str, art: str, bits, g: int, seed: int, salt: int, hess: dict | None):
    """Setzt alle 84 Linearschichten auf die (zurückgedrehte) quantisierte Fassung. bits == 0: nur Drehung und zurück (Prüfung).
    Rückgabe: Info (Zeit, Proxy-Fehler, volle Hadamard?)."""
    t0 = time.time()
    fehler, voll = [], True
    rseed = int(seed) * 10 + int(salt)
    for li, kurz, gr, mod in env.lin:
        W = env.orig[(li, kurz)]
        o, i = W.shape
        D, Qm = drehung(i, art, rseed)
        if D is not None:
            voll &= bool(D.hat_voll)
        Wr = D.vor(W) if D is not None else W
        if bits == 0:
            Wq = Wr
        else:
            H = rot_hess(hess[(li, gr)], Qm) if verf == "gptq_light" else None
            Wq = rq.quantisieren(Wr, bits, g, True, verf, H=H).Wq.float()
        Wb = D.zurueck(Wq) if D is not None else Wq
        mod.weight.copy_(Wb.to(mod.weight.device))
        if bits != 0 and hess is not None:
            Hh = hess[(li, gr)].double()
            d = (W - Wb).double()
            fehler.append(float(torch.sum((d @ Hh) * d) / max(float(torch.sum((W.double() @ Hh) * W.double())), 1e-30)))
    return {"quant_zeit_s": time.time() - t0, "proxy_fehler_rel": float(np.mean(fehler)) if fehler else None, "hadamard_voll": voll}


def schluessel_g(arm, bits, g, salt=None):
    return f"{arm}|{bits}|{g}"


def aufgaben_gewichte(erster_seed: bool, klein=False):
    """[(arm, bits, gruppe)] je Seed; seedfreie Arme (F16, F32, RTN) nur für den ersten Seed."""
    t = []
    if erster_seed:
        t += [("F32", 32, None), ("F16", 16, None)]
    bits_l = (2, 4) if klein else BITS
    for bits in bits_l:
        for arm in ("RTN", "RTN+H", "RTN+ZO", "GPTQ", "GPTQ+H", "GPTQ+ZO"):
            if arm in SEEDFREI and not erster_seed:
                continue
            t.append((arm, bits, GRUPPE))
    if not klein:
        for g in GRUPPEN_EXTRA:
            for bits in BITS_EXTRA:
                for arm in ("RTN", "RTN+H", "GPTQ", "GPTQ+H"):
                    if arm in SEEDFREI and not erster_seed:
                        continue
                    t.append((arm, bits, g))
    for bits in ((2, 4) if klein else (2, 3, 4)):
        t += [("PLAC_GPTQ", bits, GRUPPE), ("PLAC_RTN+H", bits, GRUPPE)]
    return t


def stufe_gewichte(env: Env, seeds, aus: Path, klein=False, nur_zaehlen=False):
    n_neu = 0
    for si, seed in enumerate(seeds):
        zw = Zwischen(aus / "zwischen" / f"gewichte_s{seed}.json", {"stufe": "gewichte", "seed": seed, "modell": MODELL_NAME, "version": CODE_VERSION,
                                                                      "n_val": env.n_val, "n_test": env.n_test, "abschnitt": int(env.d["wiki_val"].shape[1])})
        for arm, bits, g in aufgaben_gewichte(si == 0, klein):
            k = schluessel_g(arm, bits, g)
            if zw.hat(k):
                continue
            n_neu += 1
            if nur_zaehlen:
                continue
            pruefe_stop()
            t0 = time.time()
            env.zuruecksetzen()
            if arm == "F32":
                with torch.no_grad():
                    for n_, p in env.model.named_parameters():
                        p.copy_(env.f32[n_].to(p.device))
                info, b = {"quant_zeit_s": 0.0, "proxy_fehler_rel": None, "hadamard_voll": True}, bytes_fp16(env)
                b = {**b, "gesamt": 4 * env.params_gesamt, "gesamt_explizit": 4 * env.params_gesamt, "bit_je_gewicht_linear": 32.0}
            elif arm == "F16":
                info, b = {"quant_zeit_s": 0.0, "proxy_fehler_rel": None, "hadamard_voll": True}, bytes_fp16(env)
            else:
                verf, art, salt = ARME_G[arm]
                hess = env.hess(seed, salt)
                info = quantisiere_modell(env, verf, art, bits, g, seed, salt, hess)
                b = bytes_arm(env, bits, g, art)
            t1 = time.time()
            ev = bewerte(env, klein=False, wort=True)
            if arm == "F32":                              # alle Parameter wieder auf fp16-Werte (Referenz F16) zurück
                with torch.no_grad():
                    for p_ in env.model.parameters():
                        p_.copy_(p_.half().float())
            env.zuruecksetzen()
            zeile = {"arm": arm, "bits": bits, "gruppe": g, "seed": seed, "seedfrei": arm in SEEDFREI, "salt": ARME_G.get(arm, (0, 0, 0))[2],
                     "nll": ev["nll"], "wort": ev["wort"], "bytes": b, "mb": b["gesamt"] / 1e6, "mb_explizit": b["gesamt_explizit"] / 1e6,
                     "quant_zeit_s": info["quant_zeit_s"], "eval_zeit_s": time.time() - t1, "proxy_fehler_rel": info["proxy_fehler_rel"],
                     "hadamard_voll": info["hadamard_voll"]}
            zw.setze(k, zeile)
            tn = {c: float(np.mean(v)) for c, v in ev["nll"].items() if c.endswith("test")}
            log(f"gewichte s{seed} {k}: test-NLL {tn} wort {ev['wort']:.3f} MB {b['gesamt'] / 1e6:.1f}  ({time.time() - t0:.0f} s)")
    return n_neu


# ============================================================================ Aktivierungen: QLin (L01, K20)
def fq_sym(x, bits, clip):
    """Symmetrische dynamische Quantisierung je Token (letzte Achse), 2^bits echte Stufen, Rückrechnung (simuliert)."""
    L = 2 ** int(bits)
    halb = (L - 1) / 2
    s = (x.abs().amax(-1, keepdim=True) * clip / halb).clamp_min(1e-12)
    return (torch.clamp(torch.round(x / s + halb), 0, L - 1) - halb) * s


def fq_asym(x, bits):
    """Asymmetrische Min-Max-Quantisierung je Vektor der letzten Achse; Skala und Nullpunkt fp16-gerundet (so würden sie gespeichert)."""
    L = 2 ** int(bits)
    mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    s = ((mx - mn) / (L - 1)).clamp_min(6e-5).half().float()
    m = mn.half().float()
    return torch.clamp(torch.round((x - m) / s), 0, L - 1) * s + m


class QLin(nn.Module):
    """y = W_eff (Q (x / s)) mit Aktivierungs-Fake-Quantisierung je Token. Q dicht (Simulation; die Kosten der Drehung werden analytisch gezählt)."""

    def __init__(self, W, Q=None, sinv=None, abits=None, clip=1.0):
        super().__init__()
        self.register_buffer("W", W)
        self.Q, self.sinv, self.abits, self.clip = Q, sinv, abits, clip

    def forward(self, x):
        if self.sinv is not None:
            x = x * self.sinv
        if self.Q is not None:
            x = x @ self.Q.T
        if self.abits:
            x = fq_sym(x, self.abits, self.clip)
        return F.linear(x, self.W)


def _ersetze(env: Env, bauer):
    """Ersetzt alle Linearschichten durch bauer(li, kurz, gruppe, modul) -> Modul. Rückgabe: Liste zum Wiederherstellen."""
    alt = []
    for li, kurz, gr, mod in env.lin:
        pfad = dict((k, p) for k, p, _ in LIN)[kurz].split(".")
        eltern = env.model.model.layers[li]
        for t in pfad[:-1]:
            eltern = getattr(eltern, t)
        alt.append((eltern, pfad[-1], getattr(eltern, pfad[-1])))
        setattr(eltern, pfad[-1], bauer(li, kurz, gr, mod))
    return alt


def _wiederherstellen(alt):
    for eltern, name, mod in alt:
        setattr(eltern, name, mod)


def baue_qlin_modell(env: Env, seed, salt, wbits, wverf, art, sq_alpha, abits, clip, g=GRUPPE):
    """Gewichte (gedreht/skaliert/quantisiert) einmal berechnen; liefert fabrik(clip, abits) -> QLin-Modell-Einsatz.
    wbits None -> Gewichte fp16. art: keine|hadamard|zufall_orth. sq_alpha None|float (SmoothQuant, Skalen aus Kalibrier-amax)."""
    rseed = int(seed) * 10 + int(salt)
    hess = env.hess(seed, salt) if wverf == "gptq_light" else None
    am = env.amax(seed, salt) if sq_alpha is not None else None
    # SmoothQuant-Skala je Gruppe (q,k,v teilen): s_j = amax_x^a / max_w^(1-a)
    sq = {}
    if sq_alpha is not None:
        for li, kurz, gr, mod in env.lin:
            sq.setdefault((li, gr), []).append(env.orig[(li, kurz)].abs().amax(0))
        for key, ws in sq.items():
            wmax = torch.stack(ws).amax(0).clamp_min(1e-5)
            ax = am[key].clamp_min(1e-5)
            sq[key] = (ax ** sq_alpha / wmax ** (1 - sq_alpha)).clamp_min(1e-5)
    Wd = {}
    for li, kurz, gr, mod in env.lin:
        W = env.orig[(li, kurz)]
        o, i = W.shape
        if sq_alpha is not None:
            W = W * sq[(li, gr)][None, :]
        D, Qm = drehung(i, art, rseed)
        Wr = D.vor(W) if D is not None else W
        if wbits is not None:
            H = rot_hess(hess[(li, gr)], Qm) if wverf == "gptq_light" else None
            Wr = rq.quantisieren(Wr, wbits, g, True, wverf, H=H).Wq.float()
        Wd[(li, kurz)] = Wr.to(env.geraet)

    def einsetzen(abits_, clip_):
        qcache = {}

        def bauer(li, kurz, gr, mod):
            i = mod.weight.shape[1]
            D, Qm = drehung(i, art, rseed)
            Q = None
            if Qm is not None:
                Q = qcache.setdefault(i, Qm.to(env.geraet))
            sinv = (1.0 / sq[(li, gr)]).to(env.geraet) if sq_alpha is not None else None
            return QLin(Wd[(li, kurz)], Q, sinv, abits_, clip_)
        return _ersetze(env, bauer)
    return einsetzen


def aufgaben_l01():
    """[(name, wbits, wverf, art, sq_alpha, abits, [clips])]. Gewichte immer 4 Bit g64. Referenzen ohne Aktivierungsquantisierung (abits None)."""
    t = [("W4A16_RTN", 4, "rtn", "keine", None, None, (1.0,)), ("W4A16_RTN+H", 4, "rtn", "hadamard", None, None, (1.0,)),
         ("W4A4_RTN", 4, "rtn", "keine", None, 4, CLIPS_L01), ("W4A4_RTN+H", 4, "rtn", "hadamard", None, 4, CLIPS_L01),
         ("W4A4_RTN+ZO", 4, "rtn", "zufall_orth", None, 4, CLIPS_L01), ("W4A4_GPTQ+H", 4, "gptq_light", "hadamard", None, 4, CLIPS_L01),
         ("W4A4_GPTQ", 4, "gptq_light", "keine", None, 4, CLIPS_L01),
         ("PLAC_W4A4_RTN+H", 4, "rtn", "hadamard", None, 4, CLIPS_L01)]
    for a in SQ_ALPHAS:
        t.append((f"W4A4_SQ{a}", 4, "rtn", "keine", a, 4, CLIPS_L01))
    return t


def aufgaben_k20():
    """Gewichte fp16, Aktivierungen 2/3/4 Bit; Arme ungedreht/Hadamard/ZO; Clip-Gitter."""
    t = []
    for b in K20_BITS:
        for name, art in (("A_keine", "keine"), ("A_H", "hadamard"), ("A_ZO", "zufall_orth")):
            t.append((f"{name}{b}", None, None, art, None, b, CLIPS_K20))
        t.append((f"PLAC_A_H{b}", None, None, "hadamard", None, b, CLIPS_K20))
    return t


def stufe_akt(env: Env, seeds, aus: Path, stufe: str, aufgaben: list, nur_zaehlen=False):
    """Gemeinsame Schleife für l01 und k20 (kleine Auswertemenge, ohne Wort-Metrik)."""
    n_neu = 0
    for si, seed in enumerate(seeds):
        zw = Zwischen(aus / "zwischen" / f"{stufe}_s{seed}.json", {"stufe": stufe, "seed": seed, "modell": MODELL_NAME, "version": CODE_VERSION})
        if si == 0 and not zw.hat("F16"):
            n_neu += 1
            if not nur_zaehlen:
                pruefe_stop()
                env.zuruecksetzen()
                ev = bewerte(env, klein=True)
                zw.setze("F16", {"arm": "F16", "bits_a": None, "clip": None, "seed": seed, "seedfrei": True, "nll": ev["nll"], "mb": bytes_fp16(env)["gesamt"] / 1e6})
        for name, wbits, wverf, art, sq_a, abits, clips in aufgaben:
            seedfrei = art == "keine" and sq_a is None and wverf in (None, "rtn")
            if seedfrei and si > 0:
                continue
            salt = 1 if name.startswith("PLAC") else 0
            fehlen = [c for c in clips if not zw.hat(f"{name}|{c}")]
            if not fehlen:
                continue
            n_neu += len(fehlen)
            if nur_zaehlen:
                continue
            pruefe_stop()
            t0 = time.time()
            env.zuruecksetzen()
            einsetzen = baue_qlin_modell(env, seed, salt, wbits, wverf, art, sq_a, abits, 1.0)
            tq = time.time() - t0
            b = bytes_arm(env, wbits, GRUPPE, art) if wbits is not None else bytes_fp16(env)
            for c in fehlen:
                pruefe_stop()
                alt = einsetzen(abits, c)
                try:
                    t1 = time.time()
                    ev = bewerte(env, klein=True)
                finally:
                    _wiederherstellen(alt)
                zw.setze(f"{name}|{c}", {"arm": name, "wbits": wbits, "abits": abits, "clip": c, "alpha": sq_a, "art": art, "wverf": wverf, "seed": seed, "seedfrei": seedfrei,
                                          "nll": ev["nll"], "bytes": b, "mb": b["gesamt"] / 1e6, "mb_explizit": b["gesamt_explizit"] / 1e6, "quant_zeit_s": tq,
                                          "eval_zeit_s": time.time() - t1})
                tn = {c_: round(float(np.mean(v)), 4) for c_, v in ev["nll"].items() if c_.endswith("test")}
                log(f"{stufe} s{seed} {name} clip {c}: test-NLL {tn} ({time.time() - t1:.0f} s)")
            env.zuruecksetzen()
    return n_neu


# ============================================================================ Stufe k05: KV-Cache
def _cache_schichten(cache):
    """Liste (keys, values)-Tensoren je Schicht (transformers >= 5: cache.layers[i].keys; älter: key_cache)."""
    if hasattr(cache, "layers"):
        return [(l.keys, l.values) for l in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def _fwd(model, x, cache):
    """Vorwärtslauf mit Cache (Argumentname je nach transformers-Version: cache oder past_key_values)."""
    import inspect
    name = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    return model(x, use_cache=True, **{name: cache})


def _cache_von(out):
    for n in ("cache", "past_key_values"):
        c = getattr(out, n, None) if not isinstance(out, dict) else out.get(n)
        if c is not None:
            return c
    raise RuntimeError("Modellausgabe enthält keinen Cache")


@torch.no_grad()
def _quant_cache(cache, a, b, bits, Q):
    """Quantisiert die Positionen a:b aller Schichten im Cache (in place). Q: 64x64-Drehung (dicht, float32) oder None."""
    if b <= a:
        return
    for K, V in _cache_schichten(cache):
        for T in (K, V):
            x = T[:, :, a:b, :]
            if Q is not None:
                x = x @ Q.T
            x = fq_asym(x, bits)
            if Q is not None:
                x = x @ Q
            T[:, :, a:b, :] = x


def kv_bytes_pro_token(cfg, T, bits, fenster):
    """Mittlere KV-Cache-Bytes je Token (alle Schichten) bei Kontext T: ältere Tokens bits + fp16-Skala und -Nullpunkt je (Kopf, Vektor); Fenster fp16."""
    kvh = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    fp = 2 * 2 * kvh * hd
    if bits is None:
        return cfg.num_hidden_layers * fp
    q = 2 * kvh * (hd * bits / 8 + 4)
    fw = min(fenster, T)
    return cfg.num_hidden_layers * ((T - fw) * q + fw * fp) / T


@torch.no_grad()
def kv_nll(env: Env, seqs: torch.Tensor, P: int, bits, fenster: int, art: str, rseed: int, block=KV_BLOCK) -> np.ndarray:
    """NLL der Positionen P+1..T-1 je Sequenz. Präfix (P Token) wird in fp berechnet, danach wird der Cache quantisiert; die Fortsetzung läuft
    in Blöcken zu `block` Token mit quantisiertem Cache (Token, die das Gleitfenster verlassen, werden nachträglich quantisiert).
    Simulationsartefakt: Token des aktuellen Blocks (<= block) werden im eigenen Block in fp gesehen, d. h. das kleinste Fenster ist `block`."""
    model, dev = env.model, env.geraet
    model.eval()
    hd = getattr(env.cfg, "head_dim", None) or env.cfg.hidden_size // env.cfg.num_attention_heads
    D, Qm = drehung(hd, art, rseed)
    Q = Qm.to(dev) if Qm is not None else None
    T = seqs.shape[1]
    ausg = []
    for a in range(0, len(seqs), env.batch):
        x = seqs[a:a + env.batch].to(dev)
        out = _fwd(model, x[:, :P], None)
        cache = _cache_von(out)
        gequantelt = 0
        if bits is not None:
            gequantelt_bis = max(P - fenster, 0)
            _quant_cache(cache, 0, gequantelt_bis, bits, Q)
            gequantelt = gequantelt_bis
        summe = torch.zeros(len(x), dtype=torch.float64, device=dev)
        n = 0
        pos = P
        while pos < T - 1:
            e = min(pos + block, T - 1)
            o = _fwd(model, x[:, pos:e], cache)
            lg = o.logits.float()
            ziel = x[:, pos + 1:e + 1]
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ziel.reshape(-1), reduction="none").reshape(len(x), -1)
            summe += ce.sum(1).double()
            n += ce.shape[1]
            pos = e
            if bits is not None:
                bis = max(pos - fenster, 0)
                _quant_cache(cache, gequantelt, bis, bits, Q)
                gequantelt = max(gequantelt, bis)
        ausg.append((summe / n).cpu().numpy())
    return np.concatenate(ausg)


@torch.no_grad()
def kv_ausreisser(env: Env, seqs: torch.Tensor, P: int, rseed: int):
    """Kurtosis je Kanal von K (nach RoPE) und V im Cache (Kopf x Kanal), roh und nach 64er-Hadamard, je Schicht (Median/p99/max)."""
    dev = env.geraet
    hd = getattr(env.cfg, "head_dim", None) or env.cfg.hidden_size // env.cfg.num_attention_heads
    D, Qm = drehung(hd, "hadamard", rseed)
    out = _fwd(env.model, seqs[:8, :P].to(dev), None)
    cache = _cache_von(out)
    res = []
    for li, (K, V) in enumerate(_cache_schichten(cache)):
        zeile = {"schicht": li}
        for nm, T in (("K", K), ("V", V)):
            x = T.permute(0, 2, 1, 3).reshape(-1, T.shape[1] * T.shape[3]).float()          # (Token, Kopf*Kanal)
            xr = (T.float() @ Qm.to(dev).T).permute(0, 2, 1, 3).reshape(-1, x.shape[1])
            for tag, y in (("roh", x), ("had", xr)):
                m = Momente(y.shape[1], dev)
                m.add(y)
                zeile[f"{nm}_{tag}_kurtosis"] = _zus(m.kurtosis())
                r = m.rms()
                zeile[f"{nm}_{tag}_rms_max_zu_median"] = float(r.max() / max(np.median(r), 1e-12))
        res.append(zeile)
    return res


def aufgaben_k05():
    t = [("FP", None, 0, "keine", 0)]
    for bits in KV_BITS:
        for w in KV_FENSTER:
            for art in ("keine", "hadamard", "zufall_orth"):
                t.append((f"KV_{art}", bits, w, art, 0))
        t.append(("PLAC_KV_hadamard", bits, 0, "hadamard", 1))
    return t


def stufe_k05(env: Env, seeds, aus: Path, nur_zaehlen=False):
    if env.d.get("wiki_lang") is None:
        log("k05: wiki_lang.npy fehlt -> Stufe übersprungen")
        return 0
    n_neu = 0
    lang = env.d["wiki_lang"][:KV_N_SEQ]
    for si, seed in enumerate(seeds):
        zw = Zwischen(aus / "zwischen" / f"k05_s{seed}.json", {"stufe": "k05", "seed": seed, "modell": MODELL_NAME, "version": CODE_VERSION, "n_seq": int(len(lang)), "block": KV_BLOCK})
        for Tl in KV_KONTEXTE:
            if lang.shape[1] < Tl:
                log(f"k05: Sequenzen kürzer als {Tl} -> Kontext übersprungen")
                continue
            P = (Tl * 3) // 4
            seqs = lang[:, :Tl]
            for arm, bits, w, art, salt in aufgaben_k05():
                seedfrei = art == "keine"
                if seedfrei and si > 0:
                    continue
                k = f"{arm}|{bits}|{w}|T{Tl}"
                if zw.hat(k):
                    continue
                n_neu += 1
                if nur_zaehlen:
                    continue
                pruefe_stop()
                t0 = time.time()
                env.zuruecksetzen()
                nll = kv_nll(env, seqs, P, bits, w, art, int(seed) * 10 + salt)
                zw.setze(k, {"arm": arm, "bits": bits, "fenster": w, "art": art, "kontext": Tl, "prefix": P, "seed": seed, "seedfrei": seedfrei, "nll_seq": nll.round(6).tolist(),
                             "kv_bytes_pro_token": kv_bytes_pro_token(env.cfg, Tl, bits, w), "kv_bytes_pro_token_fp16": kv_bytes_pro_token(env.cfg, Tl, None, 0),
                             "zeit_s": time.time() - t0})
                log(f"k05 s{seed} {k}: NLL {nll.mean():.4f} KV-B/Token {kv_bytes_pro_token(env.cfg, Tl, bits, w):.0f} ({time.time() - t0:.0f} s)")
    return n_neu


# ============================================================================ Stufe ausreisser
@torch.no_grad()
def stufe_ausreisser(env: Env, seed, aus: Path, nur_zaehlen=False):
    pfad = aus / "zwischen" / "ausreisser.json"
    if pfad.exists():
        return 0
    if nur_zaehlen:
        return 1
    pruefe_stop()
    t0 = time.time()
    ids = env.kalib(seed, 0)
    Qs = {}
    for n in sorted({m.weight.shape[1] for *_, m in env.lin}):
        Qs[n] = drehung(n, "hadamard", int(seed) * 10)[1]
    _, st = kalib_pass(env, ids, hess=False, momente=True, rot_q=Qs)
    akt = []
    for key in sorted(st["mom"]):
        m, mr = st["mom"][key], st["momr"].get(key)
        r = m.rms()
        z = {"schicht": key[0], "gruppe": key[1], "kurtosis_roh": _zus(m.kurtosis()), "rms_max_zu_median_roh": float(r.max() / max(np.median(r), 1e-12)),
             "absmax_roh": float(m.amax.max())}
        if mr is not None:
            rr = mr.rms()
            z.update({"kurtosis_had": _zus(mr.kurtosis()), "rms_max_zu_median_had": float(rr.max() / max(np.median(rr), 1e-12)), "absmax_had": float(mr.amax.max())})
        akt.append(z)
    gew = []
    for li, kurz, gr, mod in env.lin:
        W = env.orig[(li, kurz)]
        cr = W.pow(2).mean(0).sqrt()
        gew.append({"schicht": li, "matrix": kurz, "kurtosis_alle": rq.kurtosis(W), "spalten_rms_max_zu_median": float(cr.max() / cr.median().clamp_min(1e-12)),
                    "absmax_zu_std": float(W.abs().max() / W.std())})
    # Massive Activations: Zwischenzustand je Schicht
    ids2 = env.d["wiki_val"][:16]
    hs = env.model(ids2.to(env.geraet), output_hidden_states=True).hidden_states
    hid = []
    for li, h in enumerate(hs):
        a = h.float().abs()
        pro_kanal = a.amax(dim=(0, 1))
        hid.append({"zustand": li, "absmax": float(a.max()), "median_abs": float(a.median()), "absmax_zu_median": float(a.max() / a.median().clamp_min(1e-12)),
                    "kanal_absmax_max_zu_median": float(pro_kanal.max() / pro_kanal.median().clamp_min(1e-12))})
    allmax = max(float(z["kurtosis_roh"]["max"]) for z in akt)
    res = {"seed": seed, "n_kalib": int(len(ids)), "aktivierungen": akt, "gewichte": gew, "zwischenzustaende": hid, "kurz": {
        "max_aktivierungs_kurtosis_roh": allmax,
        "max_aktivierungs_kurtosis_had": max((z["kurtosis_had"]["max"] for z in akt if "kurtosis_had" in z), default=None),
        "max_gewichts_kurtosis": max(g["kurtosis_alle"] for g in gew),
        "max_massive_ratio": max(h["absmax_zu_median"] for h in hid)}, "zeit_s": time.time() - t0}
    tmp = pfad.with_suffix(".tmp")
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, pfad)
    log("ausreisser:", res["kurz"])
    return 1


@torch.no_grad()
def stufe_ausreisser_kv(env: Env, seed, aus: Path):
    pfad = aus / "zwischen" / "ausreisser_kv.json"
    if pfad.exists() or env.d.get("wiki_lang") is None:
        return
    Tl = KV_KONTEXTE[-1] if env.d["wiki_lang"].shape[1] >= KV_KONTEXTE[-1] else KV_KONTEXTE[0]
    res = kv_ausreisser(env, env.d["wiki_lang"][:, :Tl], (Tl * 3) // 4, int(seed) * 10)
    pfad.write_text(json.dumps({"seed": seed, "kontext": Tl, "schichten": res}, ensure_ascii=False), encoding="utf-8")
    log("ausreisser_kv fertig")


# ============================================================================ Plan, Schätzung
def zaehle_plan(env: Env, seeds, stufen, aus: Path, klein=False):
    return {"ausreisser": stufe_ausreisser(env, seeds[0], aus, True) if "ausreisser" in stufen else 0,
            "gewichte": stufe_gewichte(env, seeds, aus, klein, True) if "gewichte" in stufen else 0,
            "k05": stufe_k05(env, seeds, aus, True) if "k05" in stufen else 0,
            "l01": stufe_akt(env, seeds, aus, "l01", aufgaben_l01(), True) if "l01" in stufen else 0,
            "k20": stufe_akt(env, seeds, aus, "k20", aufgaben_k20(), True) if "k20" in stufen else 0}


def schaetzung(env: Env, seeds, stufen, aus: Path, klein=False):
    """Misst: Auswertung einer Konfiguration (voll/klein), GPTQ einer Schicht, Wortmetrik, KV-Lauf; rechnet auf die offenen Konfigurationen hoch."""
    plan = zaehle_plan(env, seeds, stufen, aus, klein)
    t = {}
    ids = env.d["wiki_test"][:env.batch * 2]
    t0 = time.time()
    nll_chunks(env.model, ids, env.batch, env.geraet)
    dt = time.time() - t0
    n_tok = ids.shape[0] * (ids.shape[1] - 1)
    t["tokens_pro_s"] = n_tok / dt
    n_voll = sum(len(v) for v in env.menge(False).values()) * (ids.shape[1] - 1)
    n_klein = sum(len(v) for v in env.menge(True).values()) * (ids.shape[1] - 1)
    t["eval_voll_s"], t["eval_klein_s"] = n_voll / t["tokens_pro_s"], n_klein / t["tokens_pro_s"]
    t0 = time.time()
    wort_genauigkeit(env, batch=min(50, max(1, len(env.woerter))))
    t["wort_s"] = time.time() - t0
    li, kurz, gr, mod = env.lin[0]
    t0 = time.time()
    W = env.orig[(li, kurz)]
    rq.quantisieren(W, 4, GRUPPE, True, "rtn")
    t["rtn_modell_s"] = (time.time() - t0) * len(env.lin)
    H = env.hess(seeds[0], 0)
    t0 = time.time()
    tt = 0
    for li_, kurz_, gr_, mod_ in env.lin[:7]:
        rq.quantisieren(env.orig[(li_, kurz_)], 4, GRUPPE, True, "gptq_light", H=H[(li_, gr_)])
    t["gptq_modell_s"] = (time.time() - t0) * env.cfg.num_hidden_layers
    t["kv_konfig_s"] = None
    if env.d.get("wiki_lang") is not None:
        Tl = min(KV_KONTEXTE[0], env.d["wiki_lang"].shape[1])
        t0 = time.time()
        kv_nll(env, env.d["wiki_lang"][:env.batch, :Tl], (Tl * 3) // 4, 3, 0, "hadamard", 0)
        t["kv_konfig_s"] = (time.time() - t0) * (KV_N_SEQ / env.batch) * (KV_KONTEXTE[-1] / KV_KONTEXTE[0]) * 0.75
    n_g = plan["gewichte"]
    anteil_gptq = 0.45
    gesamt = {
        "gewichte": n_g * (t["eval_voll_s"] + t["wort_s"] + t["rtn_modell_s"] * (1 - anteil_gptq) + t["gptq_modell_s"] * anteil_gptq),
        "k05": plan["k05"] * (t["kv_konfig_s"] or 0),
        "l01": plan["l01"] * (t["eval_klein_s"] + t["rtn_modell_s"] * 0.15),
        "k20": plan["k20"] * t["eval_klein_s"],
        "ausreisser": 120.0 * plan["ausreisser"]}
    gesamt["summe_h"] = sum(gesamt.values()) / 3600
    res = {"offene_konfigurationen": plan, "messung": t, "geschaetzte_sekunden": gesamt, "geraet": env.geraet, "threads": torch.get_num_threads(),
           "hinweis": "Grobe Schätzung (+-50 %); Anteil GPTQ-Arme an den Gewichte-Konfigurationen mit 0,45 angenommen."}
    (aus).mkdir(parents=True, exist_ok=True)
    (aus / "schaetzung.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log("Schätzung:", json.dumps(res, ensure_ascii=False))
    return res


# ============================================================================ Meta
def meta_schreiben(aus: Path, args, env: Env | None):
    aus.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).resolve().parent
    sha = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(code.glob("*.py"))}
    import transformers
    m = {"zeit": time.strftime("%F %T"), "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "neustart": os.environ.get("SLURM_RESTART_COUNT"),
         "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__, "python": platform.python_version(), "threads": torch.get_num_threads(),
         "args": vars(args), "code_sha": sha, "code_version": CODE_VERSION, "modell": MODELL_NAME, "seeds_hinweis": "Tuning-Seeds 950-959, keine Mess-Seeds"}
    if env is not None:
        m["params_gesamt"], m["params_linear"] = env.params_gesamt, env.params_linear
        m["config"] = env.cfg.to_dict()
    p = aus / f"meta_{time.strftime('%Y%m%d_%H%M%S')}.json"
    p.write_text(json.dumps(m, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


# ============================================================================ Vortest
def _winzig_env(geraet="cpu", d=192, f=256, schichten=2, vocab=512, n_val=8, n_test=12, n_pool=24, n_kal=6, laenge=96, lang=256, seed=959):
    """Winziges Llama gleicher Architektur (Breite 192 = 12 * 16: nutzt den Paley-Hadamard-Faktor wie 768 beim echten Modell), Zufallsgewichte."""
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=d, intermediate_size=f, num_hidden_layers=schichten, num_attention_heads=d // 64, num_key_value_heads=1, head_dim=64,
                      vocab_size=vocab, max_position_embeddings=2048, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
    m = LlamaForCausalLM(cfg)
    g = np.random.default_rng(seed)
    woerter = ["Haus", "Freiheit", "Wasser", "Wissenschaft", "Forschung", "Sprache", "Universität", "Bewegung", "Verfahren", "Quantisierung", "Drehung", "Messung"]

    def abschnitte(n, L):
        txt = []
        for _ in range(n):
            s = ""
            while len(s) < L - 1:
                s += woerter[int(g.integers(len(woerter)))] + " "
            txt.append([1] + [ord(c) + 2 for c in s[:L - 1]])
        return np.array(txt, dtype=np.int64)
    daten = {"wiki_val": abschnitte(n_val, laenge), "wiki_test": abschnitte(n_test, laenge), "wiki_pool": abschnitte(n_pool, laenge), "wiki_lang": abschnitte(4, lang),
             "ws_val": abschnitte(n_val, laenge), "ws_test": abschnitte(n_test, laenge)}
    return Env(m, ZeichenTok(), daten, geraet, n_val=n_val, n_test=n_test, n_kal=n_kal, n_wort=20, batch=4)


def vortest(aus: Path | None = None) -> bool:
    """Funktionsprüfung mit winzigem Zufallsmodell (Seed 959). KEINE Messung, die Zahlen haben keine Aussage."""
    import shutil
    import tempfile
    global KV_KONTEXTE, KV_N_SEQ, KV_BITS, KV_FENSTER
    seed = 959
    t0 = time.time()
    ok = True

    def pruefe(name, bed, info=""):
        nonlocal ok
        ok &= bool(bed)
        print(f"  [{'OK' if bed else 'FEHLER'}] {name} {info}", flush=True)

    aus = Path(aus) if aus else Path(tempfile.mkdtemp(prefix="pruefstand_vortest_", dir=os.environ.get("PRUEFSTAND_TMP")))
    if aus.exists():
        shutil.rmtree(aus)
    env = _winzig_env()
    print(f"Vortest: winziges Llama, Parameter {env.params_gesamt}, linear {env.params_linear}, Seed {seed}", flush=True)
    # 1 Drehung ohne Quantisierung ändert die Ausgabe nur in Rundungsgenauigkeit (Hadamard mit Faktor 12, ZO)
    ref = float(np.mean(nll_chunks(env.model, env.menge()["wiki_test"], 4)))
    for art in ("hadamard", "zufall_orth"):
        quantisiere_modell(env, "rtn", art, 0, GRUPPE, seed, 0, None)
        n1 = float(np.mean(nll_chunks(env.model, env.menge()["wiki_test"], 4)))
        pruefe(f"Drehung {art} ohne Quantisierung gleich", abs(n1 - ref) < 1e-3, f"(|dNLL| {abs(n1 - ref):.2e})")
        env.zuruecksetzen()
    D, _ = drehung(192, "hadamard", 1)
    pruefe("Hadamard n=192 voll (Paley-Faktor 12)", D.hat_voll and D.k == 12)
    # 2 Bytezählung gegen Handrechnung: eine 256x192-Matrix bei 2 Bit, g64: Codes 256*192*2/8=12288, Skalen 256*3*2=1536, Vorzeichen 24
    pruefe("Bytes Handrechnung", rq.bytes_matrix(256, 192, 2, 64, True, True)["gesamt"] == 12288 + 1536 + 24)
    pruefe("Bytes 1.58 Bit ternär", rq.bytes_matrix(256, 192, 1.58, 64, True, False)["codes"] == -(-256 * 192 // 5))
    # 3 Positivkontrolle synthetisch: Gewichte mit wenigen großen Ausreißerspalten -> RTN-Fehler mit Hadamard deutlich kleiner;
    #   Gauß-Gewichte (keine Ausreißer) -> kein Unterschied (Neutralkontrolle, so verhält sich Rotation ohne Ausreißer)
    g = torch.Generator().manual_seed(seed)
    fe = {}
    for nm in ("ausreisser", "gauss"):
        W = torch.randn(128, 192, generator=g)
        if nm == "ausreisser":
            W[:, [3, 70, 130]] *= 25.0
        for art in ("keine", "hadamard"):
            Dd, Qm = drehung(192, art, 5)
            Wr = Dd.vor(W) if Dd else W
            Wq = rq.quantisieren(Wr, 2, 64, True, "rtn").Wq.float()
            Wb = Dd.zurueck(Wq) if Dd else Wq
            fe[(nm, art)] = float(((W - Wb) ** 2).mean())
    pruefe("Positivkontrolle synthetisch: Hadamard senkt RTN-Fehler bei Ausreißerspalten stark", fe[("ausreisser", "hadamard")] < 0.2 * fe[("ausreisser", "keine")],
           f"({fe[('ausreisser', 'keine')]:.3f} -> {fe[('ausreisser', 'hadamard')]:.3f})")
    pruefe("Neutralkontrolle: ohne Ausreißer kein Unterschied (< 5 %)", abs(fe[("gauss", "hadamard")] / fe[("gauss", "keine")] - 1) < 0.05)
    # 4 Stufen laufen (kleiner Plan), Wiederaufnahme
    stufen_ok = {}
    for lauf in (1, 2):
        n1 = stufe_ausreisser(env, seed, aus)
        n2 = stufe_gewichte(env, (seed,), aus, klein=True)
        KV_KONTEXTE, KV_N_SEQ = (128, 256), 4
        n3 = stufe_k05(env, (seed,), aus)
        l01 = aufgaben_l01()[:3] + aufgaben_l01()[-1:]
        k20 = aufgaben_k20()[:2]
        n4 = stufe_akt(env, (seed,), aus, "l01", l01)
        n5 = stufe_akt(env, (seed,), aus, "k20", k20)
        stufen_ok[lauf] = (n1, n2, n3, n4, n5)
        print(f"  Lauf {lauf}: neue Konfigurationen ausreisser/gewichte/k05/l01/k20 = {stufen_ok[lauf]}", flush=True)
    pruefe("Lauf 1 hat gerechnet", all(v > 0 for v in stufen_ok[1]))
    pruefe("Lauf 2 (Wiederaufnahme) rechnet nichts neu", all(v == 0 for v in stufen_ok[2]))
    # 5 Gewichte stimmen wieder (zurückgesetzt)
    pruefe("Gewichte nach Läufen zurückgesetzt", abs(float(np.mean(nll_chunks(env.model, env.menge()["wiki_test"], 4))) - ref) < 1e-6)
    # 6 Arme/Raten vorhanden, Placebo vorhanden, Bytes monoton
    d = json.loads((aus / "zwischen" / f"gewichte_s{seed}.json").read_text())["zeilen"]
    pruefe("Placebo-Arme vorhanden", any(k.startswith("PLAC_GPTQ") for k in d) and any(k.startswith("PLAC_RTN+H") for k in d))
    pruefe("Bytes: 2 Bit < 4 Bit", d["RTN|2|64"]["bytes"]["gesamt"] < d["RTN|4|64"]["bytes"]["gesamt"])
    pruefe("Bytes: ZO zählt Drehmatrix explizit mit", d["RTN+ZO|2|64"]["bytes"]["gesamt_explizit"] > d["RTN+ZO|2|64"]["bytes"]["gesamt"])
    pruefe("Wortmetrik berechnet", d["RTN|2|64"]["wort"] is not None)
    # 7 Auswertung
    import subprocess
    auswerter = next((c for c in (Path(__file__).resolve().parent.parent / "auswerten_pruefstand_v2.py", Path(__file__).resolve().parents[3] / "auswerten_pruefstand_v2.py")
                      if c.exists()), None) if len(Path(__file__).resolve().parents) > 3 else None
    if auswerter is None:
        print("  [--] Auswertungsskript im Bündel nicht vorhanden (liegt im Repo unter MPI/station/), Prüfung übersprungen", flush=True)
    else:
        r = subprocess.run([sys.executable, str(auswerter), str(aus), "--vortest"], capture_output=True, text=True)
        pruefe("Auswertungsskript läuft", r.returncode == 0, r.stderr[-300:] if r.returncode else "")
        pruefe("Auswertung erzeugt Tabellen", (aus / "auswertung" / "tabellen.md").exists())
    # 8 Schätzung
    res = schaetzung(env, (seed,), ("gewichte", "k05", "l01", "k20", "ausreisser"), aus / "schaetz_test", klein=True)
    pruefe("Schätzung liefert Zahlen", res["geschaetzte_sekunden"]["summe_h"] >= 0)
    print(f"Vortest {'BESTANDEN' if ok else 'FEHLGESCHLAGEN'} in {time.time() - t0:.0f} s (Ausgabe {aus})", flush=True)
    return ok


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modell", default=None)
    ap.add_argument("--daten", default=None)
    ap.add_argument("--aus", default="ergebnisse")
    ap.add_argument("--stufen", default="ausreisser,gewichte,k05,l01,k20")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(STANDARD_SEEDS))
    ap.add_argument("--geraet", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--vortest", action="store_true")
    ap.add_argument("--schaetzung", action="store_true")
    ap.add_argument("--klein", action="store_true", help="Rauchtest-Plan (nur 2/4 Bit), nie für die echte Messung")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop_handler)
    signal.signal(signal.SIGUSR1, _stop_handler)
    nt = a.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or (os.cpu_count() or 4)
    torch.set_num_threads(nt)
    if a.vortest:
        sys.exit(0 if vortest() else 1)
    if any(s not in TUNING_SEEDS for s in a.seeds):
        raise SystemExit(f"FEHLER: nur Tuning-Seeds {TUNING_SEEDS[0]}-{TUNING_SEEDS[-1]} erlaubt (Stufe-B-Erkundung, keine Mess-Seeds): {a.seeds}")
    if not a.modell or not a.daten:
        raise SystemExit("--modell und --daten angeben")
    geraet = ("cuda" if torch.cuda.is_available() else "cpu") if a.geraet == "auto" else a.geraet
    aus = Path(a.aus)
    stufen = [s.strip() for s in a.stufen.split(",") if s.strip()]
    log(f"Start: Geraet {geraet}, Threads {torch.get_num_threads()}, Seeds {a.seeds}, Stufen {stufen}, Ausgabe {aus}")
    env = lade_env(a.modell, a.daten, geraet)
    meta_schreiben(aus, a, env)
    if a.schaetzung:
        schaetzung(env, a.seeds, stufen, aus, a.klein)
        return
    plan = zaehle_plan(env, a.seeds, stufen, aus, a.klein)
    log("Offene Konfigurationen:", plan)
    t0 = time.time()
    try:
        if "ausreisser" in stufen:
            stufe_ausreisser(env, a.seeds[0], aus)
            stufe_ausreisser_kv(env, a.seeds[0], aus)
        if "gewichte" in stufen:
            stufe_gewichte(env, a.seeds, aus, a.klein)
        if "k05" in stufen:
            stufe_k05(env, a.seeds, aus)
        if "l01" in stufen:
            stufe_akt(env, a.seeds, aus, "l01", aufgaben_l01())
        if "k20" in stufen:
            stufe_akt(env, a.seeds, aus, "k20", aufgaben_k20())
    except Abbruch:
        log(f"Gestoppt nach {(time.time() - t0) / 60:.1f} min; Zwischenstände liegen in {aus}/zwischen. Neustart setzt fort.")
        sys.exit(75)
    (aus / "fertig.json").write_text(json.dumps({"zeit": time.strftime("%F %T"), "stufen": stufen, "seeds": a.seeds, "dauer_dieses_laufs_min": (time.time() - t0) / 60}), encoding="utf-8")
    log(f"FERTIG in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
