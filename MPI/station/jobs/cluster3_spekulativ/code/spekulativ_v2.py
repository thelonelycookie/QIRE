# -*- coding: utf-8 -*-
"""Cluster 3 (Spekulation, Frühausstieg) an echten Modellen, Job cluster3_spekulativ, nur CPU. Tuning-Seeds 950-952 (Vortest 959).

Ziel: LLäMmlein-1B (T). Entwurf: LLäMmlein-120M als fp16 sowie rotiert/gerastert (RTN+H, GPTQ+H, 4/3/2 Bit; 2 Bit = K18 „2-Bit-Zwilling“; L03/L16-Idee), außerdem
Kontrollen: ohne Spekulation; n-Gramm-Entwurf (Prompt-Lookup, kein Modell); unrotierte Quantisierung (RTN, GPTQ); Placebo (andere Kalibrierstichprobe).
Frühausstieg (W06/L16) am 1B-Modell: Logit-Lens (Endnorm + Kopf) nach Lage 8/12/16/18/20 von 22 ohne Training; Ausstieg über Softmax- bzw. Born-Sicherheit,
Zufallsausstieg als Kontrolle, selbst-spekulativ (Entwurf = erste l Lagen, Prüfung durch das ganze Modell).

Stufen (--stufen):
  basis   je Seed: 32 Prompts (128 Token aus wiki_test, Auswahl nach Seed), 1B-Generierung gierig (96 Token), Basis-Token/s je Thread-Zahl (1, 8, voll) auf 4 Prompts à 64 Token.
  arme    je (Arm, Seed): Entwurf bauen/quantisieren; (a) EXAKTE Annahme-Simulation für gieriges Dekodieren aus der Übereinstimmung des Entwurfs mit der 1B-Fortsetzung
          (Prefix gleich bis zum ersten Fehler => Rundenlängen exakt), für gamma 1,2,3,4,6,8; (b) Textannahme α_greedy und α_sample = Σ min(p,q) auf 32 x 256 Token Wikipedia;
          (c) echte spekulative Läufe mit KV-Cache, Zeitmessung (Thread-Zahlen 1, 8, voll), Prüfung: Ausgabe gleich der Ausgabe ohne Spekulation.
  frueh   Logit-Lens-Frühausstieg am 1B (Teacher-Forcing auf Wikipedia, Übereinstimmung/NLL/FLOPs inkl. Kopfprüfungen) und selbst-spekulative Annahme (exakte Simulation).

Erwartete Token/s: (i) Zeitmodell mit gemessenem Verhältnis c = Zeit Entwurfsschritt / Zeit Zielschritt (Entwurf mit fp32-Rechnung; quantisierte Gewichte werden als Werte
nachgebildet, die Rechnung ist dieselbe wie bei fp16 -> reine Zeit-Messung zeigt KEINEN Vorteil niedriger Bits), (ii) Bytemodell c_bytes = Bytes Entwurf / Bytes Ziel (fp16),
speicherbandbreiten-gebunden (der Pi-Fall). Tatsächliche Kernel für 3/4-Bit-Gewichte fehlen -> Aussage (ii) ist eine Rechnung, keine Messung.

Aufruf (im Job-Ordner):
  python code/spekulativ_v2.py --modell-gross <1B> --modell-klein <120M> --daten <ordner> --aus ergebnisse [--stufen basis,arme,frueh] [--seeds 950 951 952]
  python code/spekulativ_v2.py --vortest
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*past_key_values.*")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pruefstand_v2 as P  # noqa: E402
import rotation_quant as rq  # noqa: E402
import lm_gestell as lg  # noqa: E402

torch.set_grad_enabled(False)
CODE_VERSION = "spekulativ_v2-1"
TUNING_SEEDS = P.TUNING_SEEDS
STANDARD_SEEDS = P.STANDARD_SEEDS
N_PROMPT, L_PROMPT, N_GEN = 32, 128, 96            # Prompts, Prompt-Länge (Token), erzeugte Token für die Annahme-Simulation
N_ZEIT, N_GEN_ZEIT = 4, 64                         # Prompts und Token für die echten Zeitläufe
N_TEXT, L_TEXT = 32, 256                           # Text-Annahme (Teacher-Forcing)
GAMMAS = (1, 2, 3, 4, 6, 8)
ARME_D = {  # Name: (Verfahren, Drehung, Salt) für die Quantisierung des Entwurfs
    "RTN": ("rtn", "keine", 0), "RTN+H": ("rtn", "hadamard", 0), "GPTQ": ("gptq_light", "keine", 0), "GPTQ+H": ("gptq_light", "hadamard", 0),
    "PLAC_GPTQ+H": ("gptq_light", "hadamard", 1)}
# (Anzeigename, Arm, Bits): Reihenfolge = Rechenreihenfolge; fp16 zuerst (liefert c für alle)
ENTWUERFE = [("fp16", None, 16), ("ngram", None, 0), ("RTN+H4", "RTN+H", 4), ("GPTQ+H4", "GPTQ+H", 4), ("GPTQ4", "GPTQ", 4), ("RTN4", "RTN", 4), ("PLAC_GPTQ+H4", "PLAC_GPTQ+H", 4),
             ("RTN+H3", "RTN+H", 3), ("GPTQ+H3", "GPTQ+H", 3), ("GPTQ3", "GPTQ", 3), ("GPTQ+H2", "GPTQ+H", 2)]
ZEIT_GAMMAS = {"ngram": (4,), "fp16": (2, 4, 8), "GPTQ+H4": (2, 4, 8), "GPTQ+H3": (4,), "GPTQ4": (4,), "RTN+H4": (4,)}
FRUEH_LAGEN = (8, 12, 16, 18, 20)
STOP = False


def log(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


def _stop(signum, frame):
    global STOP
    STOP = True
    log(f"Signal {signum}: laufende Einheit wird noch beendet, danach Stopp (Wiederaufnahme beim nächsten Start).")


def pruefe_stop():
    if STOP:
        raise P.Abbruch()


def schreibe(pfad: Path, obj):
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_name(pfad.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, pfad)


def lies(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


# ======================================================================================================== Dekodieren mit Cache
def neuer_cache():
    from transformers import DynamicCache
    return DynamicCache()


def vorwaerts(modell, ids, cache):
    """Ein Aufruf mit KV-Cache (Parametername je nach transformers-Version: past_key_values / cache)."""
    try:
        return modell(input_ids=ids, past_key_values=cache, use_cache=True)
    except TypeError:
        return modell(input_ids=ids, cache=cache, use_cache=True)


def kuerze(cache, laenge: int):
    """Cache auf `laenge` Token kürzen (negative Anzahl funktioniert in 4.x und 5.x)."""
    jetzt = cache.get_seq_length()
    if jetzt > laenge:
        cache.crop(-(jetzt - laenge))


def basis_gierig(modell, prompt: torch.Tensor, n_neu: int):
    """Gieriges Dekodieren ohne Spekulation. Rückgabe (Token-Liste, Abstände Top1-Top2 je Schritt, Dekodierzeit s)."""
    cache = neuer_cache()
    vorwaerts(modell, prompt[:, :-1], cache)
    last = prompt[:, -1:]
    tok, marg = [], []
    t0 = time.perf_counter()
    for _ in range(n_neu):
        lgt = vorwaerts(modell, last, cache).logits[0, -1]
        t2 = torch.topk(lgt, 2)
        marg.append(float(t2.values[0] - t2.values[1]))
        nxt = int(t2.indices[0])
        tok.append(nxt)
        last = torch.tensor([[nxt]])
    return tok, marg, time.perf_counter() - t0


class ModellEntwurf:
    """Entwurfsmodell mit eigenem KV-Cache; draftet gierig."""
    art = "modell"

    def __init__(self, modell):
        self.m = modell
        self.cache = None
        self.t = 0.0

    def start(self, prompt):
        self.cache = neuer_cache()
        vorwaerts(self.m, prompt[:, :-1], self.cache)

    def vorschlag(self, last: int, gamma: int, verlauf):
        self.n0 = self.cache.get_seq_length()
        t0 = time.perf_counter()
        x, out = torch.tensor([[last]]), []
        for _ in range(gamma):
            nxt = int(vorwaerts(self.m, x, self.cache).logits[0, -1].argmax())
            out.append(nxt)
            x = torch.tensor([[nxt]])
        self.t += time.perf_counter() - t0
        self.vor = out
        return out

    def nach_pruefung(self, m_ok: int):
        """Cache so bringen, dass er alle Token außer dem letzten neuen deckt: [.., last, d1..d_m]."""
        t0 = time.perf_counter()
        g = len(self.vor)
        if m_ok >= g and g > 0:                            # alle angenommen: d_g war noch nicht im Cache
            vorwaerts(self.m, torch.tensor([[self.vor[-1]]]), self.cache)
        else:
            kuerze(self.cache, self.n0 + 1 + m_ok)
        self.t += time.perf_counter() - t0


class NgramEntwurf:
    """Prompt-Lookup: längste Übereinstimmung (3, 2, 1 Token) des Endes mit früherem Verlauf, die folgenden Token als Entwurf. Kein Modell, c ~ 0."""
    art = "ngram"

    def __init__(self):
        self.t = 0.0

    def start(self, prompt):
        pass

    def vorschlag(self, last: int, gamma: int, verlauf):
        t0 = time.perf_counter()
        v = list(verlauf) + [last]
        out = []
        for n in (3, 2, 1):
            if len(v) <= n:
                continue
            ende = v[-n:]
            for i in range(len(v) - n - 1, -1, -1):
                if v[i:i + n] == ende:
                    out = v[i + n:i + n + gamma]
                    break
            if out:
                break
        self.t += time.perf_counter() - t0
        self.vor = out
        return out

    def nach_pruefung(self, m_ok: int):
        pass


def spekulativ_gierig(ziel, entwurf, prompt: torch.Tensor, n_neu: int, gamma: int):
    """Gieriges spekulatives Dekodieren (Leviathan 2023 mit Temperatur 0): Ausgabe = gierige Ausgabe des Ziels.
    Zielcache deckt alle Token außer dem letzten; Prüfung: [last, d1..dg] in EINEM Vorwärtslauf."""
    cache = neuer_cache()
    vorwaerts(ziel, prompt[:, :-1], cache)
    entwurf.start(prompt)
    entwurf.t = 0.0
    verlauf = prompt[0].tolist()[:-1]
    last = int(prompt[0, -1])
    tok, runden, entw, ang, t_ziel = [], 0, 0, 0, 0.0
    t0 = time.perf_counter()
    while len(tok) < n_neu:
        d = entwurf.vorschlag(last, gamma, verlauf)
        L0 = cache.get_seq_length()
        t1 = time.perf_counter()
        lgt = vorwaerts(ziel, torch.tensor([[last] + d]), cache).logits[0]
        t_ziel += time.perf_counter() - t1
        g = lgt.argmax(-1).tolist()
        m = 0
        while m < len(d) and d[m] == g[m]:
            m += 1
        neu = d[:m] + [g[m]]
        kuerze(cache, L0 + 1 + m)
        entwurf.nach_pruefung(m)
        verlauf += [last] + d[:m]
        last = neu[-1]
        tok += neu
        runden += 1
        entw += len(d)
        ang += m
    return {"tokens": tok[:n_neu], "runden": runden, "entworfen": entw, "angenommen": ang, "zeit": time.perf_counter() - t0, "t_ziel": t_ziel, "t_entwurf": entwurf.t,
            "n": len(tok)}


def simuliere(agree: list[bool], gamma: int):
    """Exakte Rundenzählung für gieriges Dekodieren: agree[i] = Entwurf stimmt an Position i mit der Zielfortsetzung überein (Entwurf bedingt auf den GLEICHEN Verlauf, da bis zum ersten Fehler
    identisch). Rückgabe tokens_pro_runde, annahmerate (angenommen/entworfen)."""
    n = len(agree)
    pos = runden = ang = ent = 0
    while pos < n:
        m = 0
        while m < gamma and pos + m < n and agree[pos + m]:
            m += 1
        pos += m + 1
        runden += 1
        ang += m
        ent += gamma
    return {"tokens_pro_runde": n / runden, "annahmerate": ang / max(ent, 1), "runden": runden}


def speedup_modell(tpr: float, gamma: int, c: float) -> float:
    """Erwartete Beschleunigung (Zeit je Token ohne Spekulation / mit): tokens_pro_runde / (gamma c + 1) (Leviathan 2023, Satz 3.8 mit exakter Rundenstatistik)."""
    return tpr / (gamma * c + 1.0)


# ======================================================================================================== Daten, Modelle
def prompts_text(daten: dict, seed: int):
    """N_PROMPT Prompts (je L_PROMPT Token inkl. BOS) und N_TEXT Textstücke (je L_TEXT Token) aus wiki_test; Auswahl nach Seed."""
    t = daten["wiki_test"]
    perm = np.random.default_rng(int(seed)).permutation(len(t))
    pr = torch.as_tensor(t[np.sort(perm[:N_PROMPT])][:, :L_PROMPT]).long()
    tx = torch.as_tensor(t[np.sort(perm[N_PROMPT:N_PROMPT + N_TEXT])][:, :L_TEXT]).long()
    return pr, tx


def threads_liste(txt: str):
    voll = int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or (os.cpu_count() or 4)
    out = []
    for t in txt.split(","):
        t = t.strip()
        n = voll if t == "voll" else int(t)
        n = max(1, min(n, voll))
        if n not in out:
            out.append(n)
    return out


def bytes_modell(env, arm_info):
    """Bytes (inkl. Skalen, Vorzeichen, fp16-Einbettung) des Entwurfs: fp16 oder quantisiert."""
    if arm_info is None:
        return P.bytes_fp16(env)["gesamt"]
    arm, bits = arm_info
    return P.bytes_arm(env, bits, P.GRUPPE, ARME_D[arm][1])["gesamt"]


def lade_modelle(gross, klein, daten, geraet="cpu"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    T = AutoModelForCausalLM.from_pretrained(str(gross), torch_dtype=torch.float32).eval()
    envK = P.lade_env(klein, daten, geraet)
    return T, envK


# ======================================================================================================== Stufen
def stufe_basis(T, daten, seed, aus: Path, threads):
    pfad = aus / "zwischen" / f"basis_s{seed}.json"
    if pfad.exists():
        return lies(pfad)
    pr, tx = prompts_text(daten, seed)
    t0 = time.time()
    torch.set_num_threads(threads[-1])
    gen, marg = [], []
    for i in range(N_PROMPT):
        pruefe_stop()
        tok, mg, _ = basis_gierig(T, pr[i:i + 1], N_GEN)
        gen.append(tok)
        marg.append(mg)
    tps = {}
    tok_z, marg_z = {}, {}
    for th in threads:
        torch.set_num_threads(th)
        n, s = 0, 0.0
        tok_z[str(th)], marg_z[str(th)] = [], []
        for i in range(N_ZEIT):
            pruefe_stop()
            tok, mg, dt = basis_gierig(T, pr[i:i + 1], N_GEN_ZEIT)
            n += len(tok)
            s += dt
            tok_z[str(th)].append(tok)
            marg_z[str(th)].append(mg)
        tps[str(th)] = n / s
        log(f"basis s{seed}: 1B ohne Spekulation {th} Threads: {tps[str(th)]:.2f} Token/s")
    torch.set_num_threads(threads[-1])
    res = {"seed": seed, "gen": gen, "margen": marg, "tps_basis": tps, "tokens_zeit": tok_z, "margen_zeit": marg_z, "zeit_s": time.time() - t0, "version": CODE_VERSION}
    schreibe(pfad, res)
    return res


class SeedDaten:
    """Zielverteilung auf dem Text (log-softmax, fp16) und die 1B-Fortsetzungen, einmal je Seed im Speicher."""

    def __init__(self, T, daten, seed, basis):
        self.pr, self.tx = prompts_text(daten, seed)
        self.gen = torch.tensor(basis["gen"])
        self.seq = torch.cat([self.pr, self.gen], 1)                 # (N_PROMPT, L_PROMPT + N_GEN)
        lgt = []
        for i in range(0, len(self.tx), 8):
            lgt.append(F.log_softmax(T(self.tx[i:i + 8]).logits.float(), -1).half())
        self.lp_ziel = torch.cat(lgt)                                # (N_TEXT, L_TEXT, V)
        self.arg_ziel = self.lp_ziel.float().argmax(-1)


@torch.no_grad()
def annahme_text(M, sd: SeedDaten):
    """α_greedy und α_sample = Σ min(p, q) (T=1) des Entwurfs auf dem Text (Position i sagt Token i+1 voraus)."""
    ag, asmp = [], []
    for i in range(0, len(sd.tx), 8):
        lq = F.log_softmax(M(sd.tx[i:i + 8]).logits.float(), -1)
        lp = sd.lp_ziel[i:i + 8].float()
        ag.append((lq.argmax(-1) == lp.argmax(-1)).float().mean(-1))
        asmp.append(torch.minimum(lq.exp(), lp.exp()).sum(-1).mean(-1))
    return float(torch.cat(ag).mean()), float(torch.cat(asmp).mean())


@torch.no_grad()
def uebereinstimmung_fortsetzung(M, sd: SeedDaten):
    """agree[p][i]: Entwurf sagt an Position L_PROMPT-1+i dasselbe voraus wie die 1B-Fortsetzung gen[p][i]."""
    out = []
    for i in range(len(sd.seq)):
        lgt = M(sd.seq[i:i + 1]).logits[0]
        pred = lgt[L_PROMPT - 1:L_PROMPT - 1 + N_GEN].argmax(-1)
        out.append((pred == sd.gen[i]).tolist())
    return out


def zeit_laeufe(T, entwurf_fn, name, sd: SeedDaten, basis, threads, gammas):
    """Echte spekulative Läufe: Token/s je Thread-Zahl und gamma; Prüfung gegen die Ausgabe ohne Spekulation (gleiche Thread-Zahl)."""
    res = {}
    for th in threads:
        torch.set_num_threads(th)
        for g in gammas:
            pruefe_stop()
            n = s = ent = ang = rd = 0
            tz = te = 0.0
            gleich, erster_unterschied, erklaert = 0, [], 0
            for i in range(N_ZEIT):
                ed = entwurf_fn()
                r = spekulativ_gierig(T, ed, sd.pr[i:i + 1], N_GEN_ZEIT, g)
                n += len(r["tokens"])
                s += r["zeit"]
                tz += r["t_ziel"]
                te += r["t_entwurf"]
                ent += r["entworfen"]
                ang += r["angenommen"]
                rd += r["runden"]
                ref = basis["tokens_zeit"][str(th)][i]
                if r["tokens"] == ref:
                    gleich += 1
                else:
                    j = next(k for k in range(len(ref)) if r["tokens"][k] != ref[k])
                    erster_unterschied.append(j)
                    erklaert += int(basis["margen_zeit"][str(th)][i][j] < 1e-2) if j < len(ref) else 0
            res[f"{th}|{g}"] = {"threads": th, "gamma": g, "tps": n / s, "annahmerate": ang / max(ent, 1), "tokens_pro_runde": n / rd, "t_ziel_je_runde": tz / rd,
                                "t_entwurf_je_runde": te / rd, "t_entwurf_je_token": te / max(ent, 1), "identisch": gleich, "von": N_ZEIT, "erster_unterschied": erster_unterschied,
                                "numerisch_erklaert": erklaert}
            log(f"  tempo {name} {th} Thr γ={g}: {n / s:.2f} Token/s, α {ang / max(ent, 1):.2f}, Token/Runde {n / rd:.2f}, identisch {gleich}/{N_ZEIT}")
    return res


def stufe_arme(T, envK, daten, seed, aus: Path, basis, threads, sd: SeedDaten, mit_zeit=True, entwuerfe=None):
    ordner = aus / "zwischen"
    n_neu = 0
    n_params_T = sum(p.numel() for p in T.parameters())
    bytes_T = 2 * n_params_T                                            # Ziel in fp16 (Bytemodell)
    for name, arm, bits in (entwuerfe or ENTWUERFE):
        pfad = ordner / f"arm_{name}_s{seed}.json"
        if pfad.exists():
            continue
        pruefe_stop()
        n_neu += 1
        t0 = time.time()
        res = {"name": name, "arm": arm, "bits": bits, "seed": seed, "version": CODE_VERSION}
        envK.zuruecksetzen()
        if name == "fp16":
            entw_fn = lambda: ModellEntwurf(envK.model)                 # noqa: E731  (Env rundet die Gewichte beim Laden schon auf fp16-Werte)
            res["bytes"] = bytes_modell(envK, None)
            M = envK.model
        elif name == "ngram":
            entw_fn = lambda: NgramEntwurf()                            # noqa: E731
            res["bytes"] = 0
            M = None
        else:
            verf, art, salt = ARME_D[arm]
            info = P.quantisiere_modell(envK, verf, art, bits, P.GRUPPE, seed, salt, envK.hess(seed, salt))
            res["quant"] = info
            res["bytes"] = bytes_modell(envK, (arm, bits))
            M = envK.model
            entw_fn = lambda: ModellEntwurf(envK.model)                 # noqa: E731
        res["bytes_ziel_fp16"] = bytes_T
        res["c_bytes"] = res["bytes"] / bytes_T
        if M is not None:
            torch.set_num_threads(threads[-1])
            res["alpha_text_greedy"], res["alpha_text_sample"] = annahme_text(M, sd)
            agree = uebereinstimmung_fortsetzung(M, sd)
            res["agree_anteil"] = float(np.mean(agree))
            res["sim"] = {str(g): [simuliere(a, g) for a in agree] for g in GAMMAS}
            res["sim"] = {g: {"tokens_pro_runde": float(np.mean([x["tokens_pro_runde"] for x in v])), "annahmerate": float(np.mean([x["annahmerate"] for x in v])),
                              "tpr_je_prompt": [x["tokens_pro_runde"] for x in v]} for g, v in res["sim"].items()}
        if mit_zeit and name in ZEIT_GAMMAS:
            res["zeit"] = zeit_laeufe(T, entw_fn, name, sd, basis, threads, ZEIT_GAMMAS[name])
        envK.zuruecksetzen()
        res["dauer_s"] = time.time() - t0
        schreibe(pfad, res)
        log(f"arm {name} s{seed}: α_text_greedy {res.get('alpha_text_greedy', float('nan')):.3f} α_text_sample {res.get('alpha_text_sample', float('nan')):.3f} "
            f"Token/Runde(γ=4, exakt) {res.get('sim', {}).get('4', {}).get('tokens_pro_runde', float('nan')):.2f} c_bytes {res['c_bytes']:.3f} ({res['dauer_s']:.0f} s)")
    return n_neu


def flops_lage_llama(cfg, ctx=256):
    d, kv, hd, ff = cfg.hidden_size, cfg.num_key_value_heads, getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads, cfg.intermediate_size
    return 2 * (2 * d * d + 2 * d * kv * hd + 3 * d * ff) + 4 * (ctx // 2) * d


def stufe_frueh(T, daten, seed, aus: Path, basis, sd: SeedDaten, threads):
    pfad = aus / "zwischen" / f"frueh_s{seed}.json"
    if pfad.exists():
        return 0
    pruefe_stop()
    torch.set_num_threads(threads[-1])
    t0 = time.time()
    cfg = T.config
    L_ges, d, V = cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size
    lagen = tuple(l for l in FRUEH_LAGEN if l < L_ges)
    F_l, F_h = flops_lage_llama(cfg), 2 * V * d
    voll = L_ges * F_l + F_h

    def lens(hs, l):
        return T.lm_head(T.model.norm(hs[l]))

    # Teacher-Forcing auf dem Text
    ag = {l: [] for l in lagen}
    nll = {l: [] for l in lagen}
    conf = {(l, art): [] for l in lagen for art in ("softmax", "born")}
    lgt_l = {l: [] for l in lagen}
    nll_final, tgt_final = [], []
    for i in range(0, len(sd.tx), 4):
        x = sd.tx[i:i + 4]
        out = T(x, output_hidden_states=True)
        hs = out.hidden_states
        fin = out.logits[:, :-1].float()
        y = x[:, 1:]
        nll_final.append(F.cross_entropy(fin.reshape(-1, V), y.reshape(-1), reduction="none"))
        tgt_final.append(fin.argmax(-1).reshape(-1))
        for l in lagen:
            z = lens(hs, l)[:, :-1].float()
            ag[l].append((z.argmax(-1).reshape(-1) == fin.argmax(-1).reshape(-1)))
            nll[l].append(F.cross_entropy(z.reshape(-1, V), y.reshape(-1), reduction="none"))
            for art in ("softmax", "born"):
                conf[(l, art)].append(lg.sicherheit(z.reshape(-1, V), art))
            lgt_l[l].append(z.argmax(-1).reshape(-1))
    cat = lambda v: torch.cat(v)                                        # noqa: E731
    nll_f, am_f = cat(nll_final), cat(tgt_final)
    ag = {l: cat(v) for l, v in ag.items()}
    nl = {l: cat(v) for l, v in nll.items()}
    cf = {k: cat(v) for k, v in conf.items()}
    am_l = {l: cat(v) for l, v in lgt_l.items()}
    res = {"seed": seed, "lagen_gesamt": L_ges, "flops_lage": F_l, "flops_kopf": F_h, "flops_voll": voll, "nll_final": float(nll_f.mean()), "tokens": int(len(nll_f)), "pro_lage": {}, "ausstieg": [],
           "version": CODE_VERSION}
    for l in lagen:
        res["pro_lage"][str(l)] = {"uebereinstimmung_final": float(ag[l].float().mean()), "nll": float(nl[l].mean()), "kosten_rel": (l * F_l + F_h) / voll}
    # Ausstiegsrichtlinien: erste Lage mit Sicherheit >= tau (sonst final)
    g = torch.Generator().manual_seed(int(seed))
    for art in ("softmax", "born"):
        if art == "softmax":
            taus = (0.5, 0.7, 0.9, 0.95, 0.99)
        else:
            q = cf[(lagen[len(lagen) // 2], "born")]
            taus = tuple(float(torch.quantile(q[:1_000_000].float(), p)) for p in (0.2, 0.4, 0.6, 0.8, 0.9))
        for tau in taus:
            ausw = torch.full((len(nll_f),), L_ges, dtype=torch.long)
            for l in reversed(lagen):
                ausw = torch.where(cf[(l, art)] >= tau, torch.full_like(ausw, l), ausw)
            tok = am_f.clone()
            nll_a = nll_f.clone()
            for l in lagen:
                m = ausw == l
                tok[m] = am_l[l][m]
                nll_a[m] = nl[l][m]
            # Kosten je Token: Lagen bis zum Ausstieg + je eine Kopfprüfung an jeder Kandidatenlage bis dahin (Köpfe mitgezählt) + beim Durchlaufen aller Kandidaten zusätzlich der Endkopf
            checks = torch.full((len(ausw),), float(len(lagen)))
            for i_l, l in enumerate(lagen):
                checks[ausw == l] = i_l + 1.0
            kost = ausw.float() * F_l + checks * F_h + (ausw == L_ges).float() * F_h
            # Kontrolle: Zufallsausstieg mit derselben Lagenverteilung (Placebo: Sicherheit trägt keine Information)
            zuf = ausw[torch.randperm(len(ausw), generator=g)]
            tok_z, nll_z = am_f.clone(), nll_f.clone()
            for l in lagen:
                m = zuf == l
                tok_z[m] = am_l[l][m]
                nll_z[m] = nl[l][m]
            res["ausstieg"].append({"sicherheit": art, "tau": tau, "anteil_frueh": float((ausw < L_ges).float().mean()), "mittlere_lagen": float(ausw.float().mean()),
                                    "uebereinstimmung_final": float((tok == am_f).float().mean()), "nll": float(nll_a.mean()), "kosten_rel": float(kost.mean() / voll),
                                    "zufall_uebereinstimmung": float((tok_z == am_f).float().mean()), "zufall_nll": float(nll_z.mean())})
    # selbst-spekulativ: Entwurf = erste l Lagen + Kopf; exakte Simulation auf der 1B-Fortsetzung
    out = T(sd.seq, output_hidden_states=True)
    hs = out.hidden_states
    res["selbstspek"] = {}
    for l in lagen:
        pred = lens(hs, l)[:, L_PROMPT - 1:L_PROMPT - 1 + N_GEN].argmax(-1)
        agree = (pred == sd.gen).tolist()
        c = (l * F_l + F_h) / voll
        res["selbstspek"][str(l)] = {"c_flops": c, "agree": float(np.mean(agree)), "gamma": {str(gm): {**{k: float(np.mean([simuliere(a, gm)[k] for a in agree])) for k in ("tokens_pro_runde", "annahmerate")}} for gm in GAMMAS}}
        for gm in GAMMAS:
            e = res["selbstspek"][str(l)]["gamma"][str(gm)]
            e["speedup_flops"] = speedup_modell(e["tokens_pro_runde"], gm, c)
    res["zeit_s"] = time.time() - t0
    schreibe(pfad, res)
    log(f"frueh s{seed}: {len(res['ausstieg'])} Ausstiegsrichtlinien, Selbstspekulation Lagen {lagen} ({res['zeit_s']:.0f} s)")
    return 1


# ======================================================================================================== Vortest
def _tiny_llama(d, ff, n, vocab, seed, kv=1):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=d, intermediate_size=ff, num_hidden_layers=n, num_attention_heads=d // 32, num_key_value_heads=kv, head_dim=32, vocab_size=vocab,
                      max_position_embeddings=1024, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).eval()


def vortest() -> bool:
    import shutil
    import subprocess
    global N_PROMPT, L_PROMPT, N_GEN, N_ZEIT, N_GEN_ZEIT, N_TEXT, L_TEXT, FRUEH_LAGEN
    ok = True
    t0 = time.time()

    def pruefe(n, bed, info=""):
        nonlocal ok
        ok &= bool(bed)
        print(f"  [{'OK' if bed else 'FEHLER'}] {n} {info}", flush=True)
    print("Vortest spekulativ_v2: winzige Zufalls-Llamas (Ziel d=192, 4 Lagen; Entwurf d=192, 2 Lagen; Seed 959)", flush=True)
    seed = 959
    N_PROMPT, L_PROMPT, N_GEN, N_ZEIT, N_GEN_ZEIT, N_TEXT, L_TEXT = 6, 32, 24, 2, 20, 6, 48
    FRUEH_LAGEN = (1, 2, 3)
    T = _tiny_llama(192, 256, 4, 512, 1).double()
    envK = P._winzig_env(d=192, f=256, schichten=2, vocab=512, laenge=96)
    # Ziel und Entwurf teilen nur die Tokenisierung; die Daten kommen aus dem winzigen Env (wiki_test mit Länge 96)
    daten = {k: v.numpy() if hasattr(v, "numpy") else v for k, v in envK.d.items()}
    aus = Path(tempfile.mkdtemp(prefix="spek_vortest_", dir=os.environ.get("PRUEFSTAND_TMP")))
    threads = [1, 2]
    # 1 exakte Ausgabe: spekulatives Dekodieren (gierig) = Dekodieren ohne Spekulation, für Entwurf = anderes Modell, = Ziel selbst (α=1), = Zufallsmodell, = n-Gramm
    pr = torch.as_tensor(daten["wiki_test"][:3, :32]).long()
    for nm, ed in (("anderes Modell", lambda: ModellEntwurf(envK.model.double())), ("Entwurf = Ziel", lambda: ModellEntwurf(T)), ("n-Gramm", lambda: NgramEntwurf())):
        for g in (1, 4, 8):
            gleich = all(spekulativ_gierig(T, ed(), pr[i:i + 1], 30, g)["tokens"] == basis_gierig(T, pr[i:i + 1], 30)[0] for i in range(3))
            pruefe(f"Ausgabe exakt gleich (gierig), Entwurf {nm}, γ={g}", gleich)
    r = spekulativ_gierig(T, ModellEntwurf(T), pr[:1], 30, 4)
    pruefe("Entwurf = Ziel: Annahmerate 1", r["angenommen"] == r["entworfen"] and r["entworfen"] > 0, f"({r['angenommen']}/{r['entworfen']})")
    envK.model.float()
    # 2 Simulation = echte Läufe (gleiche Rundenzahlen) für Entwurf = anderes Modell
    tok, _, _ = basis_gierig(T, pr[:1], 40)
    Mk = envK.model.double()
    seq = torch.cat([pr[:1], torch.tensor([tok])], 1)
    pred = Mk(seq).logits[0, 31:31 + 40].argmax(-1)
    agree = (pred == torch.tensor(tok)).tolist()
    for g in (2, 4):
        sim = simuliere(agree, g)
        real = spekulativ_gierig(T, ModellEntwurf(Mk), pr[:1], 40, g)
        pruefe(f"Simulation: Rundenzahl und Annahme = echter Lauf (γ={g})", sim["runden"] == real["runden"] and abs(sim["annahmerate"] - real["angenommen"] / real["entworfen"]) < 1e-9,
               f"(sim {sim['runden']} Runden, echt {real['runden']})")
    # 3 Sampling-Regel exakt (lm_gestell.spek_schritt): Ausgabeverteilung = p
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(6, generator=g), 0)
    q = torch.softmax(torch.randn(6, generator=g), 0)
    cnt = torch.zeros(6)
    for _ in range(30000):
        x = int(torch.multinomial(q, 1, generator=g))
        t, _ = lg.spek_schritt(p, q, x, float(torch.rand((), generator=g)), g)
        cnt[t] += 1
    pruefe("Sampling-Annahmeregel (Leviathan) erhält die Verteilung p (|Δ| < 0,015)", float((cnt / cnt.sum() - p).abs().max()) < 0.015, f"({float((cnt / cnt.sum() - p).abs().max()):.4f})")
    # 4 Stufen laufen, Wiederaufnahme
    T = T.float()
    envK.model.float()
    basis = stufe_basis(T, daten, seed, aus, threads)
    sd = SeedDaten(T, daten, seed, basis)
    ent = [("fp16", None, 16), ("ngram", None, 0), ("GPTQ+H4", "GPTQ+H", 4), ("RTN+H3", "RTN+H", 3)]
    n1 = stufe_arme(T, envK, daten, seed, aus, basis, threads, sd, True, ent)
    n2 = stufe_arme(T, envK, daten, seed, aus, basis, threads, sd, True, ent)
    pruefe("Arme: Lauf 1 rechnet, Lauf 2 (Wiederaufnahme) nicht", n1 == 4 and n2 == 0, f"({n1}, {n2})")
    a = lies(aus / "zwischen" / f"arm_fp16_s{seed}.json")
    pruefe("Zeitläufe haben Prüfung gegen Dekodieren ohne Spekulation", all(v["von"] == N_ZEIT for v in a["zeit"].values()))
    pruefe("Bytes: GPTQ+H4 < fp16, c_bytes < 1", lies(aus / "zwischen" / f"arm_GPTQ+H4_s{seed}.json")["bytes"] < a["bytes"] and a["c_bytes"] < 1)
    pruefe("exakte Simulation für alle γ vorhanden", all(str(gm) in a["sim"] for gm in GAMMAS))
    n3 = stufe_frueh(T, daten, seed, aus, basis, sd, threads)
    fr = lies(aus / "zwischen" / f"frueh_s{seed}.json")
    pruefe("Frühausstieg: Lagen, Richtlinien (softmax, born, Zufall), Selbstspekulation", n3 == 1 and len(fr["ausstieg"]) == 10 and len(fr["selbstspek"]) >= 1)
    pruefe("Frühausstieg zählt Kopfprüfungen (Kosten mit Ausstieg > Lagenanteil allein möglich)", all(0 < e["kosten_rel"] < 2 for e in fr["ausstieg"]))
    # 5 Auswertung
    cands = [Path(__file__).resolve().parent / "auswerten_cluster3_spekulativ.py", Path(__file__).resolve().parents[1] / "auswerten_cluster3_spekulativ.py"]
    aw = next((c for c in cands if c.exists()), None)
    if aw is None:
        print("  [--] auswerten_cluster3_spekulativ.py nicht gefunden, Prüfung übersprungen")
    else:
        rr = subprocess.run([sys.executable, str(aw), str(aus), "--vortest"], capture_output=True, text=True)
        pruefe("Auswerteskript läuft", rr.returncode == 0, rr.stderr[-500:] if rr.returncode else "")
        pruefe("Auswertung erzeugt Tabellen", (aus / "auswertung" / "tabellen.md").exists())
    print(f"Vortest {'BESTANDEN' if ok else 'FEHLGESCHLAGEN'} in {time.time() - t0:.0f} s", flush=True)
    if ok and not os.environ.get("PRUEFSTAND_TMP_BEHALTEN"):
        shutil.rmtree(aus, ignore_errors=True)
    else:
        print("  Ausgabe:", aus)
    return ok


def meta_schreiben(aus: Path, a):
    import transformers
    code = Path(__file__).resolve().parent
    schreibe(aus / f"meta_{time.strftime('%Y%m%d_%H%M%S')}.json", {
        "zeit": time.strftime("%F %T"), "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__, "transformers": transformers.__version__,
        "threads": torch.get_num_threads(), "args": vars(a), "code_version": CODE_VERSION, "code_sha": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(code.glob("*.py"))},
        "seeds_hinweis": "Tuning-Seeds 950-959, keine Mess-Seeds", "cpu": os.popen("lscpu | grep 'Model name'").read().strip()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modell-gross", default=None)
    ap.add_argument("--modell-klein", default=None)
    ap.add_argument("--daten", default=None)
    ap.add_argument("--aus", default="ergebnisse")
    ap.add_argument("--stufen", default="basis,arme,frueh")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(STANDARD_SEEDS))
    ap.add_argument("--threads-liste", default="1,8,voll", help="Thread-Zahlen der Zeitmessung; 'voll' = alle zugeteilten Kerne")
    ap.add_argument("--ohne-zeit", action="store_true")
    ap.add_argument("--vortest", action="store_true")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGUSR1, _stop)
    if a.vortest:
        sys.exit(0 if vortest() else 1)
    if any(s not in TUNING_SEEDS for s in a.seeds):
        raise SystemExit(f"FEHLER: nur Tuning-Seeds {TUNING_SEEDS[0]}-{TUNING_SEEDS[-1]} erlaubt: {a.seeds}")
    if not (a.modell_gross and a.modell_klein and a.daten):
        raise SystemExit("--modell-gross, --modell-klein und --daten angeben")
    threads = threads_liste(a.threads_liste)
    stufen = [s.strip() for s in a.stufen.split(",") if s.strip()]
    aus = Path(a.aus)
    log(f"Start spekulativ_v2: Threads {threads}, Seeds {a.seeds}, Stufen {stufen}, Ausgabe {aus}")
    torch.set_num_threads(threads[-1])
    T, envK = lade_modelle(a.modell_gross, a.modell_klein, a.daten)
    meta_schreiben(aus, a)
    daten = {k: v for k, v in envK.d.items() if v is not None}
    t0 = time.time()
    try:
        for seed in a.seeds:
            basis = stufe_basis(T, daten, seed, aus, threads)
            sd = SeedDaten(T, daten, seed, basis)
            if "arme" in stufen:
                stufe_arme(T, envK, daten, seed, aus, basis, threads, sd, not a.ohne_zeit)
            if "frueh" in stufen:
                stufe_frueh(T, daten, seed, aus, basis, sd, threads)
    except P.Abbruch:
        log(f"Gestoppt nach {(time.time() - t0) / 60:.1f} min; Zwischenstände in {aus}/zwischen. Neustart setzt fort.")
        sys.exit(75)
    schreibe(aus / "fertig.json", {"zeit": time.strftime("%F %T"), "stufen": stufen, "seeds": a.seeds, "dauer_dieses_laufs_min": (time.time() - t0) / 60})
    log(f"FERTIG in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
