# -*- coding: utf-8 -*-
"""Skalierungsreihe v2 (Bewertungsprotokoll v2, Stufe B, Job pruefstand_v2_skala): Rotation/Quantisierung an LLäMmlein-120M und -1B.

REINE MESSUNG, kein Training. Tuning-Seeds 950-952 (Vortest 959), keine Mess-Seeds. Baut auf `pruefstand_v2.py` auf (gleicher Code, gleiche Daten,
gleiche Arme, gleiche Buchführung) und wendet den Gewichts-Prüfstand auf mehrere Modellgrößen an. Fragen:
  (1) Dettmers-Frage: Wächst der Nutzen der Rotation (RTN -> RTN+H, GPTQ -> GPTQ+H) mit der Modellgröße (120M -> 1B; Ausreißerstatistik je Größe)?
  (2) Fehlende Kontrolle „kleineres Modell gleicher Bytes“: 120M (fp16, 8 Bit, ...) gegen 1B bei 1,58/2/3/4 Bit, Gesamtbytes inkl. Skalen, Vorzeichen und
      Einbettung/Ausgabekopf (Arme „+E8“ = Einbettung und Kopf mit 8 Bit RTN statt fp16, sonst hat 1B mindestens ~0,5 GB nur wegen der Einbettung).
Mittlere Größe: Von LSX-UniWue gibt es nur 120M, 1B, 7B, 32B (kein 370M; HF-API 17.12.2026). 7B passt nicht in den Prüfstand (fp32-Kopien), daher fehlt eine
mittlere Größe; die Reihe hat zwei Punkte plus die Ausreißerstatistik. Weitere Punkte (z. B. 7B) sind eine Frage an Malte.

Arme (je Modell, je Bitbreite; Kontroll-Leiter Protokoll v2 §5): F16 (unkomprimiert), F16+E8; RTN (naive Grundlinie), RTN+H (Positivkontrolle QuaRot/QuIP-Effekt),
GPTQ-light (beste einfache Methode), GPTQ+H (Kombination), GPTQ+H+E8 (Gesamtbytes), Placebo PLAC_GPTQ und PLAC_RTN+H (andere Kalibrierstichprobe, Salt 1).
Bitbreiten (>= 5 Betriebspunkte): 1,58 / 2 / 3 / 4 / 8 (8 Bit nur RTN, RTN+H). Gruppe 64. Wiederaufnahme je (Modell, Seed, Konfiguration).

Aufruf (im Job-Ordner):
  python code/skala_v2.py --modelle 120M=<ordner> 1B=<ordner> --daten <ordner> --aus ergebnisse [--stufen ausreisser,gewichte] [--seeds 950 951 952] [--geraet cpu|cuda]
  python code/skala_v2.py --vortest | --schaetzung ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pruefstand_v2 as P  # noqa: E402
import rotation_quant as rq  # noqa: E402

torch.set_grad_enabled(False)
CODE_VERSION = "skala_v2-1"
HF_NAMEN = {"120M": "LSX-UniWue/LLaMmlein_120M", "1B": "LSX-UniWue/LLaMmlein_1B"}
GRUPPE = 64
ARME_S = {  # Name: (Verfahren, Drehung, Salt, Einbettung 8 Bit)
    "RTN": ("rtn", "keine", 0, False), "RTN+H": ("rtn", "hadamard", 0, False), "GPTQ": ("gptq_light", "keine", 0, False),
    "GPTQ+H": ("gptq_light", "hadamard", 0, False), "GPTQ+H+E8": ("gptq_light", "hadamard", 0, True),
    "PLAC_GPTQ": ("gptq_light", "keine", 1, False), "PLAC_RTN+H": ("rtn", "hadamard", 1, False)}


def aufgaben_skala(erster: bool, klein=False):
    """[(arm, bits)] je Seed. Seedfreie Arme (F16, F16+E8, RTN) nur im ersten Seed."""
    t = []
    if erster:
        t += [("F16", 16), ("F16+E8", 16)]
    b_rtn = (2, 4) if klein else (1.58, 2, 3, 4, 8)
    b_gptq = (2, 4) if klein else (2, 3, 4)
    b_gptq_h = (2, 4) if klein else (1.58, 2, 3, 4)
    b_plac = (2,) if klein else (2, 3, 4)
    if erster:
        t += [("RTN", b) for b in b_rtn]
    t += [("RTN+H", b) for b in b_rtn] + [("GPTQ", b) for b in b_gptq] + [("GPTQ+H", b) for b in b_gptq_h] + [("GPTQ+H+E8", b) for b in b_gptq_h]
    t += [(a, b) for b in b_plac for a in ("PLAC_GPTQ", "PLAC_RTN+H")]     # Salt-1-Arme zuletzt (ein Hessian-Wechsel je Seed)
    return t


def log(*a):
    P.log(*a)


# ------------------------------------------------------------------------------------------------------------ GPTQ-light auf der GPU
# rq._gptq_leicht rechnet Spalte für Spalte in float64 (O(o*i^2)); für 1B auf der CPU ~10-20 min je Konfiguration. Hier derselbe Algorithmus
# (Zeile für Zeile identisch, nur mit Geräteangabe); im Vortest wird er gegen das Original geprüft (gleiche Codes).
def _gptq_geraet(W, H, L, g, symmetrisch, daempfung, dev):
    W = W.to(dev).double().clone()
    H = H.to(dev).double().clone()
    o, n = W.shape
    tot = torch.diagonal(H) == 0
    H[tot, tot] = 1.0
    W[:, tot] = 0.0
    H += daempfung * torch.diagonal(H).mean() * torch.eye(n, dtype=H.dtype, device=dev)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    codes = torch.zeros(o, n, device=dev)
    ng = -(-n // g)
    S = torch.zeros(o, ng, device=dev)
    M = torch.zeros(o, ng, device=dev) if not symmetrisch else None
    s = m = None
    for j in range(n):
        if j % g == 0:
            s, m = rq._param_gruppe(W[:, j:j + g].float(), L, symmetrisch)
            S[:, j // g] = s[:, 0]
            if not symmetrisch:
                M[:, j // g] = m[:, 0]
        cj, qj = rq._runde(W[:, j:j + 1].float(), s, m, L, symmetrisch)
        codes[:, j] = cj[:, 0]
        err = (W[:, j] - qj[:, 0].double()) / U[j, j]
        W[:, j + 1:] -= err[:, None] * U[j, j + 1:][None, :]
    return codes.cpu(), S.cpu(), (M.cpu() if M is not None else None)


_ORIG_QUANT = rq.quantisieren
_GPTQ_GERAET = {"dev": None}


def _quantisieren_schnell(W, bits=4, gruppe=64, symmetrisch=True, verfahren="rtn", H=None, daempfung=0.01):
    dev = _GPTQ_GERAET["dev"]
    if verfahren != "gptq_light" or dev is None:
        return _ORIG_QUANT(W, bits, gruppe, symmetrisch, verfahren, H=H, daempfung=daempfung)
    Wf = W.float()
    g = Wf.shape[1] if not gruppe else int(gruppe)
    L = rq._stufen(bits)
    codes, S, M = _gptq_geraet(Wf, torch.as_tensor(H), L, g, symmetrisch, daempfung, dev)
    return rq.Quantisiert(codes.to(torch.int16), S.half(), None if symmetrisch else M.half(), float(bits), L, g, symmetrisch, W.dtype if W.is_floating_point() else torch.float32)


def gptq_geraet_setzen(dev):
    """dev = 'cuda' (oder 'cpu' für Tests): GPTQ-light läuft über _gptq_geraet; None: Original."""
    _GPTQ_GERAET["dev"] = dev
    rq.quantisieren = _quantisieren_schnell if dev else _ORIG_QUANT


def gptq_ausgelassen(env) -> bool:
    """CPU und großes Modell: GPTQ-Arme würden Tage dauern -> ausgelassen (steht in ausgelassen.json und im Log)."""
    return env.geraet != "cuda" and env.params_linear > 3e8 and not os.environ.get("SKALA_GPTQ_CPU")


# ------------------------------------------------------------------------------------------------------------ Einbettung / Kopf
def _emb_gewichte(env):
    """Eindeutige Matrizen Einbettung/Ausgabekopf: [(name, parameter)] (gebunden -> eine)."""
    m = env.model
    e, h = m.model.embed_tokens.weight, m.lm_head.weight
    return [("emb", e)] if e is h or e.data_ptr() == h.data_ptr() else [("emb", e), ("kopf", h)]


def emb_quantisieren(env, bits=8):
    if not hasattr(env, "_emb_orig"):
        env._emb_orig = {n: p.detach().clone().cpu() for n, p in _emb_gewichte(env)}
    for n, p in _emb_gewichte(env):
        p.copy_(rq.quantisieren(env._emb_orig[n], bits, GRUPPE, True, "rtn").Wq.float().to(p.device))


def emb_zuruecksetzen(env):
    if hasattr(env, "_emb_orig"):
        for n, p in _emb_gewichte(env):
            p.copy_(env._emb_orig[n].to(p.device))


def bytes_e8(env, b: dict) -> dict:
    """Bytes mit 8-Bit-Einbettung (Codes + Skalen) statt fp16."""
    b = dict(b)
    for n, p in _emb_gewichte(env):
        o, i = p.shape
        b8 = rq.bytes_matrix(o, i, 8, GRUPPE, True, False)["gesamt"]
        b["gesamt"] = int(b["gesamt"] - 2 * o * i + b8)
        b["gesamt_explizit"] = int(b["gesamt_explizit"] - 2 * o * i + b8)
    return b


def lade_env_n(modell, daten, geraet, n_val, n_test):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(modell))
    m = AutoModelForCausalLM.from_pretrained(str(modell), torch_dtype=torch.float32)
    d = {}
    for name in ("wiki_val", "wiki_test", "wiki_pool", "wiki_lang", "ws_val", "ws_test"):
        p = Path(daten) / f"{name}.npy"
        d[name] = np.load(p).astype(np.int64) if p.exists() else None
    for pflicht in ("wiki_val", "wiki_test", "wiki_pool"):
        if d[pflicht] is None:
            raise SystemExit(f"FEHLER: {daten}/{pflicht}.npy fehlt (vorbereiten_login.sh ausführen).")
    return P.Env(m, tok, d, geraet, n_val=n_val, n_test=n_test)


# ------------------------------------------------------------------------------------------------------------ Stufe gewichte
def stufe_skala(env, name: str, seeds, aus: Path, klein=False, nur_zaehlen=False):
    n_neu = 0
    for si, seed in enumerate(seeds):
        zw = P.Zwischen(aus / "zwischen" / f"skala_s{seed}.json", {"stufe": "skala", "modell": name, "seed": seed, "version": CODE_VERSION,
                                                                  "n_val": env.n_val, "n_test": env.n_test, "abschnitt": int(env.d["wiki_val"].shape[1])})
        aufg = aufgaben_skala(si == 0, klein)
        if gptq_ausgelassen(env):
            aufg = [(a_, b_) for a_, b_ in aufg if ARME_S.get(a_, ("rtn",))[0] != "gptq_light"]
            if si == 0 and not nur_zaehlen:
                log(f"WARNUNG {name}: CPU und {env.params_linear / 1e6:.0f} M lineare Parameter -> GPTQ-Arme ausgelassen (nur GPU-Variante rechnet sie; SKALA_GPTQ_CPU=1 erzwingt).")
                (aus / "ausgelassen.json").write_text(json.dumps({"modell": name, "grund": "GPTQ auf CPU zu langsam", "arme": sorted(a_ for a_, v in ARME_S.items() if v[0] == "gptq_light")}), encoding="utf-8")
        for arm, bits in aufg:
            k = f"{arm}|{bits}|{GRUPPE}"
            if zw.hat(k):
                continue
            n_neu += 1
            if nur_zaehlen:
                continue
            P.pruefe_stop()
            t0 = time.time()
            env.zuruecksetzen()
            emb_zuruecksetzen(env)
            if arm.startswith("F16"):
                info, b = {"quant_zeit_s": 0.0, "proxy_fehler_rel": None, "hadamard_voll": True}, P.bytes_fp16(env)
                if arm == "F16+E8":
                    emb_quantisieren(env)
                    b = bytes_e8(env, b)
                verf, art, salt, e8 = "-", "-", 0, arm == "F16+E8"
            else:
                verf, art, salt, e8 = ARME_S[arm]
                info = P.quantisiere_modell(env, verf, art, bits, GRUPPE, seed, salt, env.hess(seed, salt))
                b = P.bytes_arm(env, bits, GRUPPE, art)
                if e8:
                    emb_quantisieren(env)
                    b = bytes_e8(env, b)
            t1 = time.time()
            ev = P.bewerte(env, klein=False, wort=True)
            env.zuruecksetzen()
            emb_zuruecksetzen(env)
            vok, breite = env.cfg.vocab_size, env.cfg.hidden_size
            zeile = {"modell": name, "arm": arm, "bits": bits, "gruppe": GRUPPE, "seed": seed, "seedfrei": arm in ("F16", "F16+E8", "RTN"), "salt": salt, "emb8": e8,
                     "nll": ev["nll"], "wort": ev["wort"], "bytes": b, "mb": b["gesamt"] / 1e6, "mb_explizit": b["gesamt_explizit"] / 1e6,
                     "params_linear": env.params_linear, "params_gesamt": env.params_gesamt, "flops_je_token": 2 * (env.params_linear + vok * breite),
                     "quant_zeit_s": info["quant_zeit_s"], "eval_zeit_s": time.time() - t1, "proxy_fehler_rel": info["proxy_fehler_rel"], "hadamard_voll": info["hadamard_voll"]}
            zw.setze(k, zeile)
            tn = {c: round(float(np.mean(v)), 4) for c, v in ev["nll"].items() if c.endswith("test")}
            log(f"skala {name} s{seed} {k}: test-NLL {tn} wort {ev['wort']:.3f} MB {b['gesamt'] / 1e6:.1f} ({time.time() - t0:.0f} s)")
    return n_neu


def lauf(env, name, stufen, seeds, aus: Path, klein=False, nur_zaehlen=False):
    a = aus / name
    n = {"ausreisser": 0, "gewichte": 0}
    if "ausreisser" in stufen:
        n["ausreisser"] = P.stufe_ausreisser(env, seeds[0], a, nur_zaehlen)
    if "gewichte" in stufen:
        n["gewichte"] = stufe_skala(env, name, seeds, a, klein, nur_zaehlen)
    return n


# ------------------------------------------------------------------------------------------------------------ Schätzung
def schaetzung(modelle, daten, geraet, seeds, aus: Path, stufen, n_eval):
    """Misst je Modell Durchsatz (Auswertung), RTN- und GPTQ-Zeit eines Blocks; rechnet auf die offenen Konfigurationen hoch."""
    res = {"geraet": geraet, "threads": torch.get_num_threads(), "modelle": {}}
    for name, pfad in modelle:
        P.MODELL_NAME = HF_NAMEN.get(name, name)
        nv, nt = n_eval[name]
        env = lade_env_n(pfad, daten, geraet, nv, nt)
        plan = lauf(env, name, stufen, seeds, aus, nur_zaehlen=True)
        ids = env.d["wiki_test"][:env.batch * 2]
        t0 = time.time()
        P.nll_chunks(env.model, ids, env.batch, env.geraet)
        tps = ids.shape[0] * (ids.shape[1] - 1) / (time.time() - t0)
        n_tok = sum(len(v) for v in env.menge(False).values()) * (ids.shape[1] - 1)
        t0 = time.time()
        P.wort_genauigkeit(env, batch=min(50, max(1, len(env.woerter))))
        wort_s = time.time() - t0
        H = env.hess(seeds[0], 0)
        t0 = time.time()
        for li_, kurz_, gr_, mod_ in env.lin[:7]:
            rq.quantisieren(env.orig[(li_, kurz_)], 4, GRUPPE, True, "gptq_light", H=H[(li_, gr_)])
        gptq_s = (time.time() - t0) * env.cfg.num_hidden_layers
        t0 = time.time()
        for li_, kurz_, gr_, mod_ in env.lin[:7]:
            rq.quantisieren(env.orig[(li_, kurz_)], 4, GRUPPE, True, "rtn")
        rtn_s = (time.time() - t0) * env.cfg.num_hidden_layers
        eval_s = n_tok / tps + wort_s
        ng = plan["gewichte"]
        anteil_gptq = 0.6
        summe = ng * (eval_s + rtn_s * (1 - anteil_gptq) + gptq_s * anteil_gptq) + 120.0 * plan["ausreisser"] + 60.0
        res["modelle"][name] = {"offen": plan, "tokens_pro_s": tps, "eval_s": eval_s, "rtn_modell_s": rtn_s, "gptq_modell_s": gptq_s, "summe_h": summe / 3600}
        log("Schätzung", name, res["modelle"][name])
        del env
    res["summe_h"] = sum(v["summe_h"] for v in res["modelle"].values())
    res["hinweis"] = "Grobe Schätzung (+-50 %); GPTQ-Anteil 0,6 der Konfigurationen angenommen; Einbettungs-Quantisierung und Hessian-Durchlauf je Seed nicht einzeln gezählt."
    aus.mkdir(parents=True, exist_ok=True)
    (aus / "schaetzung.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res


# ------------------------------------------------------------------------------------------------------------ Vortest
def vortest() -> bool:
    import shutil
    import subprocess
    import tempfile
    ok = True
    t0 = time.time()

    def pruefe(n, bed, info=""):
        nonlocal ok
        ok &= bool(bed)
        print(f"  [{'OK' if bed else 'FEHLER'}] {n} {info}", flush=True)
    aus = Path(tempfile.mkdtemp(prefix="skala_vortest_", dir=os.environ.get("PRUEFSTAND_TMP")))
    seed = 959
    gg = torch.Generator().manual_seed(seed)
    Wt = torch.randn(48, 192, generator=gg) * 0.05
    Xt = torch.randn(400, 192, generator=gg)
    Ht = Xt.T @ Xt / 400
    q0 = _ORIG_QUANT(Wt, 3, 64, True, "gptq_light", H=Ht)
    c1, S1, _ = _gptq_geraet(Wt, Ht, rq._stufen(3), 64, True, 0.01, "cpu")
    pruefe("GPTQ-Geräteversion gleich Original (Codes und Skalen)", bool((c1.to(torch.int16) == q0.codes).all()) and bool(torch.equal(S1.half(), q0.skalen)))
    gptq_geraet_setzen("cpu")
    q1 = rq.quantisieren(Wt, 3, 64, True, "gptq_light", H=Ht)
    gptq_geraet_setzen(None)
    pruefe("Wrapper liefert dieselbe Quantisierung", bool((q1.codes == q0.codes).all()) and bool(torch.equal(q1.Wq, q0.Wq)))
    modelle = {"T1": dict(d=192, f=256, schichten=2), "T2": dict(d=256, f=384, schichten=3)}
    print("Vortest skala_v2: zwei winzige Zufalls-Llamas (Seed 959)", flush=True)
    for lauf_nr in (1, 2):
        neu = {}
        for nm, kw in modelle.items():
            env = P._winzig_env(**kw)
            ref = float(np.mean(P.nll_chunks(env.model, env.menge()["wiki_test"], 4)))
            neu[nm] = lauf(env, nm, ("ausreisser", "gewichte"), (seed,), aus, klein=True)
            emb_zuruecksetzen(env)
            pruefe(f"{nm}: Gewichte und Einbettung nach Lauf {lauf_nr} zurückgesetzt", abs(float(np.mean(P.nll_chunks(env.model, env.menge()["wiki_test"], 4))) - ref) < 1e-6)
        if lauf_nr == 1:
            pruefe("Lauf 1 hat gerechnet", all(v["gewichte"] > 0 and v["ausreisser"] > 0 for v in neu.values()), str(neu))
        else:
            pruefe("Lauf 2 (Wiederaufnahme) rechnet nichts neu", all(v["gewichte"] == 0 and v["ausreisser"] == 0 for v in neu.values()), str(neu))
    for nm in modelle:
        d = json.loads((aus / nm / "zwischen" / f"skala_s{seed}.json").read_text())["zeilen"]
        pruefe(f"{nm}: Placebo, Positiv-, Bytearme vorhanden", all(k in d for k in ("PLAC_GPTQ|2|64", "RTN|2|64", "RTN+H|2|64", "GPTQ+H|4|64", "GPTQ+H+E8|2|64", "F16|16|64", "F16+E8|16|64")))
        pruefe(f"{nm}: E8 spart Bytes", d["GPTQ+H+E8|2|64"]["mb"] < d["GPTQ+H|2|64"]["mb"] and d["F16+E8|16|64"]["mb"] < d["F16|16|64"]["mb"])
        pruefe(f"{nm}: 2 Bit < 4 Bit Bytes", d["GPTQ+H|2|64"]["mb"] < d["GPTQ+H|4|64"]["mb"])
        pruefe(f"{nm}: F16+E8 verändert Qualität (Einbettung wirklich quantisiert)", d["F16+E8|16|64"]["nll"] != d["F16|16|64"]["nll"])
    auswerter = next((c for c in (Path(__file__).resolve().parent / "auswerten_skala_v2.py", Path(__file__).resolve().parents[1] / "auswerten_skala_v2.py") if c.exists()), None)
    if auswerter is not None:
        r = subprocess.run([sys.executable, str(auswerter), str(aus), "--vortest"], capture_output=True, text=True)
        pruefe("Auswerteskript läuft", r.returncode == 0, r.stderr[-400:] if r.returncode else "")
        pruefe("Auswertung erzeugt Tabellen", (aus / "auswertung" / "tabellen.md").exists())
    else:
        print("  [--] auswerten_skala_v2.py nicht gefunden, Prüfung übersprungen", flush=True)
    print(f"Vortest {'BESTANDEN' if ok else 'FEHLGESCHLAGEN'} in {time.time() - t0:.0f} s (Ausgabe {aus})", flush=True)
    if ok and not os.environ.get("PRUEFSTAND_TMP_BEHALTEN"):
        shutil.rmtree(aus, ignore_errors=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--modelle", nargs="+", default=[], help="Name=Ordner, z. B. 120M=/pfad 1B=/pfad (Reihenfolge = Rechenreihenfolge)")
    ap.add_argument("--daten", default=None)
    ap.add_argument("--aus", default="ergebnisse")
    ap.add_argument("--stufen", default="ausreisser,gewichte")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(P.STANDARD_SEEDS))
    ap.add_argument("--geraet", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--vortest", action="store_true")
    ap.add_argument("--schaetzung", action="store_true")
    ap.add_argument("--klein", action="store_true", help="Rauchtest-Plan, nie für die echte Messung")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, P._stop_handler)
    signal.signal(signal.SIGUSR1, P._stop_handler)
    torch.set_num_threads(a.threads or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or (os.cpu_count() or 4))
    if a.vortest:
        sys.exit(0 if vortest() else 1)
    if any(s not in P.TUNING_SEEDS for s in a.seeds):
        raise SystemExit(f"FEHLER: nur Tuning-Seeds {P.TUNING_SEEDS[0]}-{P.TUNING_SEEDS[-1]} erlaubt: {a.seeds}")
    if not a.modelle or not a.daten:
        raise SystemExit("--modelle und --daten angeben")
    modelle = []
    for m in a.modelle:
        n, _, p = m.partition("=")
        if not p or not (Path(p) / "config.json").exists():
            raise SystemExit(f"FEHLER: Modell {n!r}: {p!r} hat keine config.json (vorbereiten_login.sh ausführen)")
        modelle.append((n, p))
    geraet = ("cuda" if torch.cuda.is_available() else "cpu") if a.geraet == "auto" else a.geraet
    # Auswertemenge: auf der CPU bekommt das große Modell die kleine Menge (sonst viele Stunden je Konfiguration); je Modell in der Kennung festgehalten
    n_eval = {n: ((P.N_VAL, P.N_TEST) if (geraet == "cuda" or n != "1B") else (P.KLEIN_VAL, P.KLEIN_TEST)) for n, _ in modelle}
    aus = Path(a.aus)
    stufen = [s.strip() for s in a.stufen.split(",") if s.strip()]
    if geraet == "cuda":
        gptq_geraet_setzen("cuda")
    log(f"Start skala_v2: Gerät {geraet}, Threads {torch.get_num_threads()}, Modelle {[n for n, _ in modelle]}, Seeds {a.seeds}, Stufen {stufen}, Auswertemenge {n_eval}")
    if a.schaetzung:
        schaetzung(modelle, a.daten, geraet, a.seeds, aus, stufen, n_eval)
        return
    t0 = time.time()
    try:
        for name, pfad in modelle:
            P.MODELL_NAME = HF_NAMEN.get(name, name)
            env = lade_env_n(pfad, a.daten, geraet, *n_eval[name])
            P.meta_schreiben(aus / name, a, env)
            log(f"Modell {name}: {env.params_gesamt / 1e6:.0f} M Parameter, linear {env.params_linear / 1e6:.0f} M; offen:", lauf(env, name, stufen, a.seeds, aus, a.klein, True))
            lauf(env, name, stufen, a.seeds, aus, a.klein)
            del env
            if geraet == "cuda":
                torch.cuda.empty_cache()
    except P.Abbruch:
        log(f"Gestoppt nach {(time.time() - t0) / 60:.1f} min; Zwischenstände in {aus}/<modell>/zwischen. Neustart setzt fort.")
        sys.exit(75)
    (aus / "fertig.json").write_text(json.dumps({"zeit": time.strftime("%F %T"), "modelle": [n for n, _ in modelle], "stufen": stufen, "seeds": a.seeds,
                                                 "dauer_dieses_laufs_min": (time.time() - t0) / 60}), encoding="utf-8")
    log(f"FERTIG in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
