#!/usr/bin/env python3
"""I-050 (vorregistriert, INSTITUT/vorreg_entwurf/I-050.md): Clifford-Orbit-Codebuch gegen E8 bei gleichen Bytes, PTQ eines Byte-LM.
Mess-Seeds 3000-3004, T in {4000, 8000}, Arme A-E bei ~2 und ~3 bpw, Messgroesse Test-bpc. Quantisierer unveraendert aus w6_vortest2.py.

Start:  OMP_NUM_THREADS=4 python3 i050_lauf.py einheit <seed> <T>   (eine Einheit Seed x T; Wiederaufnahme: Checkpoint nach dem Training, jeder Arm einzeln)
        python3 i050_lauf.py auswertung                              (TOST/Holm wie vorregistriert -> ergebnisse/I-050/auswertung.json/.md)
        OMP_NUM_THREADS=4 python3 i050_lauf.py rauchtest              (nur Tuning-Seed 950, T=200, verworfen)

Arme (Index-Bits je Rate in Klammern):
  A  had_orbit8  Hadamard + Orbit-Lloyd 8D (D8^3, |G|=1024)  (2)   | 3 bpw: had_orbit4 (Orbit-4D, Pauli+H^n), weil Orbit-8D bei 2^24 Punkten
                                                                       per Brute-Force nicht in 2 h je Seed kodierbar ist (W6_vortest2.md) -> vermerkt
  B  had_e8      Hadamard + E8-Nachbau (Heuristik-Kodierer)   (2/3)
  C  had_lloyd1d Hadamard + Lloyd-1D, Zeilenskala fp16         (2/3)
  D  lloyd1d     Lloyd-1D, Zeilenskala fp16, ohne Rotation     (2/3)
  E  g16s8_lloyd Gruppe 16 mit 8-Bit-Skalen + Lloyd-1D. Byte-gleich ueber die Stufenzahl: 3 Stufen (5 je Byte, 1,6 Bit) bzw.
                 6 Stufen (3 je Byte, 2,667 Bit), plus 0,5 bpw Skalen. Skala = 8-Bit-Code von log2(RMS) je Gruppe, Bereich je Matrix fp16.
"""
import os, sys, json, time, math
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(INST, "erkundung")); sys.path.insert(0, INST); sys.path.insert(0, HERE)
import numpy as np
import torch
from scipy import stats
import w6_vortest2 as W2
from w6_vortest2 import W6, f16, lins, run_arm, snr_db, decode_bench, e8_table
from Z3_bytegleich import lm_bauen2, lm_trainiere, lm_val
import abteilungen.struktur_sprache as ss
from labor import statistik as S
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

ID = "I-050"
SEEDS = (3000, 3001, 3002, 3003, 3004)
TS = (4000, 8000)
TUNING_SEED = 950
AUS = os.path.join(INST, "ergebnisse", ID)
CKD = os.path.join(INST, "ergebnisse", f"_ckpt_{ID}")
# (Arm, Rate) -> (kind, Index-Bits bzw. Stufenzahl bei E)
ARME = {("A", 2): ("had_orbit8", 2), ("B", 2): ("had_e8", 2), ("C", 2): ("had_lloyd1d", 2), ("D", 2): ("lloyd1d", 2), ("E", 2): ("g16s8_lloyd", 3),
        ("A", 3): ("had_orbit4", 3), ("B", 3): ("had_e8", 3), ("C", 3): ("had_lloyd1d", 3), ("D", 3): ("lloyd1d", 3), ("E", 3): ("g16s8_lloyd", 6)}
GRENZE_H1 = 0.02
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)


def atomar(pfad, obj):
    tmp = pfad + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, pfad)


# ------------------------------------------------------------------ Arm E (neu, nicht im Vortest)
PACK = {3: (5, 8), 6: (3, 8)}           # Stufen -> (Werte je Paket, Bits je Paket)

def q_g16s8(W, L, rng, g=16):
    o, i = W.shape; Wg = W.reshape(-1, g)
    lr = np.log2(np.sqrt((Wg ** 2).mean(1)) + 1e-12)
    lo, hi = float(f16(lr.min())), float(f16(lr.max()))
    code = np.round((lr - lo) / max(hi - lo, 1e-12) * 255)
    sc = (2.0 ** (lo + code / 255 * (hi - lo))).astype(np.float32)[:, None]
    Z = Wg / sc
    z = Z.ravel(); sub = z if len(z) <= 200000 else z[rng.choice(len(z), 200000, replace=False)]
    cb = f16(W6.lloyd1d(sub.astype(np.float64), L, 60)); cb.sort()
    t = (cb[1:] + cb[:-1]) / 2
    Q = cb[np.searchsorted(t, z)].reshape(Z.shape) * sc
    n_pak, b_pak = PACK[L]
    return Q.reshape(o, i), dict(index_bits=int(math.ceil(W.size / n_pak) * b_pak), scale_bits=8 * sc.size + 32, cb_bits=16 * L)


def run_e(L, Ws, rng):
    nW = sum(w.size for w in Ws); acct = dict(index_bits=0, scale_bits=0, cb_bits=0, sign_bits=0); Wq = []
    t = time.time()
    for W in Ws:
        Q, a = q_g16s8(W, L, rng); Wq.append(Q)
        for k in ("index_bits", "scale_bits", "cb_bits"): acct[k] += a[k]
    tot = sum(acct.values())
    return Wq, dict(**acct, total_bits=int(tot), bpw=tot / nW, bpw_index=acct["index_bits"] / nW, bpw_scale=acct["scale_bits"] / nW,
                    bpw_cb=acct["cb_bits"] / nW), dict(fit_s=time.time() - t, enc_s=0.0), {"decoder": "g16s8", "stufen": L}


# ------------------------------------------------------------------ eine Einheit (Seed x T)
def setze(sd, Wq):
    n = lm_bauen2(128, 512); n.load_state_dict(sd); n.eval()
    for (_, m), w in zip(lins(n), Wq): m.weight.data = torch.from_numpy(np.asarray(w, np.float32))
    return n


def einheit(seed, T, schnell=False):
    os.makedirs(AUS, exist_ok=True); os.makedirs(CKD, exist_ok=True)
    tag = f"s{seed}_T{T}" + ("_schnell" if schnell else "")
    pfad = os.path.join(AUS if not schnell else CKD, f"roh_{tag}.json"); ck = os.path.join(CKD, f"{tag}.pt")
    res = json.load(open(pfad)) if os.path.exists(pfad) else dict(id=ID, seed=seed, T=T, arme={}, fertig=False)
    if res.get("fertig"): log(tag, "schon fertig"); return res
    W2.SEED = seed                      # Hadamard-Vorzeichen aus dem Seed (run_arm liest W2.SEED)
    if os.path.exists(ck):
        c = torch.load(ck); log(tag, "Checkpoint geladen")
    else:
        torch.manual_seed(seed); n = lm_bauen2(128, 512)
        r = lm_trainiere(n, seed, T)
        c = {"sd": n.state_dict(), "T": T, "val_bpc": r["bpc"], "sek": r["sekunden"], "instabil": r["instabil"]}
        torch.save(c, ck + ".tmp"); os.replace(ck + ".tmp", ck); log(tag, f"trainiert val {r['bpc']:.4f} ({r['sekunden']:.0f}s)")
    te = ss.daten(False)[2]
    if "fp32_test_bpc" not in res:
        n = lm_bauen2(128, 512); n.load_state_dict(c["sd"]); n.eval()
        Ws = [m.weight.data.numpy().astype(np.float32).copy() for _, m in lins(n)]
        res.update(fp32_val_bpc=float(c["val_bpc"]), fp32_test_bpc=float(ss.bpc_auswerten(n, te)), train_s=c["sek"], instabil=c.get("instabil", False),
                   fp16_test_bpc=float(ss.bpc_auswerten(setze(c["sd"], [f16(w) for w in Ws]), te)), n_gewichte=int(sum(w.size for w in Ws)),
                   test_bytes=int(len(te)))
        atomar(pfad, res); log(tag, f"fp32 test {res['fp32_test_bpc']:.4f}")
    n = lm_bauen2(128, 512); n.load_state_dict(c["sd"]); n.eval()
    orig = [m.weight.data.numpy().astype(np.float32).copy() for _, m in lins(n)]
    ctx = {}
    for (arm, rate), (kind, b) in ARME.items():
        key = f"{arm}{rate}"
        if key in res["arme"]: continue
        rng = np.random.default_rng(seed * 10 + rate)
        if kind == "g16s8_lloyd":
            Wq, acct, tm, info = run_e(b, orig, rng)
        else:
            if kind == "had_e8":
                if b == 2:
                    if "e8tab_val" not in ctx: ctx["e8tab_val"] = e8_table(W6.E8Book(16))
                    ctx["e8tab_cached"] = ctx["e8tab_val"]
                else: ctx["e8tab_cached"] = None
            Wq, acct, tm, info = run_arm(kind, b, orig, None, rng, ctx)
        bpc_t = float(ss.bpc_auswerten(setze(c["sd"], Wq), te))
        dec = decode_bench(kind, b, None, orig[2], info, rng) if info.get("decoder") != "g16s8" else None
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
        res["arme"][key] = dict(arm=arm, rate=rate, kind=kind, index_bits_oder_stufen=b, test_bpc=bpc_t, delta_vs_fp32=bpc_t - res["fp32_test_bpc"],
                                **acct, snr_db_gepoolt=snr_db(np.concatenate([w.ravel() for w in orig]), np.concatenate([w.ravel() for w in Wq])),
                                **tm, decode=dec, info={k: v for k, v in info.items() if k != "tab"})
        atomar(pfad, res)
        log(tag, f"{key} {kind:12s} bpw {acct['bpw']:.3f} test {bpc_t:.4f} snr {res['arme'][key]['snr_db_gepoolt']:.2f} fit {tm['fit_s']:.0f}s enc {tm['enc_s']:.0f}s")
    res["fertig"] = True; res["laufzeit_s"] = time.time() - T0; atomar(pfad, res)
    return res


# ------------------------------------------------------------------ Auswertung (vorregistriert)
def auswertung():
    roh = {}
    for s in SEEDS:
        for T in TS:
            p = os.path.join(AUS, f"roh_s{s}_T{T}.json")
            if os.path.exists(p): roh[(s, T)] = json.load(open(p))
    fertig = [k for k, r in roh.items() if r.get("fertig")]
    out = dict(id=ID, einheiten_fertig=len(fertig), einheiten_gesamt=len(SEEDS) * len(TS), hinweise=[
        "Rate 3 bpw: Arm A = Orbit-4D statt Orbit-8D (2^24 Punkte nicht in 2 h je Seed kodierbar), vorab erlaubt.",
        "E8 ist ein Nachbau mit Heuristik-Kodierer, nicht E8P (QuIP#).",
        "H2 wird bei 2 bpw (wie H1) als Holm-Familie geprueft; 3 bpw beschreibend.",
        "Wirkung klassisch (I-038): quanten-inspiriert."])
    if len(fertig) < len(SEEDS) * len(TS): out["warnung"] = "nicht alle Einheiten fertig"
    def wert(arm, rate): return np.array([roh[k]["arme"][f"{arm}{rate}"]["test_bpc"] for k in sorted(fertig)])
    out["einheiten"] = [f"s{s}_T{T}" for s, T in sorted(fertig)]
    out["mittel"] = {f"{a}{r}": dict(test_bpc=float(wert(a, r).mean()), sd=float(wert(a, r).std(ddof=1)) if len(fertig) > 1 else None,
                                     bpw=float(np.mean([roh[k]["arme"][f"{a}{r}"]["bpw"] for k in fertig])),
                                     snr_db=float(np.mean([roh[k]["arme"][f"{a}{r}"]["snr_db_gepoolt"] for k in fertig])))
                     for a in "ABCDE" for r in (2, 3)}
    # Bytegleichheit (+-5 %) je Rate
    for r in (2, 3):
        b = {a: out["mittel"][f"{a}{r}"]["bpw"] for a in "ABCDE"}; m = np.mean(list(b.values()))
        out[f"bytegleich_{r}"] = dict(bpw=b, max_abweichung=float(max(abs(v - m) / m for v in b.values())))
    # H1: TOST A-B bei 2 bpw
    d = wert("A", 2) - wert("B", 2); lo, hi = S.t_ki(d, 0.90); p_tost = S.tost_t(d, GRENZE_H1)
    p_zwei = float(stats.ttest_1samp(d, 0).pvalue) if len(d) > 1 else 1.0
    if p_tost < 0.05: u = "GLEICHWERTIG (|A-B| < 0,02 bpc)"
    else: u = "nicht gleichwertig nachgewiesen; " + ("A besser (Orbit besser als E8)" if d.mean() < 0 else "A schlechter (Orbit schlechter als E8)")
    out["H1"] = dict(diff_mittel=float(d.mean()), ki90=[float(lo), float(hi)], p_tost=p_tost, p_zweiseitig=p_zwei, n=int(len(d)), urteil=u)
    # H2: A,B besser als C,D,E (gepaart einseitig t, Holm) + Vorzeichentest
    for r in (2, 3):
        p, info = {}, {}
        for x in "AB":
            for y in "CDE":
                dd = wert(x, r) - wert(y, r)
                p[f"{x}<{y}"] = float(stats.ttest_rel(wert(x, r), wert(y, r), alternative="less").pvalue)
                info[f"{x}<{y}"] = dict(diff_mittel=float(dd.mean()), negativ=int((dd < 0).sum()), n=int(len(dd)),
                                       p_vorzeichen=float(stats.binomtest(int((dd < 0).sum()), len(dd), 0.5, alternative="greater").pvalue))
        ph = S.holm_adjustiert(p)
        for k in info: info[k].update(p_t=p[k], p_holm=ph[k], signifikant=bool(ph[k] < 0.05))
        out[f"H2_{r}bpw"] = dict(familie="vorregistriert" if r == 2 else "beschreibend", tests=info,
                                 urteil=("alle 6 Holm-signifikant" if all(v["signifikant"] for v in info.values()) else
                                         f"{sum(v['signifikant'] for v in info.values())}/6 Holm-signifikant"))
    # H3: C-D (Rotation allein)
    for r in (2, 3):
        dd = wert("C", r) - wert("D", r); lo, hi = S.t_ki(dd, 0.90)
        out[f"H3_{r}bpw"] = dict(diff_mittel=float(dd.mean()), ki90=[float(lo), float(hi)], n=int(len(dd)))
    atomar(os.path.join(AUS, "auswertung.json"), out)
    md = [f"# I-050 Auswertung (automatisch, {time.strftime('%d.%m.%Y %H:%M')})", "",
          f"Einheiten fertig: {out['einheiten_fertig']}/{out['einheiten_gesamt']} (Seeds 3000-3004 x T 4000/8000). Test-bpc.", "",
          "| Arm | 2 bpw: Test-bpc ± sd | bpw | SNR dB | 3 bpw: Test-bpc ± sd | bpw | SNR dB |", "|---|---|---|---|---|---|---|"]
    for a in "ABCDE":
        m2, m3 = out["mittel"][f"{a}2"], out["mittel"][f"{a}3"]
        f = lambda m: f"{m['test_bpc']:.4f} ± {m['sd']:.4f}" if m["sd"] is not None else f"{m['test_bpc']:.4f}"
        md.append(f"| {a} | {f(m2)} | {m2['bpw']:.3f} | {m2['snr_db']:.2f} | {f(m3)} | {m3['bpw']:.3f} | {m3['snr_db']:.2f} |")
    h = out["H1"]
    md += ["", f"**H1 (TOST A−B, 2 bpw, Grenze 0,02):** {h['urteil']}; A−B {h['diff_mittel']:+.4f} bpc, 90-%-KI [{h['ki90'][0]:+.4f}; {h['ki90'][1]:+.4f}], p_TOST {h['p_tost']:.3g}, n {h['n']}."]
    for r in (2, 3):
        md.append(f"**H2 {r} bpw ({out[f'H2_{r}bpw']['familie']}):** {out[f'H2_{r}bpw']['urteil']}: " + "; ".join(
            f"{k} {v['diff_mittel']:+.4f} ({v['negativ']}/{v['n']}, p_Holm {v['p_holm']:.3g})" for k, v in out[f"H2_{r}bpw"]["tests"].items()))
        h3 = out[f"H3_{r}bpw"]; md.append(f"**H3 {r} bpw (C−D):** {h3['diff_mittel']:+.4f} bpc, 90-%-KI [{h3['ki90'][0]:+.4f}; {h3['ki90'][1]:+.4f}].")
    md += ["", f"Bytegleichheit: max. Abweichung 2 bpw {out['bytegleich_2']['max_abweichung']*100:.1f} %, 3 bpw {out['bytegleich_3']['max_abweichung']*100:.1f} %.", ""] + [f"- {x}" for x in out["hinweise"]]
    open(os.path.join(AUS, "auswertung.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "einheit":
        s, T = int(sys.argv[2]), int(sys.argv[3]); assert s in SEEDS and T in TS; einheit(s, T)
    elif sys.argv[1] == "rauchtest":
        einheit(TUNING_SEED, 200, schnell=True)
    else:
        auswertung()
