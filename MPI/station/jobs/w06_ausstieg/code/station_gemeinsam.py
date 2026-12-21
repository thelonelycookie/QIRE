# -*- coding: utf-8 -*-
"""Gemeinsames für die Nachtest-Jobs w14_ausduennen, w06_ausstieg, w12_rekurrenz (Audit Welle 3, Protokoll v2): Ablage je Aufgabe (Wiederaufnahme),
Prozesspool mit sauberem Stopp, Lernratensuche mit Randprüfung, Daten, Bootstrap. Erkundung auf Tuning-Seeds, kein Befund."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

TUNING_SEEDS = tuple(range(950, 960))
STANDARD_SEEDS = tuple(range(950, 959))          # 959 = Vortest
EPS_ACC = 0.005                                  # Äquivalenzgrenzen (Audit Welle 3): 0,5 Prozentpunkte bzw. 0,010 bpc
EPS_BPC = 0.010
STOP = False


def log(*a):
    print(time.strftime("[%F %T]"), *a, flush=True)


def _stop(signum, frame):
    global STOP
    STOP = True
    log(f"Signal {signum}: stoppe (fertige Aufgaben bleiben, Neustart setzt fort).")


def signale():
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGUSR1, _stop)


def schreibe(pfad: Path, obj):
    pfad = Path(pfad)
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_name(pfad.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, pfad)


def speichere_modell(pfad: Path, obj):
    pfad = Path(pfad)
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_name(pfad.name + f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, pfad)


def lies(pfad: Path):
    return json.loads(Path(pfad).read_text(encoding="utf-8"))


def _init_arbeiter():
    torch.set_num_threads(1)
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)          # damit pool.terminate() greift


def _rechne(auftrag):
    fn, pfad, spec = auftrag
    t = time.time()
    erg = fn(spec)
    erg["spec"] = spec
    erg["sekunden"] = time.time() - t
    schreibe(pfad, erg)
    return pfad.stem


def lauf(fn, aufgaben, aus: Path, prozesse: int, phase: str, ordner: str = "zwischen") -> int:
    """aufgaben: Liste (schluessel, spec). Ergebnis je Aufgabe in aus/<ordner>/<schluessel>.json; vorhandene werden übersprungen. Gibt die Zahl gerechneter Aufgaben zurück."""
    z = Path(aus) / ordner
    offen = [(fn, z / f"{k}.json", s) for k, s in aufgaben if not (z / f"{k}.json").exists()]
    log(f"Phase {phase}: {len(offen)} von {len(aufgaben)} Aufgaben offen")
    if STOP:
        sys.exit(75)
    if not offen:
        return 0
    t0 = time.time()
    if prozesse <= 1:
        for i, a in enumerate(offen):
            if STOP:
                sys.exit(75)
            _rechne(a)
    else:
        pool = mp.get_context("fork").Pool(prozesse, initializer=_init_arbeiter)
        it = pool.imap_unordered(_rechne, offen, chunksize=1)
        fertig = 0
        while fertig < len(offen):
            try:
                it.next(timeout=5)
                fertig += 1
                if fertig % max(1, len(offen) // 20) == 0:
                    log(f"  {phase}: {fertig}/{len(offen)}")
            except mp.TimeoutError:
                pass
            if STOP:
                pool.terminate()
                pool.join()
                sys.exit(75)
        pool.close()
        pool.join()
    log(f"Phase {phase}: {len(offen)} Aufgaben in {(time.time() - t0) / 60:.1f} min")
    return len(offen)


def suche_parallel(fn, zellen, gitter, aus: Path, prozesse: int, phase: str, max_erweiterung=2, faktor=10 ** 0.5) -> int:
    """Lernratensuche mit je einer Aufgabe pro (Zelle, lr), Randprüfung in Runden. fn(spec mit 'lr') -> {"score": kleiner=besser, ...}. Je Zelle steht danach
    zwischen/<schluessel>.json = Ergebnis der besten lr plus tabelle und am_rand. Einzelläufe in suche/. Gibt die Zahl gerechneter Aufgaben zurück."""
    aus = Path(aus)
    offen = [(k, s) for k, s in zellen if not (aus / "zwischen" / f"{k}.json").exists()]
    lrs = {k: list(gitter) for k, _ in offen}
    n = 0
    for runde in range(2 * max_erweiterung + 1):
        n += lauf(fn, [(f"{k}_lr{lr:.3g}", dict(s, lr=lr)) for k, s in offen for lr in lrs[k]], aus, prozesse, f"{phase} Runde {runde}", "suche")
        neu = False
        for k, _ in offen:
            tab = {lr: lies(aus / "suche" / f"{k}_lr{lr:.3g}.json")["score"] for lr in lrs[k]}
            best = min(tab, key=tab.get)
            if best == min(tab) and sum(x < min(gitter) for x in tab) < max_erweiterung:
                lrs[k].append(min(tab) / faktor)
                neu = True
            elif best == max(tab) and sum(x > max(gitter) for x in tab) < max_erweiterung:
                lrs[k].append(max(tab) * faktor)
                neu = True
        if not neu:
            break
    for k, _ in offen:
        erg = {lr: lies(aus / "suche" / f"{k}_lr{lr:.3g}.json") for lr in lrs[k]}
        best = min(erg, key=lambda x: erg[x]["score"])
        schreibe(aus / "zwischen" / f"{k}.json", dict(erg[best], tabelle={f"{x:.3g}": erg[x]["score"] for x in sorted(erg)}, am_rand=bool(best in (min(erg), max(erg)))))
    return n


def suche_lr(messe, gitter, max_erweiterung=2, faktor=10 ** 0.5):
    """messe(lr) -> (score kleiner=besser, ergebnis). Gleiches Gitter für alle Arme; liegt das Beste am Rand, wird das Gitter dort verlängert (je Seite max. 2x).
    Gibt {lr, tabelle, am_rand, ergebnis} zurück."""
    tab, erg = {}, {}
    for lr in gitter:
        tab[lr], erg[lr] = messe(lr)
    unten = oben = 0
    while True:
        best = min(tab, key=tab.get)
        if best == min(tab) and unten < max_erweiterung:
            neu, unten = min(tab) / faktor, unten + 1
        elif best == max(tab) and oben < max_erweiterung:
            neu, oben = max(tab) * faktor, oben + 1
        else:
            break
        tab[neu], erg[neu] = messe(neu)
    best = min(tab, key=tab.get)
    return {"lr": best, "tabelle": {f"{k:.3g}": v for k, v in sorted(tab.items())}, "am_rand": bool(best in (min(tab), max(tab))), "ergebnis": erg[best]}


# ------------------------------------------------------------------ Daten
_CACHE = {}


def bilder(daten, name: str, klein=False):
    """(xtr, ytr, xva, yva, xte, yte): 55 000 / 5 000 / 10 000 (offizieller Test) wie labor/kompression_bytes."""
    k = ("b", str(daten), name, klein)
    if k not in _CACHE:
        b = np.load(Path(daten) / f"{name}.npz")
        x, y = torch.tensor(b["x"], dtype=torch.float32), torch.tensor(b["y"], dtype=torch.long)
        t = (x[:55000], y[:55000], x[55000:60000], y[55000:60000], x[60000:], y[60000:])
        _CACHE[k] = tuple(v[:n] for v, n in zip(t, (1500, 1500, 300, 300, 500, 500))) if klein else t
    return _CACHE[k]


def text(daten, klein=False):
    """(train, val, test) als uint8-Tensoren: Zeilen '# text =' aus UD_German-GSD (fester Split)."""
    k = ("t", str(daten), klein)
    if k not in _CACHE:
        teile = []
        for t in ("train", "dev", "test"):
            z = [l[9:].rstrip("\n") for l in (Path(daten) / f"de_gsd_{t}.conllu").read_text(encoding="utf-8").splitlines(True) if l.startswith("# text = ")]
            teile.append(torch.from_numpy(np.frombuffer("\n".join(z).encode("utf-8"), np.uint8).copy()))
        tr, va, te = teile
        _CACHE[k] = (tr[:40000], va[:4096], te[:4096]) if klein else (tr, va[:65536], te[:65536])
    return _CACHE[k]


def synthetische_daten(ziel: Path, seed=959):
    """Nur Vortest: kleine lernbare Ersatzdaten im Format der echten."""
    ziel = Path(ziel)
    ziel.mkdir(parents=True, exist_ok=True)
    g = np.random.default_rng(seed)
    proto = g.random((10, 784)).astype(np.float32)
    for nm in ("mnist", "fashion_mnist"):
        y = g.integers(0, 10, 61000)
        x = np.clip(proto[y] * 0.5 + g.random((61000, 784)).astype(np.float32) * 0.5, 0, 1).astype(np.float32)
        np.savez(ziel / f"{nm}.npz", x=x, y=y.astype(np.int64))
    s = ["Der schnelle braune Fuchs springt über den faulen Hund.", "Quanten-inspirierte Verfahren sind klassische Rechnungen.", "Heute scheint die Sonne über dem Harz."]
    for t, n in (("train", 900), ("dev", 100), ("test", 100)):
        (ziel / f"de_gsd_{t}.conllu").write_text("".join(f"# text = {s[int(g.integers(3))]}\n1\tx\n\n" for _ in range(n)), encoding="utf-8")


# ------------------------------------------------------------------ Statistik
def bootstrap_ki(werte, n=10000, alpha=0.05, seed=0):
    """(Mittel, untere, obere) Grenze des Perzentil-Bootstraps."""
    a = np.asarray(werte, dtype=float)
    if len(a) == 0:
        return (math.nan, math.nan, math.nan)
    g = np.random.default_rng(seed)
    m = a[g.integers(0, len(a), (n, len(a)))].mean(1)
    return float(a.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def urteil(diff, placebo_rauschen, eps):
    """diff = je Seed (positiv = Idee besser). Regel vor dem Lauf: grün: KI-Untergrenze > eps und Mittel > 2 x Placebo; rot: KI-Obergrenze < -eps;
    gelb: ganzes KI innerhalb ±eps; sonst unentschieden."""
    m, lo, hi = bootstrap_ki(diff)
    if len(diff) < 3:
        return "grau (zu wenige Seeds)"
    if lo > eps and m > 2 * placebo_rauschen:
        return "grün"
    if hi < -eps:
        return "rot"
    if lo >= -eps and hi <= eps:
        return "gelb"
    return "unentschieden"


def standard_argumente(beschreibung):
    import argparse
    ap = argparse.ArgumentParser(description=beschreibung)
    ap.add_argument("--daten", default=None)
    ap.add_argument("--aus", default="ergebnisse")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(STANDARD_SEEDS))
    ap.add_argument("--stufen", default=None, help="nur diese Teile (kommagetrennt)")
    ap.add_argument("--prozesse", type=int, default=0)
    ap.add_argument("--vortest", action="store_true")
    a = ap.parse_args()
    if not a.vortest:
        if any(s not in TUNING_SEEDS for s in a.seeds):
            raise SystemExit(f"FEHLER: nur Tuning-Seeds {TUNING_SEEDS[0]}-{TUNING_SEEDS[-1]}: {a.seeds}")
        if not a.daten:
            raise SystemExit("--daten angeben")
    a.prozesse = a.prozesse or int(os.environ.get("SLURM_CPUS_PER_TASK", 0)) or (os.cpu_count() or 4)
    return a


def vortest_rahmen(name, lauf_alles, auswerter_name, pruefungen=None):
    """Mini-Plan auf synthetischen Daten, Seed 959: Lauf, Wiederaufnahme (2. Lauf rechnet nichts), Auswertung. Gibt True bei Erfolg."""
    import shutil
    import subprocess
    import tempfile
    t0 = time.time()
    ok = True

    def pruefe(n, bed, info=""):
        nonlocal ok
        ok &= bool(bed)
        print(f"  [{'OK' if bed else 'FEHLER'}] {n} {info}", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix=f"{name}_vortest_", dir=os.environ.get("PRUEFSTAND_TMP")))
    daten, aus = tmp / "daten", tmp / "ergebnisse"
    synthetische_daten(daten)
    n1 = lauf_alles(aus, daten, [959], 2, True, None)
    n2 = lauf_alles(aus, daten, [959], 2, True, None)
    pruefe("Lauf 1 rechnet, Lauf 2 (Wiederaufnahme) nichts", n1 > 0 and n2 == 0, f"({n1}, {n2})")
    if pruefungen:
        pruefungen(aus, pruefe)
    hier = Path(__file__).resolve().parent
    aw = next((c for c in (hier / auswerter_name, hier.parent / auswerter_name) if c.exists()), None)
    if aw is None:
        pruefe("Auswerter vorhanden", False, auswerter_name)
    else:
        r = subprocess.run([sys.executable, str(aw), str(aus)], capture_output=True, text=True)
        pruefe("Auswerteskript läuft", r.returncode == 0, r.stderr[-800:] if r.returncode else "")
        pruefe("Tabellen erzeugt", (aus / "auswertung" / "tabellen.md").exists())
        if r.returncode == 0 and os.environ.get("VORTEST_ZEIGEN"):
            print((aus / "auswertung" / "tabellen.md").read_text()[:3000])
    print(f"Vortest {name} {'BESTANDEN' if ok else 'FEHLGESCHLAGEN'} in {time.time() - t0:.0f} s", flush=True)
    if ok:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("  Ausgabe:", tmp)
    return ok
