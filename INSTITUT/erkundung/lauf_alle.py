"""Führt alle Erkundungsskripte K*.py / E*.py (auch Z[0-9]_*.py, außer Z1_z2lr) und W[0-9][0-9].py (Welle 3) über die Tuning-Seeds 950-954 parallel aus
(Wiederaufnahme: fertige roh/<KID>_s<seed>.json werden übersprungen; *_schnell.json und *.partial zählen nie als fertig).
Aufruf (Raven, im INSTITUT-Ordner):  OMP_NUM_THREADS=1 python3 erkundung/lauf_alle.py [--seeds 950 951 ...] [--nur K01 K03 W14] [--welle 3]
  --welle 3 : nur die W-Skripte (Welle 3); --nur filtert zusätzlich."""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
HIER = os.path.dirname(os.path.abspath(__file__))
def fertig(pfad):
    """Fertig = endgültige JSON (nicht *_schnell, nicht *.partial) existiert und ist lesbar."""
    if not os.path.exists(pfad) or "_schnell" in os.path.basename(pfad): return False
    try:
        with open(pfad) as f: json.load(f)
        return True
    except Exception: return False
def eine(kid, seed):
    ziel = os.path.join(HIER, "roh", f"{kid}_s{seed}.json")
    if fertig(ziel): return kid, seed, "vorhanden", 0
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(HIER, f"{kid}.py"), "--seed", str(seed)],
                       cwd=os.path.dirname(HIER), capture_output=True, text=True)
    with open(os.path.join(HIER, "roh", f"{kid}_s{seed}.log"), "w") as f: f.write(r.stdout + r.stderr)
    return kid, seed, "ok" if r.returncode == 0 else f"FEHLER {r.returncode}", time.time() - t
if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--seeds", type=int, nargs="*", default=[950, 951, 952, 953, 954])
    a.add_argument("--nur", nargs="*"); a.add_argument("--welle", type=int, choices=[3], help="3 = nur W[0-9][0-9].py (Welle 3)"); a.add_argument("--prozesse", type=int, default=int(os.environ.get("INSTITUT_PROZESSE", "4")))
    o = a.parse_args(); os.makedirs(os.path.join(HIER, "roh"), exist_ok=True)
    muster = ("W[0-9][0-9].py",) if o.welle == 3 else ("[KE][0-9][0-9]*.py", "Z[0-9]_*.py", "W[0-9][0-9].py")
    kids = sorted(os.path.basename(p)[:-3] for pat in muster for p in glob.glob(os.path.join(HIER, pat)) if os.path.basename(p) != "Z1_z2lr.py")
    if o.nur: kids = [k for k in kids if k in o.nur]
    auf = [(k, s) for k in kids for s in o.seeds]
    print(f"{len(auf)} Aufgaben, {o.prozesse} Prozesse", flush=True)
    with ProcessPoolExecutor(o.prozesse) as ex:
        for f in as_completed([ex.submit(eine, k, s) for k, s in auf]):
            k, s, st, dt = f.result(); print(f"{k} s{s}: {st} ({dt/60:.1f} min)", flush=True)
