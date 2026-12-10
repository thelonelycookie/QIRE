"""Schnelle Walsh-Hadamard-Transformation (FWHT) in drei Varianten.

  fwht_numpy   reine numpy-Fassung (ganzzahlig exakt, beliebige Dtypes)
  fwht_torch   torch-Fassung: batchfähig, Autograd, Normierung 1/√n (Hadamard ist symmetrisch,
               also ist die Rückwärtsableitung wieder dieselbe Transformation)
  fwht_c       C-Kern (c/fwht.c) über ctypes: int16 / int32 / float32, nur Addition/Subtraktion,
               optional mit Vorzeichen-Diagonale fusioniert, optional OpenMP.
               Kompiliert bei Bedarf mit gcc -O3 -march=native; fehlt gcc, fällt alles auf numpy zurück.
               Der C-Code ist portabel (keine x86-Intrinsics); auf ARM vektorisiert gcc/clang per NEON,
               dort wird statt -march=native automatisch -mcpu=native versucht.

Konvention: Transformiert wird die LETZTE Achse (Länge n = Zweierpotenz). Unnormiert gilt H·H = n·I
(Sylvester-Hadamard, Zeilen in natürlicher Ordnung); normiert (1/√n) ist H orthogonal und selbstinvers.

Kosten (METHODIK 2): ideale Operationen = n·log2(n) Additionen/Subtraktionen je Zeile
(`fwht_ops`), dichte Matrix gleicher Größe = 2·n² FLOPs je Zeile (`dicht_flops`).
Quelle: Fino & Algazi 1976 (schnelle Walsh-Hadamard); Anwendung in Fastfood: Le, Sarlós, Smola, ICML 2013.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:                                      # torch ist nur für fwht_torch/benchmark nötig
    torch = None

_HIER = Path(__file__).resolve().parent
_C_QUELLE = _HIER / "c" / "fwht.c"


# ------------------------------------------------------------------ Hilfen / Zählung
def ist_zweierpotenz(n: int) -> bool:
    """True, wenn n = 2^k mit k >= 0."""
    return n >= 1 and (n & (n - 1)) == 0


def fwht_ops(n: int, batch: int = 1) -> int:
    """Ideale Operationen (Additionen/Subtraktionen) der FWHT: batch · n · log2(n)."""
    return int(batch * n * int(math.log2(n)))


def dicht_flops(n: int, batch: int = 1) -> int:
    """FLOPs der dichten Matmul x(batch,n) @ H(n,n): batch · 2 · n²."""
    return int(batch * 2 * n * n)


def hadamard_matrix(n: int, dtype=np.float32) -> np.ndarray:
    """Dichte unnormierte Sylvester-Hadamard-Matrix (n,n) mit Einträgen ±1 (für Tests und Matmul-Vergleich)."""
    if not ist_zweierpotenz(n):
        raise ValueError(f"n={n} ist keine Zweierpotenz")
    H = np.ones((1, 1), dtype=dtype)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def _pruefe(n: int):
    if not ist_zweierpotenz(n):
        raise ValueError(f"Länge {n} ist keine Zweierpotenz")


# ------------------------------------------------------------------ numpy
def fwht_numpy(x, vz=None, normiert: bool = False) -> np.ndarray:
    """FWHT über die letzte Achse mit numpy (Kopie, Eingabe bleibt unverändert).

    vz: optionale Vorzeichen-Diagonale (±1, Länge n), wird VOR der Transformation angewandt.
    normiert: True -> Faktor 1/√n (nur sinnvoll bei Gleitkomma; Ganzzahlen bleiben unnormiert).
    Ganzzahl-Dtypes bleiben exakt (kein Float-Umweg). Kosten: n·log2(n) Add/Sub je Zeile."""
    x = np.array(x, copy=True)
    n = x.shape[-1]
    _pruefe(n)
    if vz is not None:
        x = x * np.asarray(vz).astype(x.dtype)
    lead = x.shape[:-1]
    h = 1
    while h < n:
        y = x.reshape(*lead, n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2)
        x = y.reshape(*lead, n)
        h *= 2
    if normiert:
        if not np.issubdtype(x.dtype, np.floating):
            raise ValueError("normiert=True braucht Gleitkomma")
        x = x * x.dtype.type(1.0 / math.sqrt(n))
    return x


# ------------------------------------------------------------------ torch
def _fwht_torch_roh(x, normiert: bool):
    """Schmetterlinge ohne Autograd-Buchführung; ein Puffer, Ergebnis je Stufe per Slice-Zuweisung."""
    n = x.shape[-1]
    lead = x.shape[:-1]
    y = x.contiguous().clone()
    h = 1
    while h < n:
        v = y.view(*lead, n // (2 * h), 2, h)
        a = v[..., 0, :].clone()
        b = v[..., 1, :]
        v[..., 0, :].add_(b)           # a + b
        b.mul_(-1).add_(a)             # a - b   (b wurde zu -b, dann + a)
        h *= 2
    if normiert:
        y.mul_(1.0 / math.sqrt(n))
    return y


if torch is not None:
    class _FwhtFunktion(torch.autograd.Function):
        """FWHT mit eigener Rückwärtsableitung: H ist symmetrisch, also grad_x = H · grad_y (gleiche Normierung)."""

        @staticmethod
        def forward(ctx, x, normiert):
            ctx.normiert = normiert
            return _fwht_torch_roh(x, normiert)

        @staticmethod
        def backward(ctx, g):
            return _fwht_torch_roh(g, ctx.normiert), None


def fwht_torch(x, vz=None, normiert: bool = True):
    """FWHT über die letzte Achse mit torch (batchfähig, Autograd, Standard-Normierung 1/√n).

    Intern in-place-artig: ein einziger Arbeitspuffer je Aufruf, Schmetterlinge per add_/mul_;
    Autograd über eigene Function (Rückwärts = dieselbe Transformation, kein Zwischenspeicher).
    vz: optionale Diagonale (±1) VOR der Transformation (autograd-fähig, wenn Tensor mit grad).
    Kosten: n·log2(n) Add/Sub je Zeile (+ n Mult. bei Normierung)."""
    if torch is None:
        raise ImportError("torch fehlt")
    _pruefe(x.shape[-1])
    if vz is not None:
        x = x * vz
    return _FwhtFunktion.apply(x, bool(normiert))


# ------------------------------------------------------------------ C-Kern
_LIB = None
_LIB_VERSUCHT = False
_LIB_INFO = {"verfuegbar": False, "openmp": False, "grund": "noch nicht versucht", "pfad": None, "flags": None}


def _bauverzeichnis() -> Path:
    for p in (_HIER / "c" / "_build", Path(tempfile.gettempdir()) / "qire_fwht_build"):
        try:
            p.mkdir(parents=True, exist_ok=True)
            if os.access(p, os.W_OK):
                return p
        except OSError:
            continue
    raise OSError("kein beschreibbares Bauverzeichnis")


def _kompiliere() -> Path | None:
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if cc is None:
        _LIB_INFO["grund"] = "kein C-Compiler (gcc) gefunden"
        return None
    quelle = _C_QUELLE.read_bytes()
    kennung = hashlib.sha1(quelle + platform.machine().encode() + cc.encode()).hexdigest()[:12]
    ziel = _bauverzeichnis() / f"fwht_{kennung}.so"
    if ziel.exists():
        _LIB_INFO["flags"] = "(Zwischenspeicher)"
        return ziel
    arch = ["-mcpu=native"] if platform.machine().lower() in ("aarch64", "arm64") else ["-march=native"]
    versuche = [["-O3", *arch, "-fopenmp"], ["-O3", *arch], ["-O3", "-fopenmp"], ["-O3"]]
    letzter = ""
    for flags in versuche:
        cmd = [cc, *flags, "-std=c99", "-fPIC", "-shared", str(_C_QUELLE), "-o", str(ziel)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as e:
            letzter = str(e)
            continue
        if r.returncode == 0:
            _LIB_INFO["flags"] = " ".join(flags)
            return ziel
        letzter = r.stderr[-300:]
    _LIB_INFO["grund"] = f"Kompilierung fehlgeschlagen: {letzter}"
    return None


def _lade():
    """Lädt (und baut bei Bedarf) die C-Bibliothek; Ergebnis wird gemerkt. None bei Misserfolg."""
    global _LIB, _LIB_VERSUCHT
    if _LIB_VERSUCHT:
        return _LIB
    _LIB_VERSUCHT = True
    if os.environ.get("QIRE_FWHT_OHNE_C"):
        _LIB_INFO["grund"] = "per QIRE_FWHT_OHNE_C abgeschaltet"
        return None
    try:
        pfad = _kompiliere()
        if pfad is None:
            return None
        lib = ctypes.CDLL(str(pfad))
        vp, i64, i32, f32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_float
        lib.fwht_i16.argtypes = [vp, i64, i64, vp, i32]
        lib.fwht_i32.argtypes = [vp, i64, i64, vp, i32]
        lib.fwht_f32.argtypes = [vp, i64, i64, vp, f32, i32]
        for f in (lib.fwht_i16, lib.fwht_i32, lib.fwht_f32):
            f.restype = ctypes.c_int
        lib.fwht_mit_openmp.restype = ctypes.c_int
        _LIB = lib
        _LIB_INFO.update(verfuegbar=True, openmp=bool(lib.fwht_mit_openmp()), grund="ok", pfad=str(pfad))
    except Exception as e:                               # noqa: BLE001 - jeder Ladefehler -> numpy-Fallback
        _LIB_INFO["grund"] = f"Laden fehlgeschlagen: {e}"
        _LIB = None
    return _LIB


def c_info() -> dict:
    """Zustand des C-Kerns: verfuegbar, openmp, grund, pfad, flags (löst ggf. den Bau aus)."""
    _lade()
    return dict(_LIB_INFO)


def c_verfuegbar() -> bool:
    """True, wenn der C-Kern gebaut und geladen werden konnte."""
    return _lade() is not None


_DTYPES = {np.dtype(np.int16): "fwht_i16", np.dtype(np.int32): "fwht_i32", np.dtype(np.float32): "fwht_f32"}


def fwht_c(x, vz=None, normiert: bool = False, threads: int = 1, in_place: bool = False) -> np.ndarray:
    """FWHT über die letzte Achse im C-Kern (int16, int32 oder float32; andere Dtypes -> numpy).

    vz: optionale Vorzeichen-Diagonale (±1, Länge n), im Kern VOR der Transformation fusioniert (nur Negieren).
    normiert: Faktor 1/√n (nur float32). threads: OpenMP-Threads über die Batch-Zeilen (wenn mit OpenMP gebaut).
    in_place: x selbst überschreiben (muss C-zusammenhängendes numpy-Array passenden Dtypes sein), sonst Kopie.
    Ganzzahlen laufen bei |x|·n >= 2^15 (int16) bzw. 2^31 (int32) modulo über – Aufrufer prüft die Grenze.
    Ohne gcc oder bei fremdem Dtype: Fallback fwht_numpy (gleiches Ergebnis). Kosten: n·log2(n) Add/Sub je Zeile."""
    x_in = x
    x = np.asarray(x)
    n = x.shape[-1]
    _pruefe(n)
    lib = _lade()
    name = _DTYPES.get(x.dtype)
    if lib is None or name is None:
        y = fwht_numpy(x, vz=vz, normiert=normiert and np.issubdtype(x.dtype, np.floating))
        if in_place and isinstance(x_in, np.ndarray):
            x_in[...] = y
            return x_in
        return y
    if normiert and x.dtype != np.float32:
        raise ValueError("normiert=True nur für float32")
    if in_place:
        if not (isinstance(x_in, np.ndarray) and x_in.flags.c_contiguous and x_in.flags.writeable):
            raise ValueError("in_place braucht beschreibbares, C-zusammenhängendes numpy-Array")
        y = x_in
    else:
        y = np.ascontiguousarray(x).copy()
    batch = int(np.prod(y.shape[:-1], dtype=np.int64)) if y.ndim > 1 else 1
    vzp = None
    if vz is not None:
        vz = np.ascontiguousarray(np.asarray(vz), dtype=np.int8)
        if vz.shape != (n,):
            raise ValueError(f"vz muss Form ({n},) haben")
        vzp = vz.ctypes.data
    fn = getattr(lib, name)
    if name == "fwht_f32":
        skala = 1.0 / math.sqrt(n) if normiert else 1.0
        rc = fn(y.ctypes.data, batch, n, vzp, skala, int(threads))
    else:
        rc = fn(y.ctypes.data, batch, n, vzp, int(threads))
    if rc != 0:
        raise ValueError("C-Kern: n keine Zweierpotenz")
    return y


# ------------------------------------------------------------------ Mikro-Benchmark
def _zeit(f, wiederholungen: int) -> float:
    """Beste (kleinste) Zeit in Millisekunden aus `wiederholungen` Läufen, nach einem Aufwärmlauf."""
    f()
    t = []
    for _ in range(wiederholungen):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return 1000.0 * min(t)


def benchmark(n: int = 1024, batch: int = 256, threads: int = 1, wiederholungen: int = 5, dicht_max_n: int = 8192) -> dict:
    """Mikro-Benchmark auf Zufallsdaten (V11, I-045-v5-Zeitlücke): FWHT numpy / torch / C gegen dichte Matmul gleicher Größe.

    Rückgabe: dict mit Zeiten in ms (beste von `wiederholungen`): numpy, torch, c_f32, c_i16, c_i32, dicht_matmul
    (float32 x(batch,n) @ H(n,n), Matrix vorab gebaut; None für n > dicht_max_n), Verhältnisse
    (dicht_matmul / c_f32 usw.), Zählungen (ideale_ops = batch·n·log2 n, matmul_flops = batch·2n²), threads, c_info.
    Beim torch/BLAS-Vergleich werden torch.set_num_threads(threads) und der C-Kern-Parameter threads gesetzt;
    numpy ist einkernig. Der C-Wert für int16 nutzt kleine Werte (|x|<=2), damit nichts überläuft."""
    _pruefe(n)
    rng = np.random.default_rng(12345)
    xf = rng.standard_normal((batch, n)).astype(np.float32)
    x16 = rng.integers(-1, 2, size=(batch, n)).astype(np.int16) if n <= 8192 else None
    x32 = rng.integers(-1000, 1000, size=(batch, n)).astype(np.int32)
    res = {"n": n, "batch": batch, "threads": threads, "einheit": "ms", "c_info": c_info()}
    res["numpy"] = _zeit(lambda: fwht_numpy(xf), wiederholungen)
    if torch is not None:
        alt = torch.get_num_threads()
        torch.set_num_threads(threads)
        xt = torch.from_numpy(xf)
        with torch.no_grad():
            res["torch"] = _zeit(lambda: fwht_torch(xt), wiederholungen)
        H = None
        if n <= dicht_max_n:
            Ht = torch.from_numpy(hadamard_matrix(n))
            with torch.no_grad():
                res["dicht_matmul"] = _zeit(lambda: xt @ Ht, wiederholungen)
        else:
            res["dicht_matmul"] = None
        torch.set_num_threads(alt)
    else:
        res["torch"] = None
        if n <= dicht_max_n:
            Hn = hadamard_matrix(n)
            res["dicht_matmul"] = _zeit(lambda: xf @ Hn, wiederholungen)
        else:
            res["dicht_matmul"] = None
    if c_verfuegbar():
        res["c_f32"] = _zeit(lambda: fwht_c(xf, threads=threads), wiederholungen)
        res["c_f32_vz"] = _zeit(lambda: fwht_c(xf, vz=np.ones(n, np.int8), threads=threads), wiederholungen)
        res["c_i32"] = _zeit(lambda: fwht_c(x32, threads=threads), wiederholungen)
        res["c_i16"] = _zeit(lambda: fwht_c(x16, threads=threads), wiederholungen) if x16 is not None else None
    else:
        for k in ("c_f32", "c_f32_vz", "c_i32", "c_i16"):
            res[k] = None
    res["ideale_ops"] = fwht_ops(n, batch)
    res["matmul_flops"] = dicht_flops(n, batch)
    d = res.get("dicht_matmul")
    res["verhaeltnis_dicht_zu_c"] = (d / res["c_f32"]) if d and res.get("c_f32") else None
    res["verhaeltnis_dicht_zu_torch"] = (d / res["torch"]) if d and res.get("torch") else None
    res["verhaeltnis_dicht_zu_numpy"] = (d / res["numpy"]) if d else None
    return res


if __name__ == "__main__":
    import json
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    b = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    t = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    print(json.dumps(benchmark(n, b, t), indent=1, default=str))
