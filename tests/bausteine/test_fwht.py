"""Tests fwht.py: alle Varianten gleiches Ergebnis, H·H = n·I, Ganzzahl exakt, Fallback, Zählung."""
import math

import numpy as np
import pytest
import torch

from labor.qire_bausteine import fwht as F


def _ref(x, vz=None):
    n = x.shape[-1]
    H = F.hadamard_matrix(n, np.float64)
    x = x.astype(np.float64)
    if vz is not None:
        x = x * vz
    return x @ H


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64, 256])
def test_numpy_gegen_dichte_matrix(n):
    x = np.random.default_rng(0).standard_normal((3, n))
    assert np.allclose(F.fwht_numpy(x), _ref(x))


@pytest.mark.parametrize("n", [1, 2, 4, 8, 32, 128, 1024])
def test_alle_varianten_gleich(n):
    rng = np.random.default_rng(n)
    x = rng.standard_normal((5, n)).astype(np.float32)
    vz = rng.integers(0, 2, n).astype(np.int8) * 2 - 1
    soll = _ref(x, vz)
    tol = dict(rtol=1e-4, atol=1e-3 * math.sqrt(n))
    assert np.allclose(F.fwht_numpy(x, vz=vz), soll, **tol)
    assert np.allclose(F.fwht_torch(torch.from_numpy(x), vz=torch.from_numpy(vz).float(), normiert=False).numpy(), soll, **tol)
    assert F.c_verfuegbar()
    assert np.allclose(F.fwht_c(x, vz=vz), soll, **tol)
    # normiert
    assert np.allclose(F.fwht_c(x, vz=vz, normiert=True), soll / math.sqrt(n), **tol)
    assert np.allclose(F.fwht_torch(torch.from_numpy(x), vz=torch.from_numpy(vz).float()).numpy(), soll / math.sqrt(n), **tol)
    assert np.allclose(F.fwht_numpy(x, vz=vz, normiert=True), soll / math.sqrt(n), **tol)


def test_hh_gleich_n_mal_eins():
    n = 64
    I = np.eye(n, dtype=np.float32)
    HH = F.fwht_numpy(F.fwht_numpy(I))
    assert np.array_equal(HH, n * I)
    assert np.array_equal(F.fwht_c(F.fwht_c(I)), n * I)
    t = F.fwht_torch(F.fwht_torch(torch.eye(n), normiert=False), normiert=False)
    assert torch.equal(t, n * torch.eye(n))
    # normiert: selbstinvers
    t = F.fwht_torch(F.fwht_torch(torch.eye(n)))
    assert torch.allclose(t, torch.eye(n), atol=1e-6)


@pytest.mark.parametrize("dtype,n", [(np.int16, 256), (np.int32, 1024)])
def test_ganzzahl_exakt(dtype, n):
    rng = np.random.default_rng(1)
    x = rng.integers(-3, 4, size=(7, n)).astype(dtype)      # |x|·n < 2^15 bzw. 2^31
    vz = (rng.integers(0, 2, n) * 2 - 1).astype(np.int8)
    soll = (x.astype(np.int64) * vz) @ F.hadamard_matrix(n, np.int64)
    y = F.fwht_c(x, vz=vz)
    assert y.dtype == dtype and np.array_equal(y.astype(np.int64), soll)
    assert np.array_equal(F.fwht_numpy(x, vz=vz).astype(np.int64), soll)
    # Hin und zurück: H·H = n·I exakt
    assert np.array_equal(F.fwht_c(F.fwht_c(x)).astype(np.int64), n * x.astype(np.int64))


def test_int16_ueberlauf_ist_modulo():
    x = np.full((1, 4), 20000, dtype=np.int16)
    y = F.fwht_c(x)
    assert y[0, 0] == np.int16(np.int64(80000) % 65536 - 65536 if np.int64(80000) % 65536 >= 32768 else np.int64(80000) % 65536)


def test_in_place_und_threads_und_batchform():
    x = np.random.default_rng(2).standard_normal((2, 3, 32)).astype(np.float32)
    soll = F.fwht_numpy(x)
    y = x.copy()
    r = F.fwht_c(y, in_place=True, threads=2)
    assert r is y and np.allclose(y, soll, atol=1e-4)
    assert np.allclose(F.fwht_c(x, threads=2), soll, atol=1e-4)
    assert np.allclose(F.fwht_c(x[0, 0]), soll[0, 0], atol=1e-4)    # 1-D


def test_fremder_dtype_faellt_auf_numpy():
    x = np.arange(8, dtype=np.float64)
    assert np.allclose(F.fwht_c(x), F.fwht_numpy(x))


def test_keine_zweierpotenz():
    with pytest.raises(ValueError):
        F.fwht_numpy(np.zeros(6))
    with pytest.raises(ValueError):
        F.fwht_c(np.zeros(6, np.float32))
    with pytest.raises(ValueError):
        F.fwht_torch(torch.zeros(6))


def test_torch_autograd_und_batch():
    n = 16
    x = torch.randn(4, 3, n, dtype=torch.float64, requires_grad=True)
    d = (torch.randint(0, 2, (n,)).double() * 2 - 1).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a, b: F.fwht_torch(a, vz=b), (x, d))
    y = F.fwht_torch(x)
    assert y.shape == x.shape
    # Eingabe bleibt unverändert (kein echtes In-place auf dem Aufrufer-Tensor)
    z = torch.randn(2, n)
    z0 = z.clone()
    F.fwht_torch(z)
    assert torch.equal(z, z0)


def test_fallback_ohne_c(monkeypatch):
    monkeypatch.setattr(F, "_LIB", None)
    monkeypatch.setattr(F, "_LIB_VERSUCHT", True)
    x = np.random.default_rng(3).standard_normal((2, 16)).astype(np.float32)
    assert not F.c_verfuegbar()
    assert np.allclose(F.fwht_c(x, normiert=True), F.fwht_numpy(x, normiert=True), atol=1e-5)
    y = x.copy()
    assert F.fwht_c(y, in_place=True) is y


def test_zaehlung():
    assert F.fwht_ops(8) == 24 and F.fwht_ops(1024, 10) == 10 * 1024 * 10
    assert F.dicht_flops(8, 2) == 2 * 2 * 64


def test_benchmark_klein():
    r = F.benchmark(n=64, batch=8, threads=1, wiederholungen=1)
    for k in ("numpy", "torch", "dicht_matmul", "c_f32", "c_i16", "c_i32"):
        assert r[k] is not None and r[k] > 0
    assert r["ideale_ops"] == 8 * 64 * 6 and r["matmul_flops"] == 8 * 2 * 64 * 64
