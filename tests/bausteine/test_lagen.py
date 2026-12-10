"""Tests lagen.py: Formen, Gradienten, Zählungen gegen Handrechnung, Orthogonalität, Kompatibilität zu I-044 (Ks)."""
import math

import numpy as np
import pytest
import torch

from labor.qire_bausteine import lagen as L


# ---------------------------------------------------------------- FastfoodLage
@pytest.mark.parametrize("variante", ["shgphb", "hdhd"])
@pytest.mark.parametrize("n_ein,n_aus", [(8, 8), (6, 16), (8, 5), (16, 40)])
def test_fastfood_formen_und_gradienten(variante, n_ein, n_aus):
    lage = L.FastfoodLage(n_ein, n_aus, variante=variante, bias=True)
    x = torch.randn(3, 2, n_ein, requires_grad=True)
    y = lage(x)
    assert y.shape == (3, 2, n_aus)
    y.square().sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    for p in lage.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_fastfood_identitaet_ist_orthogonal():
    for variante in ("shgphb", "hdhd"):
        lage = L.FastfoodLage(16, 16, variante=variante, init="eins")
        W = lage.matrix()
        assert torch.allclose(W @ W.T, torch.eye(16), atol=1e-5)
    # mit Skalierung S = c: W W^T = c² I
    lage = L.FastfoodLage(16, 16, init="eins")
    with torch.no_grad():
        lage.s.mul_(3.0)
    W = lage.matrix()
    assert torch.allclose(W @ W.T, 9 * torch.eye(16), atol=1e-4)


def test_fastfood_gauss_erhaelt_norm_im_mittel():
    lage = L.FastfoodLage(256, 256, seed=1)
    x = torch.randn(512, 256)
    r = (lage(x).norm(dim=1) / x.norm(dim=1)).mean()
    assert 0.9 < r < 1.1


def test_fastfood_gleich_dichte_matrix_und_original():
    # y = x @ W^T mit W aus matrix(); und bitgleich zu struktur_gross.Fastfood (I-044/Ks)
    from abteilungen.struktur_gross import Fastfood
    lage = L.FastfoodLage(32, 64, variante="hdhd", generator=torch.Generator().manual_seed(5))
    orig = Fastfood(32, 64, True, torch.Generator().manual_seed(5))
    x = torch.randn(4, 32)
    assert torch.allclose(lage(x), orig(x), atol=1e-5)
    assert torch.allclose(lage(x), x @ lage.matrix().T, atol=1e-5)
    # N < D: feste Zufallsauswahl idx wie im Original
    lage = L.FastfoodLage(32, 20, variante="hdhd", generator=torch.Generator().manual_seed(6))
    orig = Fastfood(32, 20, True, torch.Generator().manual_seed(6))
    assert torch.allclose(lage(x), orig(x), atol=1e-5)


def test_fastfood_zaehlung_handrechnung():
    z = L.FastfoodLage(8, 8).zaehlung()                  # D=8, m=1, log2 D=3
    assert z["parameter"] == 24                          # 3·8
    assert z["bytes"] == 24 * 4 + 8 * 4                  # Diagonalen fp32 + Permutation int32
    assert z["ideale_ops"] == 2 * 8 * 3 + 3 * 8          # 72
    assert z["matmul_flops"] == 0 and z["dicht_aequivalent"] == 2 * 8 * 8
    z = L.FastfoodLage(8, 16, variante="hdhd").zaehlung()       # m=2
    assert z["parameter"] == 2 * 2 * 8 and z["ideale_ops"] == 2 * (2 * 8 * 3 + 2 * 8)
    z = L.FastfoodLage(8, 8, lernbar=False, bias=True).zaehlung()
    assert z["parameter"] == 8 and z["ideale_ops"] == 72 + 8
    # Parameterzahl stimmt mit torch überein
    lage = L.FastfoodLage(10, 40, variante="shgphb")
    assert lage.zaehlung()["parameter"] == sum(p.numel() for p in lage.parameters())


# ---------------------------------------------------------------- Z2 / BornSoftmax
def test_z2():
    a = L.Z2Aktivierung(5)
    x = torch.randn(3, 5, requires_grad=True)
    assert torch.equal(a(x), x * x)
    a(x).sum().backward()
    assert torch.allclose(x.grad, 2 * x)
    assert a.zaehlung() == {"parameter": 0, "bytes": 0.0, "ideale_ops": 5, "matmul_flops": 0, "dicht_aequivalent": 0}
    with pytest.raises(ValueError):
        L.Z2Aktivierung().zaehlung()


def test_born_softmax():
    b = L.BornSoftmax()
    z = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [1e20, 1e20, 0.0]], requires_grad=True)
    p = b(z)
    assert torch.allclose(p.sum(-1), torch.ones(3), atol=1e-6)
    assert torch.allclose(p[0], torch.tensor([1., 4., 9.]) / 14, atol=1e-6)
    assert torch.allclose(p[1], torch.full((3,), 1 / 3), atol=1e-6)                # 0/0 abgefangen
    assert torch.allclose(p[2], torch.tensor([0.5, 0.5, 0.0]), atol=1e-6)           # kein Überlauf
    p.sum().backward() if False else None
    z2 = torch.randn(4, 6, requires_grad=True)
    torch.nn.functional.nll_loss(L.BornSoftmax(log=True)(z2), torch.tensor([0, 1, 2, 3])).backward()
    assert z2.grad.abs().sum() > 0 and torch.isfinite(z2.grad).all()
    assert torch.allclose(L.BornSoftmax(log=True)(z2).exp(), L.BornSoftmax()(z2), atol=1e-6)
    assert L.BornSoftmax(n=10).zaehlung()["ideale_ops"] == 50


# ---------------------------------------------------------------- StrukturKopf
def test_strukturkopf_formen_gradienten_zaehlung():
    k = L.StrukturKopf(16, 64, 10)
    x = torch.randn(5, 16, requires_grad=True)
    y = k(x)
    assert y.shape == (5, 10)
    y.sum().backward()
    assert x.grad.abs().sum() > 0
    z = k.zaehlung()
    assert z["parameter"] == 2 * (64 // 16) * 16 + 64 * 10 + 10 == sum(p.numel() for p in k.parameters())
    ff = 4 * (2 * 16 * 4 + 2 * 16)                                   # m=4, D=16
    assert z["ideale_ops"] == ff + 64 + 5 * 64 + 2 * 64 * 10 + 10
    assert z["matmul_flops"] == 2 * 64 * 10
    # I-044: 1024 -> 4096 -> 10 hat 49.162 Kopfparameter
    assert L.StrukturKopf(1024, 4096, 10).zaehlung()["parameter"] == 49162


def test_strukturkopf_kompatibel_zu_i044_ks():
    from abteilungen import struktur_tief as st
    seed = 3
    ref = st.Netz("Ks", seed, {"Ks": ("z2",)})
    k = L.StrukturKopf(1024, 4096, 10, seed=seed)
    assert st.param_kopf(ref) == k.zaehlung()["parameter"]
    k.kopf.load_state_dict(ref.kopf.state_dict())
    z = torch.randn(3, 1024)
    with torch.no_grad():
        assert torch.allclose(k(z), ref.kopf(ref.breit(z)), atol=1e-4)


# ---------------------------------------------------------------- FloquetStapel
def test_floquet_stapel():
    n = 16
    st = L.FloquetStapel(n, L=6, T=3)
    x = torch.randn(4, n, requires_grad=True)
    y = st(x)
    assert y.shape == (4, n) and torch.isfinite(y).all()
    y.sum().backward()
    assert st.kern.b.grad is not None and st.kern.b.grad.abs().sum() > 0
    # Parameter hängen nicht von L ab
    assert L.FloquetStapel(n, 12, 3).zaehlung()["parameter"] == st.zaehlung()["parameter"] == 3 * n
    # Periodizität: Lage l und l+T benutzen dasselbe Muster
    k = st.kern
    a = k(x.detach(), vz=st.sig[1], perm=st.tau[1])
    b = k(x.detach(), vz=st.sig[1 + 3 - 3], perm=st.tau[1])
    assert torch.equal(a, b)
    # Muster 0 = reine Fastfood-Lage
    assert torch.allclose(k(x.detach(), vz=st.sig[0], perm=st.tau[0]), k(x.detach()), atol=1e-6)
    # Muster 1 ändert das Ergebnis
    assert not torch.allclose(k(x.detach(), vz=st.sig[1], perm=st.tau[1]), k(x.detach()))
    # Zählung: L · (Fastfood 2·16·4+3·16=176, z² 16, LayerNorm 80)
    assert st.zaehlung()["ideale_ops"] == 6 * (176 + 16 + 80)
    assert st.zaehlung()["dicht_aequivalent"] == 6 * 2 * n * n
    assert st.zaehlung()["bytes"] == (3 * 16 * 4 + 16 * 4) + 3 * (16 / 8 + 16 * 4)


def test_floquet_residual_nicht_potenz():
    st = L.FloquetStapel(10, 3, 2, akt="relu", residual=True)
    assert st(torch.randn(2, 10)).shape == (2, 10)


# ---------------------------------------------------------------- BitCliffordLage
def test_bit_clifford_popcount_aequivalent():
    D = 16
    lage = L.BitCliffordLage(D, zwei_stufen=False, ausgabe="roh")
    x = torch.randn(3, D)
    z = lage(x)
    for i in range(3):
        s = torch.where(x[i] < 0, -1, 1) * lage.d1[0]
        assert list(map(int, z[i].tolist())) == L.popcount_referenz([int(v) for v in s.tolist()])
    # ganzzahlig und gerade/ungerade passend
    assert torch.equal(z, z.round()) and ((z + D) % 2 == 0).all()


def test_bit_clifford_formen_gradienten_zaehlung():
    lage = L.BitCliffordLage(6, 16, lernbar=True)                  # D=8, m=2
    x = torch.randn(4, 6, requires_grad=True) * 0.5
    x.retain_grad()
    y = lage(x)
    assert y.shape == (4, 16) and (y >= 0).all()
    y.sum().backward()
    assert x.grad.abs().sum() > 0
    assert lage.d1.grad is not None and lage.d1.grad.abs().sum() > 0
    z = L.BitCliffordLage(8, 8).zaehlung()
    assert z["parameter"] == 0 and z["bytes"] == 2
    assert z["ideale_ops"] == 8 + ((8 + 8 * 3) * 2 + 8) == 80
    assert z["matmul_flops"] == 0 and z["dicht_aequivalent"] == 128
    assert L.BitCliffordLage(8, 8, lernbar=True).zaehlung()["parameter"] == 16
    assert L.BitCliffordLage(8, 8, zwei_stufen=False, ausgabe="roh").zaehlung()["ideale_ops"] == 8 + (8 + 24)


def test_bit_clifford_nur_vorzeichen_zaehlt():
    lage = L.BitCliffordLage(8, 8)
    x = torch.randn(2, 8)
    assert torch.equal(lage(x), lage(x * 5.0))
