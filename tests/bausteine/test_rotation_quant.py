"""Tests fuer labor/qire_bausteine/rotation_quant.py (synthetisch, ohne Messseeds)."""
import math

import numpy as np
import pytest
import torch

from labor.qire_bausteine import rotation_quant as rq

torch.set_num_threads(1)


def _ausreisser(o=48, i=256, seed=0, n_aus=3, faktor=40.0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(o, i, generator=g)
    W[:, torch.randperm(i, generator=g)[:n_aus]] *= faktor           # Ausreisserspalten
    return W


@pytest.mark.parametrize("art,n", [("hadamard", 64), ("hadamard", 768), ("hadamard", 48), ("kronecker", 768),
                                   ("kronecker", 100), ("kronecker", 77), ("zufall_orth", 50), ("keine", 20)])
def test_drehung_orthogonal_und_umkehrbar(art, n):
    D = rq.Drehung(n, art, seed=3)
    Q = D.matrix()
    assert torch.allclose(Q @ Q.T, torch.eye(n, dtype=torch.float64), atol=1e-9)
    X = torch.randn(5, n, dtype=torch.float64)
    Y = D.vor(X)
    assert torch.allclose(D.zurueck(Y), X, atol=1e-9)
    assert torch.allclose(Y.norm(dim=-1), X.norm(dim=-1), atol=1e-9)
    # W' x' = W x
    W = torch.randn(7, n, dtype=torch.float64)
    assert torch.allclose(D.vor(W) @ D.vor(X).T, W @ X.T, atol=1e-8)


def test_hadamard_strikt_und_kronecker_fallback():
    assert rq.Drehung(768, "hadamard").hat_voll                    # 768 = 12 * 64, H_12 (Paley, 11 prim)
    with pytest.raises(ValueError):
        rq.Drehung(100, "hadamard")                                # 100 = 4 * 25: kein Paley-Faktor
    d = rq.Drehung(100, "kronecker")
    assert not d.hat_voll and d.k == 25
    A = rq.drehen(np.random.default_rng(0).standard_normal((3, 64)), "hadamard", 1)
    assert isinstance(A, np.ndarray)
    assert np.allclose(rq.drehen(A, "hadamard", 1, zurueck=True), rq.drehen(rq.drehen(A, "hadamard", 1, zurueck=True), "keine"), atol=1e-9)


def test_achse_nullte():
    X = torch.randn(32, 5, dtype=torch.float64)
    Y = rq.drehen(X, "hadamard", 2, achse=0)
    assert torch.allclose(rq.drehen(Y, "hadamard", 2, achse=0, zurueck=True), X, atol=1e-10)


def test_drehung_senkt_quantisierungsfehler_bei_ausreissern():
    W = _ausreisser()
    assert rq.kurtosis(W) > 10
    for art in ("hadamard", "kronecker", "zufall_orth"):
        D = rq.Drehung(W.shape[1], art, seed=1)
        for gruppe in (None, 64):
            roh = rq.fehlermasse(W, rq.quantisieren(W, 4, gruppe).Wq)["rel_fro"]
            Wd = D.vor(W)
            gedreht = rq.fehlermasse(W, D.zurueck(rq.quantisieren(Wd, 4, gruppe).Wq))["rel_fro"]
            assert gedreht < 0.6 * roh, (art, gruppe, gedreht, roh)
    assert rq.kurtosis(D.vor(W)) < 0.2 * rq.kurtosis(W)


def test_zwei_bit_hat_vier_stufen():
    """I-048-Lehre: bei 2 Bit genau 4 Stufen, nicht ternaer."""
    W = torch.randn(32, 256)
    for symm in (True, False):
        q = rq.quantisieren(W, 2, gruppe=None, symmetrisch=symm)
        assert q.stufen == 4
        assert set(q.codes.unique().tolist()) == {0, 1, 2, 3}
        assert all(len(torch.unique(row)) == 4 for row in q.Wq)       # je Zeile 4 verschiedene Werte
    q = rq.quantisieren(W, 2, gruppe=64)
    s = q.skalen.float()
    erw = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    z = q.Wq[:, :64] / s[:, :1]
    assert torch.allclose(torch.unique(z.round(decimals=3)), erw, atol=1e-2)
    assert rq.quantisieren(W, 1, None).stufen == 2 and rq.quantisieren(W, 1.58, None).stufen == 3
    assert len(torch.unique(rq.quantisieren(W, 1.58, None).Wq[0])) == 3
    assert rq.quantisieren(W, 8, 64).stufen == 256


@pytest.mark.parametrize("bits", [1, 1.58, 2, 3, 4, 8])
def test_fehler_faellt_mit_bits_und_codes_im_bereich(bits):
    W = torch.randn(16, 128)
    q = rq.quantisieren(W, bits, 64)
    assert q.codes.min() >= 0 and q.codes.max() <= q.stufen - 1
    assert rq.fehlermasse(W, q.Wq)["rel_fro"] < {1: 0.7, 1.58: 0.6, 2: 0.45, 3: 0.2, 4: 0.12, 8: 0.01}[bits]


def test_fehler_monoton_in_bits():
    W = torch.randn(32, 128)
    f = [rq.fehlermasse(W, rq.quantisieren(W, b, 64).Wq)["rel_fro"] for b in (1, 2, 3, 4, 8)]
    assert all(a > b for a, b in zip(f, f[1:]))


def test_bytezaehlung_exakt():
    o, i = 10, 100
    # 4 Bit, Gruppe 64: Codes 10*100*4/8 = 500; Gruppen je Zeile 2 -> 20 Skalen = 40 B; Nullpunkte 40 B; Vorzeichen 13 B
    b = rq.bytes_matrix(o, i, 4, 64, symmetrisch=False, drehung_vorzeichen=True)
    assert b == dict(codes=500, skalen=40, nullpunkte=40, vorzeichen=13, gesamt=500 + 40 + 40 + 13)
    assert rq.bytes_matrix(o, i, 4, 64, True)["gesamt"] == 540
    # ternaer: 5 Trits je Byte
    assert rq.bytes_matrix(10, 100, 1.58, None)["codes"] == 200
    assert rq.bytes_matrix(3, 7, 3, None)["codes"] == math.ceil(21 * 3 / 8)
    # gleiche Formel wie kompression_bytes.bytes_q_linear (Zeilenskala+Nullpunkt = 4 B/Zeile, Vorzeichen i/8)
    o, i, bits = 512, 512, 3
    ref = o * i * bits / 8 + o * 2 + o * 2 + i / 8
    assert rq.bytes_matrix(o, i, bits, None, False, True)["gesamt"] == ref
    # aus den tatsaechlichen Tensoren
    W = torch.randn(10, 100)
    q = rq.quantisieren(W, 4, 64, symmetrisch=False)
    assert q.skalen.numel() * 2 + q.nullpunkte.numel() * 2 == 80
    assert q.bytes(rq.Drehung(100, "kronecker"))["gesamt"] == 593
    t = rq.bytes_gesamt([(10, 100), (4, 64)], 4, 64, True, True, rest_fp16_params=14)
    assert t["gesamt"] == (500 + 40 + 13) + (128 + 8 + 8) + 28 and t["rest_fp16"] == 28 and t["fp16_linear"] == 2 * (1000 + 256)


def test_rekonstruktion_aus_gespeicherten_groessen():
    W = torch.randn(8, 100)
    for symm in (True, False):
        q = rq.quantisieren(W, 3, 32, symm)
        assert q.skalen.dtype == torch.float16
        assert torch.allclose(q.rekonstruieren(), q.Wq)
        assert q.codes.shape == (8, 100) and q.skalen.shape == (8, 4)        # 100 = 3*32 + 4


def test_gptq_light_besser_im_ausgang():
    g = torch.Generator().manual_seed(0)
    n = 64
    B = torch.randn(n, n, generator=g) / 4 + torch.eye(n)
    X = torch.randn(600, n, generator=g) @ B                      # korrelierte Eingaben
    W = torch.randn(24, n, generator=g)
    H = X.T @ X
    e_rtn = rq.fehlermasse(W, rq.quantisieren(W, 3, 32).Wq, X)["rel_ausgang"]
    e_gptq = rq.fehlermasse(W, rq.quantisieren(W, 3, 32, verfahren="gptq_light", H=H).Wq, X)["rel_ausgang"]
    assert e_gptq < e_rtn
    with pytest.raises(ValueError):
        rq.quantisieren(W, 3, 32, verfahren="gptq_light")


def test_aktivierungen():
    x = torch.randn(6, 64)
    x[:, 5] *= 50                                                 # Ausreisserkanal
    xq, s, c = rq.aktivierungen_quantisieren(x, 8, "token")
    assert c.min() >= 0 and c.max() <= 255 and s.shape == (6, 1)
    assert (xq - x).abs().max() <= float(s.max()) / 2 + 1e-6
    e_roh = rq.fehlermasse(x, rq.aktivierungen_quantisieren(x, 4)[0])["rel_fro"]
    D = rq.Drehung(64, "hadamard", 0)
    xd = D.vor(x)
    e_rot = rq.fehlermasse(xd, rq.aktivierungen_quantisieren(x, 4, drehung=D)[0])["rel_fro"]
    assert e_rot < e_roh
    # 4 Bit hat 16 Stufen
    assert len(torch.unique(rq.aktivierungen_quantisieren(torch.linspace(-1, 1, 1000)[None], 4)[2])) == 16
    xq2, _, _ = rq.aktivierungen_quantisieren(x, 8, "tensor", symmetrisch=False)
    assert (xq2 - x).abs().max() < 0.5


def test_entropie():
    c = torch.randint(0, 4, (200000,))
    assert rq.entropie_bits(c) == pytest.approx(2.0, abs=0.01)
    assert rq.entropie_bits(torch.zeros(100, dtype=torch.long)) == 0.0
    assert rq.entropie_bits(torch.tensor([0, 0, 0, 1])) == pytest.approx(-(0.75 * math.log2(0.75) + 0.25 * math.log2(0.25)))
    # gaussverteilte Gewichte bei 4 Bit: Entropie < 4 Bit -> Entropiekodierung spart
    q = rq.quantisieren(torch.randn(64, 256), 4, 64)
    eb = rq.entropie_bytes(q)
    assert eb["entropie_bit_je_symbol"] < 4 and eb["gesamt_entropie"] < eb["gesamt_fest"]
    assert rq.entropie_bits(c, miller_madow=True) > rq.entropie_bits(c)


def test_fehlermasse():
    W = torch.randn(5, 8)
    f = rq.fehlermasse(W, W)
    assert f["rel_fro"] == 0 and f["sqnr_db"] == float("inf")
    f = rq.fehlermasse(W, 0 * W)
    assert f["rel_fro"] == pytest.approx(1.0) and f["sqnr_db"] == pytest.approx(0.0, abs=1e-9)
