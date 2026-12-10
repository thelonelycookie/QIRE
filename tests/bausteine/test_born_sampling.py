"""Tests fuer labor/qire_bausteine/born_sampling.py (nur synthetische Kleindaten, keine Messseeds)."""
import numpy as np
import pytest
import torch

from labor.qire_bausteine import born_sampling as bs


def _schief(m=12, n=64, p=10, seed=5, expo=6):
    """Schiefe Spaltenlaengen: einige wenige Spalten dominieren."""
    g = np.random.default_rng(seed)
    prof = g.random(n) ** expo * 5 + 0.02                 # gemeinsame Ausreisserkanaele in A (Spalten) und B (Zeilen)
    A = g.standard_normal((m, n)) * prof
    B = g.standard_normal((n, p)) * np.sqrt(prof)[:, None]
    return A.astype(np.float64), B.astype(np.float64)


def test_wahrscheinlichkeiten_summe_eins_und_laengenquadrat():
    A = np.array([[3.0, 0.0, 1.0], [4.0, 0.0, 0.0]])
    p = bs.born_wahrscheinlichkeiten(A, 0)
    assert p.sum() == pytest.approx(1.0)
    assert p == pytest.approx(np.array([25.0, 0.0, 1.0]) / 26.0)
    p1 = bs.born_wahrscheinlichkeiten(A, 1)           # je Zeile
    assert p1 == pytest.approx(np.array([10.0, 16.0]) / 26.0)


@pytest.mark.parametrize("verfahren", ["born", "optimal", "uniform", "born_ohne_zuruecklegen"])
@pytest.mark.parametrize("rotation", [None, "hadamard"])
def test_unverzerrt(verfahren, rotation):
    A, B = _schief()
    C = A @ B
    n_zug = 1500
    S = np.zeros_like(C)
    for s in range(n_zug):
        S += bs.approx_matmul(A, B, 16, verfahren, rotation, seed=s)
    S /= n_zug
    # Standardfehler des Mittels aus der theoretischen Varianz; 6 sigma Toleranz auf die Frobenius-Norm
    sd = np.sqrt(bs.theoretische_varianz(A, B, 16, verfahren, rotation, seed=0) / n_zug)
    assert np.linalg.norm(S - C) < 6 * sd + 1e-9 + (0.0 if verfahren != "born_ohne_zuruecklegen" else 0.0)


def test_topk_ist_verzerrt_aber_deterministisch():
    A, B = _schief()
    C1 = bs.approx_matmul(A, B, 8, "topk", seed=1)
    C2 = bs.approx_matmul(A, B, 8, "topk", seed=2)
    assert np.allclose(C1, C2)
    assert np.linalg.norm(C1 - A @ B) > 1e-6


def test_ohne_zuruecklegen_genau_k_verschiedene():
    A, B = _schief()
    for s in range(20):
        _, info = bs.approx_matmul(A, B, 10, "born_ohne_zuruecklegen", seed=s, mit_info=True)
        assert len(set(info["idx"].tolist())) == 10
    # k = n: exakt
    C = bs.approx_matmul(A, B, A.shape[1], "born_ohne_zuruecklegen", seed=0)
    assert np.allclose(C, A @ B)


def test_fehler_faellt_wie_eins_durch_wurzel_k():
    A, B = _schief(expo=2)                              # mildere Schiefe: sonst Schwanz-Rauschen im RMS
    C = A @ B

    def rms(k):
        return np.sqrt(np.mean([np.linalg.norm(bs.approx_matmul(A, B, k, "born", seed=s) - C) ** 2 for s in range(600)]))
    r4, r16, r64 = rms(4), rms(16), rms(64)
    assert r4 / r16 == pytest.approx(2.0, rel=0.25)
    assert r16 / r64 == pytest.approx(2.0, rel=0.25)
    # Schranke ||A||_F ||B||_F / sqrt(k) gilt (RMS) und Formel passt zur Messung
    assert r16 <= bs.fehlerschranke(A, B, 16)
    assert r16 == pytest.approx(np.sqrt(bs.theoretische_varianz(A, B, 16, "born")), rel=0.15)


def test_born_besser_als_uniform_bei_schiefer_verteilung():
    A, B = _schief()
    C = A @ B

    def rms(v):
        return np.sqrt(np.mean([np.linalg.norm(bs.approx_matmul(A, B, 16, v, seed=s) - C) ** 2 for s in range(300)]))
    assert rms("born") < 0.6 * rms("uniform")
    assert bs.theoretische_varianz(A, B, 16, "born") < bs.theoretische_varianz(A, B, 16, "uniform")
    assert bs.theoretische_varianz(A, B, 16, "optimal") <= bs.theoretische_varianz(A, B, 16, "born") + 1e-9


def test_rotation_flacht_verteilung_ab():
    A, B = _schief(n=100)                              # keine Zweierpotenz: Auffuellung wird getestet
    a = torch.as_tensor(A)
    b = torch.as_tensor(B)
    for rot in ("hadamard", "zufall_orth"):
        a2, b2 = bs.rotieren_paar(a, b, rot, seed=3)
        assert torch.allclose(a2 @ b2, a @ b, atol=1e-9)           # Produkt bleibt exakt
        assert bs.kohaerenz(a2) < 0.4 * bs.kohaerenz(a)
    # Hadamard-Rotation macht Gleichverteilung nahezu so gut wie Born -> Uniform-Varianz sinkt stark
    v_roh = bs.theoretische_varianz(A, B, 16, "uniform")
    v_rot = bs.theoretische_varianz(A, B, 16, "uniform", "hadamard", seed=3)
    assert v_rot < 0.5 * v_roh


def test_gradcheck_exakter_fall():
    torch.manual_seed(0)
    A = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
    B = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
    # k = n ohne Zuruecklegen ist deterministisch = exaktes Produkt -> numerischer Gradient muss passen
    f = lambda a, b: bs.born_matmul(a, b, 6, "born_ohne_zuruecklegen")
    assert torch.autograd.gradcheck(f, (A, B), eps=1e-6, atol=1e-6)
    f2 = lambda a, b: bs.born_matmul(a, b, 8, "born_ohne_zuruecklegen", "hadamard", 1)
    assert torch.autograd.gradcheck(f2, (A, B), eps=1e-6, atol=1e-6)


def test_autograd_rueckwaerts_unverzerrt():
    torch.manual_seed(1)
    A = torch.randn(5, 20, dtype=torch.float64, requires_grad=True)
    B = torch.randn(20, 4, dtype=torch.float64, requires_grad=True)
    G = torch.randn(5, 4, dtype=torch.float64)
    ex_A, ex_B = G @ B.detach().T, A.detach().T @ G
    gA = torch.zeros_like(ex_A)
    gB = torch.zeros_like(ex_B)
    n = 1500
    for s in range(n):
        A.grad = B.grad = None
        (bs.born_matmul(A, B, 8, "born", None, 10 * s, rueckwaerts_k=8) * G).sum().backward()
        gA += A.grad / n
        gB += B.grad / n
    assert (gA - ex_A).norm() < 0.25 * ex_A.norm()
    assert (gB - ex_B).norm() < 0.25 * ex_B.norm()
    # Standard (rueckwaerts_k=None): exakter Gradient
    A.grad = B.grad = None
    (bs.born_matmul(A, B, 8, "born", None, 0) * G).sum().backward()
    assert torch.allclose(A.grad, ex_A) and torch.allclose(B.grad, ex_B)


def test_zaehlung():
    z = bs.zaehle_multiplikationen(32, 1024, 64, 128, rotation="hadamard", verfahren="born")
    assert z["exakt"] == 32 * 1024 * 64 and z["kern"] == 32 * 128 * 64
    assert z["rotation_mult"] == (32 + 64) * 1024 and z["rotation_add"] == (32 + 64) * 1024 * 10
    assert z["gesamt_mult"] == z["kern"] + z["rotation_mult"] + z["normen"]
    _, info = bs.approx_matmul(np.ones((3, 20)), np.ones((20, 2)), 7, "born", mit_info=True)
    assert info["multiplikationen"] == 3 * 7 * 2


def test_gradient_komprimieren_unverzerrt_und_bytes():
    g = np.random.default_rng(0).standard_normal((6, 10)) * np.linspace(0.1, 4, 10)[None, :]
    S = torch.zeros(6, 10, dtype=torch.float64)
    n = 3000
    for s in range(n):
        S += bs.gradienten_komprimieren(torch.as_tensor(g), 24, "hadamard", "born", seed=s).entpacken().double() / n
    gt = torch.as_tensor(g)
    assert (S - gt).norm() < 0.2 * gt.norm()
    kg = bs.gradienten_komprimieren(torch.as_tensor(g, dtype=torch.float32), 24, "hadamard", seed=1)
    assert kg.entpacken().shape == (6, 10) and kg.bytes() < 4 * g.size
    # Rotation None und zufall_orth ebenfalls unverzerrt
    for rot in (None, "zufall_orth"):
        S = torch.zeros(6, 10, dtype=torch.float64)
        for s in range(1500):
            S += bs.gradienten_komprimieren(gt, 24, rot, "born", seed=s).entpacken().double() / 1500
        assert (S - gt).norm() < 0.25 * gt.norm()


def test_beispiel_auswahl_unverzerrt_und_varianz_ordnung():
    g = np.random.default_rng(2)
    N = 60
    normen = g.random(N) ** 4 * 5 + 0.05
    vec = g.standard_normal(N)                       # skalare "Gradienten" g_i = vec_i * normen_i / |vec_i|-frei: nehme Betrag=normen
    gi = normen * np.sign(vec)
    soll = gi.mean()
    for potenz, misch, ohne in [(2, 0.0, False), (1, 0.0, False), (2, 0.3, False), (1, 0.0, True)]:
        est = []
        for s in range(3000):
            idx, w = bs.beispiel_auswahl(normen, 10, potenz, misch, seed=s, ohne_zuruecklegen=ohne)
            est.append((w * gi[idx]).sum())
        est = np.array(est)
        assert abs(est.mean() - soll) < 5 * est.std() / np.sqrt(len(est)) + 1e-12
    v1 = bs.beispiel_varianz(normen, 10, 1.0)
    v2 = bs.beispiel_varianz(normen, 10, 2.0)
    v0 = bs.beispiel_varianz(normen, 10, 0.0)
    assert v1 <= v2 + 1e-12 and v1 <= v0 + 1e-12
