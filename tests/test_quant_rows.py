"""I-048: quant_rows(bits=2) muss 4 echte Stufen erzeugen (2**bits), nicht 3 (ternaer)."""
import torch

from abteilungen import kompression_bytes as kb


def _stufen(q, i):
    return torch.unique(q[i])


def test_zwei_bit_vier_stufen():
    torch.manual_seed(0)
    W = torch.randn(32, 256)
    q = kb.quant_rows(W, 2)
    for i in range(32):
        assert len(_stufen(q, i)) == 4


def test_zwei_bit_stufen_sind_mittelpunktraster():
    torch.manual_seed(1)
    W = torch.randn(8, 512)
    q = kb.quant_rows(W, 2)
    for i in range(8):
        u = _stufen(q, i)
        s = u[-1] / 1.5
        assert torch.allclose(u, torch.tensor([-1.5, -0.5, 0.5, 1.5]) * s, atol=1e-5)


def test_bits_hoechstens_2_hoch_bits_stufen_und_fehler_sinkt():
    torch.manual_seed(2)
    W = torch.randn(16, 512)
    fehler = []
    for b in (2, 3, 4, 8):
        q = kb.quant_rows(W, b)
        assert all(len(_stufen(q, i)) <= 2 ** b for i in range(16))
        fehler.append(float(((q - W) ** 2).mean()))
    assert fehler == sorted(fehler, reverse=True)


def test_vier_stufen_besser_als_ternaer_bei_gleichen_bits():
    torch.manual_seed(3)
    W = torch.randn(16, 512)
    neu = float(((kb.quant_rows(W, 2) - W) ** 2).mean())
    alt = float(((kb.quant_rows(W, 2, alt=True) - W) ** 2).mean())
    assert neu < alt


def test_altverhalten_ternaer_reproduzierbar():
    torch.manual_seed(4)
    W = torch.randn(8, 256)
    q = kb.quant_rows(W, 2, alt=True)
    assert all(len(_stufen(q, i)) <= 3 for i in range(8))


def test_nullzeile_und_form():
    W = torch.zeros(4, 16)
    q = kb.quant_rows(W, 2)
    assert q.shape == W.shape and torch.isfinite(q).all()
