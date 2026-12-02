"""I-052 (abteilungen/quant_drehung.py): schnelle Einzeltests der Bausteine (der volle Vortest läuft in tests/test_vortests.py)."""
import torch

from abteilungen import quant_drehung as q


def test_hadamard_kronecker_orthonormal():
    for n in (64, 12, 192, 768):
        p = q.Plan(n)
        assert p.hat_voll
        I = torch.eye(n)
        Hm = q.mal_h(I, p)
        assert float((Hm @ Hm.T - I).abs().max()) < 1e-5


def test_bytezaehlung_handrechnung():
    # eine Matrix 128 x 128, 2 Bit, g64: Indizes 4096 + 256 Gruppen x 4 B + Vorzeichen 32 B; Rest 1000 Parameter x 2 B
    b = q.bytes_zaehlung([(128, 128)], 128 * 128 + 1000, 128 * 128, "HG", 2)
    assert (b["indizes"], b["skalen_nullpunkte"], b["vorzeichen"], b["rest_fp16"]) == (4096, 1024, 32, 2000)
    assert b["gesamt"] == 4096 + 1024 + 32 + 2000
    assert q.bytes_zaehlung([(128, 128)], 128 * 128 + 1000, 128 * 128, "G", 2)["vorzeichen"] == 0


def test_kollapsregel():
    assert q.kollapsregel(31.0, 10.0)["rate"] == 3
    assert q.kollapsregel(20.0, 10.0)["rate"] == 2
