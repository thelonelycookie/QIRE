"""Tests für labor/qire_bausteine/lm_gestell.py (winzige Modelle, Zufallsgewichte, keine Messläufe)."""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "INSTITUT"))
torch.set_num_threads(1)
from labor.qire_bausteine import lm_gestell as G  # noqa: E402

KL = dict(d=16, lagen=3, koepfe=2, ctx=16, ffn_faktor=2)


def test_spekulativ_exakte_verteilung():
    """Monte-Carlo: Ausgabe von spek_schritt ist p-verteilt, unabhängig von q (Toy-Verteilungen)."""
    gen = torch.Generator().manual_seed(1)
    for _ in range(3):
        p = F.softmax(torch.randn(5, generator=gen) * 2, -1)
        q = F.softmax(torch.randn(5, generator=gen) * 2, -1)
        n = 40000
        xs = torch.multinomial(q, n, replacement=True, generator=gen)
        us = torch.rand(n, generator=gen)
        zaehl = torch.zeros(5)
        ok = 0
        for x, u in zip(xs.tolist(), us.tolist()):
            t, a = G.spek_schritt(p, q, x, u, gen)
            zaehl[t] += 1
            ok += a
        emp = zaehl / n
        assert (emp - p).abs().max() < 0.012            # ~5 sigma
        assert abs(ok / n - G.alpha_aus_verteilungen(p, q)) < 0.012


def test_spekulativ_modelle_laufen_und_kennzahlen():
    gross, klein = G.MiniLM(G.MiniKonfig(**KL, seed=1)), G.MiniLM(G.MiniKonfig(**{**KL, "lagen": 1}, seed=2))
    r = G.spekulativ_erzeuge(klein, gross, torch.randint(0, 256, (1, 4)), 12, gamma=3, seed=0)
    assert len(r["tokens"]) >= 12 and 0 <= r["annahmerate"] <= 1 and 1 <= r["token_je_runde"] <= 4
    assert G.erwartete_beschleunigung(1.0, 4, 0.0) == 5
    assert G.erwartete_beschleunigung(0.0, 4, 0.0) == 1
    # Identisches Modell als Entwurf: Annahmerate 1
    r2 = G.spekulativ_erzeuge(gross, gross, torch.randint(0, 256, (1, 4)), 8, gamma=3, seed=0)
    assert r2["annahmerate"] > 0.999


def test_moe_zaehlung_und_router():
    for router in ("softmax", "born"):
        m = G.MoEFFN(16, 32, n_exp=4, k=2, router=router)
        y = m(torch.randn(3, 5, 16))
        assert y.shape == (3, 5, 16) and int(m.letzte_last.sum()) == 15 * 2
        pe = 16 * 32 + 32 + 32 * 16 + 16
        assert m.param_je_experte() == pe
        assert m.param_gesamt() == 4 * 16 + 4 * pe and m.param_aktiv() == 4 * 16 + 2 * pe
        assert m.bytes_je_token(4) == m.param_aktiv() * 0.5
        p = m.router_p(torch.randn(7, 16))
        assert torch.allclose(p.sum(-1), torch.ones(7), atol=1e-5)
    assert G.token_pro_s_schaetzung(1e9, 4.0) == pytest.approx(4.0)
    # MoE-Modell: aktive Parameter < Gesamt
    mm = G.MiniLM(G.MiniKonfig(**KL, ffn="moe", n_exp=4, top_k=1))
    assert mm(torch.randint(0, 256, (2, 8))).shape == (2, 8, 256)
    assert mm.bytes_je_token(16) < G.MiniLM(G.MiniKonfig(**{**KL, "ffn_faktor": 8})).bytes_je_token(16)


def test_ffn_varianten_und_aktivierung():
    x = torch.randint(0, 256, (2, 8))
    for ffn in ("dicht", "fastfood", "niedrigrang"):
        for akt in ("gelu", "z2"):
            m = G.MiniLM(G.MiniKonfig(**KL, ffn=ffn, akt=akt))
            assert m(x).shape == (2, 8, 256) and torch.isfinite(m(x)).all()
    # Fastfood hat weniger FFN-Parameter und ist orthogonal-ähnlich (Hadamard normiert)
    v = torch.randn(4, 16)
    assert torch.allclose(G.fwht(G.fwht(v)), v, atol=1e-5)
    d = G.MiniLM(G.MiniKonfig(**KL, ffn="dicht")).param_aktiv_lage(0)
    f = G.MiniLM(G.MiniKonfig(**KL, ffn="fastfood")).param_aktiv_lage(0)
    assert f < d


def test_fruehausstieg_spart_lagen():
    m = G.MiniLM(G.MiniKonfig(**KL))
    x = torch.randint(0, 256, (2, 16))
    txt = torch.randint(0, 256, (200,), dtype=torch.uint8)
    # Schwelle 0: alles steigt nach Lage 0 aus; Schwelle > 1: nie (voll)
    r0 = G.fruehausstieg_lage(m, x, 0.0)
    assert (r0["lage"] == 0).all()
    r1 = G.fruehausstieg_lage(m, x, 2.0)
    assert (r1["lage"] == m.c.lagen - 1).all()
    assert torch.allclose(r1["logits"], m(x), atol=1e-5)
    a, b = G.fruehausstieg_bewerte(m, txt, 0.0), G.fruehausstieg_bewerte(m, txt, 2.0)
    assert a["mittlere_lagen"] == 1 and a["gespart"] > 0
    assert b["mittlere_lagen"] == m.c.lagen and b["gespart"] < 0       # ehrlich: Köpfe kosten Zusatz-FLOPs
    # Born-Sicherheit: gültige Wahrscheinlichkeit
    z = torch.randn(4, 256)
    assert (G.sicherheit(z, "born") <= 1).all() and (G.sicherheit(z, "softmax") >= 1 / 256).all()
    assert G.fruehausstieg_lage(m, x, 0.5, "born")["lage"].max() < m.c.lagen


def test_bpc_bekannte_verteilung():
    V = 256
    ziel = torch.randint(0, V, (3, 10))
    gleich = torch.zeros(3, 10, V)
    assert G.bpc_aus_logits(gleich, ziel) == pytest.approx(8.0, abs=1e-5)      # uniform: log2(256)
    lg = torch.full((3, 10, V), -50.0)
    lg.scatter_(-1, ziel[..., None], 0.0)
    assert G.bpc_aus_logits(lg, ziel) < 1e-6
    p = torch.tensor([0.5, 0.25, 0.25] + [1e-12] * 253)                        # Entropie ~1,5 bit bei Ziehung aus p
    gen = torch.Generator().manual_seed(0)
    z = torch.multinomial(p / p.sum(), 100000, replacement=True, generator=gen)
    assert G.bpc_aus_logits(p.log().expand(100000, V), z) == pytest.approx(1.5, abs=0.02)


def test_bpc_modell_und_quantisierung():
    m = G.MiniLM(G.MiniKonfig(**KL))
    txt = torch.randint(0, 256, (400,), dtype=torch.uint8)
    b = G.bpc(m, txt)
    assert 7 < b < 10                                                          # Zufallsgewichte ~ uniform
    q = G.quantisiere_modell(m, G.quant_gleichmaessig(2))
    n = sum(1 for s in m.modules() if isinstance(s, torch.nn.Linear))
    assert n > 0
    w0, w1 = m.lagen[0].qkv.weight, q.lagen[0].qkv.weight
    assert not torch.equal(w0, w1) and len(torch.unique(w1[0])) <= 4
    assert w0.equal(m.lagen[0].qkv.weight)                                     # Original unverändert
    ident = G.quantisiere_modell(m, lambda W: W)
    x = torch.randint(0, 256, (1, 8))
    assert torch.allclose(ident(x), m(x), atol=1e-6)
    assert G.token_pro_s_messung(m, n_token=3, ctx=8, wiederholungen=1) > 0


def test_kurz_trainieren_senkt_verlust():
    m = G.MiniLM(G.MiniKonfig(**KL))
    txt = torch.tensor(list(b"abcabcabc" * 40), dtype=torch.uint8)
    b0 = G.bpc(m, txt)
    G.kurz_trainieren(m, txt, schritte=15)
    assert G.bpc(m, txt) < b0
