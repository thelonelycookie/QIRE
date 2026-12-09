"""Tests fuer INSTITUT/labor/methodik_next.py und die `_v_next`-Entwurfsmodule (nur synthetische Daten, keine Messseeds, kein Lauf)."""
import math

import pytest
import torch

from labor import methodik_next as mn


# ---------------------------------------------------------------- Bausteine
def test_lr_gitter_beide_seiten():
    g = mn.lr_gitter((1e-3, 3e-3, 1e-2), faktor=3, unten=2, oben=1)
    assert len(g) == 6
    assert g[0] == pytest.approx(1e-3 / 9) and g[-1] == pytest.approx(3e-2)
    assert list(g) == sorted(g)


def test_rand_warnung():
    g = (1e-3, 3e-3, 1e-2)
    assert "UNTEREN" in mn.rand_warnung(g, 1e-3)
    assert "OBEREN" in mn.rand_warnung(g, 1e-2)
    assert mn.rand_warnung(g, 3e-3) is None
    assert "nur 2" in mn.rand_warnung((1e-3, 1e-2), 1e-3)


def test_lr_suche_erweitert_nach_oben_und_unten():
    # Optimum bei 0,3: Start-Gitter liegt darunter -> muss nach oben wachsen
    f = lambda z, lr: -abs(math.log10(lr / 0.3))
    r = mn.lr_suche_je_zelle(["a"], f, (1e-3, 3e-3, 1e-2), faktor=3)
    assert r["a"]["lr"] == pytest.approx(0.3 / 1, rel=0.6)
    assert max(r["a"]["gitter"]) > 1e-2
    # Optimum bei 1e-5: Gitter muss nach unten wachsen
    r = mn.lr_suche_je_zelle(["b"], lambda z, lr: -abs(math.log10(lr / 1e-5)), (1e-3, 3e-3, 1e-2), faktor=3)
    assert min(r["b"]["gitter"]) < 1e-3
    assert r["b"]["lr"] < 1e-3


def test_lr_suche_innenwahl_ohne_warnung_und_randwarnung_bei_erschoepfung():
    r = mn.lr_suche_je_zelle([("x", 1)], lambda z, lr: -abs(math.log10(lr / 3e-3)), (1e-3, 3e-3, 1e-2))
    assert r[("x", 1)]["warnung"] is None and r[("x", 1)]["lr"] == pytest.approx(3e-3)
    # monoton steigend -> nie ein Innenoptimum: nach max_erweiterungen bleibt eine Randwarnung
    r = mn.lr_suche_je_zelle(["m"], lambda z, lr: lr, (1.0, 2.0, 3.0), faktor=2, max_erweiterungen=2)
    assert r["m"]["am_rand"] and "OBEREN" in r["m"]["warnung"]


def test_warnungen_aus_tuning_und_urteil():
    t = {"a": {"lr": 1e-2, "gitter": {"0.001": 0.5, "0.003": 0.6, "0.01": 0.7}},
         "b": {"lr": 3e-3, "gitter": {"0.001": 0.5, "0.003": 0.8, "0.01": 0.7}},
         "c": {"lr": 3e-3, "am_rand": True}}
    w = mn.warnungen_aus_tuning(t)
    assert set(w) == {"a", "c"}
    assert mn.urteil_mit_warnung("H1", {}) == "H1"
    assert "VORBEHALT" in mn.urteil_mit_warnung("H1", w)


def test_zeitreihe_pruefen():
    mn.zeitreihe_pruefen((5, 15, 40))
    with pytest.raises(ValueError):
        mn.zeitreihe_pruefen((5, 15))
    with pytest.raises(ValueError):
        mn.zeitreihe_pruefen((5, 5, 5))


def test_zaehlung_pflichtfelder():
    z = mn.zaehlung(10, 40.0, 8.0, 100, 200)
    assert z["bytes"] == 48.0
    assert mn.pruefe_zaehlung(z, zeit_erforderlich=False) == []
    assert mn.pruefe_zaehlung(z) == ["zeit_s"]
    assert "ideale_ops" in mn.pruefe_zaehlung(mn.zaehlung(1, 1.0))


def test_pruefe_familie_und_kontrollen_zuerst():
    mn.pruefe_familie(("a", "b"))
    with pytest.raises(ValueError):
        mn.pruefe_familie(("a", "a"))
    assert mn.kontrollen_zuerst(["A", "B", "L", "Q"], ["L", "Q"]) == ["L", "Q", "A", "B"]
    with pytest.raises(ValueError):
        mn.kontrollen_zuerst(["A"], ["L"])


def test_differenz_vorzeichen():
    d = mn.differenz(0.9, 0.8, "A", "B")
    assert d["text"] == "A − B" and d["wert"] == pytest.approx(0.1)
    d = mn.differenz(2.0, 3.0, "Zeit_A", "Zeit_B", groesser_ist_besser=False)
    assert d["wert"] == pytest.approx(1.0)               # A schneller -> positiv


def test_stoppuhr_positiv():
    assert mn.stoppuhr(lambda: sum(range(100)), mindest=0.001, wdh=2) > 0


# ---------------------------------------------------------------- struktur_gross_v_next
def test_gross_plan_und_zaehlung():
    from abteilungen import struktur_gross_v_next as v
    p = v.plan()
    assert p["zellen"] == len(v.DATENSAETZE) * 3 * len(v.ARME_NEXT) * 3
    assert len(set(v.EPOCHEN_REIHE)) >= 3 and len(v.DATENSAETZE) >= 2
    z = p["zaehlungen"]["cifar10"]["1024"]
    for a in v.ARME_NEXT:
        assert mn.pruefe_zaehlung(z[a], zeit_erforderlich=False) == [], a
    # Kontrolle Akl hat hoechstens die Gesamt-Bytes von E (+ Rundungsspielraum einer Breite)
    assert z["Akl"]["bytes"] <= z["E"]["bytes"] + 4 * (3072 + 11)
    assert z["Akl"]["parameter"] < z["A"]["parameter"] / 100
    zellen = v.zellen()
    assert [a for _, _, a, _ in zellen[:9]] == ["LIN"] * 9              # Kontrollen zuerst


def test_gross_augmentierung_form_und_orthogonale():
    from abteilungen import struktur_gross_v_next as v
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(5, 3 * 32 * 32)
    assert v.augmentiere(x, 3, gen).shape == x.shape
    q = v.ZufallOrth(1024, 1024, 0)
    assert torch.allclose(q.Q.T @ q.Q, torch.eye(1024), atol=1e-3)
    out = v.baue_netz("Q", 1024, 1024, 0)(torch.randn(2, 1024))
    assert out.shape == (2, 10)
    for arm in ("LIN", "Akl", "B", "E", "K"):
        assert v.baue_netz(arm, 1024, 1024, 0)(torch.randn(2, 1024)).shape == (2, 10)


# ---------------------------------------------------------------- struktur_tief_v_next
def test_tief_plan_und_kontrollnetze():
    from abteilungen import struktur_tief_v_next as v
    p = v.plan()
    assert p["zellen"] == len(v.DATENSAETZE) * len(v.EPOCHEN_REIHE) * len(v.ARME_NEXT)
    for a, z in p["zaehlungen"].items():
        assert mn.pruefe_zaehlung(z, zeit_erforderlich=False) == [], a
    assert p["zaehlungen"]["Kdk"]["bytes"] <= p["zaehlungen"]["Ks"]["bytes"] + 4 * (v.FEAT + 11)   # gleiche Rumpf-Bytes, Kopf hoechstens Ks
    x = torch.randn(2, 3072)
    for a in v.ARME_NEXT:
        assert v.baue(a, 0, {"Ks": ("z2",)}).eval()(x).shape == (2, 10), a


# ---------------------------------------------------------------- skalierung_n10_v_next
def test_n10_plan_kontrolle_und_fwht():
    from abteilungen import skalierung_n10_v_next as v
    p = v.plan()
    assert "cifar10_grau" in p["datensaetze"] and len(p["datensaetze"]) >= 3
    assert p["kontrollen_zuerst"] == ["haar_klein_sq", "pix"]
    for res, zz in p["zaehlungen"].items():
        for a, z in zz.items():
            assert mn.pruefe_zaehlung(z, zeit_erforderlich=False) == [], (res, a)
        # kleines dichtes Modell: d/16 Zeilen, Bytes ehrlich ausgewiesen (mehr als Fastfood: 16x pro Zeile)
        d = int(res) ** 2
        assert v.zeilen_klein(d) == d // 16
        assert zz["haar_klein_sq"]["bytes"] == 4.0 * (d // 16) * d > zz["fastfood2"]["bytes"]
    # FWHT in torch == dichte Hadamard-Matrix
    from abteilungen.skalierung_n10 import walsh
    x = torch.randn(3, 64)
    assert torch.allclose(v.fwht_torch(x), x @ walsh(6).T, atol=1e-4)


def test_n10_zeit_next_schnell():
    from abteilungen import skalierung_n10_v_next as v
    z = v.zeit_next(64, batch=4, threads=(1, 2))
    assert z["threads1"]["dicht_s"] > 0 and z["threads2"]["fastfood_s"] > 0


# ---------------------------------------------------------------- pareto_schuss_v_next
def test_pareto_budgets_zellen_und_zaehlung():
    from abteilungen import pareto_schuss_v_next as v
    assert [v.winkel(L) for L in v.LAGEN] == [384, 2048, 4096, 8192]
    assert len(v.LAGEN) >= 3 and len(v.DATENSAETZE) >= 2
    for budget in (384, 2048, 4096, 8192):
        b = v.block_groesse(budget)
        assert b * (b - 1) // 2 <= budget < (b + 1) * b // 2
    zz = v.zellen()
    assert zz[0][1] == "blk"                                   # Kontrolle zuerst
    p = v.plan()
    for k, z in p["zaehlungen"].items():
        assert mn.pruefe_zaehlung(z, zeit_erforderlich=False) == [], k
    assert p["zaehlungen"]["ff3"]["parameter"] == 384 == p["zaehlungen"]["gi3"]["parameter"]


def test_pareto_u_orthogonal_synthetisch():
    from abteilungen import pareto_schuss_v_next as v
    g = torch.Generator().manual_seed(0)
    x = torch.randn(40, v.N, generator=g).abs()
    x = x / x.norm(dim=1, keepdim=True)
    y = torch.randint(0, 10, (40,), generator=g)
    for typ in ("ff", "gi"):
        U, par = v.trainiere_klein_next(typ, x, y, 0.25, 1e-2, 0, lagen=5, schritte=2, mit_param=True)
        assert par == 5 * 128
        assert float((U @ U.T - torch.eye(v.N)).abs().max()) < 1e-3
    U = v.trainiere_block(x, y, 0.25, 1e-2, 0, budget=300, schritte=2)
    assert float((U @ U.T - torch.eye(v.N)).abs().max()) < 1e-3


# ---------------------------------------------------------------- gesamt_kombi_v_next
def test_kombi_auswahlregeln():
    from abteilungen import gesamt_kombi_v_next as v
    r = v.waehle_m({16: 0.80, 32: 0.85, 48: 0.897, 64: 0.90}, 0.90)
    assert r["m"] == 48 and r["warnung"] is None
    r = v.waehle_m({16: 0.90, 32: 0.90}, 0.90)
    assert r["m"] == 16 and "RANDWARNUNG" in r["warnung"]
    r = v.waehle_m({16: 0.5, 32: 0.6}, 0.9)
    assert r["m"] == 32 and "RANDWARNUNG" in r["warnung"]
    assert v.waehle_stufe({2: 0.80, 4: 0.88, 8: 0.90, 12: 0.9005})["k"] == 8
    assert "RANDWARNUNG" in v.waehle_stufe({2: 0.9, 4: 0.9})["warnung"]


def test_kombi_konfig_namen():
    from abteilungen import gesamt_kombi_v_next as v
    from abteilungen import kaskade as K
    c = v.baue_konfig(64, 32, 4, 12)
    assert "kombi_m64" in c["varianten"] and "k4_top64" in c["stufenmodelle"] and c["haupt"] == ("kombi_m64", "kombi_m32")
    assert all(k in K.T_JE_K for k in c["k"])
    assert all(k in K.T_JE_K for k in v.STUFEN_GITTER)
    for name, (modell, _) in c["feste"].items():
        assert modell in c["stufenmodelle"]
    for name, (namen, _) in c["varianten"].items():
        assert all(n in c["stufenmodelle"] for n in namen)
    assert mn.pruefe_zaehlung(v.zaehle(2, 48), zeit_erforderlich=False) == []
