"""Tests für labor/qire_bausteine/pruefstand.py (rein synthetisch, keine Messläufe)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "INSTITUT"))
from labor import methodik_next as MN  # noqa: E402
from labor.qire_bausteine import pruefstand as P  # noqa: E402

PUNKTE = [1, 2, 4, 8, 16]
CHECK = dict(mechanismus="Vorhersage X", heimatregime=True, anwendungsart=True, groesse=True, saettigung=True)


def kosten(faktor=1.0):
    return lambda p: MN.zaehlung(100 * p, 100 * p * faktor, ideale_ops=200 * p * faktor)


def arm(name, rolle, bonus=0.0, faktor=1.0, opt=3e-3, sd=0.001, gitter=(1e-3, 3e-3, 1e-2), protokoll=None):
    """Güte = 0,5 + 0,02·log2 p + bonus − Abstand zur besten Rate + Seed-Rauschen."""
    def fn(p, seed, lr):
        rauschen = np.random.default_rng([seed, p, sum(map(ord, name))]).normal(0, sd)
        guete = 0.5 + 0.02 * math.log2(p) + bonus - 0.01 * math.log10(lr / opt) ** 2 + rauschen
        if protokoll is not None:
            protokoll.append(("train", name, p, seed, lr))

        def test():
            if protokoll is not None:
                protokoll.append(("test", name, p, seed, lr))
            return guete
        return P.Ergebnis(guete, test)
    return P.Arm(name, rolle, fn, kosten(faktor), gitter)


def stand(bonus_idee, positiv=0.1, check=CHECK, seeds=range(950, 958), idee_faktor=1.0, extra=(), **kw):
    basis = arm("basis", "basis")
    arme = [arm("idee", "idee", bonus_idee, idee_faktor), basis, P.placebo_von(basis),
            arm("pos", "positiv", positiv), arm("topk", "kontrolle"), *extra]
    return P.Pruefstand(arme, PUNKTE, list(seeds), [980, 981], eps=0.005, checkliste=check, **kw)


@pytest.mark.parametrize("bonus, urteil", [(0.05, "grün"), (0.0, "gelb"), (-0.05, "rot")])
def test_urteile(bonus, urteil):
    b = stand(bonus).lauf()
    assert b["urteil"] == urteil, P.kurzbericht(b)


def test_positivkontrolle_ohne_wirkung_ist_grau():
    b = stand(0.05, positiv=0.0).lauf()
    assert b["urteil"] == "grau" and any("Positivkontrolle" in g for g in b["gruende"])


@pytest.mark.parametrize("weg", ["placebo", "pos", "topk"])
def test_pflichtarm_fehlt_ist_grau(weg):
    s = stand(0.05)
    s.arme = [a for a in s.arme if a.name != weg]
    assert s.lauf()["urteil"] == "grau"


def test_checkliste_punkte_und_seeds():
    assert stand(0.05, check=dict(CHECK, heimatregime=False)).lauf()["urteil"] == "grau"
    s = stand(0.05)
    s.punkte = PUNKTE[:4]
    assert s.lauf()["urteil"] == "grau"
    assert stand(0.05, seeds=range(950, 953)).lauf()["urteil"] == "grau"


def test_teurer_ist_nicht_gruen_und_billiger_nicht_rot():
    assert stand(0.05, idee_faktor=2.0).lauf()["urteil"] == "grau"
    b = stand(-0.05, idee_faktor=0.1).lauf()
    assert b["urteil"] == "gelb" and any("Pareto" in g for g in b["gruende"])


def test_gitter_wird_erweitert():
    b = stand(0.0, extra=[arm("klein", "klein", opt=0.09)]).lauf()
    r = b["tuning"]["klein"][1]
    assert r["lr"] > 1e-2 and not r["am_rand"] and len(r["gitter"]) > 3


def test_rand_ist_fehler_oder_grau():
    extra = [arm("klein", "klein", opt=1e3)]
    with pytest.raises(P.RandFehler):
        stand(0.05, extra=extra, max_erweiterungen=1).lauf()
    b = stand(0.05, extra=extra, max_erweiterungen=1, rand_fehler=False).lauf()
    assert b["urteil"] == "grau" and any("Gitterrand" in g for g in b["gruende"])


def test_test_erst_am_ende_und_nur_einmal():
    log = []
    s = stand(0.0, extra=[arm("klein", "klein", protokoll=log)])
    s.lauf()
    tests = [e for e in log if e[0] == "test"]
    assert len(tests) == len({e[1:4] for e in tests}) == len(PUNKTE) * 8
    assert not {e[3] for e in tests} & {980, 981}
    erster = log.index(tests[0])
    assert not [e for e in log[erster:] if e[0] == "train" and e[3] in (980, 981)]
    with pytest.raises(P.TestFehler):
        s.lauf()


def test_test_als_zahl_abgelehnt():
    a = P.Arm("x", "klein", lambda p, s, lr: P.Ergebnis(0.5, 0.5), kosten())
    with pytest.raises(AssertionError):
        stand(0.0, extra=[a]).lauf()


def test_wiederaufnahme(tmp_path):
    log = []

    def neu():
        return stand(0.05, ablage=tmp_path, extra=[arm("klein", "klein", protokoll=log)])
    b1 = neu().lauf()
    assert log
    log.clear()
    b2 = neu().lauf()
    assert b2["test"] == b1["test"] and not log          # nichts neu trainiert, Test nicht neu ausgewertet


@pytest.mark.parametrize("seeds, tuning, modus, frei", [
    ([1, 2], [980], "erkundung", ""), ([950], [1], "erkundung", ""), ([950, 980], [980], "erkundung", ""),
    ([1, 2], [980], "messung", ""), ([950], [980], "messung", "ja")])
def test_seed_waechter(seeds, tuning, modus, frei):
    with pytest.raises(P.SeedFehler):
        P.pruefe_seeds(seeds, tuning, modus, frei)


def test_messmodus_mit_freigabe():
    P.pruefe_seeds([1, 2], [980], "messung", "Malte, Datum")


def test_statistik_und_pareto():
    assert P.mde(0.01, 5) > P.mde(0.01, 20)
    n = P.noetige_seeds(0.01, 0.005)
    assert P.mde(0.01, n) <= 0.005 < P.mde(0.01, n - 1)
    q = [dict(arm="a", bytes=1, ops=1, guete=0.5), dict(arm="b", bytes=2, ops=2, guete=0.4),
         dict(arm="b", bytes=2, ops=2, guete=0.6)]
    assert P.pareto_front(q) == [q[0], q[2]]
