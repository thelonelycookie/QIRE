"""Gemeinsamer Prüfstand nach BEWERTUNGSPROTOKOLL_V2: Lernratensuche, Val/Test-Trennung, Pflicht-Arme, Budgetkurve,
Statistik und automatisches Urteil grün/gelb/rot/grau.

Vorhandenes wird benutzt, nicht kopiert: labor.statistik (Bootstrap, TOST, Holm, Wilcoxon) und labor.methodik_next
(Gittersuche mit Randprüfung, Kostenzählung `zaehlung`).

Ablauf von `Pruefstand.lauf()`:
  1. Tuning aller Arme je Budgetpunkt NUR auf Val (Tuning-Seeds); Gitter wächst, solange das Beste am Rand liegt.
  2. Danach (Auswahl eingefroren) Messung je Seed; der Test wird je (Arm, Punkt, Seed) genau einmal ausgewertet.
  3. `bewerte()` bildet Vergleiche, Pareto-Front, Teststärke und das Urteil.

Vorzeichen: Differenzen immer "Idee minus Vergleich", positiv = besser (auch wenn kleiner besser ist, z. B. bpc).

Entscheidungsregeln (vorab fest):
  grau  – ein Punkt der Checkliste fehlt (Gründe in der Liste), oder die Daten entscheiden nicht.
  grün  – an mindestens einem Budgetpunkt schlägt die Idee ALLE Vergleichsarme (Holm-p < alpha, Mittel > eps und
          > 2x Placebo-Rauschen, Bootstrap-KI > 0), ohne mehr Bytes oder Operationen zu kosten.
  rot   – an keinem Punkt relevanter Vorteil gegen die stärkste Kontrolle, mindestens einmal klar schlechter, kein
          Punkt der Idee auf der eps-Pareto-Front, genug Seeds, Heimatregime getestet.
  gelb  – an allen Punkten kein relevanter Vorteil gegen die stärkste Kontrolle, aber kein rot.
Die "stärkste Kontrolle" je Punkt wird nach Val gewählt, nie nach Test.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats

from .. import methodik_next as MN
from .. import statistik as S

TUNING_SEEDS = range(950, 990)
MIN_PUNKTE = 5
MIN_SEEDS = 5
ROLLEN = ("idee", "basis", "placebo", "positiv", "positiv_ref", "kontrolle", "klein", "kombi")
VERGLEICHSROLLEN = ("basis", "kontrolle", "klein")
CHECKLISTE = ("mechanismus", "heimatregime", "anwendungsart", "groesse", "saettigung")


class PruefstandFehler(Exception):
    pass


class RandFehler(PruefstandFehler):
    """Lernrate liegt trotz Gittererweiterung am Rand."""


class SeedFehler(PruefstandFehler):
    pass


class TestFehler(PruefstandFehler, AssertionError):
    """Test-Split zum Tuning oder mehr als einmal benutzt."""


@dataclass
class Ergebnis:
    """Rückgabe eines Trainingslaufs: Val-Güte sofort, Test als Funktion, die nur der Prüfstand aufruft."""
    val: float
    test: Callable[[], float]


@dataclass
class Arm:
    """fn(punkt, seed, lr) -> Ergebnis;  kosten(punkt) -> methodik_next.zaehlung(...) mit bytes und ideale_ops.
    gitter=None: Arm ohne Lernrate (z. B. reine Inferenz), lr ist dann None."""
    name: str
    rolle: str
    fn: Callable
    kosten: Callable
    gitter: Optional[Sequence[float]] = (1e-3, 3e-3, 1e-2)

    def __post_init__(self):
        if self.rolle not in ROLLEN:
            raise ValueError(f"unbekannte Rolle {self.rolle!r}, erlaubt: {ROLLEN}")


def placebo_von(arm: Arm, versatz: int = 20, name: str = "placebo") -> Arm:
    """Grundlinie mit anderem Seed (bleibt im Tuning-Bereich 950-989)."""
    def fn(punkt, seed, lr):
        if seed not in TUNING_SEEDS:
            raise SeedFehler("placebo_von gilt nur für Tuning-Seeds; im Messmodus eigenen Placebo-Arm definieren")
        return arm.fn(punkt, TUNING_SEEDS[(seed - TUNING_SEEDS[0] + versatz) % len(TUNING_SEEDS)], lr)
    return Arm(name, "placebo", fn, arm.kosten, arm.gitter)


def pruefe_seeds(seeds: Sequence[int], tuning_seeds: Sequence[int], modus: str = "erkundung", freigabe: str = ""):
    """Erkundung: alle Seeds aus 950-989. Messung: nur mit genannter Freigabe, Mess-Seeds außerhalb 950-989.
    Immer: Tuning- und Mess-Seeds getrennt, keine Doppelten."""
    seeds, tuning_seeds = list(seeds), list(tuning_seeds)
    if not seeds or not tuning_seeds:
        raise SeedFehler("seeds und tuning_seeds dürfen nicht leer sein")
    if len(set(seeds)) != len(seeds) or len(set(tuning_seeds)) != len(tuning_seeds):
        raise SeedFehler("doppelte Seeds")
    if set(seeds) & set(tuning_seeds):
        raise SeedFehler(f"Tuning- und Mess-Seeds überschneiden sich: {sorted(set(seeds) & set(tuning_seeds))}")
    if any(s not in TUNING_SEEDS for s in tuning_seeds):
        raise SeedFehler(f"Tuning nur auf 950-989: {tuning_seeds}")
    if modus == "erkundung":
        if any(s not in TUNING_SEEDS for s in seeds):
            raise SeedFehler(f"Erkundung nur auf Seeds 950-989: {seeds}")
    elif modus == "messung":
        if not freigabe:
            raise SeedFehler("Messmodus braucht eine Freigabe (Text: wer, wann)")
        if any(s in TUNING_SEEDS for s in seeds):
            raise SeedFehler(f"Mess-Seeds dürfen nicht aus 950-989 sein: {seeds}")
    else:
        raise ValueError("modus: 'erkundung' oder 'messung'")


# ----------------------------------------------------------------- Statistik
def _p_groesser(d: np.ndarray, schwelle: float = 0.0) -> float:
    """Einseitiger gepaarter t-Test, H1: Mittel > schwelle."""
    m, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    if se == 0:
        return 0.0 if m > schwelle else 1.0
    return float(stats.t.sf((m - schwelle) / se, len(d) - 1))


def mde(sd: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Kleinster nachweisbarer Effekt (zweiseitiger gepaarter t-Test, t-Näherung) bei Streuung sd der Differenzen."""
    if n < 2:
        return math.inf
    return float((stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)) * sd / math.sqrt(n))


def noetige_seeds(sd: float, effekt: float, alpha: float = 0.05, power: float = 0.8, max_n: int = 1000) -> int:
    for n in range(2, max_n + 1):
        if mde(sd, n, alpha, power) <= effekt:
            return n
    return max_n + 1


def pareto_front(punkte: Sequence[dict], eps: float = 0.0) -> list:
    """punkte: {'bytes', 'ops', 'guete' (höher = besser), 'arm', ...}. Dominiert ist ein Punkt, wenn ein anderer
    höchstens gleich viel kostet (beide Maße) und mindestens guete-eps erreicht (bei eps=0: in einem echt besser)."""
    front = []
    for i, p in enumerate(punkte):
        dominiert = False
        for j, q in enumerate(punkte):
            if i == j or q["bytes"] > p["bytes"] or q["ops"] > p["ops"]:
                continue
            gleich_oder = q["guete"] >= p["guete"] - eps
            echt = eps > 0 or q["guete"] > p["guete"] or q["bytes"] < p["bytes"] or q["ops"] < p["ops"]
            if gleich_oder and echt and not (eps > 0 and q["arm"] == p["arm"]):
                dominiert = True
                break
        if not dominiert:
            front.append(p)
    return front


# ----------------------------------------------------------------- Urteil
def bewerte(rollen: dict, val: dict, test: dict, kosten: dict, checkliste: dict, eps: float,
            hoeher_besser: bool = True, alpha: float = 0.05, kosten_toleranz: float = 0.05,
            vorab_gruende: Sequence[str] = ()) -> dict:
    """Urteil aus fertigen Zahlen (auch für vorhandene Rohdaten nutzbar).
    rollen {arm: rolle};  val/test {arm: {punkt: [je Seed, gleiche Reihenfolge]}};  kosten {arm: {punkt: zaehlung}}."""
    if eps <= 0:
        raise ValueError("eps (Äquivalenzgrenze) muss vorab > 0 festgelegt sein")
    vz = 1.0 if hoeher_besser else -1.0
    gruende = list(vorab_gruende)
    von = {r: [a for a, x in rollen.items() if x == r] for r in ROLLEN}

    for k in CHECKLISTE:
        v = checkliste.get(k)
        if (k == "mechanismus" and not (isinstance(v, str) and v.strip())) or (k != "mechanismus" and v is not True):
            gruende.append(f"Checkliste: '{k}' nicht erfüllt")
    for r in ("idee", "basis", "placebo", "positiv"):
        if len(von[r]) != 1 and not (r == "positiv" and von[r]):
            gruende.append(f"Pflicht-Arm '{r}' fehlt" if not von[r] else f"mehrere Arme mit Rolle '{r}'")
    if not (von["kontrolle"] or von["klein"]):
        gruende.append("Pflicht-Arm 'kontrolle' (beste bekannte Methode) oder 'klein' fehlt")

    punkte = list(dict.fromkeys(p for a in test for p in test[a]))
    for a in rollen:
        if set(test.get(a, {})) != set(punkte):
            raise PruefstandFehler(f"Arm {a!r} hat nicht alle Budgetpunkte")
    if len(punkte) < MIN_PUNKTE:
        gruende.append(f"nur {len(punkte)} Budgetpunkte (mindestens {MIN_PUNKTE})")
    n = min((len(test[a][p]) for a in rollen for p in punkte), default=0)
    if n < MIN_SEEDS:
        gruende.append(f"nur {n} Seeds (mindestens {MIN_SEEDS})")

    bericht = {"urteil": "grau", "gruende": gruende, "punkte": punkte, "n_seeds": n, "vergleiche": [], "front": []}
    if len(von["idee"]) != 1 or n < 2:
        return bericht
    idee = von["idee"][0]

    def diff(a, b, p):
        return vz * (np.asarray(test[a][p], float) - np.asarray(test[b][p], float))

    # Prüfung des Prüfstands: Placebo und Positivkontrolle
    rauschen = {p: 0.0 for p in punkte}
    if von["basis"] and von["placebo"]:
        for p in punkte:
            d = diff(von["placebo"][0], von["basis"][0], p)
            rauschen[p] = abs(float(d.mean()))
            lo, hi = S.bootstrap_ki([d], np.mean)
            if lo > eps or hi < -eps:
                gruende.append(f"Placebo weicht bei Punkt {p} um {d.mean():+.4g} ab (> eps): Prüfstand unzuverlässig")
    ref = von["positiv_ref"] or von["basis"]
    if ref:
        for a in von["positiv"]:
            wirkt = False
            for p in punkte:
                d = diff(a, ref[0], p)
                m = float(d.mean())
                if m > max(eps, 2 * rauschen[p]) and _p_groesser(d) < alpha / len(punkte):
                    wirkt = True
            if not wirkt:
                gruende.append(f"Positivkontrolle {a!r} wirkt nicht: ein echter Effekt wäre unentdeckt geblieben")

    # Vergleiche Idee gegen Kontroll-Leiter, Holm über alle (Arm, Punkt)
    gegner = [a for r in VERGLEICHSROLLEN for a in von[r]]
    ps = {"besser": {}, "schlechter": {}, "gleich": {}, "kein_vorteil": {}}
    roh = {}
    for g in gegner:
        for p in punkte:
            d = diff(idee, g, p)
            k = (g, p)
            roh[k] = d
            ps["besser"][k] = _p_groesser(d)
            ps["schlechter"][k] = _p_groesser(-d)
            ps["gleich"][k] = S.tost_t(d, eps)
            ps["kein_vorteil"][k] = _p_groesser(-d, -eps)        # H1: Mittel < eps
    adj = {name: S.holm_adjustiert(v) for name, v in ps.items()}
    vgl = {}
    for (g, p), d in roh.items():
        m, sd = float(d.mean()), float(d.std(ddof=1))
        lo, hi = S.bootstrap_ki([d], np.mean)
        ci, cg = kosten[idee][p], kosten[g][p]
        teurer = any(ci[f] > cg[f] * (1 + kosten_toleranz) for f in ("bytes", "ideale_ops"))
        e = {"gegen": g, "rolle": rollen[g], "punkt": p, "diff": m, "ki95": (lo, hi), "sd": sd,
             "p_wilcoxon": S.wilcoxon_exakt(d), "mde": mde(sd, len(d), alpha), "noetige_seeds": noetige_seeds(sd, eps, alpha),
             "p_holm": {name: adj[name][(g, p)] for name in adj}, "teurer": teurer,
             "besser": bool(adj["besser"][(g, p)] < alpha and m > eps and m > 2 * rauschen[p] and lo > 0),
             "schlechter": bool(adj["schlechter"][(g, p)] < alpha and m < -eps and hi < 0),
             "gleich": bool(adj["gleich"][(g, p)] < alpha),
             "kein_vorteil": bool(adj["kein_vorteil"][(g, p)] < alpha)}
        vgl[(g, p)] = e
        bericht["vergleiche"].append(e)

    front_arme = [idee] + gegner
    alle = [{"arm": a, "punkt": p, "bytes": kosten[a][p]["bytes"], "ops": kosten[a][p]["ideale_ops"],
             "guete": vz * float(np.mean(test[a][p]))} for a in front_arme for p in punkte]
    bericht["front"] = [(q["arm"], q["punkt"]) for q in pareto_front(alle)]
    idee_auf_eps_front = [q["punkt"] for q in pareto_front(alle, eps) if q["arm"] == idee]

    if gruende or not gegner:
        return bericht

    siege = [p for p in punkte if all(vgl[(g, p)]["besser"] and not vgl[(g, p)]["teurer"] for g in gegner)]
    if siege:
        bericht["urteil"] = "grün"
        gruende.append(f"schlägt alle Vergleichsarme bei Punkt(en) {siege} ohne Mehrkosten")
        return bericht
    staerkste = {p: max(gegner, key=lambda g: vz * float(np.mean(val[g][p]))) for p in punkte}
    haupt = [vgl[(staerkste[p], p)] for p in punkte]
    bericht["staerkste_kontrolle"] = staerkste
    teure_siege = [e["punkt"] for e in haupt if e["besser"] and e["teurer"]]
    if all(e["kein_vorteil"] or e["gleich"] for e in haupt):
        schlechter = [e["punkt"] for e in haupt if e["schlechter"]]
        zu_wenig = max(e["noetige_seeds"] for e in haupt)
        if schlechter and not idee_auf_eps_front and zu_wenig <= n:
            bericht["urteil"] = "rot"
            gruende.append(f"kein relevanter Vorteil an allen Punkten, klar schlechter bei {schlechter}, nirgends auf der Pareto-Front")
        else:
            bericht["urteil"] = "gelb"
            gruende.append("kein relevanter Vorteil gegen die stärkste Kontrolle an allen Punkten")
            if schlechter and idee_auf_eps_front:
                gruende.append(f"kein rot: Idee liegt bei {idee_auf_eps_front} auf der Pareto-Front (dort billiger)")
            if zu_wenig > n:
                gruende.append(f"kein rot möglich: Teststärke verlangt {zu_wenig} Seeds, vorhanden {n}")
    else:
        offen = [e["punkt"] for e in haupt if not (e["kein_vorteil"] or e["gleich"])]
        gruende.append(f"nicht entschieden bei Punkt(en) {offen}; nötige Seeds bis {max(e['noetige_seeds'] for e in haupt)}")
        if teure_siege:
            gruende.append(f"besser nur bei höheren Kosten ({teure_siege}): bei gleichen Bytes/Operationen vergleichen")
    return bericht


# ----------------------------------------------------------------- Lauf
class Pruefstand:
    def __init__(self, arme: Sequence[Arm], punkte: Sequence, seeds: Sequence[int], tuning_seeds: Sequence[int],
                 eps: float, checkliste: dict, hoeher_besser: bool = True, modus: str = "erkundung",
                 freigabe: str = "", faktor: float = 3.0, max_erweiterungen: int = 4, rand_fehler: bool = True,
                 ablage=None):
        pruefe_seeds(seeds, tuning_seeds, modus, freigabe)
        namen = [a.name for a in arme]
        if len(set(namen)) != len(namen):
            raise ValueError("Armnamen doppelt")
        if len(set(punkte)) != len(punkte):
            raise ValueError("Budgetpunkte doppelt")
        for a in arme:
            if a.gitter is not None and len(set(a.gitter)) < 3:
                raise ValueError(f"Arm {a.name!r}: Gitter braucht mindestens 3 Raten")
        self.arme, self.punkte = list(arme), list(punkte)
        self.seeds, self.tuning_seeds = list(seeds), list(tuning_seeds)
        self.eps, self.checkliste, self.hoeher_besser = eps, dict(checkliste), hoeher_besser
        self.faktor, self.max_erweiterungen, self.rand_fehler = faktor, max_erweiterungen, rand_fehler
        self.ablage = None if ablage is None else Path(ablage)
        self._gelaufen = False

    def _zelle(self, arm: Arm, punkt, seed: int, lr, mit_test: bool) -> dict:
        """Ein Lauf, je Seed abgelegt (Wiederaufnahme). Test nur, wenn mit_test (Messphase)."""
        pfad = None
        if self.ablage is not None:
            art = "messung" if mit_test else "tuning"
            pfad = self.ablage / f"{art}_{arm.name}_{punkt}_s{seed}_lr{lr!r}.json"
            if pfad.exists():
                return json.loads(pfad.read_text(encoding="utf-8"))
        erg = arm.fn(punkt, seed, lr)
        if not isinstance(erg, Ergebnis) or not callable(erg.test):
            raise TestFehler(f"Arm {arm.name!r} muss Ergebnis(val, test=<Funktion>) liefern; Test nicht selbst rechnen")
        aus = {"val": float(erg.val)}
        if mit_test:
            aus["test"] = float(erg.test())
        if pfad is not None:
            pfad.parent.mkdir(parents=True, exist_ok=True)
            tmp = pfad.with_name(pfad.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(aus), encoding="utf-8")
            os.replace(tmp, pfad)
        return aus

    def _tune(self, arm: Arm, punkt) -> dict:
        if arm.gitter is None:
            return {"lr": None, "warnung": None}
        vz = 1.0 if self.hoeher_besser else -1.0

        def val(_, lr):
            v = vz * float(np.mean([self._zelle(arm, punkt, s, lr, False)["val"] for s in self.tuning_seeds]))
            return v if math.isfinite(v) else -1e300             # divergierte Raten verlieren
        r = MN.lr_suche_je_zelle([0], val, arm.gitter, self.faktor, self.max_erweiterungen)[0]
        if r["warnung"] and self.rand_fehler:
            raise RandFehler(f"Arm {arm.name!r}, Punkt {punkt}: {r['warnung']}")
        return r

    def lauf(self, **bewertung) -> dict:
        if self._gelaufen:
            raise TestFehler("Test-Split wird nur einmal ausgewertet: lauf() nicht wiederholen, bewerte() nutzen")
        kosten = {a.name: {p: a.kosten(p) for p in self.punkte} for a in self.arme}
        for a, je in kosten.items():
            for p, z in je.items():
                if z.get("bytes") is None or z.get("ideale_ops") is None:
                    raise PruefstandFehler(f"Kosten von {a!r} bei {p}: bytes und ideale_ops sind Pflicht")
        tuning = {a.name: {p: self._tune(a, p) for p in self.punkte} for a in self.arme}
        self._gelaufen = True                                    # ab hier Auswahl eingefroren
        val, test = {}, {}
        for a in self.arme:
            val[a.name], test[a.name] = {}, {}
            for p in self.punkte:
                erg = [self._zelle(a, p, s, tuning[a.name][p]["lr"], True) for s in self.seeds]
                val[a.name][p] = [e["val"] for e in erg]
                test[a.name][p] = [e["test"] for e in erg]
        gruende = []
        warn = [f"{a} @ {p}" for a, je in tuning.items() for p, r in je.items() if r["warnung"]]
        if warn:
            gruende.append(f"Lernrate am Gitterrand: {', '.join(warn)}")
        if len({len(a.gitter) for a in self.arme if a.gitter is not None}) > 1:
            gruende.append("ungleiches Suchbudget: Gitter der Arme sind verschieden lang")
        for a, je in test.items():
            if not all(math.isfinite(v) for w in je.values() for v in w):
                raise PruefstandFehler(f"Arm {a!r}: Testwert nicht endlich")
        rollen = {a.name: a.rolle for a in self.arme}
        b = bewerte(rollen, val, test, kosten, self.checkliste, self.eps, self.hoeher_besser,
                    vorab_gruende=gruende, **bewertung)
        b.update(rollen=rollen, val=val, test=test, kosten=kosten, eps=self.eps, seeds=self.seeds,
                 tuning_seeds=self.tuning_seeds, tuning=tuning)
        return b


def kurzbericht(b: dict) -> str:
    z = [f"Urteil: {b['urteil']}"] + [f"- {g}" for g in b["gruende"]]
    for e in b["vergleiche"]:
        marke = "besser" if e["besser"] else "schlechter" if e["schlechter"] else "gleich" if e["gleich"] else "offen"
        z.append(f"  {e['punkt']} gegen {e['gegen']}: {e['diff']:+.4g} [{e['ki95'][0]:+.4g}, {e['ki95'][1]:+.4g}] "
                 f"{marke}{', teurer' if e['teurer'] else ''} (MDE {e['mde']:.3g})")
    return "\n".join(z)
