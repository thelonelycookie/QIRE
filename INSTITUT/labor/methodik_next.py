"""Gemeinsame Bausteine fuer die verbesserten Laufmodule (Suffix `_v_next`), nach INSTITUT/METHODIK.md (09.12.2026).

Nichts hier rechnet einen Lauf. Es sind kleine, getestete Funktionen:

  1. Standardprofil     lr_gitter, lr_suche_je_zelle (Gitter nach BEIDEN Seiten, eine Suche je Zelle), rand_warnung,
                        zeitreihe_pruefen (mindestens 3 Punkte in T bzw. Epochen)
  2. Zaehlungen         zaehlung / pruefe_zaehlung (Parameter, Bytes mit Skalen, ideale Ops, Matmul-FLOPs, Zeit)
  3. Zweiter Datensatz  pruefe_familie
  4. Kontrollen         kontrollen_zuerst (staerkste Kontrolle zuerst)
  5. Vorzeichen         differenz (immer A - B, positiv = besser)
  6. Zeit               stoppuhr (Minimum ueber Wiederholungen, Thread-Zahl waehlbar)
Begründung zur Ratensuche: eine Suche je Zelle über methodik_next.lr_suche_je_zelle (Gitter nach beiden Seiten, Randwarnung); der Tuning-Seed wird vom Aufrufer vergeben und liegt nie bei den Mess-Seeds.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Iterable, Sequence

# --------------------------------------------------------------------------- 1. Standardprofil
MIN_ZEITPUNKTE = 3


def lr_gitter(basis: Sequence[float], faktor: float = 3.0, unten: int = 1, oben: int = 1) -> tuple:
    """Gitter nach beiden Seiten verlaengern: `unten` Stufen kleiner als das kleinste, `oben` Stufen groesser als das groesste."""
    g = sorted(float(x) for x in basis)
    if not g or faktor <= 1:
        raise ValueError("Gitter leer oder Faktor <= 1")
    links = [g[0] / faktor ** k for k in range(unten, 0, -1)]
    rechts = [g[-1] * faktor ** k for k in range(1, oben + 1)]
    return tuple(links + g + rechts)


def rand_warnung(gitter: Iterable[float], gewaehlt: float, toleranz: float = 1e-9) -> str | None:
    """Warnt, wenn die gewaehlte Rate am Rand des Gitters liegt (dann ist das Optimum nicht umschlossen)."""
    g = sorted(float(x) for x in gitter)
    if len(g) < 3:
        return f"Gitter hat nur {len(g)} Punkte: Rand nicht beurteilbar"
    r = float(gewaehlt)
    if abs(r - g[0]) <= toleranz * max(1.0, abs(g[0])):
        return f"RANDWARNUNG: Rate {r:g} liegt am UNTEREN Gitterrand ({g[0]:g}); Optimum nicht umschlossen"
    if abs(r - g[-1]) <= toleranz * max(1.0, abs(g[-1])):
        return f"RANDWARNUNG: Rate {r:g} liegt am OBEREN Gitterrand ({g[-1]:g}); Optimum nicht umschlossen"
    return None


def warnungen_aus_tuning(tuning: dict) -> dict:
    """tuning[zelle] = {'lr': ..., 'gitter': {lr: ...}, 'am_rand': bool}  ->  {zelle: Warnungstext}. Nur Zellen mit Warnung.

    Ein Eintrag zaehlt als Warnung, wenn `am_rand` gesetzt ist (Gitter erschoepft) ODER die gewaehlte Rate am Rand des
    gemessenen Gitters liegt."""
    aus = {}
    for zelle, v in tuning.items():
        text = rand_warnung([float(k) for k in v.get("gitter", {})], v["lr"]) if v.get("gitter") else None
        if text is None and v.get("am_rand"):
            text = f"RANDWARNUNG: Rate {v['lr']:g} gilt als Randwahl (Gitter erschoepft oder Nachbar ungeprueft)"
        if text:
            aus[str(zelle)] = text
    return aus


def urteil_mit_warnung(urteil: str, warnungen: dict) -> str:
    """Haengt die Randwarnungen an den Urteilstext (das Urteil gilt dann nur unter Vorbehalt)."""
    if not warnungen:
        return urteil
    zellen = ", ".join(sorted(warnungen))
    return f"{urteil} [VORBEHALT: Lernrate am Gitterrand in {len(warnungen)} Zelle(n): {zellen}]"


def lr_suche_je_zelle(zellen: Sequence, trainiere_val: Callable[[object, float], float], basis_gitter: Sequence[float],
                      faktor: float = 3.0, max_erweiterungen: int = 4) -> dict:
    """Eine Lernratensuche JE ZELLE (Zelle = Schluessel aus z. B. (Datensatz, N, Arm, Epochen)).

    `trainiere_val(zelle, lr)` -> Validierungsgenauigkeit (Tuning-Seed, nie Test). Das Gitter wird nach beiden Seiten
    verlaengert, solange das Maximum am Rand liegt (hoechstens `max_erweiterungen` mal je Seite). Rueckgabe je Zelle:
    {'lr', 'gitter': {lr: acc}, 'am_rand': bool, 'warnung': str|None}. Seriell und deterministisch (Aufrufer
    parallelisiert ueber Zellen)."""
    aus = {}
    for z in zellen:
        g = sorted(float(x) for x in basis_gitter)
        werte: dict = {}
        unten = oben = 0
        while True:
            for lr in g:
                if lr not in werte:
                    werte[lr] = float(trainiere_val(z, lr))
            best = max(sorted(werte), key=lambda r: (werte[r], -r))          # Gleichstand -> kleinere Rate
            if best == min(werte) and unten < max_erweiterungen:
                g = [min(werte) / faktor] + sorted(werte)
                unten += 1
            elif best == max(werte) and oben < max_erweiterungen:
                g = sorted(werte) + [max(werte) * faktor]
                oben += 1
            else:
                break
        warn = rand_warnung(werte.keys(), best)
        aus[z] = {"lr": best, "gitter": dict(sorted(werte.items())), "am_rand": warn is not None, "warnung": warn}
    return aus


def zeitreihe_pruefen(punkte: Sequence, minimum: int = MIN_ZEITPUNKTE) -> None:
    """Standardprofil: eine Zeitreihe in T (Schritte/Epochen) mit mindestens `minimum` verschiedenen Punkten."""
    if len(set(punkte)) < minimum:
        raise ValueError(f"Zeitreihe braucht mindestens {minimum} verschiedene Punkte, hat {sorted(set(punkte))}")


# --------------------------------------------------------------------------- 2. Zaehlungen
ZAEHL_FELDER = ("parameter", "bytes", "ideale_ops", "matmul_flops", "zeit_s")


def zaehlung(parameter: int, bytes_gewichte: float, bytes_skalen: float = 0.0, ideale_ops: float | None = None,
             matmul_flops: float | None = None, zeit_s: float | None = None) -> dict:
    """Pflichtfelder der Vorregistrierung. `bytes` = Gewichte PLUS Skalen/Vorzeichen/Bias-Zusatz.
    ideale_ops: algorithmisch (z. B. FWHT 2·D·log2 D), matmul_flops: wie umgesetzt (dichte/Kronecker-Matmul), zeit_s: gemessen."""
    return {"parameter": int(parameter), "bytes": float(bytes_gewichte) + float(bytes_skalen),
            "bytes_gewichte": float(bytes_gewichte), "bytes_skalen": float(bytes_skalen),
            "ideale_ops": None if ideale_ops is None else float(ideale_ops),
            "matmul_flops": None if matmul_flops is None else float(matmul_flops),
            "zeit_s": None if zeit_s is None else float(zeit_s)}


def pruefe_zaehlung(z: dict, zeit_erforderlich: bool = True) -> list:
    """Liste fehlender Pflichtfelder (leer = vollstaendig). Zeit darf vor der Messung fehlen (zeit_erforderlich=False)."""
    fehlt = []
    for f in ZAEHL_FELDER:
        if z.get(f) is None and not (f == "zeit_s" and not zeit_erforderlich):
            fehlt.append(f)
    return fehlt


def bytes_dicht(parameter: int, bits: int = 32) -> float:
    return parameter * bits / 8.0


def log2_ops_fwht(D: int) -> float:
    """Schmetterlinge einer FWHT der Laenge D: D/2·log2 D, je 2 Additionen = D·log2 D Operationen."""
    return D * math.log2(D)


# --------------------------------------------------------------------------- 3. Zweiter Datensatz
def pruefe_familie(datensaetze: Sequence[str], minimum: int = 2) -> None:
    """Der zweite Datensatz gehoert von Anfang an zur Familie (METHODIK 3)."""
    if len(set(datensaetze)) < minimum:
        raise ValueError(f"Familie braucht mindestens {minimum} Datensaetze, hat {sorted(set(datensaetze))}")


# --------------------------------------------------------------------------- 4. Kontrollen zuerst
def kontrollen_zuerst(arme: Sequence[str], kontrollen: Sequence[str]) -> list:
    """Reihenfolge der Aufgaben: erst die Kontrollen (in der angegebenen Staerke-Reihenfolge, staerkste zuerst), dann die uebrigen
    Arme in ihrer Reihenfolge. Fehlende Kontrollen werden nicht erfunden, aber gemeldet (ValueError)."""
    fehlt = [k for k in kontrollen if k not in arme]
    if fehlt:
        raise ValueError(f"Kontrollen nicht in der Armliste: {fehlt}")
    return list(kontrollen) + [a for a in arme if a not in kontrollen]


# --------------------------------------------------------------------------- 5. Vorzeichen
def differenz(a: float, b: float, name_a: str = "A", name_b: str = "B", groesser_ist_besser: bool = True) -> dict:
    """Immer „A − B“, positiv = besser. Ist kleiner besser (Zeit, Bytes), wird das Vorzeichen umgekehrt, damit positiv besser bleibt."""
    d = (a - b) if groesser_ist_besser else (b - a)
    return {"text": f"{name_a} − {name_b}", "wert": d, "positiv_ist_besser": True}


# --------------------------------------------------------------------------- 6. Zeit
def stoppuhr(f: Callable[[], object], mindest: float = 0.02, wdh: int = 7, threads: int | None = None) -> float:
    """Sekunden je Aufruf (Minimum ueber Wiederholungen). threads setzt torch.set_num_threads (None = unveraendert)."""
    if threads is not None:
        import torch
        torch.set_num_threads(int(threads))
    f()
    n = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        dt = time.perf_counter() - t0
        if dt >= mindest or n >= 4096:
            break
        n *= 4
    best = dt / n
    for _ in range(wdh - 1):
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        best = min(best, (time.perf_counter() - t0) / n)
    return best
