"""Abteilung Clifford/Hardware -- VERBESSERTER ENTWURF fuer I-034-fashion (kombiniertes Magie-Budget auf Fashion-MNIST), Datei `gesamt_kombi_v_next`.
Das Original `gesamt_kombi.py` bleibt unveraendert und wird importiert (Vorbereitung, Zustaende, Kostenformel). Dieses Modul rechnet nichts
von selbst. Regeln: INSTITUT/METHODIK.md; Lehre aus FEHLERBUCH (I-034-fashion): jeder Baustein braucht eine EIGENE Kalibrierung je Datensatz.

SCHWAECHE: Top-m (48/32), Stufen (0, 2, 8) und die Rate 0,08 stammen aus MNIST (I-033, C-mnist). Auf Fashion verlor Top-48 mehr, und mehr Bilder
  erreichten die Quantenstufe; `zwei_0_8_m48` lag mit 6,5 % nahe am Ziel. Ausserdem: eine Rate fuer alle Modelle, kein Randtest, nur ein Datensatz je
  Kalibrierung, keine starke Kontrolle (Top-m gegen Zufalls-m).
AENDERUNGEN
  1. Kalibrierung je Datensatz auf eigenen Tuning-Seeds (nie Mess-Seeds, nie Test):
       m-Gitter (16, 24, 32, 48, 64, 96, 128)  -> `waehle_m`   (kleinstes m, dessen Validierungsgenauigkeit hoechstens TOL unter exakt-geladen liegt),
       Stufenpaare aus K.T_JE_K                 -> `waehle_stufe` (kleinste Stufe innerhalb TOL der besten),
       Rate je Zelle (Modell, k, Laden) mit Gitter nach beiden Seiten, Randwarnung -> `lr_je_zelle`.
  2. Staerkste Kontrolle zuerst: `zufall_m` (Zufallswahl statt Top-m bei gleichem m) und `k0_klassisch` (nur Stufe 0) laufen vor den Top-m-Armen.
  3. Zweiter Datensatz von Anfang an: `DATENSAETZE = (fashion_mnist, mnist)`; die Kalibrierung laeuft fuer beide, damit die MNIST-Werte als Kontrollpunkt
     mitgemessen werden (Gegenprobe der Regel „je Datensatz neu waehlen“).
  4. Zaehlungen (`zaehle`): Parameter (freie Winkel + Kopf), Bytes (fp32), ideale Ops (T-Zahl je Bild nach K.T_JE_K und Lade-T), Matmul-FLOPs
     (2^n x 2^n-Matrix wie umgesetzt), Zeit.
  5. `baue_konfig(kal)` liefert die datensatzspezifischen STUFENMODELLE / VARIANTEN / FESTE / HAUPT als Woerterbuecher. HINWEIS: Das Original-Modul
     verdrahtet die Namen `kombi_m48/kombi_m32/top_48/top_32` fest; ein vollstaendiger Lauf mit anderen m braucht eine Verallgemeinerung von
     `gesamt_kombi.seed_zeile/auswertung/urteil` (Namen aus der Konfiguration statt Literale). Das ist NICHT Teil dieses Entwurfs und im Bericht vermerkt.
  6. Vorzeichen: A − B, positiv = besser.
Begründung zur Ratensuche: eine Suche je Zelle über methodik_next.lr_suche_je_zelle (Gitter nach beiden Seiten, Randwarnung); der Tuning-Seed wird vom Aufrufer vergeben und liegt nie bei den Mess-Seeds. Stufenmodelle starten mit frischem Kopf (wie `_gerundet` im Original), nur die Winkel stammen vom vollen Modell.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from abteilungen import gesamt_kombi as g0
from abteilungen import kaskade as K
from abteilungen.clifford import _baue, _gerundet
from abteilungen.lade_magie import arm_zustand, t_formel
from labor import methodik_next as mn
from labor.gemeinsam import genauigkeit, trainiere

KARTE = "I-034-fashion-v-next"
DATENSAETZE = ("fashion_mnist", "mnist")
M_GITTER = (16, 24, 32, 48, 64, 96, 128)
STUFEN_GITTER = (1, 2, 4, 8, 12, 32)          # alle in K.T_JE_K
KONTROLLEN = ("k0_klassisch", "zufall_m")
TOL = 0.005                                    # 0,5 pp Validierungstoleranz fuer die Wahl (vorab; in der Vorregistrierung zu bestaetigen)
LR_BASIS = (0.02, 0.04, 0.08, 0.16)
LR_FAKTOR = 2


# ------------------------------------------------------------------ reine Auswahlregeln (getestet)
def waehle_m(val_acc_je_m: dict, val_acc_exakt: float, tol: float = TOL) -> dict:
    """Kleinstes m, dessen Validierungsgenauigkeit hoechstens `tol` unter exakt-geladen liegt (weniger Lade-T). Keines -> groesstes m + Warnung."""
    ms = sorted(val_acc_je_m)
    for m in ms:
        if val_acc_je_m[m] >= val_acc_exakt - tol:
            return {"m": m, "warnung": None if m != ms[0] else
                    f"RANDWARNUNG: kleinstes m des Gitters ({m}) genuegt schon; kleinere m ungeprueft"}
    return {"m": ms[-1], "warnung": f"RANDWARNUNG: kein m im Gitter erreicht exakt − {100 * tol:.1f} pp; groesstes m ({ms[-1]}) gewaehlt"}


def waehle_stufe(val_acc_je_k: dict, tol: float = TOL) -> dict:
    """Kleinste Stufe k (billigste T), deren Validierungsgenauigkeit hoechstens `tol` unter der besten liegt."""
    ks = sorted(val_acc_je_k)
    best = max(val_acc_je_k.values())
    for k in ks:
        if val_acc_je_k[k] >= best - tol:
            warn = None
            if k == ks[0]:
                warn = f"RANDWARNUNG: kleinste Stufe des Gitters (k={k}) genuegt; kleinere ungeprueft"
            elif k == ks[-1] and len(ks) > 1:
                warn = f"RANDWARNUNG: groesste Stufe des Gitters (k={k}) noetig; hoehere ungeprueft"
            return {"k": k, "warnung": warn}
    raise AssertionError("unerreichbar")


def lr_je_zelle(zell, val_fn, basis=LR_BASIS, faktor=LR_FAKTOR) -> dict:
    """Rate je Zelle (Modell, k, Laden, Datensatz); `val_fn(zelle, lr)` -> Validierungsgenauigkeit. Gitter nach beiden Seiten, Randwarnung."""
    return mn.lr_suche_je_zelle(zell, val_fn, basis, faktor)


def baue_konfig(m_haupt: int, m_zweit: int, k_mid: int, k_hoch: int) -> dict:
    """Datensatzspezifische Konfiguration (Namen aus den gewaehlten Werten). Struktur wie in gesamt_kombi, nur mit freien m und k."""
    ms = (m_haupt, m_zweit)
    stufen = {"k0_exakt": (0, "exakt"), f"k{k_mid}_exakt": (k_mid, "exakt"), f"k{k_hoch}_exakt": (k_hoch, "exakt"),
              **{f"k{k}_top{m}": (k, f"top_{m}") for m in ms for k in (k_mid, k_hoch)}}
    var = {f"kombi_m{m}": (["k0_exakt", f"k{k_mid}_top{m}", f"k{k_hoch}_top{m}"], f"top_{m}") for m in ms}
    var["hybrid_dicht"] = (["k0_exakt", f"k{k_mid}_exakt", f"k{k_hoch}_exakt"], "dicht")
    var["hybrid_duenn"] = (["k0_exakt", f"k{k_mid}_exakt", f"k{k_hoch}_exakt"], "duenn")
    var[f"zwei_0_{k_hoch}_m{m_haupt}"] = (["k0_exakt", f"k{k_hoch}_top{m_haupt}"], f"top_{m_haupt}")
    feste = {"k0_klassisch": ("k0_exakt", "klassisch"), f"k{k_mid}_dicht": (f"k{k_mid}_exakt", "dicht"),
             f"k{k_mid}_duenn": (f"k{k_mid}_exakt", "duenn"), f"k{k_hoch}_dicht": (f"k{k_hoch}_exakt", "dicht"),
             **{f"k{k}_top{m}": (f"k{k}_top{m}", f"top_{m}") for m in ms for k in (k_mid, k_hoch)}}
    return {"stufenmodelle": stufen, "varianten": var, "feste": feste, "haupt": tuple(f"kombi_m{m}" for m in ms),
            "lade_arm": {f"top_{m}": f"top_{m}" for m in ms} | {"duenn": "referenz"}, "m": ms, "k": (k_mid, k_hoch)}


# ------------------------------------------------------------------ Kalibrierung (rechnet; nur mit Tuning-Seeds aufrufen)
def _val_modell(seed, k, laden, schritte, lr, ordner, nach_laden_seed=0):
    """Validierungsgenauigkeit eines Stufenmodells (k, Laden) auf den Zustaenden SEINES Ladens. Laden: 'exakt' | 'top_m' | 'zufall_m'."""
    d = dict(np.load(g0._pfad(ordner, seed)[0]))
    f = lambda p: torch.tensor(p, dtype=torch.float32)
    voll, _ = _baue("voll", seed, g0.N)
    voll.load_state_dict(torch.load(g0._pfad(ordner, seed)[1]))
    m = _gerundet(voll, k, seed)

    def zust(teil, art):
        if art == "exakt":
            return d[f"p_{teil}"]
        return arm_zustand(d[f"phi_{teil}"], art, seed=nach_laden_seed, teil="train" if teil == "tr" else "test")
    trainiere(m, f(zust("tr", laden)), torch.tensor(d["y_tr"]), schritte, lr, seed=seed)
    with torch.no_grad():
        return genauigkeit(m(f(zust("va", laden))), torch.tensor(d["y_va"]))


def kalibriere(ds: str, tuning_seed: int, schritte: int = g0.SCHRITTE, lr: float = 0.08, n_train: int = g0.N_TRAIN_GESAMT,
               n_test: int = 500, m_gitter=M_GITTER, stufen_gitter=STUFEN_GITTER, k_fuer_m: int = 8) -> dict:
    """Kalibrierung EINES Datensatzes auf EINEM Tuning-Seed (Validierung, kein Test). Seriell. Gibt Rohwerte + Auswahl zurueck.
    Aufrufer vergibt Tuning-Seeds, die nicht in den Mess-Seeds/_BELEGT liegen. n_test klein (Testbilder werden hier nicht bewertet)."""
    import shutil
    import tempfile
    t0 = time.time()
    ordner = tempfile.mkdtemp(prefix="gesamt_kombi_vnext_")
    try:
        g0._vorbereitung((tuning_seed, n_train, n_test, schritte, {"voll": lr, "ohne_schaltung": lr}, ordner, ds))
        exakt = {k: _val_modell(tuning_seed, k, "exakt", schritte, lr, ordner) for k in stufen_gitter}
        top = {m: _val_modell(tuning_seed, k_fuer_m, f"top_{m}", schritte, lr, ordner) for m in m_gitter}
        zuf = {m: _val_modell(tuning_seed, k_fuer_m, f"zufall_{m}", schritte, lr, ordner) for m in m_gitter}
    finally:
        shutil.rmtree(ordner, ignore_errors=True)
    wm = waehle_m(top, exakt[k_fuer_m] if k_fuer_m in exakt else max(exakt.values()))
    ws = waehle_stufe(exakt)
    return {"datensatz": ds, "tuning_seed": tuning_seed, "val_exakt_je_k": exakt, "val_top_je_m": top, "val_zufall_je_m": zuf,
            "wahl_m": wm, "wahl_stufe": ws, "kontrolle_zufall_schlechter": {m: top[m] - zuf[m] for m in m_gitter},
            "sekunden": time.time() - t0}


# ------------------------------------------------------------------ Zaehlungen
def zaehle(k: int, m: int | None, t_laden_bild: float | None = None, zeit_s: float | None = None, n: int = g0.N) -> dict:
    """Pflichtzaehlung eines Stufenmodells (k freie Winkel, Laden top-m). Parameter = k + Kopf (2^n·10 + 10); Bytes fp32;
    ideale Ops = Hardware-T je Bild (K.T_JE_K[k]) plus gemessene Lade-T; Matmul-FLOPs = 2^n x 2^n-Matrix wie simuliert."""
    dim = 2 ** n
    par = k + dim * 10 + 10
    ideal = float(K.T_JE_K[k]) + (0.0 if t_laden_bild is None else float(t_laden_bild))
    matm = 2.0 * dim * dim + 20.0 * dim
    return mn.zaehlung(par, 4.0 * (k + dim * 10), 4.0 * 10, ideal, matm, zeit_s)


def plan() -> dict:
    return {"karte": KARTE, "datensaetze": list(DATENSAETZE), "m_gitter": list(M_GITTER), "stufen_gitter": list(STUFEN_GITTER),
            "kontrollen_zuerst": list(KONTROLLEN), "toleranz_pp": 100 * TOL, "lr_basis": list(LR_BASIS),
            "lr_faktor": LR_FAKTOR, "zaehlung_beispiel_k2": zaehle(2, 48),
            "hinweis": "Kalibrierung auf Tuning-Seeds; Mess-Seeds/Vorregistrierung folgen erst nach Maltes Freigabe (Entscheidung 7)."}
