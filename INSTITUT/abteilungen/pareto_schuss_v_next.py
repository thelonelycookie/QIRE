"""Abteilung Information -- VERBESSERTER ENTWURF fuer I-046 / I-046-v2 („Pareto Genauigkeit x Information pro Schuss“), Datei `pareto_schuss_v_next`.
Die Originale `pareto_schuss.py` und `pareto_schuss_v2.py` bleiben unveraendert und werden importiert (Messung, Verlust, Hilfen).
Dieses Modul rechnet nichts von selbst. Regeln: INSTITUT/METHODIK.md.

SCHWAECHEN: I-046 hatte 32.640 Parameter (U_voll) gegen 0 (feste Arme); I-046-v2 verglich nur bei 384 Parametern (3 Lagen). Dazwischen
  fehlt die Kurve: zwei Punkte statt Pareto-Kurve. Nur MNIST 16x16. Keine starke Kontrolle gleicher Parameter (gelernt ohne Struktur).
AENDERUNGEN
  1. Zwischenbudgets 2k-8k: Lagenzahl L in (3, 16, 32, 64) -> 384, 2.048, 4.096, 8.192 Winkel je Struktur (je 128 Winkel pro Lage; N = 256).
     (`trainiere_klein_next(..., lagen=L)`; die Formeln sind die von I-046-v2 mit frei waehlbarer Lagenzahl.)
  2. Zweiter Datensatz von Anfang an: mnist UND fashion_mnist (`daten(ds, seed, klein)` der Originale kennt beide).
  3. Rate je Zelle (Datensatz, Typ, Lagen, lambda) mit Gitter nach beiden Seiten (Faktor 3) und Randwarnung.
  4. Zaehlungen je Arm: Parameter, Bytes (fp32 Winkel), ideale Ops, Matmul-FLOPs (Hadamard als dichtes N x N umgesetzt), Zeit.
  5. Staerkste Kontrolle zuerst: `lin` (linearer Kopf direkt auf den Pixeln, kein U), `haar` (feste Zufalls-Orthogonale, wie I-046),
     `blk` (dichte gelernte Orthogonale NUR auf b Koordinaten, b(b-1)/2 <= Winkelbudget: kleines dichtes Modell gleicher Parameter).
  6. Vorzeichen: A − B, positiv = besser.
Begründung zur Ratensuche: eine Suche je Zelle über methodik_next.lr_suche_je_zelle (Gitter nach beiden Seiten, Randwarnung); der Tuning-Seed wird vom Aufrufer vergeben und liegt nie bei den Mess-Seeds.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.linalg import hadamard

from abteilungen import pareto_schuss as p1
from abteilungen import pareto_schuss_v2 as p2
from abteilungen.holevo_wirkungsgrad import daten, kopf_acc, kopf_fit, mischung
from labor import methodik_next as mn

KARTE = "I-046-v-next"
N = p2.N                              # 256
PAARE = p2.PAARE                      # 128 Winkel je Lage
DATENSAETZE = ("mnist", "fashion_mnist")
LAGEN = (3, 16, 32, 64)               # 384 / 2.048 / 4.096 / 8.192 Winkel
TYPEN = ("ff", "gi")
LAMS = {"0": 0.0, "25": 0.25, "100": 1.0}
LR_BASIS = {"ff": (1e-2, 3e-2, 1e-1), "gi": (1e-2, 3e-2, 1e-1), "blk": (3e-3, 1e-2, 3e-2)}
LR_FAKTOR = 3
KONTROLLEN = ("lin", "haar", "blk")
SCHRITTE = p1.SCHRITTE


def winkel(lagen: int) -> int:
    return lagen * PAARE


def block_groesse(budget: int) -> int:
    """Groesstes b mit b(b-1)/2 <= budget (dichte schiefsymmetrische Parameter)."""
    b = int((1 + math.sqrt(1 + 8 * budget)) / 2)
    while b * (b - 1) // 2 > budget:
        b -= 1
    return b


def _start(typ, seed, lagen):
    if typ == "gi":
        return [torch.zeros(PAARE, requires_grad=True) for _ in range(lagen)]
    g = torch.Generator().manual_seed(seed + 4600)
    return [(torch.rand(PAARE, generator=g) * 2 * math.pi).requires_grad_(True) for _ in range(lagen)]


def _wende(typ, theta, paare, z, H):
    for l, th in enumerate(theta):
        z = p2._dreh(z, th, paare[l])
        if typ == "ff":
            z = z @ H
    return z


def baue_U_next(typ, theta, paare):
    H = p2._hadamard() if typ == "ff" else None
    return _wende(typ, theta, paare, torch.eye(N), H).T


def trainiere_klein_next(typ, xtr, ytr, lam, lr, seed, lagen, schritte=SCHRITTE, mit_param=False):
    """Wie pareto_schuss_v2.trainiere_klein, aber mit frei waehlbarer Lagenzahl (Budget 128·lagen)."""
    art = 3 if typ == "ff" else 2
    paare = [p2._paare(seed, art, l) for l in range(lagen)]
    theta = _start(typ, seed, lagen)
    H = p2._hadamard() if typ == "ff" else None
    W = torch.zeros(N, 10, requires_grad=True)
    b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam(theta + [W, b], lr=lr)
    for _ in range(schritte):
        z = _wende(typ, theta, paare, xtr, H)
        P = z ** 2
        P = P / P.sum(1, keepdim=True)
        f = (P - P.mean(0)) / P.std(0).clamp_min(1e-6)
        ce = F.cross_entropy(f @ W + b, ytr)
        loss = (1 - lam) * ce - lam * p1._info_torch(P, ytr).float() / p1.LOG10
        if not torch.isfinite(loss):
            return None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        U = baue_U_next(typ, theta, paare).detach()
    return (U, sum(t.numel() for t in theta)) if mit_param else U


def trainiere_block(xtr, ytr, lam, lr, seed, budget, schritte=SCHRITTE):
    """Kontrolle `blk`: dichte gelernte Orthogonale nur auf b zufaelligen Koordinaten (Rest Identitaet), b(b-1)/2 <= budget."""
    torch.manual_seed(seed)
    b = block_groesse(budget)
    idx = torch.randperm(N, generator=torch.Generator().manual_seed(seed + 4700))[:b]
    A = torch.zeros(b, b, requires_grad=True)
    W = torch.zeros(N, 10, requires_grad=True)
    bias = torch.zeros(10, requires_grad=True)
    opt = torch.optim.Adam([A, W, bias], lr=lr)

    def U_voll():
        Ub = torch.linalg.matrix_exp(A - A.T)
        U = torch.eye(N)
        U = U.index_put((idx[:, None], idx[None, :]), Ub)
        return U
    for _ in range(schritte):
        U = U_voll()
        P = (xtr @ U.T) ** 2
        P = P / P.sum(1, keepdim=True)
        f = (P - P.mean(0)) / P.std(0).clamp_min(1e-6)
        loss = (1 - lam) * F.cross_entropy(f @ W + bias, ytr) - lam * p1._info_torch(P, ytr).float() / p1.LOG10
        if not torch.isfinite(loss):
            return None
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return U_voll().detach()


def lineare_kontrolle(xtr, ytr, xte, yte) -> dict:
    """Linearer Arm: Softmax-Regression direkt auf den (normierten) Pixeln, ohne U. Nur Genauigkeit (I_C ist ohne Quadrat nicht definiert)."""
    h = kopf_fit(xtr, ytr, p1.L2_EXAKT, max_iter=p1.ITER_EXAKT)
    return {"acc_inf": kopf_acc(h, xte, yte)}


def U_arm(arm: str, xtr, ytr, seed, lr, lagen=3, lam=0.25):
    """Arm -> U. arm in {'id','haar','ff','gi','blk'}. Fuer 'lin' gibt es kein U (lineare_kontrolle)."""
    if arm == "id":
        return torch.eye(N)
    if arm == "haar":
        return mischung("haar", seed)
    if arm == "blk":
        return trainiere_block(xtr, ytr, lam, lr, seed, winkel(lagen))
    return trainiere_klein_next(arm, xtr, ytr, lam, lr, seed, lagen)


def _bereite_next(ds, seed, klein):
    xtr, ytr, xte, yte = daten(ds, seed, klein)
    n = lambda x: x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return n(xtr.float()), ytr.long(), n(xte.float()), yte.long()


# ------------------------------------------------------------------ Rate je Zelle, Randwarnung
def zellen(datensaetze=DATENSAETZE, typen=TYPEN + ("blk",), lagen=LAGEN, lams=tuple(LAMS)) -> list:
    """Tuning-Zellen (Datensatz, Typ, Lagen, lambda-Name); Kontrollen zuerst. `blk` zaehlt als Kontrolle (gleiche Budgets)."""
    mn.pruefe_familie(datensaetze)
    mn.zeitreihe_pruefen(lagen)                       # >= 3 Budgetpunkte (statt zwei)
    erst = [t for t in typen if t == "blk"]
    zweit = [t for t in typen if t != "blk"]
    return [(ds, t, L, lam) for t in erst + zweit for ds in datensaetze for L in lagen for lam in lams]


def tuning_je_zelle(zell, seed, klein=False) -> dict:
    """Kriterium wie I-046-v2: (1 − λ)·acc_inf + λ·I_C/log2(10) auf Validierung (letzte 10 % des Trainings)."""
    cache = {}

    def val(z, lr):
        ds, typ, L, lamn = z
        lam = LAMS[lamn]
        if ds not in cache:
            xtr, ytr, _, _ = _bereite_next(ds, seed, klein)
            nv = len(ytr) // 10
            cache[ds] = (xtr[:-nv], ytr[:-nv], xtr[-nv:], ytr[-nv:])
        xa, ya, xv, yv = cache[ds]
        U = U_arm(typ, xa, ya, seed, lr, L, lam)
        if U is None:
            return 0.0
        m = p1.messe(U, xa, ya, xv, yv, seed, f"{typ}{L}{lamn}")
        return (1 - lam) * m["acc_inf"] + lam * m["I_C"] / p1.LOG10
    gitter = {t: LR_BASIS[t] for t in LR_BASIS}
    aus = {}
    for z in zell:
        aus.update(mn.lr_suche_je_zelle([z], val, gitter[z[1]], LR_FAKTOR))
    return aus


def urteil_zusatz(tuning: dict, urteil_text: str) -> str:
    return mn.urteil_mit_warnung(urteil_text, mn.warnungen_aus_tuning({str(k): v for k, v in tuning.items()}))


# ------------------------------------------------------------------ Zaehlungen
def zaehle(typ: str, lagen: int, zeit_s: float | None = None) -> dict:
    """Pflichtzaehlung der Mischung U je Vektor (Kopf 256->10 in allen Armen gleich). Bytes fp32 je Winkel/Parameter."""
    lg = int(math.log2(N))
    if typ in ("id", "lin"):
        return mn.zaehlung(0, 0.0, 0.0, 0, 0, zeit_s)
    if typ == "haar":
        return mn.zaehlung(0, 0.0, 0.0, 2 * N * N - N, 2 * N * N - N, zeit_s)           # Matrix aus Seed erzeugt
    if typ == "blk":
        b = block_groesse(winkel(lagen))
        return mn.zaehlung(b * (b - 1) // 2, 4.0 * (b * (b - 1) // 2), 0.0, 2 * b * b - b, 2 * N * N - N, zeit_s)
    par = winkel(lagen)
    dreh = lagen * PAARE * 6                                  # je Drehung 4 Mul + 2 Add
    if typ == "gi":
        return mn.zaehlung(par, 4.0 * par, 0.0, dreh, dreh, zeit_s)
    ideal = dreh + lagen * N * lg                             # Hadamard als FWHT
    matm = dreh + lagen * (2 * N * N - N)                     # Hadamard als dichtes N x N umgesetzt
    return mn.zaehlung(par, 4.0 * par, 0.0, ideal, matm, zeit_s)


def zeit_next(typ: str, lagen: int, batch: int = 64, threads=(1, 4)) -> dict:
    theta = [torch.randn(PAARE) for _ in range(lagen)]
    paare = [p2._paare(0, 3 if typ == "ff" else 2, l) for l in range(lagen)]
    H = p2._hadamard() if typ == "ff" else None
    x = torch.randn(batch, N)
    aus = {}
    with torch.no_grad():
        for t in threads:
            aus[f"threads{t}_s"] = mn.stoppuhr(lambda: _wende(typ, theta, paare, x, H), mindest=0.03, threads=t)
    torch.set_num_threads(1)
    return aus


def plan() -> dict:
    return {"karte": KARTE, "datensaetze": list(DATENSAETZE), "typen": list(TYPEN), "lagen": list(LAGEN),
            "winkel": {str(L): winkel(L) for L in LAGEN}, "lambda": LAMS, "kontrollen_zuerst": list(KONTROLLEN),
            "lr_basis": {k: list(v) for k, v in LR_BASIS.items()}, "lr_faktor": LR_FAKTOR, "zellen": len(zellen()),
            "zaehlungen": {f"{t}{L}": zaehle(t, L) for t in TYPEN + ("blk",) for L in LAGEN}}
