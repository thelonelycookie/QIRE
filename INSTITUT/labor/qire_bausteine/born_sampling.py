"""Längenquadrat-(Born-)Ziehen: unverzerrte Näherungen von Matrixprodukten, Gradienten und Beispielauswahl.

Idee (klassisch, quanten-inspiriert im Sinne der Tang-Dequantisierung; die Wirkung ist klassisch, I-038):
Ziehe Indizes j mit Wahrscheinlichkeit p_j ~ |Betrag|^2 (Born-Regel) und gewichte mit 1/(k p_j) -> unverzerrt.

Quellen
  - Drineas, Kannan, Mahoney (2006): Fast Monte Carlo Algorithms for Matrices I: Approximating Matrix Multiplication,
    SIAM J. Comput. 36(1). Schätzer C~ = (1/k) sum_t A[:,j_t] B[j_t,:] / p_{j_t};
    E||AB - C~||_F^2 = (1/k) (sum_j ||a_j||^2 ||b_j||^2 / p_j - ||AB||_F^2). Optimal: p_j ~ ||a_j|| ||b_j||.
  - Tang (2019): A quantum-inspired classical algorithm for recommendation systems, STOC (Längenquadrat-Ziehen, ℓ2-Sampling).
  - Needell, Ward, Srebro (2014): Stochastic Gradient Descent, Weighted Sampling, and the Randomized Kaczmarz Algorithm,
    NeurIPS (Gewichtung nach Lipschitz-Konstanten, "teilweise verzerrtes" Ziehen = Mischung mit Gleichverteilung).
  - Zhao, Zhang (2015): Stochastic Optimization with Importance Sampling, ICML (optimal: p_i ~ ||g_i||, nicht ||g_i||^2).
  - Rotation vor dem Ziehen: zufällige Vorzeichen + Hadamard (Ailon, Chazelle 2009; Tropp 2011 SRHT) macht die
    Spalten-/Einträge-Verteilung flach ("Kohärenz" sinkt), dann ist auch gleichverteiltes Ziehen nahe am Born-Ziehen.

Wann hilft Rotation? Nur wenn Ausreißerkanäle in A (Spalten) UND B (Zeilen) zusammenfallen (typisch: Aktivierung x Gewicht):
dann ist die Varianz des Gleichverteilt-Ziehens n*sum_j ||a_j||^2 ||b_j||^2 groß und sinkt nach der Rotation auf ~||A||_F^2 ||B||_F^2.
Ist eine Seite schon flach, bringt sie nichts (Test: test_born_sampling.py).

Kosten: siehe `zaehle_multiplikationen` (METHODIK 2: Multiplikationen und Additionen getrennt).

Verfahren für `approx_matmul`:
  born                  Ziehen mit Zurücklegen, p_j ~ ||A[:,j]||^2, Gewicht 1/(k p_j)      (unverzerrt)
  optimal               wie born, aber p_j ~ ||A[:,j]|| ||B[j,:]|| (DKM-Optimum)             (unverzerrt)
  uniform               p_j = 1/n                                                            (unverzerrt)
  born_ohne_zuruecklegen genau k verschiedene Indizes, Einschlusswahrscheinlichkeiten pi_j = min(1, c p_j)
                        (systematisches Ziehen), Horvitz-Thompson-Gewicht 1/pi_j              (unverzerrt)
  topk                  deterministisch die k größten p_j, Gewicht 1                          (VERZERRT, Basislinie)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

VERFAHREN = ("born", "optimal", "uniform", "topk", "born_ohne_zuruecklegen")
ROTATIONEN = (None, "hadamard", "zufall_orth")


# ----------------------------------------------------------------------------- Hilfen
def _t(x):
    """numpy/torch -> torch (float32 bleibt, ganzzahlig -> float32). Gibt (tensor, war_numpy) zurück."""
    if isinstance(x, torch.Tensor):
        return x, False
    t = torch.as_tensor(np.asarray(x))
    return (t if t.is_floating_point() else t.float()), True


def _erzeuger(seed):
    if isinstance(seed, torch.Generator):
        return seed
    g = torch.Generator()
    g.manual_seed(0 if seed is None else int(seed))
    return g


def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormale schnelle Walsh-Hadamard-Transformation entlang der letzten Achse (Länge 2^m), O(n log n)
    (wie abteilungen/quant_drehung.fwht)."""
    n = x.shape[-1]
    if n == 1:
        return x
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), 2)
        h *= 2
    return y.reshape(x.shape) / math.sqrt(n)


def _naechste_zweierpotenz(n: int) -> int:
    return 1 << max(0, (n - 1).bit_length())


def born_wahrscheinlichkeiten(A, achse: int = 0, potenz: float = 2.0):
    """Ziehwahrscheinlichkeiten aus den Längen der Zeilen/Spalten von A.

    achse=0: p_j ~ ||A[:, j]||^potenz (Länge je SPALTE j, Summe über Achse 0), achse=1: je ZEILE.
    potenz=2 ist das Längenquadrat (Born), potenz=1 die Länge. Entartet (alles 0) -> Gleichverteilung.
    Rückgabe: float64-Vektor (numpy, falls A numpy, sonst torch)."""
    a, war_np = _t(A)
    laenge = torch.linalg.vector_norm(a.double(), dim=achse)
    w = laenge ** potenz
    s = w.sum()
    p = w / s if float(s) > 0 else torch.full_like(w, 1.0 / w.numel())
    return p.numpy() if war_np else p


def _einschluss(p: torch.Tensor, k: int) -> torch.Tensor:
    """pi_j = min(1, c p_j) mit sum pi = k (Wasserfüllen). Voraussetzung k <= Anzahl p_j > 0."""
    n = p.numel()
    if k >= n:
        return torch.ones_like(p)
    pi = torch.zeros_like(p)
    fest = torch.zeros(n, dtype=torch.bool)
    for _ in range(n):
        rest = k - int(fest.sum())
        massa = p[~fest].sum()
        c = rest / massa
        neu = (~fest) & (c * p >= 1.0)
        if not neu.any():
            pi = torch.where(fest, torch.ones_like(p), c * p)
            return pi
        fest = fest | neu
    return torch.where(fest, torch.ones_like(p), p)


def _ziehe(p: torch.Tensor, k: int, verfahren: str, erz: torch.Generator):
    """Index- und Gewichtsvektor (idx, w) so, dass sum_t w_t * x[idx_t] ein Schätzer für sum_j x_j ist."""
    n = p.numel()
    if verfahren == "topk":
        idx = torch.topk(p, min(k, n)).indices
        return idx, torch.ones(idx.numel(), dtype=p.dtype)
    if verfahren == "born_ohne_zuruecklegen":
        k = min(k, n)
        pi = _einschluss(p, k)
        perm = torch.randperm(n, generator=erz)
        cs = torch.cumsum(pi[perm], 0)
        u = float(torch.rand(1, generator=erz, dtype=torch.float64))
        vor = torch.cat([torch.zeros(1, dtype=cs.dtype), cs[:-1]])
        gewaehlt = torch.floor(cs - u) > torch.floor(vor - u)
        idx = perm[gewaehlt]
        return idx, 1.0 / pi[idx]
    # mit Zurücklegen
    idx = torch.multinomial(p, k, replacement=True, generator=erz)
    return idx, 1.0 / (k * p[idx])


def _wahrscheinlichkeiten(A: torch.Tensor, B: torch.Tensor, verfahren: str) -> torch.Tensor:
    """Ziehwahrscheinlichkeiten über die innere Dimension n von A (m x n) @ B (n x p)."""
    n = A.shape[1]
    if verfahren == "uniform":
        return torch.full((n,), 1.0 / n, dtype=torch.float64)
    if verfahren == "optimal":
        w = torch.linalg.vector_norm(A.double(), dim=0) * torch.linalg.vector_norm(B.double(), dim=1)
    else:   # born, topk, born_ohne_zuruecklegen
        w = torch.linalg.vector_norm(A.double(), dim=0) ** 2
    s = w.sum()
    return w / s if float(s) > 0 else torch.full((n,), 1.0 / n, dtype=torch.float64)


# ----------------------------------------------------------------------------- Rotation
def rotieren_paar(A: torch.Tensor, B: torch.Tensor, rotation, seed=0):
    """Rotation der inneren Dimension: (A Q^T, Q B) mit orthogonalem Q, also A B = (A Q^T)(Q B).
    'hadamard': Q = H D (D = Zufallsvorzeichen, H orthonormal); innere Dimension wird mit Nullen auf die nächste
    Zweierpotenz aufgefüllt (ändert das Produkt nicht). 'zufall_orth': dichte Haar-Rotation (O(n^2), nur Referenz)."""
    if rotation is None:
        return A, B
    erz = _erzeuger(seed)
    n = A.shape[1]
    if rotation == "hadamard":
        N = _naechste_zweierpotenz(n)
        s = (torch.randint(0, 2, (n,), generator=erz) * 2 - 1).to(A.dtype)
        Ap = torch.nn.functional.pad(A * s[None, :], (0, N - n))
        Bp = torch.nn.functional.pad(B * s[:, None], (0, 0, 0, N - n))
        # (A D) H  und  H (D B)   (H symmetrisch, orthonormal): beide Seiten mit derselben Matrix H
        return _fwht(Ap), _fwht(Bp.T.contiguous()).T.contiguous()
    if rotation == "zufall_orth":
        q, r = torch.linalg.qr(torch.randn(n, n, generator=erz, dtype=torch.float64))
        Q = (q * torch.sign(torch.diagonal(r))[None, :]).to(A.dtype)
        return A @ Q.T, Q @ B
    raise ValueError(f"rotation {rotation!r} unbekannt")


def kohaerenz(A, achse: int = 0) -> float:
    """Schiefe der Längenquadrat-Verteilung: n * max_j p_j (1 = flach, n = alles in einer Spalte). Kennzahl für 'Rotation
    flacht ab'."""
    p = born_wahrscheinlichkeiten(A, achse)
    p = np.asarray(p)
    return float(p.size * p.max())


# ----------------------------------------------------------------------------- Kern
def approx_matmul(A, B, k: int, verfahren: str = "born", rotation=None, seed=0, mit_info: bool = False):
    """Unverzerrte Näherung von A @ B (A: m x n, B: n x p) aus k von n Rang-1-Termen.

    verfahren siehe Moduldocstring; rotation None | 'hadamard' | 'zufall_orth' (vor dem Ziehen, innere Dimension).
    Unverzerrtheit: E[C~] = A B für alle Verfahren außer 'topk'. Der Fehler fällt ~ 1/sqrt(k)
    (Schranke: `fehlerschranke`). Kosten: m*k*p Multiplikationen (+ Rotation/Normen, siehe `zaehle_multiplikationen`).
    mit_info=True -> zusätzlich dict(idx, gewichte, p, multiplikationen)."""
    if verfahren not in VERFAHREN:
        raise ValueError(f"verfahren {verfahren!r} unbekannt, erlaubt: {VERFAHREN}")
    a, np_a = _t(A)
    b, _ = _t(B)
    b = b.to(a.dtype)
    erz = _erzeuger(seed)
    a, b = rotieren_paar(a, b, rotation, erz)
    p = _wahrscheinlichkeiten(a, b, verfahren)
    idx, w = _ziehe(p, int(k), verfahren, erz)
    C = (a[:, idx] * w.to(a.dtype)[None, :]) @ b[idx, :]
    if np_a:
        C = C.numpy()
    if mit_info:
        return C, dict(idx=idx, gewichte=w, p=p, multiplikationen=a.shape[0] * len(idx) * b.shape[1])
    return C


def theoretische_varianz(A, B, k: int, verfahren: str = "born", rotation=None, seed=0) -> float:
    """Erwartete quadratische Frobenius-Abweichung E||AB - C~||_F^2 bei Ziehen MIT Zurücklegen (DKM 2006):
    (1/k) (sum_j ||a_j||^2 ||b_j||^2 / p_j - ||AB||_F^2). Für 'born_ohne_zuruecklegen' ist sie kleiner (obere
    Näherung = Formel mit p statt pi), für 'topk' gibt es keine Varianz, sondern einen Bias -> hier ebenfalls die Formel
    (nur als Richtwert). Mit rotation wird das tatsächlich rotierte Paar (gleiche seed) ausgewertet."""
    a, _ = _t(A)
    b, _ = _t(B)
    b = b.to(a.dtype)
    a, b = rotieren_paar(a, b, rotation, _erzeuger(seed))
    p = _wahrscheinlichkeiten(a, b, verfahren).double()
    na2 = torch.linalg.vector_norm(a.double(), dim=0) ** 2
    nb2 = torch.linalg.vector_norm(b.double(), dim=1) ** 2
    m = p > 0
    summe = (na2[m] * nb2[m] / p[m]).sum()
    exakt = torch.linalg.matrix_norm((a.double() @ b.double()), "fro") ** 2
    return float(torch.clamp(summe - exakt, min=0) / k)


def fehlerschranke(A, B, k: int) -> float:
    """DKM-Schranke für Born-Ziehen: sqrt(E||AB - C~||_F^2) <= ||A||_F ||B||_F / sqrt(k)."""
    a, _ = _t(A)
    b, _ = _t(B)
    return float(torch.linalg.matrix_norm(a.double(), "fro") * torch.linalg.matrix_norm(b.double(), "fro") / math.sqrt(k))


def zaehle_multiplikationen(m: int, n: int, p: int, k: int, rotation=None, verfahren: str = "born") -> dict:
    """Kosten eines Näherungs-Matmul (METHODIK 2). 'exakt' = m*n*p. Bei Rotation: Vorzeichen (m+p)*n Mult.,
    FWHT (m+p)*N*log2(N) Additionen (N = nächste Zweierpotenz; zufall_orth: (m+p)*n^2 Mult. -> nur Referenz).
    Normen für p_j: m*n + n*p Mult. (born: nur m*n). 'gesamt_mult' ist die Summe der Multiplikationen."""
    N = _naechste_zweierpotenz(n)
    mult_kern = m * k * p
    mult_rot = add_rot = 0
    if rotation == "hadamard":
        mult_rot = (m + p) * n
        add_rot = (m + p) * N * int(math.log2(N))
    elif rotation == "zufall_orth":
        mult_rot = (m + p) * n * n
        add_rot = mult_rot
    mult_norm = 0 if verfahren == "uniform" else (m * n if verfahren in ("born", "topk", "born_ohne_zuruecklegen") else m * n + n * p)
    return dict(exakt=m * n * p, kern=mult_kern, rotation_mult=mult_rot, rotation_add=add_rot, normen=mult_norm,
                gesamt_mult=mult_kern + mult_rot + mult_norm, anteil=(mult_kern + mult_rot + mult_norm) / (m * n * p))


# ----------------------------------------------------------------------------- Torch: autograd (P1, TR17)
class BornMatmul(torch.autograd.Function):
    """Vorwärts: approx_matmul(A, B, k) (P1). Rückwärts: exaktes G B^T und A^T G (Standard; Gradient des
    Erwartungswerts, da der Schätzer unverzerrt ist) oder, falls rueckwaerts_k gesetzt, selbst wieder mit
    Born-Ziehen genähert (TR17; dann unverzerrter, aber verrauschter Gradient).

    Aufruf: BornMatmul.apply(A, B, k, verfahren, rotation, seed, rueckwaerts_k). Zwei Zufallsströme (seed, seed+1)."""

    @staticmethod
    def forward(ctx, A, B, k, verfahren="born", rotation=None, seed=0, rueckwaerts_k=None):
        ctx.save_for_backward(A, B)
        ctx.rk, ctx.verfahren, ctx.rotation, ctx.seed = rueckwaerts_k, verfahren, rotation, seed
        return approx_matmul(A.detach(), B.detach(), k, verfahren, rotation, seed)

    @staticmethod
    def backward(ctx, G):
        A, B = ctx.saved_tensors
        if ctx.rk is None:
            return G @ B.T, A.T @ G, None, None, None, None, None
        gA = approx_matmul(G, B.T, ctx.rk, ctx.verfahren, ctx.rotation, ctx.seed + 1)
        gB = approx_matmul(A.T, G, ctx.rk, ctx.verfahren, ctx.rotation, ctx.seed + 2)
        return gA, gB, None, None, None, None, None


def born_matmul(A: torch.Tensor, B: torch.Tensor, k: int, verfahren: str = "born", rotation=None, seed: int = 0,
                rueckwaerts_k: int | None = None) -> torch.Tensor:
    """Komfort-Aufruf von `BornMatmul` (Autograd). Für Batch-Eingaben (..., m, n) vorher auf 2-D umformen."""
    return BornMatmul.apply(A, B, k, verfahren, rotation, seed, rueckwaerts_k)


# ----------------------------------------------------------------------------- TR01: Gradienten komprimieren
@dataclass
class KomprimierterGradient:
    """Übertragene Größen: Indizes + Werte (bereits mit 1/(k p)-Gewicht und Häufigkeit), Form, Rotationsseed."""
    idx: torch.Tensor
    werte: torch.Tensor
    form: tuple
    n_gepolstert: int
    rotation: str | None
    seed: int
    k: int

    def bytes(self, wert_bytes: int = 2, index_bytes: int | None = None) -> int:
        """Bytes der Übertragung: k' Paare (Wert, Index) + 8 B Seed. Index: ceil(log2 N / 8) B, wenn nicht angegeben."""
        ib = index_bytes if index_bytes is not None else max(1, -(-int(math.ceil(math.log2(max(2, self.n_gepolstert)))) // 8))
        return int(self.idx.numel()) * (wert_bytes + ib) + 8

    def entpacken(self) -> torch.Tensor:
        """Unverzerrte Schätzung des Gradienten (zurückgedreht, in Originalform)."""
        x = torch.zeros(self.n_gepolstert, dtype=self.werte.dtype)
        x.index_add_(0, self.idx, self.werte)
        n = int(np.prod(self.form))
        if self.rotation == "hadamard":
            erz = _erzeuger(self.seed)
            s = (torch.randint(0, 2, (n,), generator=erz) * 2 - 1).to(x.dtype)
            x = _fwht(x[None, :])[0][:n] * s
        elif self.rotation == "zufall_orth":
            Q = _zufalls_orth(n, self.seed, x.dtype)
            x = Q.T @ x
        return x.reshape(self.form)


def _zufalls_orth(n: int, seed: int, dtype):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=_erzeuger(seed), dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))[None, :]).to(dtype)


def gradienten_komprimieren(g, k: int, rotation: str | None = "hadamard", verfahren: str = "born", seed: int = 0) -> KomprimierterGradient:
    """TR01: Gradient g (beliebige Form) -> Rotation (Zufallsvorzeichen + Hadamard) -> k Einträge nach Längenquadrat
    ziehen (p_i ~ x_i^2 für born, 1/N für uniform) -> Gewicht 1/(k p_i). `entpacken()` liefert eine UNVERZERRTE Schätzung
    (E = g, da Rotation orthogonal und Ziehen mit 1/(k p)-Gewicht). Ehrliche Einordnung: für dichte, flache Vektoren ist der
    relative Fehler ~ sqrt(N/k) für born wie uniform; Born gewinnt bei schiefer/dünner Verteilung, Rotation gewinnt, wenn
    ohne sie wenige Einträge dominieren und uniform gezogen wird. Frobenius-Fehlerformel: (N*||x||^2 - ||x||^2)/k bei flachem x."""
    t, _ = _t(g)
    form = tuple(t.shape)
    x = t.reshape(-1).double()
    n = x.numel()
    erz = _erzeuger(seed)
    if rotation == "hadamard":
        N = _naechste_zweierpotenz(n)
        s = (torch.randint(0, 2, (n,), generator=_erzeuger(seed)) * 2 - 1).to(x.dtype)
        x = _fwht(torch.nn.functional.pad(x * s, (0, N - n))[None, :])[0]
    elif rotation == "zufall_orth":
        x = _zufalls_orth(n, seed, x.dtype) @ x
        N = n
    elif rotation is None:
        N = n
    else:
        raise ValueError(rotation)
    if verfahren == "uniform":
        p = torch.full((N,), 1.0 / N, dtype=torch.float64)
    else:
        w = x ** 2
        p = w / w.sum() if float(w.sum()) > 0 else torch.full((N,), 1.0 / N, dtype=torch.float64)
    # Ziehstrom getrennt vom Vorzeichenstrom
    erz2 = _erzeuger(seed + 7919)
    idx, w_ = _ziehe(p, int(k), "born" if verfahren in ("born", "uniform") else verfahren, erz2)
    werte = x[idx] * w_
    # gleiche Indizes zusammenfassen
    uniq, inv = torch.unique(idx, return_inverse=True)
    summe = torch.zeros(uniq.numel(), dtype=x.dtype).index_add_(0, inv, werte)
    return KomprimierterGradient(uniq, summe.to(t.dtype if t.is_floating_point() else torch.float32), form, N, rotation, seed, int(k))


# ----------------------------------------------------------------------------- TR02: Beispielauswahl
def beispiel_auswahl(grad_normen, k: int, potenz: float = 2.0, mischung: float = 0.0, seed=0, ohne_zuruecklegen: bool = False):
    """TR02: k Beispiele aus N ziehen, p_i ~ ||g_i||^potenz (potenz=2: Längenquadrat/Born; potenz=1: varianzoptimal nach
    Zhao & Zhang 2015) gemischt mit Gleichverteilung: p = mischung/N + (1-mischung) p_i (Needell, Ward, Srebro 2014:
    "teilweise verzerrtes" Ziehen, begrenzt die Gewichte 1/(N p)).
    Rückgabe (idx, gewichte) mit gewicht_t = 1/(N k p_idx) bzw. 1/(N pi) (ohne Zurücklegen), so dass
    sum_t gewicht_t * g_idx_t eine UNVERZERRTE Schätzung des mittleren Gradienten (1/N) sum_i g_i ist."""
    gn, np_ = _t(grad_normen)
    N = gn.numel()
    w = gn.double().abs() ** potenz
    p = w / w.sum() if float(w.sum()) > 0 else torch.full((N,), 1.0 / N, dtype=torch.float64)
    p = mischung / N + (1.0 - mischung) * p
    erz = _erzeuger(seed)
    idx, gew = _ziehe(p, int(k), "born_ohne_zuruecklegen" if ohne_zuruecklegen else "born", erz)
    gew = gew / N
    return (idx.numpy(), gew.numpy()) if np_ else (idx, gew)


def beispiel_varianz(grad_normen, k: int, potenz: float = 2.0, mischung: float = 0.0) -> float:
    """Spur der Kovarianz des Schätzers im ungünstigen Fall paralleler Gradienten, nur über die Normen:
    (1/k) (sum_i ||g_i||^2 / (N^2 p_i) - ||mean g||^2) mit ||mean g|| <= mean ||g_i|| (obere Schranke). Dient dem Vergleich
    p ~ ||g|| (kleinste Varianz) gegen p ~ ||g||^2 gegen gleichverteilt."""
    gn, _ = _t(grad_normen)
    N = gn.numel()
    gnd = gn.double().abs()
    w = gnd ** potenz
    p = mischung / N + (1 - mischung) * w / w.sum()
    return float(((gnd ** 2 / (N ** 2 * p)).sum() - gnd.mean() ** 2) / k)
