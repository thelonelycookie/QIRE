"""Drehung + Quantisierung mit einheitlicher API und exakter Bytezählung.

Vereinheitlicht (ohne deren schwere Importe) die Bausteine aus
  - INSTITUT/abteilungen/quant_drehung.py (I-052: Hadamard-Plan n = k*2^m, Paley-Faktor, Gruppen-RTN/GPTQ, Bytezählung)
  - INSTITUT/abteilungen/kompression_bytes.py (quant_rows mit der I-048-Korrektur: bei b Bit gibt es 2^b ECHTE Stufen)

Quellen: Ailon, Chazelle 2009 (FJLT); Tropp 2011 (SRHT); Ashkboos et al. 2024 (QuaRot: Hadamard, bei Nicht-Zweierpotenzen
Kronecker-Produkt aus bekannter Hadamard-Matrix und Walsh-Hadamard); Chee et al. 2023 (QuIP: zufällige orthogonale
Rotationen); Frantar et al. 2022 (GPTQ); Ma et al. 2024 (BitNet b1.58, Ternär); Paley 1933 (Hadamard-Matrizen).

Konvention Drehung: Zeilenvektoren w werden mit Q = H D gedreht, w' = Q w (D = Zufallsvorzeichen, H orthonormal).
Wird auf die Eingangsdimension angewandt (letzte Achse von W (o x i)), so gilt für Aktivierungen x' = Q x:  W' x' = W x.
Q ist orthogonal, die Frobenius-Norm bleibt erhalten; Quantisierungsfehler in der gedrehten Basis = Fehler in der Ursprungsbasis.

Kosten: Drehen O(n log n) je Zeile (Hadamard) bzw. O(n k) (Kronecker mit dichtem k-Faktor) bzw. O(n^2) (zufall_orth);
Bytes siehe `bytes_matrix` (Codes + fp16-Skalen/Nullpunkte je Gruppe + Vorzeichenbits der Drehung; Seeds gelten als bekannt wie in I-052).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

ARTEN = ("keine", "hadamard", "zufall_orth", "kronecker")
BITS = (1, 1.58, 2, 3, 4, 8)


# ============================================================================ Hadamard-Bausteine
def _fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormale Walsh-Hadamard-Transformation entlang der letzten Achse (Länge 2^m), O(n log n)."""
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


def _ist_primzahl(n: int) -> bool:
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def paley_hadamard(k: int):
    """Ganzzahlige Hadamard-Matrix der Ordnung k nach Paley I (k-1 prim, = 3 mod 4), sonst None (k=1 -> [[1]])."""
    if k == 1:
        return np.ones((1, 1))
    q = k - 1
    if not (_ist_primzahl(q) and q % 4 == 3):
        return None
    chi = np.full(q, -1.0)
    chi[0] = 0.0
    chi[(np.arange(1, q) ** 2) % q] = 1.0
    Q = chi[(np.arange(q)[None, :] - np.arange(q)[:, None]) % q]
    S = np.zeros((k, k))
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Q
    return np.eye(k) + S


def _zerlege(n: int):
    """n = k * 2^m mit kleinstem k, für das eine Paley-Hadamard-Matrix H_k existiert. -> (k, m, H_k oder None).
    Existiert keines, wird (ungerader Anteil, v2, None) geliefert."""
    v2 = (n & -n).bit_length() - 1
    ungerade = n >> v2
    for j in range(v2 + 1):
        k = ungerade << j
        H = paley_hadamard(k) if k > 1 else np.ones((1, 1))
        if H is not None:
            return k, v2 - j, H
    return ungerade, v2, None


def _haar(n: int, g: np.random.Generator) -> torch.Tensor:
    Q, R = np.linalg.qr(g.standard_normal((n, n)))
    return torch.tensor(Q * np.sign(np.diag(R))[None, :], dtype=torch.float64)


# ============================================================================ Drehung
class Drehung:
    """Orthogonale Drehung Q der Länge n (art in ARTEN). Q x = H (s * x).

    keine        Identität.
    hadamard     H = (H_k / sqrt k) (x) (WHT_{2^m}); H_k Paley-Hadamard-Matrix. Fehlt sie für n -> ValueError.
    kronecker    wie hadamard, aber fehlt H_k, wird für den ungeraden Anteil k eine dichte Haar-Orthogonalmatrix
                 genommen (QuaRot-Stil: Kronecker-Produkt aus kleinem dichtem Block und Walsh-Hadamard); `hat_voll` = False.
    zufall_orth  dichte Haar-Rotation n x n (QuIP-Stil, nur Referenz, O(n^2))."""

    def __init__(self, n: int, art: str = "hadamard", seed: int = 0):
        if art not in ARTEN:
            raise ValueError(f"art {art!r} unbekannt, erlaubt: {ARTEN}")
        self.n, self.art, self.seed = int(n), art, int(seed)
        g = np.random.default_rng([self.seed, self.n, 17])
        self.s = torch.tensor(g.choice([-1.0, 1.0], self.n), dtype=torch.float64) if art != "keine" else None
        self.Hk, self.k, self.m, self.hat_voll, self.Qd = None, 1, 0, True, None
        if art in ("hadamard", "kronecker"):
            k, m, H = _zerlege(self.n)
            if H is None:
                if art == "hadamard":
                    raise ValueError(f"keine Paley-Hadamard-Matrix für n={n} (n = {k} * 2^{m}); art='kronecker' verwenden")
                self.hat_voll = False
                self.Hk = _haar(k, g)
            else:
                self.Hk = torch.tensor(H / math.sqrt(k), dtype=torch.float64)
            self.k, self.m = k, m
        elif art == "zufall_orth":
            self.Qd = _haar(self.n, g)

    # -- Anwendung entlang einer Achse (Standard: letzte)
    def vor(self, X: torch.Tensor, achse: int = -1) -> torch.Tensor:
        """w' = Q w für jede Zeile entlang `achse`."""
        if self.art == "keine":
            return X.clone()
        X = X.movedim(achse, -1)
        d = X.dtype
        Y = X.double() * self.s
        if self.art == "zufall_orth":
            Y = Y @ self.Qd.T
        else:
            Y = Y.reshape(*Y.shape[:-1], self.k, 1 << self.m)
            if self.k > 1:
                Y = torch.einsum("ca,...ab->...cb", self.Hk, Y)
            if self.m > 0:
                Y = _fwht(Y)
            Y = Y.reshape(*X.shape)
        return Y.to(d).movedim(-1, achse)

    def zurueck(self, Y: torch.Tensor, achse: int = -1) -> torch.Tensor:
        """Umkehrung w = Q^T w'."""
        if self.art == "keine":
            return Y.clone()
        Y = Y.movedim(achse, -1)
        d = Y.dtype
        Z = Y.double()
        if self.art == "zufall_orth":
            Z = Z @ self.Qd
        else:
            Z = Z.reshape(*Z.shape[:-1], self.k, 1 << self.m)
            if self.m > 0:
                Z = _fwht(Z)
            if self.k > 1:
                Z = torch.einsum("ac,...ab->...cb", self.Hk, Z)
            Z = Z.reshape(*Y.shape)
        return (Z * self.s).to(d).movedim(-1, achse)

    def matrix(self) -> torch.Tensor:
        """Dichte n x n-Matrix Q (zum Prüfen; Q x = vor(x))."""
        return self.vor(torch.eye(self.n, dtype=torch.float64)).T.contiguous()

    def vorzeichen_bytes(self) -> int:
        """Gespeicherte Vorzeichenbits der Drehung, ceil(n/8) B (Seed-Erzeugung gilt als bekannt, I-052-Konvention)."""
        return 0 if self.art == "keine" else -(-self.n // 8)

    def flops(self, zeilen: int = 1) -> int:
        """Multiplikationen+Additionen grob: hadamard n log2(2^m) + n k Multiplikationen, zufall_orth n^2, plus n Vorzeichen."""
        if self.art == "keine":
            return 0
        if self.art == "zufall_orth":
            return zeilen * (self.n * self.n + self.n)
        return zeilen * (self.n * self.m + self.n * self.k + self.n)


def drehen(W, art: str = "hadamard", seed: int = 0, achse: int = -1, zurueck: bool = False):
    """Kurzform: W entlang `achse` mit Drehung(art) drehen (zurueck=True: Rückdrehung). Akzeptiert numpy oder torch und
    gibt denselben Typ zurück. Für wiederholte Anwendung (Aktivierungen!) lieber `Drehung(n, art, seed)` behalten."""
    np_ = not isinstance(W, torch.Tensor)
    t = torch.as_tensor(np.asarray(W)) if np_ else W
    if not t.is_floating_point():
        t = t.float()
    D = Drehung(t.shape[achse], art, seed)
    out = D.zurueck(t, achse) if zurueck else D.vor(t, achse)
    return out.numpy() if np_ else out


# ============================================================================ Quantisierer
def _stufen(bits) -> int:
    """Anzahl ECHTER Stufen: 2^bits (1.58 -> 3, ternär). I-048-Lehre: bei 2 Bit genau 4 Stufen, nicht ternär."""
    b = float(bits)
    if abs(b - 1.58) < 0.01:
        return 3
    if b not in (1.0, 2.0, 3.0, 4.0, 8.0):
        raise ValueError(f"bits={bits} nicht in {BITS}")
    return 2 ** int(b)


def _bits_pro_code(bits) -> float:
    """Gespeicherte Bits je Code. Ternär: 5 Trits je Byte (3^5 = 243 <= 256) = 1,6 Bit statt log2 3 = 1,585."""
    return 1.6 if abs(float(bits) - 1.58) < 0.01 else float(bits)


@dataclass
class Quantisiert:
    """Ergebnis von `quantisieren`: gespeicherte Größen (codes, skalen, nullpunkte) und Rekonstruktion."""
    codes: torch.Tensor          # (o, i) int16, 0..L-1
    skalen: torch.Tensor         # (o, ng) fp16
    nullpunkte: torch.Tensor | None   # (o, ng) fp16 oder None (symmetrisch)
    bits: float
    stufen: int
    gruppe: int
    symmetrisch: bool
    dtype: torch.dtype

    @property
    def form(self):
        return tuple(self.codes.shape)

    def rekonstruieren(self) -> torch.Tensor:
        o, i = self.form
        idx = torch.arange(i) // self.gruppe
        s = self.skalen.float()[:, idx]
        if self.symmetrisch:
            W = (self.codes.float() - (self.stufen - 1) / 2) * s
        else:
            W = self.codes.float() * s + self.nullpunkte.float()[:, idx]
        return W.to(self.dtype)

    @property
    def Wq(self) -> torch.Tensor:
        return self.rekonstruieren()

    def bytes(self, drehung: Drehung | None = None) -> dict:
        o, i = self.form
        return bytes_matrix(o, i, self.bits, self.gruppe, self.symmetrisch, drehung_vorzeichen=drehung is not None and drehung.art != "keine")


_FAKTOREN = np.linspace(0.4, 1.0, 13)


def _param_gruppe(Wg: torch.Tensor, L: int, symmetrisch: bool):
    """Skala (und Nullpunkt) je Zeile einer Gruppe (..., g); fp16 gerundet (so wird gespeichert).
    symmetrisch: Stufen (j - (L-1)/2) s, j = 0..L-1, s per MSE-Gittersuche (13 Clip-Faktoren 0,4..1,0 x max) = quant_rows.
    asymmetrisch: Min-Max, s = (max-min)/(L-1), Nullpunkt = min."""
    if symmetrisch:
        amax = Wg.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        halb = (L - 1) / 2
        beste, bs_ = None, None
        for f in _FAKTOREN:
            s = (amax * float(f) / halb).half().float()
            s = s.clamp_min(6e-5)
            j = torch.clamp(torch.round(Wg / s + halb), 0, L - 1)
            e = (((j - halb) * s - Wg) ** 2).sum(-1, keepdim=True)
            if beste is None:
                beste, bs_ = e, s
            else:
                m = e < beste
                beste, bs_ = torch.where(m, e, beste), torch.where(m, s, bs_)
        return bs_, None
    mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    s = ((mx - mn) / (L - 1)).clamp_min(6e-5).half().float()
    return s, mn.half().float()


def _runde(W: torch.Tensor, s, m, L: int, symmetrisch: bool):
    if symmetrisch:
        halb = (L - 1) / 2
        j = torch.clamp(torch.round(W / s + halb), 0, L - 1)
        return j, (j - halb) * s
    j = torch.clamp(torch.round((W - m) / s), 0, L - 1)
    return j, j * s + m


def _gptq_leicht(W: torch.Tensor, H: torch.Tensor, L: int, g: int, symmetrisch: bool, daempfung: float):
    """GPTQ ohne Blockbildung (Frantar 2022): Spalte für Spalte runden, Fehler über die Cholesky-Faktoren der inversen
    Hesse (H = X^T X) auf die restlichen Spalten verteilen. Gruppenparameter werden zu Gruppenbeginn aus den schon
    aktualisierten Gewichten bestimmt. O(i^3) -> nur für kleine/mittlere Matrizen."""
    W = W.double().clone()
    H = H.double().clone()
    o, n = W.shape
    tot = torch.diagonal(H) == 0
    H[tot, tot] = 1.0
    W[:, tot] = 0.0
    H += daempfung * torch.diagonal(H).mean() * torch.eye(n, dtype=H.dtype)
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    codes = torch.zeros(o, n)
    ng = -(-n // g)
    S = torch.zeros(o, ng)
    M = torch.zeros(o, ng) if not symmetrisch else None
    s = m = None
    for j in range(n):
        if j % g == 0:
            s, m = _param_gruppe(W[:, j:j + g].float(), L, symmetrisch)
            S[:, j // g] = s[:, 0]
            if not symmetrisch:
                M[:, j // g] = m[:, 0]
        cj, qj = _runde(W[:, j:j + 1].float(), s, m, L, symmetrisch)
        codes[:, j] = cj[:, 0]
        err = (W[:, j] - qj[:, 0].double()) / U[j, j]
        W[:, j + 1:] -= err[:, None] * U[j, j + 1:][None, :]
    return codes, S, M


def quantisieren(W, bits=4, gruppe: int | None = 64, symmetrisch: bool = True, verfahren: str = "rtn", H=None, daempfung: float = 0.01) -> Quantisiert:
    """Gewichte W (o x i) je Gruppe von `gruppe` Spalten (None: je Zeile) auf 2^bits ECHTE Stufen quantisieren.

    bits in {1, 1.58, 2, 3, 4, 8} (1: zwei Stufen ±s/2; 1.58: ternär; 2: VIER Stufen {-1,5; -0,5; 0,5; 1,5} s — I-048-Lehre).
    symmetrisch: Mittelpunktgitter, nur Skala je Gruppe; sonst Min-Max mit Nullpunkt.
    verfahren: 'rtn' (round to nearest, MSE-Clip) oder 'gptq_light' (braucht H = X^T X der Eingaben, i x i)."""
    t = torch.as_tensor(np.asarray(W)) if not isinstance(W, torch.Tensor) else W
    dtype = t.dtype if t.is_floating_point() else torch.float32
    Wf = t.float()
    o, n = Wf.shape
    g = n if not gruppe else int(gruppe)
    L = _stufen(bits)
    if verfahren == "rtn":
        codes = torch.zeros(o, n)
        ng = -(-n // g)
        S = torch.zeros(o, ng)
        M = None if symmetrisch else torch.zeros(o, ng)
        for gi in range(ng):
            a, b = gi * g, min((gi + 1) * g, n)
            s, m = _param_gruppe(Wf[:, a:b], L, symmetrisch)
            c, _ = _runde(Wf[:, a:b], s, m, L, symmetrisch)
            codes[:, a:b] = c
            S[:, gi] = s[:, 0]
            if not symmetrisch:
                M[:, gi] = m[:, 0]
    elif verfahren == "gptq_light":
        if H is None:
            raise ValueError("gptq_light braucht H = X^T X (i x i)")
        codes, S, M = _gptq_leicht(Wf, torch.as_tensor(H), L, g, symmetrisch, daempfung)
    else:
        raise ValueError(f"verfahren {verfahren!r} unbekannt")
    return Quantisiert(codes.to(torch.int16), S.half(), None if symmetrisch else M.half(), float(bits), L, g, symmetrisch, dtype)


# ============================================================================ Bytes
def bytes_matrix(o: int, i: int, bits, gruppe: int | None = 64, symmetrisch: bool = True, drehung_vorzeichen: bool = False) -> dict:
    """Exakte Bytes einer quantisierten o x i-Matrix: Codes ceil(o*i*b/8) (ternär: ceil(o*i/5)), je (Zeile, Gruppe) eine
    fp16-Skala (2 B) und, falls asymmetrisch, ein fp16-Nullpunkt (2 B), plus ceil(i/8) B Vorzeichenbits der Drehung."""
    g = i if not gruppe else int(gruppe)
    ng = o * -(-i // g)
    if abs(float(bits) - 1.58) < 0.01:
        codes = -(-o * i // 5)
    else:
        codes = -(-int(round(o * i * float(bits))) // 8)
    sk = 2 * ng
    nu = 0 if symmetrisch else 2 * ng
    vz = -(-i // 8) if drehung_vorzeichen else 0
    return dict(codes=codes, skalen=sk, nullpunkte=nu, vorzeichen=vz, gesamt=codes + sk + nu + vz)


def bytes_gesamt(formen, bits, gruppe: int | None = 64, symmetrisch: bool = True, drehung: bool = False, rest_fp16_params: int = 0) -> dict:
    """Summe über Matrizen `formen` = [(o, i), ...] plus `rest_fp16_params` unquantisierte Parameter à 2 B (Bias, Norm, ...).
    Vergleich: fp16 ist 2 B je Gewicht (`fp16_linear`)."""
    teile = [bytes_matrix(o, i, bits, gruppe, symmetrisch, drehung) for o, i in formen]
    out = {k: int(sum(t[k] for t in teile)) for k in ("codes", "skalen", "nullpunkte", "vorzeichen", "gesamt")}
    out["rest_fp16"] = 2 * int(rest_fp16_params)
    out["gesamt"] += out["rest_fp16"]
    out["fp16_linear"] = 2 * int(sum(o * i for o, i in formen))
    return out


# ============================================================================ Aktivierungen (L01)
def aktivierungen_quantisieren(x, bits: int = 8, pro: str = "token", symmetrisch: bool = True, drehung: Drehung | None = None,
                               clip: float = 1.0):
    """L01: Aktivierungen x (..., n) quantisieren-und-zurückrechnen (simuliert). pro='token': eine Skala je Vektor der
    letzten Achse (dynamisch), 'tensor': eine für alles. Optional vorher drehen (QuaRot: glättet Ausreißerkanäle; dann muss
    das Gewicht mit derselben Drehung gedreht sein) — der Rückgabewert bleibt in der GEDREHTEN Basis.
    clip<1 schneidet bei clip*absmax. Rückgabe (x_q, skala, codes). Kosten: n Mult. + n Vergleiche je Token + Drehung."""
    t = torch.as_tensor(np.asarray(x)) if not isinstance(x, torch.Tensor) else x
    if drehung is not None:
        t = drehung.vor(t)
    L = _stufen(bits)
    halb = (L - 1) / 2
    xf = t.float()
    if symmetrisch:
        am = xf.abs().amax(-1, keepdim=True) if pro == "token" else xf.abs().amax().reshape(1)
        s = (am * clip / halb).clamp_min(1e-12)
        j = torch.clamp(torch.round(xf / s + halb), 0, L - 1)
        xq = (j - halb) * s
    else:
        mn = xf.amin(-1, keepdim=True) if pro == "token" else xf.amin().reshape(1)
        mx = xf.amax(-1, keepdim=True) if pro == "token" else xf.amax().reshape(1)
        s = ((mx - mn) * clip / (L - 1)).clamp_min(1e-12)
        j = torch.clamp(torch.round((xf - mn) / s), 0, L - 1)
        xq = j * s + mn
    return xq.to(t.dtype), s, j.to(torch.int16)


# ============================================================================ Entropie (V20) und Fehlermaße
def entropie_bits(codes, miller_madow: bool = False) -> float:
    """V20: empirische Shannon-Entropie der quantisierten Symbole in Bit je Symbol (Plug-in-Schätzer;
    miller_madow=True addiert (K-1)/(2 N ln 2) gegen die Unterschätzung bei kleinem N). Untergrenze für verlustfreie
    Entropiekodierung (Huffman/ANS) der Codes bei i.i.d.-Annahme; Skalen kommen extra (`bytes_matrix`)."""
    c = torch.as_tensor(np.asarray(codes)) if not isinstance(codes, torch.Tensor) else codes
    _, n_k = torch.unique(c.reshape(-1), return_counts=True)
    N = int(n_k.sum())
    p = n_k.double() / N
    H = float(-(p * torch.log2(p)).sum())
    if miller_madow:
        H += (len(n_k) - 1) / (2 * N * math.log(2))
    return H


def entropie_bytes(q: Quantisiert, miller_madow: bool = False) -> dict:
    """Bytes mit Entropiekodierung der Codes (Schätzung, ohne Tabellenkosten) gegenüber fester Breite."""
    n = int(q.codes.numel())
    H = entropie_bits(q.codes, miller_madow)
    fest = bytes_matrix(*q.form, q.bits, q.gruppe, q.symmetrisch)
    kodiert = math.ceil(n * H / 8)
    return dict(entropie_bit_je_symbol=H, codes_entropie=kodiert, codes_fest=fest["codes"],
                gesamt_entropie=kodiert + fest["skalen"] + fest["nullpunkte"], gesamt_fest=fest["gesamt"])


def fehlermasse(W, Wq, X=None) -> dict:
    """rel_fro = ||W-Wq||_F/||W||_F, mse, max_abs, sqnr_db = 10 log10(||W||^2/||W-Wq||^2). Mit X (n_proben x i):
    rel_ausgang = ||(W-Wq) X^T||_F / ||W X^T||_F (Fehler der Schicht-Ausgabe)."""
    W = torch.as_tensor(np.asarray(W)).double() if not isinstance(W, torch.Tensor) else W.double()
    Wq = torch.as_tensor(np.asarray(Wq)).double() if not isinstance(Wq, torch.Tensor) else Wq.double()
    d = W - Wq
    e2, w2 = float((d ** 2).sum()), float((W ** 2).sum())
    out = dict(rel_fro=math.sqrt(e2 / w2) if w2 > 0 else float("nan"), mse=e2 / W.numel(), max_abs=float(d.abs().max()),
               sqnr_db=10 * math.log10(w2 / e2) if e2 > 0 and w2 > 0 else float("inf"))
    if X is not None:
        Xd = torch.as_tensor(np.asarray(X)).double() if not isinstance(X, torch.Tensor) else X.double()
        out["rel_ausgang"] = float(torch.linalg.matrix_norm(d @ Xd.T) / torch.linalg.matrix_norm(W @ Xd.T))
    return out


def kurtosis(W) -> float:
    """Überschuss-Kurtosis aller Einträge (Maß für Ausreißerlastigkeit; Gauß = 0)."""
    t = torch.as_tensor(np.asarray(W)).double() if not isinstance(W, torch.Tensor) else W.double()
    z = (t - t.mean()) / t.std()
    return float((z ** 4).mean() - 3)
