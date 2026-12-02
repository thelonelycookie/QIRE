"""Abteilung Struktur -- I-052 „Hadamard-Drehung macht ein vortrainiertes Sprachmodell bei 2 Bit besser“ (LLäMmlein-120M).
(Wirkung klassisch (I-038); formuliert wird „quanten-inspirierter Vorteil“, nicht „Quantenvorteil“.)
Vorregistrierung: INSTITUT/vorreg_entwurf/I-052.md (dort stehen Frage, Arme, Hypothesen und Urteile; dieses Modul setzt sie 1:1 um).
Einordnung: Nachmessung bekannter Verfahren (QuIP, Chee 2023; QuIP#, Tseng 2024; QuaRot, Ashkboos 2024; GPTQ, Frantar 2022), kein „erstmals“.

ARME (je Rate 2/3/4 Bit, g64, fp16-Skala + fp16-Nullpunkt je Gruppe):
  G   GPTQ ohne Drehung            HG  Hadamard-Drehung + GPTQ        ZG  dichte Haar-Zufallsdrehung + GPTQ
  R   RTN (Runden) ohne Drehung    HR  Hadamard + RTN                  F   fp16 ungequantelt (Referenz, ohne Rate)
  HV  Hadamard-Drehung + 8D-Vektorquantisierung (ergänzt 02.12.): Gruppenskala fp16 je 64 Gewichte (RMS), Blöcke zu 8 Gewichten.
      2 Bit: Orbit-Lloyd-Buch 8D (D8^3 lokal, |G| = 1024, m = 64, 2^16 Punkte, Brute-Force-Kodierung); 3/4 Bit (2^24 Punkte nicht brute-force-
      kodierbar) und bei projizierter Kodierzeit > 2 h je Seed: E8-Nachbau (Regel + Heuristik-Kodierer, Skala D fp16). Code aus
      phase2/runde1/w6_vortest.py (orbit_lloyd, gen_group, E8Book) wiederverwendet. Bytes: Indizes + Skalen (2 B/Gruppe) + Vorzeichen
      + Codebuch (Orbit: 64 x 8 fp16 = 1024 B je Modell, E8: 2 B). Kein Hessian, kein Nullpunkt (Gruppen sind nach der Drehung mittelwertfrei).
  ID  (nur Vortest, NK) Identitätsdrehung + GPTQ über denselben Drehungs-Codepfad; muss bitgleich G sein.
DREHUNG je Matrix W (o x i):  W' = U W V,  U = S_L H_o,  V = H_i S_R  (H orthonormal, S Vorzeichendiagonalen aus dem Seed).
  Vorhersage:  y = U^T (W' (V^T x)), also Laufzeit-Drehung mit schneller Walsh-Hadamard-Transformation.  Breite n = k * 2^m:
  H = H_k (x) H_(2^m) (Kronecker; H_k nach Paley, k = 12, 20, 28, 36, ... wie bei QuaRot). Gibt es kein H_k, wird für den
  ungeraden Anteil eine dichte Zufallsdrehung eingesetzt (Abweichung, wird im Ergebnis vermerkt: "hadamard_voll": false).
  Für 120M (768 = 12*64, 2048, 256) gilt immer ein echtes Hadamard.
  ZG: dichte Haar-Matrizen U (o x o) und V (i x i) (QR einer Gauß-Matrix). Bytes: gleich HG gezählt (o + i Bit je Matrix),
  damit HG und ZG bytegleich verglichen werden (die Haar-Matrix ließe sich aus dem Seed erzeugen, kostet aber O(n^2) Laufzeit).
GPTQ: eigener Nachbau (OBS-Fehlerrückgabe, Cholesky der invertierten Hessian, Blöcke zu 128 Spalten, act-order AUS,
  Dämpfung 1 % der mittleren Diagonale). Gegen eine einfache Referenz (explizite OBS-Eliminierung in float64) im Vortest geprüft.
  Hessian: Mittel von x x^T über die Kalibrierabschnitte, EINMAL am ungequantelten Modell (nicht Schicht für Schicht nachgeführt);
  für gedrehte Matrizen H' = V^T H V.
Quantisierer je Gruppe (64 Gewichte entlang der Eingabe): asymmetrisch, w ~ s*q + m, q in 0..2^b-1; s und m auf fp16 gerundet.
BYTES (alles gezählt): Indizes ceil(b*o*i/8) + Gruppen o*ceil(i/64)*4 (fp16 s + fp16 m) + Vorzeichen ceil((o+i)/8) (nur HG, HR, ZG)
  + alles Übrige (Einbettung, Ausgabeschicht, Normen) in fp16 = 2 Byte je Parameter, in ALLEN Armen gleich.
DATEN: deutsche Wikipedia (wikimedia/wikipedia 20231101.de), Split nach Artikel über SHA-1 wie MPI/daten_i043.py (Bucket < 6 Test, >= 9 Pool),
  ein Abschnitt à 512 Tokens je Artikel (Startpunkt per Hash), einmal fest gezogen und als Datei abgelegt (INSTITUT/daten/i052/).
SEED ändert: die 128 Kalibrierabschnitte (aus dem Pool) und die Vorzeichen bzw. Haar-Drehungen. Alle Arme eines Seeds nutzen dieselben Kalibrierdaten.
ENTSCHEIDUNGSPUNKT (Kollapsregel): G@2 Bit auf dem Tuning-Seed > 3 x Perplexität von F -> Hauptvergleich bei 3 Bit; festgeschrieben in
  ergebnisse/I-052/entscheidungspunkt.json VOR jeder Messzahl.
HYPOTHESEN (n = 10 Seeds, gepaart, einseitiger t-Test, Holm über H1 und H2, alpha 0,05; Grenzen unten als Konstanten):
  H1: NLL(G) - NLL(HG) > 0 am Entscheidungspunkt:  BESSER (p_Holm < 0,05 und Mittel >= 0,02) | KLEIN (signifikant, < 0,02) |
      H0 (einseitig sicher in Gegenrichtung, p < 0,025) | HU.
  H2: HG ~ ZG, TOST +-0,02 (p_TOST geht in Holm):  GLEICHWERTIG | ZG_BESSER (ZG um > 0,02 signifikant besser) | HG_BESSER | HU.
      (ZG_BESSER/HG_BESSER: einseitiger t-Test gegen +-0,02 bei p < 0,025, Bonferroni über die zwei Richtungen; nicht in Holm.)
  H4: NLL(HG) - NLL(HV) > 0 (VQ besser als skalares GPTQ nach Drehung), Urteile wie H1 (BESSER/KLEIN/H0/HU), Holm jetzt über H1, H2, H4.
  H3 (beschreibend): Spearman-rho zwischen Wortvervollständigung und -NLL über die Arme (Permutations-p); nur wenn F >= 10 % schafft.
  PK: bei 4 Bit liegt jeder GPTQ-Arm (G, HG, ZG) im Mittel innerhalb 0,05 nats/Token von F; sonst sind ALLE Urteile HU.
  NK/Vortest: Identitätsdrehung bitgleich G; Drehung ohne Quantisierung |Delta NLL| < 1e-3.  B: Kurven NLL gegen Bytes, Zeiten.
Lauf: python3 direktor.py lauf I-052   (Wiederaufnahme je (Arm, Rate, Seed) in ergebnisse/_zwischen_I-052.json)
Rauchtest (nur Tuning-Seed 3290, kleine Datenmenge): python3 -m abteilungen.quant_drehung rauchtest
Bibliotheken (Vortest/Rauchtest gelaufen mit): siehe LIBS unten (torch 2.15.0, transformers 5.25.1, numpy 2.5.3, scipy 1.18.1, datasets 5.2.0).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from labor.gemeinsam import ERGEBNISSE
from labor.statistik import ALPHA, holm_adjustiert, spearman_permutation, tost_t

from scipy import stats

KARTE = "I-052"
MESS_SEEDS = tuple(range(3200, 3210))
TUNING_SEED = 3290
ARME_Q = ("G", "HG", "ZG", "R", "HR", "HV")
HV_RATEN = (2, 3)               # 4 Bit nur beschreibend, falls Kodierzeit es erlaubt
HV_KODIERZEIT_MAX_S = 7200      # > 2 h je Seed -> E8-Nachbau statt Orbit-8D
GPTQ_ARME = ("G", "HG", "ZG", "ID")
RATEN = (2, 3, 4)
GRUPPE = 64
N_KAL = 128
N_TEST = 2000
N_WOERTER = 2000
ABSCHNITT = 512
RELEVANZ = 0.02            # nats/Token (~2 % Perplexität)
PK_GRENZE = 0.05
KOLLAPS_FAKTOR = 3.0
WORT_MIN_F = 0.10
MODELL_NAME = "LSX-UniWue/LLaMmlein_120M"
WURZEL = Path(__file__).resolve().parent.parent
DATEN = Path(os.environ.get("QIRE_DATEN", WURZEL / "daten"))
MODELL_DIR = DATEN / "modelle" / "LLaMmlein_120M"
DATEN_DIR = DATEN / "i052"
ZWISCHEN = ERGEBNISSE / "_zwischen_I-052.json"
ENTSCHEIDUNG = ERGEBNISSE / "I-052" / "entscheidungspunkt.json"
FLAGG = WURZEL / "phase2" / "flaggschiff"
BUCHSTABEN = "A-Za-zÄÖÜäöüß"
LIZENZ = "CC BY-SA 3.0 und GFDL (wikimedia/wikipedia, Datensatzkarte)"
LIBS = {"torch": "2.15.0", "transformers": "5.25.1", "numpy": "2.5.3", "scipy": "1.18.1", "datasets": "5.2.0"}

HYPOTHESEN = {
    "H1": "NLL(G) - NLL(HG) > 0 am Entscheidungspunkt. BESSER | KLEIN | H0 | HU (Holm über H1, H2; Relevanzgrenze 0,02 nats/Token).",
    "H2": "HG und ZG gleichwertig (TOST +-0,02). GLEICHWERTIG | ZG_BESSER | HG_BESSER | HU.",
    "H4": "NLL(HG) - NLL(HV) > 0 am Entscheidungspunkt (Holm über H1, H2, H4). BESSER | KLEIN | H0 | HU.",
    "H3": "beschreibend: Spearman-rho Wortvervollständigung gegen -NLL über die Arme.",
    "PK": "bei 4 Bit liegt jeder GPTQ-Arm innerhalb 0,05 nats/Token von F; sonst alles HU.",
    "NK": "Identitätsdrehung + GPTQ bitgleich G (nur Vortest).",
    "B": "beschreibend: NLL gegen Bytes (2/3/4 Bit), Dateigrößen, Zeiten.",
}


# ============================================================================ Hadamard / Kronecker
def _legendre(q: int) -> np.ndarray:
    chi = np.full(q, -1, dtype=np.int64)
    chi[0] = 0
    chi[(np.arange(1, q) ** 2) % q] = 1
    return chi


def _ist_primzahl(n: int) -> bool:
    return n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1))


def _paley(k: int):
    """Hadamard-Matrix der Ordnung k nach Paley I (k-1 prim, = 3 mod 4) oder II (k/2-1 prim, = 1 mod 4); sonst None."""
    q = k - 1
    if _ist_primzahl(q) and q % 4 == 3:
        chi = _legendre(q)
        Q = chi[(np.arange(q)[None, :] - np.arange(q)[:, None]) % q]
        S = np.zeros((k, k), dtype=np.int64)
        S[0, 1:] = 1
        S[1:, 0] = -1
        S[1:, 1:] = Q
        return np.eye(k, dtype=np.int64) + S
    if k % 2 == 0:
        q = k // 2 - 1
        if _ist_primzahl(q) and q % 4 == 1:
            chi = _legendre(q)
            Q = chi[(np.arange(q)[None, :] - np.arange(q)[:, None]) % q]
            S = np.zeros((q + 1, q + 1), dtype=np.int64)
            S[0, 1:] = 1
            S[1:, 0] = 1
            S[1:, 1:] = Q
            E = np.eye(q + 1, dtype=np.int64)
            return np.block([[S + E, S - E], [S - E, -S - E]])
    return None


def hadamard_matrix(k: int):
    """Ganzzahlige Hadamard-Matrix der Ordnung k (k = 1, Zweierpotenz, Paley, Produkte mit Zweierpotenzen) oder None."""
    if k == 1:
        return np.ones((1, 1), dtype=np.int64)
    if k & (k - 1) == 0:
        H = np.ones((1, 1), dtype=np.int64)
        while H.shape[0] < k:
            H = np.block([[H, H], [H, -H]])
        return H
    H = _paley(k)
    if H is None and k % 2 == 0:
        h = hadamard_matrix(k // 2)
        if h is not None:
            H = np.kron(np.array([[1, 1], [1, -1]], dtype=np.int64), h)
    if H is not None:
        assert (H @ H.T == k * np.eye(k, dtype=np.int64)).all(), f"Hadamard {k} fehlerhaft"
    return H


class Plan:
    """Zerlegung n = k * 2^m: orthonormales H_n = (H_k / sqrt k) (x) (H_2^m / sqrt 2^m). hat_voll = echte Hadamard-Matrix.
    Fehlt H_k, ist Hk eine dichte Zufallsdrehung (k = ungerader Anteil), hat_voll = False."""

    def __init__(self, n: int, seed: int = 0):
        self.n = n
        v2 = (n & -n).bit_length() - 1
        ungerade = n >> v2
        self.k, self.m, self.hat_voll, Hk = None, None, True, None
        for j in range(v2 + 1):
            k = ungerade << j
            Hk = hadamard_matrix(k)
            if Hk is not None:
                self.k, self.m = k, v2 - j
                break
        if Hk is None:
            self.k, self.m, self.hat_voll = ungerade, v2, False
            g = np.random.default_rng([seed, n, 99])
            Q, R = np.linalg.qr(g.standard_normal((self.k, self.k)))
            Hk = Q * np.sign(np.diag(R))
            self.Hk = torch.tensor(Hk, dtype=torch.float32)
        else:
            self.Hk = torch.tensor(Hk / math.sqrt(self.k), dtype=torch.float32)
        self._geraet = {}

    def hk(self, ref: torch.Tensor):
        key = (ref.device, ref.dtype)
        if key not in self._geraet:
            self._geraet[key] = self.Hk.to(device=ref.device, dtype=ref.dtype)
        return self._geraet[key]


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Schnelle Walsh-Hadamard-Transformation entlang der letzten Achse (Länge 2^m), orthonormal; O(n log n)."""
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
    return (y.reshape(x.shape)) / math.sqrt(n)


def mal_h(M: torch.Tensor, plan: Plan, trans: bool = False) -> torch.Tensor:
    """M @ H_n (trans=False) bzw. M @ H_n^T (trans=True), entlang der letzten Achse (Länge n = k * 2^m)."""
    Y = M.reshape(*M.shape[:-1], plan.k, 1 << plan.m)
    if plan.k > 1:
        A = plan.hk(M)
        Y = torch.einsum("ca,...ab->...cb", A, Y) if trans else torch.einsum("ac,...ab->...cb", A, Y)
    if plan.m > 0:
        Y = fwht(Y)
    return Y.reshape(*M.shape)


# ============================================================================ Drehungen
class DrehungId:
    """Identität über denselben Codepfad (NK)."""
    art = "ID"
    hadamard_voll = True

    def __init__(self, o, i, seed=0):
        self.o, self.i = o, i

    def vorw(self, W): return W.clone()
    def rueck(self, Wp): return Wp.clone()
    def hess(self, H): return H.clone()
    def x_ein(self, x): return x
    def y_aus(self, y): return y
    def vorzeichen_bytes(self): return 0


class DrehungHadamard:
    """W' = (S_L H_o) W (H_i S_R)."""
    art = "HAD"

    def __init__(self, o, i, seed, geraet="cpu"):
        self.o, self.i = o, i
        g = np.random.default_rng(seed)
        self.sL = torch.tensor(g.choice([-1.0, 1.0], o), dtype=torch.float32, device=geraet)
        self.sR = torch.tensor(g.choice([-1.0, 1.0], i), dtype=torch.float32, device=geraet)
        self.po, self.pi = Plan(o, seed), Plan(i, seed + 1)
        self.hadamard_voll = self.po.hat_voll and self.pi.hat_voll

    def vorw(self, W):
        A = self.sL[:, None] * mal_h(W.T.contiguous(), self.po, True).T
        return mal_h(A.contiguous(), self.pi, False) * self.sR[None, :]

    def rueck(self, Wp):
        A = mal_h((Wp * self.sR[None, :]).contiguous(), self.pi, True)
        return mal_h((self.sL[:, None] * A).T.contiguous(), self.po, False).T.contiguous()

    def hess(self, H):
        A = mal_h(H.contiguous(), self.pi, False) * self.sR[None, :]
        return (mal_h(A.T.contiguous(), self.pi, False) * self.sR[None, :]).T.contiguous()

    def x_ein(self, x):                     # x' = V^T x  (Zeilenform: x V)
        return mal_h(x, self.pi, False) * self.sR

    def y_aus(self, yp):                    # y = U^T y'  (Zeilenform: y' U)
        return mal_h(yp * self.sL, self.po, False)

    def vorzeichen_bytes(self):
        return -(-(self.o + self.i) // 8)


class DrehungDicht:
    """Dichte Haar-Zufallsdrehungen U (o x o), V (i x i): W' = U W V."""
    art = "DICHT"
    hadamard_voll = True

    def __init__(self, o, i, seed, geraet="cpu"):
        self.o, self.i = o, i
        g = np.random.default_rng(seed)

        def haar(n):
            Q, R = np.linalg.qr(g.standard_normal((n, n)).astype(np.float64))
            return torch.tensor(Q * np.sign(np.diag(R)), dtype=torch.float32, device=geraet)
        self.U, self.V = haar(o), haar(i)

    def vorw(self, W): return self.U @ W @ self.V
    def rueck(self, Wp): return self.U.T @ Wp @ self.V.T
    def hess(self, H): return self.V.T @ H @ self.V
    def x_ein(self, x): return x @ self.V
    def y_aus(self, yp): return yp @ self.U
    def vorzeichen_bytes(self): return -(-(self.o + self.i) // 8)       # bytegleich HG gezählt (siehe Kopf)


def drehung_fuer(arm: str, o: int, i: int, seed: int, geraet="cpu"):
    if arm in ("G", "R", "F"):
        return None
    if arm == "ID":
        return DrehungId(o, i)
    if arm in ("HG", "HR"):
        return DrehungHadamard(o, i, seed, geraet)
    if arm == "ZG":
        return DrehungDicht(o, i, seed, geraet)
    raise ValueError(arm)


# ============================================================================ Quantisierer
def _gruppen_param(Wg: torch.Tensor, bits: int):
    """Min-Max je Zeile der Gruppe; s und m auf fp16 gerundet (so werden sie gespeichert). Wg: (o, <=g)."""
    mn, mx = Wg.min(1).values, Wg.max(1).values
    s = ((mx - mn) / (2 ** bits - 1)).clamp_min(6.2e-5)
    return s.half().float().to(Wg.dtype), mn.half().float().to(Wg.dtype)


def _quant(w, s, m, bits):
    q = torch.clamp(torch.round((w - m) / s), 0, 2 ** bits - 1)
    return q, q * s + m


def dequant(q, S, M, g=GRUPPE):
    """Aus gespeicherten Größen (q uint8 (o,i), S/M fp16 (o,ngruppen)) die Gewichte rekonstruieren."""
    idx = torch.arange(q.shape[1], device=q.device) // g
    return q.float() * S.float()[:, idx] + M.float()[:, idx]


@torch.no_grad()
def rtn(W: torch.Tensor, bits: int, g: int = GRUPPE):
    o, n = W.shape
    ng = -(-n // g)
    Q = torch.zeros_like(W)
    qi = torch.zeros(o, n, dtype=torch.uint8, device=W.device)
    S = torch.zeros(o, ng, dtype=torch.float16, device=W.device)
    M = torch.zeros(o, ng, dtype=torch.float16, device=W.device)
    for gi in range(ng):
        a, b = gi * g, min((gi + 1) * g, n)
        s, m = _gruppen_param(W[:, a:b], bits)
        q, wq = _quant(W[:, a:b], s[:, None], m[:, None], bits)
        Q[:, a:b], qi[:, a:b] = wq, q.to(torch.uint8)
        S[:, gi], M[:, gi] = s.half(), m.half()
    return Q, qi, S, M


def _hessian_vorbereiten(W, H, daempfung):
    W, H = W.clone(), H.clone()
    tot = torch.diag(H) == 0
    H[tot, tot] = 1.0
    W[:, tot] = 0.0
    H += daempfung * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    return W, H


@torch.no_grad()
def gptq(W: torch.Tensor, H: torch.Tensor, bits: int, g: int = GRUPPE, block: int = 128, daempfung: float = 0.01):
    """GPTQ (Frantar 2022), kompakter Eigenbau, act-order aus. Rückgabe (Wq dequantisiert, q uint8, S fp16, M fp16)."""
    assert block % g == 0
    o, n = W.shape
    W, H = _hessian_vorbereiten(W, H, daempfung)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    ng = -(-n // g)
    Q = torch.zeros_like(W)
    qi = torch.zeros(o, n, dtype=torch.uint8, device=W.device)
    S = torch.zeros(o, ng, dtype=torch.float16, device=W.device)
    M = torch.zeros(o, ng, dtype=torch.float16, device=W.device)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        Hb = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            j = i1 + i
            if j % g == 0:
                s, m = _gruppen_param(W1[:, i:min(i + g, i2 - i1)], bits)
                S[:, j // g], M[:, j // g] = s.half(), m.half()
            w = W1[:, i]
            q, wq = _quant(w, s, m, bits)
            Q[:, j], qi[:, j] = wq, q.to(torch.uint8)
            err = (w - wq) / Hb[i, i]
            W1[:, i:] -= err[:, None] * Hb[i, i:][None, :]
            Err[:, i] = err
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    return Q, qi, S, M


@torch.no_grad()
def gptq_referenz(W, H, bits, g=GRUPPE, daempfung=0.01):
    """Einfache Referenz: explizite OBS-Eliminierung der Inversen Spalte für Spalte (float64, ohne Cholesky/Blöcke)."""
    W, H = _hessian_vorbereiten(W.double(), H.double(), daempfung)
    n = W.shape[1]
    Hinv = torch.linalg.inv(H)
    Q = torch.zeros_like(W)
    for j in range(n):
        if j % g == 0:
            s, m = _gruppen_param(W[:, j:j + g], bits)
        w = W[:, j]
        _, wq = _quant(w, s, m, bits)
        Q[:, j] = wq
        err = (w - wq) / Hinv[j, j]
        W[:, j + 1:] -= err[:, None] * Hinv[j, j + 1:][None, :]
        Hinv = Hinv - Hinv[:, j:j + 1] @ Hinv[j:j + 1, :] / Hinv[j, j]
    return Q


# ============================================================================ Modell: lineare Schichten, Bytes, Hessians
LIN = (("q", "self_attn.q_proj", "attn"), ("k", "self_attn.k_proj", "attn"), ("v", "self_attn.v_proj", "attn"),
       ("o", "self_attn.o_proj", "o"), ("gate", "mlp.gate_proj", "mlp"), ("up", "mlp.up_proj", "mlp"),
       ("down", "mlp.down_proj", "down"))


def lineare(model):
    """[(schicht, kurzname, hess_schluessel, modul)] aller quantisierten Linearschichten."""
    aus = []
    for li, blk in enumerate(model.model.layers):
        for kurz, pfad, hs in LIN:
            mod = blk
            for t in pfad.split("."):
                mod = getattr(mod, t)
            aus.append((li, kurz, hs, mod))
    return aus


def bytes_zaehlung(formen, anzahl_gesamt, anzahl_linear, arm, bits, g=GRUPPE, vorz=None, buch_bytes=0):
    """Alle Bytes. formen: [(o, i)] der quantisierten Matrizen; anzahl_gesamt/-linear: Parameter des Modells bzw. der Matrizen.
    vorz: Vorzeichenbytes je Matrix (Liste) oder None (rechnet aus dem Arm). HV: Skala 2 B je Gruppe (kein Nullpunkt) + buch_bytes."""
    rest = 2 * (anzahl_gesamt - anzahl_linear)
    if arm == "F":
        return {"indizes": 0, "skalen_nullpunkte": 0, "vorzeichen": 0, "codebuch": 0, "rest_fp16": rest,
                "linear_fp16": 2 * anzahl_linear, "gesamt": 2 * anzahl_gesamt}
    ind = sum(-(-bits * o * i // 8) for o, i in formen)
    gr = sum(o * -(-i // g) * (2 if arm == "HV" else 4) for o, i in formen)
    if vorz is None:
        vorz = [-(-(o + i) // 8) if arm in ("HG", "HR", "ZG", "HV") else 0 for o, i in formen]
    return {"indizes": ind, "skalen_nullpunkte": gr, "vorzeichen": int(sum(vorz)), "codebuch": int(buch_bytes), "rest_fp16": rest,
            "linear_fp16": 0, "gesamt": ind + gr + int(sum(vorz)) + int(buch_bytes) + rest}


def parameterzahlen(model):
    gesamt = sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())
    lin = sum(m.weight.numel() for *_, m in lineare(model))
    return gesamt, lin


@torch.no_grad()
def hessians(model, ids: torch.Tensor, batch=8, geraet="cpu"):
    """Mittel von x x^T je Eingabe-Gruppe (attn, o, mlp, down) und Schicht, am (ungequantelten) Modell. -> {(li, hs): (i,i)}"""
    H, anz, haken = {}, {}, []
    for li, kurz, hs, mod in lineare(model):
        if (li, hs) in H or kurz in ("k", "v", "up"):
            continue
        def vor(m, args, key=(li, hs)):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            if key not in H:
                H[key] = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=x.device)
                anz[key] = 0
            H[key] += (x.T @ x).double()
            anz[key] += x.shape[0]
        haken.append(mod.register_forward_pre_hook(vor))
    try:
        model.eval()
        for a in range(0, len(ids), batch):
            model(ids[a:a + batch].to(geraet))
    finally:
        for h in haken:
            h.remove()
    return {k: (v / anz[k]).float() for k, v in H.items()}


@torch.no_grad()
def quantisiere(model, orig: dict, arm: str, bits: int, hess: dict, seed: int, g=GRUPPE, geraet="cpu", behalte_rot=False):
    """Setzt die Gewichte aller Linearschichten auf die (zurückgedrehte) quantisierte Fassung. orig: {(li,kurz): W fp32}.
    bits = 0: nur Drehung (und zurück), keine Quantisierung (Vortest). Rückgabe: Info mit Bytes, Zeit, Fehlern."""
    t0 = time.time()
    formen, vorz, fehler, rot = [], [], [], {}
    voll = True
    for li, kurz, hs, mod in lineare(model):
        W = orig[(li, kurz)].to(geraet).float()
        o, i = W.shape
        D = drehung_fuer(arm, o, i, seed * 100003 + li * 10 + [x[0] for x in LIN].index(kurz), geraet)
        Wr = D.vorw(W) if D is not None else W
        if D is not None:
            voll &= D.hadamard_voll
        if bits == 0:
            Wq = Wr
        elif arm in GPTQ_ARME:
            Hr = D.hess(hess[(li, hs)].to(geraet)) if D is not None else hess[(li, hs)].to(geraet)
            Wq = gptq(Wr, Hr, bits, g)[0]
        else:
            Wq = rtn(Wr, bits, g)[0]
        Wback = D.rueck(Wq) if D is not None else Wq
        mod.weight.copy_(Wback)
        if hess is not None and (li, hs) in hess and bits > 0:
            Hh = hess[(li, hs)].to(geraet)
            d = (W - Wback)
            fehler.append(float(torch.sum((d @ Hh) * d) / max(float(torch.sum((W @ Hh) * W)), 1e-30)))
        formen.append((o, i))
        vorz.append(D.vorzeichen_bytes() if D is not None else 0)
        if behalte_rot:
            rot[(li, kurz)] = (D, Wq)
    gesamt, lin = parameterzahlen(model)
    info = {"bytes": bytes_zaehlung(formen, gesamt, lin, arm, bits, g, vorz), "quant_zeit_s": time.time() - t0,
            "proxy_fehler_rel": float(np.mean(fehler)) if fehler else None, "hadamard_voll": bool(voll)}
    if behalte_rot:
        info["rot"] = rot
    return info


# ============================================================================ HV: Hadamard + 8D-Vektorquantisierung
def _w6():
    """Lädt w6_vortest (orbit_lloyd, gen_group, group_sets, E8Book) aus phase2/runde1."""
    for pf in (WURZEL / "phase2" / "runde1", WURZEL / "erkundung"):
        if str(pf) not in sys.path:
            sys.path.insert(0, str(pf))
    import w6_vortest
    return w6_vortest


def hv_modus(rate: int, projektion_s: float = 0.0) -> str:
    """'orbit8' nur bei 2 Bit und projizierter Kodierzeit <= 2 h je Seed, sonst E8-Nachbau (Vorregistrierung)."""
    return "orbit8" if rate == 2 and projektion_s <= HV_KODIERZEIT_MAX_S else "e8"


def _argmin_torch(X: torch.Tensor, C: torch.Tensor, chunk=2048):
    h = 0.5 * (C * C).sum(1)
    out = torch.empty(len(X), dtype=torch.long, device=X.device)
    CT = C.T.contiguous()
    for a in range(0, len(X), chunk):
        out[a:a + chunk] = (X[a:a + chunk] @ CT - h).argmax(1)
    return out


@torch.no_grad()
def quantisiere_hv(model, orig, bits, seed, g=GRUPPE, geraet="cpu", n_train=20000, iter_orbit=15, modus=None, behalte_rot=False):
    """HV: Hadamard-Drehung + 8D-VQ. Alle Matrizen des Modells teilen EIN Codebuch (Orbit: 64x8 fp16; E8: Skala D fp16).
    Rückgabe wie quantisiere(); info['hv'] enthält Modus, Kodierzeit, Projektion, Codebuchbytes."""
    W6 = _w6()
    t0 = time.time()
    mats, Ds, scs, Zs, formen = [], [], [], [], []
    for li, kurz, hs, mod in lineare(model):
        W = orig[(li, kurz)].to(geraet).float()
        o, i = W.shape
        D = DrehungHadamard(o, i, seed * 100003 + li * 10 + [x[0] for x in LIN].index(kurz), geraet)
        Wr = D.vorw(W)
        Wg = Wr.reshape(o * (i // g), g)
        sc = (Wg.pow(2).mean(1, keepdim=True).sqrt() + 1e-12).half().float()
        Zs.append((Wg / sc).reshape(-1, 8)); scs.append(sc); Ds.append(D); formen.append((o, i))
    B = torch.cat(Zs)
    rng = np.random.default_rng([seed, 8])
    tr = B[torch.tensor(rng.choice(len(B), min(n_train, len(B)), replace=False))].cpu().numpy().astype(np.float64)
    t_fit0 = time.time()
    # Kodierzeit projizieren: 20000 Blöcke gegen die Tabelle messen (nur Orbit)
    modus = modus or hv_modus(bits)
    proj = 0.0
    if modus == "orbit8":
        Gm = W6.gen_group(W6.group_sets(3)["D8^n lokal (H,X,Z je Qubit)"])
        m_ = 2 ** (8 * bits) // len(Gm)
        V, _ = W6.orbit_lloyd(Gm, m_, tr, rng, iter_orbit)
        V = V.astype(np.float16).astype(np.float32)
        C = torch.tensor(np.einsum("gij,mj->mgi", Gm, V).reshape(m_ * len(Gm), 8), dtype=torch.float32, device=geraet)
        t_fit = time.time() - t_fit0
        t1 = time.time()
        _argmin_torch(B[:20000], C)
        proj = (time.time() - t1) * len(B) / min(20000, len(B))
        if proj > HV_KODIERZEIT_MAX_S:                       # Fallback laut Vorregistrierung
            modus = "e8"
    if modus == "orbit8":
        t1 = time.time()
        idx = _argmin_torch(B, C)
        Bq = C[idx]
        t_enc = time.time() - t1
        buch = 2 * V.size
    else:
        bk = W6.E8Book(8 * bits)
        sub = tr[:20000]
        t1 = time.time()
        gr_ = (math.sqrt(5) - 1) / 2
        a_, b_ = 0.15, 1.2
        c_, d_ = b_ - gr_ * (b_ - a_), a_ + gr_ * (b_ - a_)
        fc, fd = bk.mse(sub, c_), bk.mse(sub, d_)
        for _ in range(9):
            if fc < fd:
                b_, d_, fd = d_, c_, fc; c_ = b_ - gr_ * (b_ - a_); fc = bk.mse(sub, c_)
            else:
                a_, c_, fc = c_, d_, fd; d_ = a_ + gr_ * (b_ - a_); fd = bk.mse(sub, d_)
        Dsk = float(np.float16((a_ + b_) / 2))
        t_fit = time.time() - t1
        t1 = time.time()
        Bn = B.cpu().numpy().astype(np.float64)
        Bq = torch.tensor(np.concatenate([bk.enc(Bn[s:s + 20000], Dsk) for s in range(0, len(Bn), 20000)]), dtype=torch.float32, device=geraet) * 1.0
        t_enc = time.time() - t1
        buch = 2
    # E8: bk.enc liefert bereits D*q (Rekonstruktion in Zs-Einheiten)
    pos, rot = 0, {}
    for (li, kurz, hs, mod), D, sc, (o, i) in zip(lineare(model), Ds, scs, formen):
        n_ = o * i // 8
        Q = (Bq[pos:pos + n_].reshape(o * (i // g), g) * sc).reshape(o, i)
        pos += n_
        mod.weight.copy_(D.rueck(Q))
        if behalte_rot:
            rot[(li, kurz)] = (D, Q)
    gesamt, lin = parameterzahlen(model)
    info = {"bytes": bytes_zaehlung(formen, gesamt, lin, "HV", bits, g, None, buch), "quant_zeit_s": time.time() - t0,
            "proxy_fehler_rel": None, "hadamard_voll": all(D.hadamard_voll for D in Ds),
            "hv": {"modus": modus, "buch_fit_s": t_fit, "kodier_s": t_enc, "projektion_orbit_s": proj, "buch_bytes": buch,
                   "n_bloecke": int(len(B))}}
    if behalte_rot:
        info["rot"] = rot
    return info


class RotLinear(nn.Module):
    """Laufzeit-Drehung: y = U^T (W' (V^T x)) mit gespeichertem gedrehtem Gewicht W' (so würde das Modell ausgeliefert)."""

    def __init__(self, D, Wp):
        super().__init__()
        self.D = D
        self.register_buffer("Wp", Wp.clone())

    def forward(self, x):
        return self.D.y_aus(self.D.x_ein(x) @ self.Wp.T)


def laufzeit_drehung_einsetzen(model, rot: dict):
    """Ersetzt die Linearschichten durch RotLinear (Rückgabe: Liste zum Wiederherstellen)."""
    alt = []
    for li, kurz, hs, mod in lineare(model):
        D, Wq = rot[(li, kurz)]
        if D is None:
            continue
        pfad = dict((k, p) for k, p, _ in LIN)[kurz].split(".")
        eltern = model.model.layers[li]
        for t in pfad[:-1]:
            eltern = getattr(eltern, t)
        alt.append((eltern, pfad[-1], getattr(eltern, pfad[-1])))
        setattr(eltern, pfad[-1], RotLinear(D, Wq))
    return alt


def laufzeit_drehung_entfernen(alt):
    for eltern, name, mod in alt:
        setattr(eltern, name, mod)


# ============================================================================ Bewertung
@torch.no_grad()
def nll_test(model, ids: torch.Tensor, batch=4, geraet="cpu") -> float:
    """Mittlerer Test-NLL in nats/Token (nächstes Token, alle 511 Positionen je Abschnitt)."""
    model.eval()
    summe, anz = 0.0, 0
    for a in range(0, len(ids), batch):
        x = ids[a:a + batch].to(geraet)
        lg = model(x).logits[:, :-1].float()
        summe += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum"))
        anz += x[:, 1:].numel()
    return summe / anz


def _enc(tok, text):
    try:
        return tok.encode(text, add_special_tokens=False)
    except TypeError:
        return tok.encode(text)


def waehle_woerter(tok, test_ids: torch.Tensor, n: int = N_WOERTER, seed: int = 0):
    """Feste Wortliste: Wörter mit >= 5 Buchstaben aus der Testmenge (nicht am Abschnittsrand, >= 100 Zeichen Vorlauf).
    Rückgabe (texte der Abschnitte, [(abschnitt, start, wort)]); Auswahl deterministisch (Seed 0, unabhängig vom Mess-Seed)."""
    texte = [tok.decode(r.tolist()) for r in test_ids]
    muster = re.compile(rf"(?<![{BUCHSTABEN}])[{BUCHSTABEN}]{{5,}}(?![{BUCHSTABEN}])")
    kand = [(si, m.start(), m.group()) for si, t in enumerate(texte) for m in muster.finditer(t)
            if m.start() >= 100 and m.end() < len(t) - 1]
    g = np.random.default_rng(seed)
    if len(kand) > n:
        kand = [kand[k] for k in sorted(g.choice(len(kand), n, replace=False))]
    return texte, kand


@torch.no_grad()
def wort_genauigkeit(model, tok, texte, woerter, ctx_tokens=64, max_neu=8, batch=50, geraet="cpu"):
    """Wortvervollständigung (S-009/I-051): Kontext bis zu den ersten 3 Buchstaben, gierig bis zum Wortende; Anteil exakt richtiger Wörter."""
    model.eval()
    treffer = 0
    muster = re.compile(rf"[{BUCHSTABEN}]*")
    for a in range(0, len(woerter), batch):
        teil = woerter[a:a + batch]
        prom = [_enc(tok, texte[si][max(0, st - 400):st + 3])[-ctx_tokens:] for si, st, w in teil]
        L = max(len(p) for p in prom)
        ids = torch.zeros(len(prom), L, dtype=torch.long)
        mask = torch.zeros(len(prom), L, dtype=torch.long)
        for r, p in enumerate(prom):
            ids[r, L - len(p):] = torch.tensor(p)
            mask[r, L - len(p):] = 1
        ids, mask = ids.to(geraet), mask.to(geraet)
        for _ in range(max_neu):
            pos = (mask.cumsum(1) - 1).clamp_min(0)
            lg = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -1]
            ids = torch.cat([ids, lg.argmax(-1, keepdim=True)], 1)
            mask = torch.cat([mask, torch.ones(len(prom), 1, dtype=torch.long, device=geraet)], 1)
        for r, (si, st, w) in enumerate(teil):
            gen = ids[r, L:].tolist()
            voll, vor = tok.decode(prom[r] + gen), tok.decode(prom[r])
            fort = voll[len(vor):] if voll.startswith(vor) else tok.decode(gen)
            if texte[si][st:st + 3] + muster.match(fort).group() == w:
                treffer += 1
    return treffer / max(1, len(woerter))


# ============================================================================ Daten
def _sha(s):
    return int(hashlib.sha1(str(s).encode("utf-8")).hexdigest()[:16], 16)


def baue_daten(ziel=DATEN_DIR, n_test=N_TEST, n_pool=2000, modell_dir=MODELL_DIR, min_zeichen=2600, log=print):
    """Zieht Testmenge und Kalibrierpool aus der deutschen Wikipedia (HF streaming), einmal fest, nach `ziel` (gitignored).
    Split nach Artikel-ID (SHA-1, wie MPI/daten_i043.py): Bucket < 6 Test, >= 9 Pool. Ein Abschnitt je Artikel; Startpunkt per Hash."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    ziel = Path(ziel)
    ziel.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(modell_dir))
    ds = load_dataset("wikimedia/wikipedia", "20231101.de", split="train", streaming=True)
    test, pool, ids_t, ids_p = [], [], [], []
    for art in ds:
        if len(test) >= n_test and len(pool) >= n_pool:
            break
        b = int(hashlib.sha1(str(art["id"]).encode()).hexdigest()[:8], 16) % 100
        if 6 <= b < 9 or (b < 6 and len(test) >= n_test) or (b >= 9 and len(pool) >= n_pool) or len(art["text"]) < min_zeichen:
            continue
        t = tok(art["text"], add_special_tokens=False)["input_ids"]
        if len(t) < ABSCHNITT:
            continue
        start = _sha("start" + str(art["id"])) % (len(t) - ABSCHNITT + 1)
        (test if b < 6 else pool).append(t[start:start + ABSCHNITT])
        (ids_t if b < 6 else ids_p).append(int(art["id"]))
        if (len(test) + len(pool)) % 100 == 0:
            log(f"  Daten: {len(test)} Test, {len(pool)} Pool")
    np.save(ziel / "test.npy", np.array(test, dtype=np.int32))
    np.save(ziel / "pool.npy", np.array(pool, dtype=np.int32))
    meta = {"quelle": "wikimedia/wikipedia 20231101.de", "lizenz": LIZENZ, "modell_tokenizer": MODELL_NAME, "abschnitt_tokens": ABSCHNITT,
            "n_test": len(test), "n_pool": len(pool), "artikel_test": ids_t, "artikel_pool": ids_p,
            "sha256": {f: hashlib.sha256((ziel / f).read_bytes()).hexdigest() for f in ("test.npy", "pool.npy")},
            "zeit": time.strftime("%Y-%m-%d %H:%M:%S")}
    (ziel / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


class Umgebung:
    """Alles, was ein Lauf braucht: Modell (fp16-gerundet, fp32 gerechnet), Originalgewichte, Daten, Wortliste."""

    def __init__(self, model, tok, test_ids, pool_ids, geraet="cpu", n_kal=N_KAL, n_woerter=N_WOERTER, batch=4):
        self.model, self.tok, self.geraet, self.n_kal, self.batch = model.to(geraet).eval(), tok, geraet, n_kal, batch
        for p in self.model.parameters():                     # alle Referenzgewichte sind fp16-Werte (Bytes: 2 je Parameter)
            p.data = p.data.half().float()
        self.test, self.pool = test_ids.long(), pool_ids.long()
        self.orig = {(li, kurz): mod.weight.detach().clone() for li, kurz, _, mod in lineare(self.model)}
        self.texte, self.woerter = waehle_woerter(tok, self.test, n_woerter)
        self._hess_seed, self._hess = None, None

    def kalib(self, seed):
        g = np.random.default_rng([seed, 52])
        return self.pool[torch.tensor(np.sort(g.choice(len(self.pool), min(self.n_kal, len(self.pool)), replace=False)))]

    def hess(self, seed):
        if self._hess_seed != seed:
            self.zuruecksetzen()
            self._hess, self._hess_seed = hessians(self.model, self.kalib(seed), geraet=self.geraet), seed
        return self._hess

    def zuruecksetzen(self):
        with torch.no_grad():
            for li, kurz, _, mod in lineare(self.model):
                mod.weight.copy_(self.orig[(li, kurz)])


def lade_umgebung(geraet=None, n_test=N_TEST, n_woerter=N_WOERTER, n_kal=N_KAL, daten=DATEN_DIR, modell_dir=MODELL_DIR):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    geraet = geraet or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(modell_dir))
    model = AutoModelForCausalLM.from_pretrained(str(modell_dir), torch_dtype=torch.float32)
    test = torch.from_numpy(np.load(Path(daten) / "test.npy")[:n_test])
    pool = torch.from_numpy(np.load(Path(daten) / "pool.npy"))
    return Umgebung(model, tok, test, pool, geraet, n_kal, n_woerter, batch=8 if geraet == "cuda" else 4)


# ============================================================================ eine Konfiguration
def rechne_zeile(env: Umgebung, arm: str, rate: int, seed: int, mit_wort=True) -> dict:
    """Eine (Arm, Rate, Seed)-Konfiguration: quantisieren, Test-NLL, Wortvervollständigung, Bytes, Zeiten."""
    env.zuruecksetzen()
    if arm == "F":
        info = {"bytes": bytes_zaehlung([], *parameterzahlen(env.model), "F", 16), "quant_zeit_s": 0.0, "proxy_fehler_rel": None,
                "hadamard_voll": True}
    elif arm == "HV":
        info = quantisiere_hv(env.model, env.orig, rate, seed, geraet=env.geraet)
    else:
        hess = env.hess(seed) if arm in GPTQ_ARME else None
        info = quantisiere(env.model, env.orig, arm, rate, hess, seed, geraet=env.geraet)
    t0 = time.time()
    nll = nll_test(env.model, env.test, env.batch, env.geraet)
    t_eval = time.time() - t0
    wort = wort_genauigkeit(env.model, env.tok, env.texte, env.woerter, geraet=env.geraet) if mit_wort else None
    env.zuruecksetzen()
    return {"arm": arm, "rate": rate, "seed": seed, "nll": nll, "ppl": math.exp(nll), "wort": wort, "n_woerter": len(env.woerter),
            "bytes": info["bytes"], "mb": info["bytes"]["gesamt"] / 1e6, "quant_zeit_s": info["quant_zeit_s"], "eval_zeit_s": t_eval,
            "proxy_fehler_rel": info["proxy_fehler_rel"], "hadamard_voll": info["hadamard_voll"], "hv": info.get("hv")}


# ============================================================================ Wiederaufnahme
class _Abbruch(Exception):
    pass


def schluessel(arm, rate, seed):
    return f"{arm}|{rate}|{seed}"


def _lade_zwischen(pfad: Path, kennung: dict) -> dict:
    if not Path(pfad).exists():
        return {}
    inhalt = json.loads(Path(pfad).read_text())
    if inhalt.get("kennung") != kennung:
        raise ValueError(f"Zwischendatei {pfad} stammt aus anderen Einstellungen -- nicht mischen; umbenennen")
    return inhalt["zeilen"]


def _schreibe_zwischen(pfad: Path, kennung: dict, zeilen: dict):
    pfad = Path(pfad)
    pfad.parent.mkdir(parents=True, exist_ok=True)
    tmp = pfad.with_name(pfad.name + ".tmp")
    tmp.write_text(json.dumps({"karte": KARTE, "kennung": kennung, "zeilen": zeilen}, ensure_ascii=False))
    os.replace(tmp, pfad)


def rechne_alle(env, aufgaben, pfad, kennung, abbruch_nach=None, mit_wort=True, log=print) -> dict:
    """aufgaben: [(arm, rate, seed)] in Reihenfolge; fertige stehen in der Zwischendatei und werden übersprungen. Jede
    fertige Konfiguration wird sofort gesichert. abbruch_nach: nur für den Vortest (simulierter Absturz)."""
    zeilen = _lade_zwischen(pfad, kennung)
    neu = 0
    for arm, rate, seed in aufgaben:
        k = schluessel(arm, rate, seed)
        if k in zeilen:
            continue
        if abbruch_nach is not None and neu >= abbruch_nach:
            raise _Abbruch()
        zeilen[k] = rechne_zeile(env, arm, rate, seed, mit_wort)
        neu += 1
        _schreibe_zwischen(pfad, kennung, zeilen)
        log(f"  fertig: {k} NLL {zeilen[k]['nll']:.4f} ({len(zeilen)} in Zwischendatei)")
    return zeilen


def aufgabenliste(seeds, raten=RATEN, arme=ARME_Q):
    """F ohne Rate und ohne Zufall (einmal, unter dem ersten Seed); je Seed alle Arme, damit der Hessian-Cache nur einmal je Seed rechnet."""
    liste = [("F", 16, seeds[0])]
    for s in seeds:
        liste += [(a, r, s) for r in raten for a in arme if a != "HV" or r in HV_RATEN]
    return liste


# ============================================================================ Entscheidungspunkt (Kollapsregel)
def kollapsregel(ppl_g2: float, ppl_f: float) -> dict:
    kollaps = ppl_g2 > KOLLAPS_FAKTOR * ppl_f
    return {"rate": 3 if kollaps else 2, "kollaps": bool(kollaps), "ppl_G_2bit": ppl_g2, "ppl_F": ppl_f,
            "faktor": ppl_g2 / ppl_f, "regel": f"G@2 Bit > {KOLLAPS_FAKTOR}-fache Perplexität von F -> Hauptvergleich bei 3 Bit"}


def entscheide(env, pfad=ENTSCHEIDUNG, tuning_seed=TUNING_SEED, log=print) -> dict:
    """Legt den Hauptvergleich auf dem Tuning-Seed fest (vor jeder Messzahl) und schreibt entscheidungspunkt.json. Existiert sie, gilt sie."""
    pfad = Path(pfad)
    if pfad.exists():
        return json.loads(pfad.read_text())
    f = rechne_zeile(env, "F", 16, tuning_seed, mit_wort=False)
    g = rechne_zeile(env, "G", 2, tuning_seed, mit_wort=False)
    d = kollapsregel(g["ppl"], f["ppl"])
    d.update({"tuning_seed": tuning_seed, "nll_G_2bit": g["nll"], "nll_F": f["nll"], "zeit": time.strftime("%Y-%m-%d %H:%M:%S"),
              "hinweis": "vor allen Messzahlen festgeschrieben"})
    pfad.parent.mkdir(parents=True, exist_ok=True)
    pfad.write_text(json.dumps(d, indent=1))
    log(f"  Entscheidungspunkt: {d['rate']} Bit (G@2: ppl {g['ppl']:.1f}, F: ppl {f['ppl']:.1f})")
    return d


# ============================================================================ Auswertung (Urteile)
def _t_einseitig(d, mu0: float, richtung: str) -> float:
    """Gepaarter einseitiger t-Test auf Mittel > mu0 ('groesser') bzw. < mu0 ('kleiner'); n < 2 -> 1."""
    d = np.asarray(d, float)
    if len(d) < 2:
        return 1.0
    m, se = float(d.mean()) - mu0, float(d.std(ddof=1) / math.sqrt(len(d)))
    if se == 0.0:
        return 0.0 if (m > 0 if richtung == "groesser" else m < 0) else 1.0
    t = m / se
    return float(stats.t.sf(t, len(d) - 1) if richtung == "groesser" else stats.t.cdf(t, len(d) - 1))


def _reihe(zeilen, arm, rate, seeds, feld="nll"):
    return np.array([zeilen[schluessel(arm, rate, s)][feld] for s in seeds], float)


def auswertung(zeilen: dict, seeds, entscheidung: dict) -> dict:
    """Alle Hypothesen laut Vorregistrierung. zeilen: {"Arm|Rate|Seed": Zeile}; entscheidung: {"rate": 2|3}."""
    r = int(entscheidung["rate"])
    seeds = list(seeds)
    f_zeile = next(z for z in zeilen.values() if z["arm"] == "F")
    f_nll = f_zeile["nll"]
    # --- PK
    pk = {}
    for a in ("G", "HG", "ZG"):
        try:
            pk[a] = float(np.mean(_reihe(zeilen, a, 4, seeds)) - f_nll)
        except KeyError:
            pk[a] = None
    pk_ok = all(v is not None and abs(v) <= PK_GRENZE for v in pk.values())
    # --- H1
    nG, nHG, nZG = (_reihe(zeilen, a, r, seeds) for a in ("G", "HG", "ZG"))
    d1, d2 = nG - nHG, nHG - nZG
    p_h1, p_gegen = _t_einseitig(d1, 0.0, "groesser"), _t_einseitig(d1, 0.0, "kleiner")
    p_tost = tost_t(d2, RELEVANZ)
    # --- H4: HG gegen HV (nur wenn HV-Zeilen am Entscheidungspunkt vorliegen)
    hat_hv = all(schluessel("HV", r, s) in zeilen for s in seeds)
    if hat_hv:
        d4 = nHG - _reihe(zeilen, "HV", r, seeds)
        p_h4, p_h4_gegen = _t_einseitig(d4, 0.0, "groesser"), _t_einseitig(d4, 0.0, "kleiner")
    familie = {"H1": p_h1, "H2": p_tost}
    if hat_hv:
        familie["H4"] = p_h4
    holm = holm_adjustiert(familie)
    m1 = float(d1.mean())
    if holm["H1"] < ALPHA and m1 >= RELEVANZ:
        u1 = "BESSER"
    elif holm["H1"] < ALPHA:
        u1 = "KLEIN"
    elif p_gegen < ALPHA / 2:
        u1 = "H0"
    else:
        u1 = "HU"
    p_zg, p_hg = _t_einseitig(d2, RELEVANZ, "groesser"), _t_einseitig(d2, -RELEVANZ, "kleiner")
    if holm["H2"] < ALPHA:
        u2 = "GLEICHWERTIG"
    elif p_zg < ALPHA / 2:
        u2 = "ZG_BESSER"
    elif p_hg < ALPHA / 2:
        u2 = "HG_BESSER"
    else:
        u2 = "HU"
    if hat_hv:
        m4 = float(d4.mean())
        if holm["H4"] < ALPHA and m4 >= RELEVANZ:
            u4 = "BESSER"
        elif holm["H4"] < ALPHA:
            u4 = "KLEIN"
        elif p_h4_gegen < ALPHA / 2:
            u4 = "H0"
        else:
            u4 = "HU"
        h4 = {"urteil": u4, "mittel_diff": m4, "p": p_h4, "p_gegen": p_h4_gegen, "p_holm": holm["H4"]}
    else:
        u4, h4 = "HU (keine HV-Daten)", {"urteil": "HU (keine HV-Daten)"}
    if not pk_ok:
        u1 = u2 = "HU (PK durchgefallen)"
        if hat_hv:
            u4 = h4["urteil"] = "HU (PK durchgefallen)"
    # --- H3 (beschreibend)
    arme3 = [a for a in ("G", "HG", "ZG", "R", "HR", "HV") if all(schluessel(a, r, s) in zeilen for s in seeds)]
    wort = {a: float(np.mean(_reihe(zeilen, a, r, seeds, "wort"))) for a in arme3 if zeilen[schluessel(a, r, seeds[0])]["wort"] is not None}
    nllm = {a: float(np.mean(_reihe(zeilen, a, r, seeds))) for a in arme3}
    wort["F"], nllm["F"] = f_zeile["wort"], f_nll
    h3 = {"wort_f": f_zeile["wort"], "wort_mittel": wort, "nll_mittel": nllm}
    if f_zeile["wort"] is not None and len(wort) >= 3:
        namen = sorted(wort)
        sp = spearman_permutation([wort[a] for a in namen], [-nllm[a] for a in namen], seed=0)
        h3.update({"rho": sp["rho"], "p_perm": sp["p"], "methode": sp["methode"], "arme": namen,
                   "beschreibend_nur": f_zeile["wort"] < WORT_MIN_F})
    # --- B
    b = {}
    for (a, rt) in sorted({(z["arm"], z["rate"]) for z in zeilen.values()}):
        sel = [z for z in zeilen.values() if z["arm"] == a and z["rate"] == rt]
        b[f"{a}|{rt}"] = {"nll_mittel": float(np.mean([z["nll"] for z in sel])), "ppl_mittel": float(np.mean([z["ppl"] for z in sel])),
                          "mb": float(np.mean([z["mb"] for z in sel])), "bytes_gesamt": sel[0]["bytes"]["gesamt"],
                          "quant_zeit_s": float(np.mean([z["quant_zeit_s"] for z in sel])), "n": len(sel)}
    text = (f"H1 {u1} (Rate {r} Bit; mittl. Diff {m1:+.4f} nats, p_Holm {holm['H1']:.4f}); H2 {u2} (p_TOST,Holm {holm['H2']:.4f}); "
            f"H4 {u4}; PK {'bestanden' if pk_ok else 'DURCHGEFALLEN'}")
    return {"urteil": text, "H1": {"urteil": u1, "mittel_diff": m1, "p": p_h1, "p_gegen": p_gegen, "p_holm": holm["H1"], "n": len(seeds)},
            "H2": {"urteil": u2, "mittel_diff_HG_minus_ZG": float(d2.mean()), "p_tost": p_tost, "p_holm": holm["H2"],
                   "p_ZG_besser": p_zg, "p_HG_besser": p_hg},
            "H4": h4, "H3": h3, "PK": {"bestanden": bool(pk_ok), "diff_zu_F_4bit": pk, "grenze": PK_GRENZE}, "B": b, "entscheidung": entscheidung}


# ============================================================================ Lauf
def lauf(schnell=False, seeds=MESS_SEEDS, zwischen=None, geraet=None, n_woerter=N_WOERTER, **_):
    """Hauptlauf (Raven GPU; auf CPU nur Notlösung). schnell=True -> Rauchtest auf dem Tuning-Seed (kein Befund)."""
    if schnell:
        return rauchtest(geraet=geraet)
    seeds = tuple(seeds)
    erlaubt = set(MESS_SEEDS)
    assert set(seeds) <= erlaubt, f"Seeds {seeds} nicht in der Vorregistrierung ({MESS_SEEDS[0]}-{MESS_SEEDS[-1]})"
    env = lade_umgebung(geraet, n_woerter=n_woerter)
    ent = entscheide(env)
    kennung = {"karte": KARTE, "modell": MODELL_NAME, "g": GRUPPE, "n_kal": N_KAL, "n_test": len(env.test), "n_woerter": len(env.woerter),
               "arme": list(ARME_Q), "raten": list(RATEN), "hv_raten": list(HV_RATEN), "libs": LIBS}
    pfad = Path(zwischen) if zwischen else ZWISCHEN
    zeilen = rechne_alle(env, aufgabenliste(seeds), pfad, kennung)
    erg = auswertung(zeilen, seeds, ent)
    erg.update({"karte": KARTE, "hypothesen": HYPOTHESEN, "seeds": list(seeds), "kennung": kennung, "zwischendatei": str(pfad),
                "zeilen": zeilen})
    return erg


# ============================================================================ Rauchtest (nur Tuning-Seed)
def rauchtest(geraet=None, n_test=20, n_woerter=100, rate=2, ausgabe=FLAGG / "I-052_rauchtest", log=print):
    """Rauchtest Tuning-Seed 3290, kleine Datenmenge, je Arm eine Konfiguration. KEIN Befund. Schreibt .json und .md."""
    geraet = geraet or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    env = lade_umgebung(geraet, n_test=n_test, n_woerter=n_woerter)
    t_laden = time.time() - t0
    t0 = time.time()
    env.hess(TUNING_SEED)
    t_hess = time.time() - t0
    zeilen = {}
    for arm, r in (("F", 16), ("G", rate), ("HG", rate), ("ZG", rate), ("R", rate), ("HR", rate), ("HV", rate)):
        z = rechne_zeile(env, arm, r, TUNING_SEED)
        z["gesamtzeit_s"] = z["quant_zeit_s"] + z["eval_zeit_s"]
        zeilen[arm] = z
        log(f"  {arm}: NLL {z['nll']:.4f} ppl {z['ppl']:.1f} Wort {z['wort']:.3f} MB {z['mb']:.1f} quant {z['quant_zeit_s']:.1f}s eval {z['eval_zeit_s']:.1f}s")
    # Vorhersagezeit mit/ohne Laufzeit-Drehung (HG, ZG), beschreibend
    lz = {}
    x = env.test[:4].to(geraet)
    for arm in ("HG", "ZG"):
        env.zuruecksetzen()
        info = quantisiere(env.model, env.orig, arm, rate, env.hess(TUNING_SEED), TUNING_SEED, geraet=geraet, behalte_rot=True)
        with torch.no_grad():
            t1 = time.time(); a = env.model(x).logits; t_gefaltet = time.time() - t1
            alt = laufzeit_drehung_einsetzen(env.model, info["rot"])
            t1 = time.time(); b = env.model(x).logits; t_laufzeit = time.time() - t1
            laufzeit_drehung_entfernen(alt)
        lz[arm] = {"gefaltet_s": t_gefaltet, "laufzeit_drehung_s": t_laufzeit, "max_abw_logits": float((a - b).abs().max())}
    env.zuruecksetzen()
    kr = kollapsregel(zeilen["G"]["ppl"], zeilen["F"]["ppl"])
    erg = {"hinweis": "Rauchtest Tuning-Seed, kein Befund", "seed": TUNING_SEED, "geraet": geraet, "rate": rate, "n_test_abschnitte": len(env.test),
           "n_test_tokens": int(env.test.numel()), "n_kalibrierabschnitte": env.n_kal, "n_woerter": len(env.woerter), "libs": LIBS,
           "threads": torch.get_num_threads(), "zeit_laden_s": t_laden, "zeit_hessian_s": t_hess, "zeilen": zeilen, "laufzeit_drehung": lz,
           "kollapsregel_probe": kr, "datum": time.strftime("%Y-%m-%d %H:%M:%S")}
    ausgabe = Path(ausgabe)
    ausgabe.parent.mkdir(parents=True, exist_ok=True)
    ausgabe.with_suffix(".json").write_text(json.dumps(erg, indent=1, ensure_ascii=False))
    return erg


# ============================================================================ Vortest
def _winzig(d=128, f=256, schichten=2, heads=4, kv=2, vocab=256):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(TUNING_SEED)
    cfg = LlamaConfig(vocab_size=vocab, hidden_size=d, intermediate_size=f, num_hidden_layers=schichten, num_attention_heads=heads,
                      num_key_value_heads=kv, max_position_embeddings=256, tie_word_embeddings=False, head_dim=d // heads)
    return LlamaForCausalLM(cfg).float()


class _ZeichenTok:
    """Zeichen-Tokenizer für den Vortest (Byte = Token)."""
    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8", "ignore"))

    def decode(self, ids):
        return bytes(int(i) % 256 for i in ids).decode("utf-8", "ignore")


def _synth_text(n, laenge=ABSCHNITT, seed=TUNING_SEED):
    """Synthetische deutschähnliche Abschnitte aus einem kleinen Wortschatz (wiederholbar, damit ein Winzigmodell etwas lernt)."""
    g = np.random.default_rng(seed)
    woerter = ["Haus", "Garten", "Wasser", "Berlin", "Schule", "Zeitung", "Strasse", "Wetter", "Bruecke", "Fenster", "Kirche", "Wiese",
               "und", "der", "die", "das", "ist", "mit", "von"]
    zeilen = []
    for _ in range(n):
        s = ""
        while len(s) < laenge + 8:
            s += woerter[g.integers(len(woerter))] + " "
        zeilen.append(np.frombuffer(s[:laenge].encode(), dtype=np.uint8).astype(np.int64))
    return torch.tensor(np.stack(zeilen))


def _winzig_umgebung(d=128, f=256, heads=4, kv=2, train=True, n_test=8, n_pool=24, n_kal=8, n_woerter=40):
    model = _winzig(d, f, 2, heads, kv)
    ids = _synth_text(n_test + n_pool + 16)
    if train:
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        for st in range(80):
            x = ids[(st * 8) % (len(ids) - 8):(st * 8) % (len(ids) - 8) + 8, :128]
            loss = model(x, labels=x).loss
            opt.zero_grad(); loss.backward(); opt.step()
    return Umgebung(model, _ZeichenTok(), ids[:n_test], ids[n_test:n_test + n_pool], "cpu", n_kal, n_woerter, batch=4)


def _synth_zeilen(seeds, nll_f, mu, sd=0.003, rate=2, wort_f=0.4, seed=TUNING_SEED):
    """Synthetische Zeilen für die Urteilszweige. mu: {Arm: mittlerer NLL bei `rate`}; bei 4 Bit liegen GPTQ-Arme bei nll_f + 0,02."""
    g = np.random.default_rng(seed)
    z = {schluessel("F", 16, seeds[0]): {"arm": "F", "rate": 16, "seed": seeds[0], "nll": nll_f, "ppl": math.exp(nll_f), "wort": wort_f,
                                       "mb": 1.0, "bytes": {"gesamt": 1}, "quant_zeit_s": 0.0}}
    bytes_ = 1000
    for r, deltas in ((rate, mu), (4, {a: nll_f + 0.02 for a in ("G", "HG", "ZG", "R", "HR")})):
        if r == 4 and rate == 4:
            continue
        gemeinsam = g.normal(0, 0.01, len(seeds))                 # gemeinsame Seed-Schwankung aller Arme (Paarung)
        for a, m in deltas.items():
            for k, s in enumerate(seeds):
                v = m + gemeinsam[k] + g.normal(0, sd)
                z[schluessel(a, r, s)] = {"arm": a, "rate": r, "seed": s, "nll": float(v), "ppl": math.exp(v), "mb": 1.0,
                                          "wort": float(wort_f - 0.1 * (v - nll_f) + g.normal(0, 0.01)),
                                          "bytes": {"gesamt": bytes_}, "quant_zeit_s": 1.0}
    return z


def _vortest_hadamard():
    ok = True
    for n in (1, 2, 64, 12, 20, 28, 36, 48, 96, 192, 256, 768, 2048):
        p = Plan(n)
        I = torch.eye(n, dtype=torch.float64)
        Hm = mal_h(I.float(), p, False).double()
        orth = float((Hm @ Hm.T - I).abs().max()) < 1e-5
        trn = float((mal_h(I.float(), p, True).double() - Hm.T).abs().max()) < 1e-5
        ok &= orth and trn and p.hat_voll
        if not (orth and trn and p.hat_voll):
            print(f"  FEHLER Hadamard n={n}: orth {orth} trans {trn} voll {p.hat_voll}", flush=True)
    p = Plan(3 * 16)                                         # kein H_3, H_6, H_12 ... doch: 48 = 12*4 -> voll; ungerade Probe:
    p = Plan(5 * 4)                                          # 20 -> Paley
    ok &= p.hat_voll
    p = Plan(7 * 8)                                          # 56 = 28*2 (Paley II, q = 13)
    ok &= p.hat_voll
    p = Plan(11 * 4)                                         # 44 (Paley I, q = 43)
    ok &= p.hat_voll
    p = Plan(13 * 4)                                         # 52: Paley II q=25 nicht prim -> dichter Ersatz
    ok &= (not p.hat_voll)
    I = torch.eye(52)
    Hm = mal_h(I, p, False)
    ok &= float((Hm @ Hm.T - I).abs().max()) < 1e-4          # trotzdem orthogonal
    print(f"  Hadamard/Kronecker orthonormal, fwht = Matrix: {'ok' if ok else 'FEHLER'}", flush=True)
    # Drehungen: Rundreise und Gleichheit Laufzeit-Form
    o = True
    for kind, (oo, ii) in (("HAD", (192, 384)), ("HAD", (64, 128)), ("DICHT", (64, 128)), ("ID", (64, 128))):
        g = torch.Generator().manual_seed(TUNING_SEED)
        W = torch.randn(oo, ii, generator=g)
        x = torch.randn(5, ii, generator=g)
        D = {"HAD": DrehungHadamard, "DICHT": DrehungDicht, "ID": DrehungId}[kind](oo, ii, TUNING_SEED)
        Wp = D.vorw(W)
        rund = float((D.rueck(Wp) - W).abs().max())
        y_lauf = D.y_aus(D.x_ein(x) @ Wp.T)
        lauf_ = float((y_lauf - x @ W.T).abs().max())
        Hs = torch.randn(ii, ii, generator=g); Hs = Hs @ Hs.T
        V_h = D.hess(Hs)
        # Hessian-Gleichung: x'^T x' = V^T x x^T V  -> Probe: Mittel von x'x'^T gleich hess(mittel x x^T)
        Hx = x.T @ x
        hs = float((D.x_ein(x).T @ D.x_ein(x) - D.hess(Hx)).abs().max())
        o &= rund < 1e-4 and lauf_ < 1e-3 and hs < 1e-3
        if not (rund < 1e-4 and lauf_ < 1e-3 and hs < 1e-3):
            print(f"  FEHLER Drehung {kind} {oo}x{ii}: Rundreise {rund:.2e}, Laufzeit {lauf_:.2e}, Hessian {hs:.2e}", flush=True)
    print(f"  Drehungen (Rundreise, Laufzeitform = W x, Hessian-Transformation): {'ok' if o else 'FEHLER'}", flush=True)
    return bool(ok and o)


def _vortest_gptq():
    g = torch.Generator().manual_seed(TUNING_SEED)
    n, o = 192, 48                                           # 3 Gruppen, 2 Blöcke (128 + 64 Spalten)
    X = torch.randn(512, n, generator=g, dtype=torch.float64) @ torch.randn(n, n, generator=g, dtype=torch.float64) * 0.3
    H = X.T @ X / 512
    W = torch.randn(o, n, generator=g, dtype=torch.float64) * 0.05
    ok = True
    for bits in (2, 3, 4):
        Q, qi, S, M = gptq(W, H, bits)
        R = gptq_referenz(W, H, bits)
        gleich = float((Q == R).double().mean())
        d = float((Q - R).abs().max())
        Qr = rtn(W, bits)[0]
        def proxy(Wq): return float(torch.sum(((W - Wq) @ H) * (W - Wq)))
        besser = proxy(Q) < proxy(Qr)
        rekon = float((dequant(qi, S, M) - Q.float()).abs().max()) < 1e-3 * float(Q.abs().max())
        werte = int(qi.max()) <= 2 ** bits - 1
        ok &= gleich > 0.999 and d < 1e-6 and besser and rekon and werte
        print(f"  GPTQ {bits} Bit: gleich Referenz {gleich:.4f} (max {d:.1e}), Proxy GPTQ {proxy(Q):.4f} < RTN {proxy(Qr):.4f}: {besser}, "
              f"Rekonstruktion {rekon}", flush=True)
    return bool(ok)


def _vortest_positivkontrolle():
    """Synthetische Matrix mit wenigen großen Ausreißerspalten: HG quantisiert nachweislich besser als G."""
    g = torch.Generator().manual_seed(TUNING_SEED)
    o, n = 128, 256
    W = torch.randn(o, n, generator=g) * 0.02
    W[:, [3, 70, 140, 200]] *= 30.0                            # vier Ausreißerspalten
    X = torch.randn(1024, n, generator=g)
    H = X.T @ X / 1024
    def fehler(arm, bits):
        D = drehung_fuer(arm, o, n, TUNING_SEED)
        Wr = D.vorw(W) if D else W
        Hr = D.hess(H) if D else H
        Wq = gptq(Wr, Hr, bits)[0]
        Wb = D.rueck(Wq) if D else Wq
        d = W - Wb
        return float(torch.sum((d @ H) * d) / torch.sum((W @ H) * W))
    ok = True
    for bits in (2, 3):
        eg, eh = fehler("G", bits), fehler("HG", bits)
        ok &= eh < 0.7 * eg
        print(f"  Positivkontrolle {bits} Bit (Ausreißerspalten): relativer Ausgabefehler G {eg:.4f}, HG {eh:.4f}: {'ok' if eh < 0.7 * eg else 'FEHLER'}", flush=True)
    return bool(ok)


def _vortest_bytes():
    env = _winzig_umgebung(train=False, n_woerter=4)
    erwartet_ind = {2: 73728, 3: 110592, 4: 147456}           # Handrechnung: 294.912 Gewichte in den Linearschichten (2 Schichten)
    ok = True
    for arm, vz in (("G", 0), ("R", 0), ("HG", 512), ("HR", 512), ("ZG", 512)):
        for b in (2, 3, 4):
            info = quantisiere(env.model, env.orig, arm, b, env.hess(TUNING_SEED) if arm in GPTQ_ARME else None, TUNING_SEED)
            e = erwartet_ind[b] + 18432 + vz + 132352        # Gruppen 4.608 x 4 B; Rest: (32.768 + 32.768 + 640) x 2 B
            if info["bytes"]["gesamt"] != e:
                ok = False
                print(f"  FEHLER Bytes {arm} {b} Bit: {info['bytes']['gesamt']} != {e}", flush=True)
    # HV (Handrechnung): Skalen 4.608 Gruppen x 2 B = 9.216; Vorzeichen 512; Codebuch Orbit 64 x 8 x 2 = 1.024, E8 2 B
    hv2 = quantisiere_hv(env.model, env.orig, 2, TUNING_SEED, n_train=3000, iter_orbit=4)
    hv3 = quantisiere_hv(env.model, env.orig, 3, TUNING_SEED, n_train=3000)
    e2 = 73728 + 9216 + 512 + 1024 + 132352
    e3 = 110592 + 9216 + 512 + 2 + 132352
    hvok = hv2["bytes"]["gesamt"] == e2 and hv3["bytes"]["gesamt"] == e3 and hv2["hv"]["modus"] == "orbit8" and hv3["hv"]["modus"] == "e8"
    if not hvok:
        print(f"  FEHLER HV-Bytes: {hv2['bytes']['gesamt']} (erw. {e2}), {hv3['bytes']['gesamt']} (erw. {e3})", flush=True)
    ok &= hvok
    for rate_, hv_ in ((2, hv2), (3, hv3)):                  # Qualität: relativer MSE der Gewichte (Orbit ~ -10,6 dB, E8-3-Bit besser)
        rel = []
        for li, kurz, _, mod in lineare(env.model):
            W0 = env.orig[(li, kurz)]
            rel.append(float((mod.weight.detach() - W0).pow(2).sum() / W0.pow(2).sum()))
        # nach dem zweiten Aufruf stehen die 3-Bit-Gewichte im Modell; 2 Bit nur für den letzten Aufruf prüfbar
        break
    rel3 = float(np.mean(rel))
    gut = rel3 < 0.1                                         # 3 Bit E8: < 10 % relativer Fehler (erwartet ~ 3 %)
    ok &= gut
    print(f"  HV E8 3 Bit relativer Gewichtsfehler {rel3:.3f}: {'ok' if gut else 'FEHLER'}", flush=True)
    env.zuruecksetzen()
    quantisiere_hv(env.model, env.orig, 2, TUNING_SEED, n_train=3000, iter_orbit=4)
    rel2 = float(np.mean([float((mod.weight.detach() - env.orig[(li, kurz)]).pow(2).sum() / env.orig[(li, kurz)].pow(2).sum())
                          for li, kurz, _, mod in lineare(env.model)]))
    gut = rel2 < 0.2                                         # 2 Bit Orbit-8D: ~ 0,09 erwartet
    ok &= gut
    print(f"  HV Orbit-8D 2 Bit relativer Gewichtsfehler {rel2:.3f}: {'ok' if gut else 'FEHLER'}", flush=True)
    env.zuruecksetzen()
    bf = bytes_zaehlung([], *parameterzahlen(env.model), "F", 16)["gesamt"]
    ok &= bf == 2 * (294912 + 66176)
    print(f"  Bytezählung gegen Handrechnung (z.B. G 2 Bit = 224.512, HG 2 Bit = 225.024, HV 2 Bit = 216.832, F = {bf}): {'ok' if ok else 'FEHLER'}", flush=True)
    return bool(ok)


def _vortest_modell():
    """NK, Drehung ohne Quantisierung, Laufzeit-Drehung, Wortvervollständigung, Wiederaufnahme, Gesamtlauf auf dem Tuning-Seed."""
    ok = True
    env = _winzig_umgebung()
    nll_f = nll_test(env.model, env.test)
    ok &= nll_f < math.log(256) - 0.5                        # Winzigmodell hat etwas gelernt
    # NK: Identitätsdrehung + GPTQ bitgleich G
    hs = env.hess(TUNING_SEED)
    quantisiere(env.model, env.orig, "G", 2, hs, TUNING_SEED)
    wg = [m.weight.clone() for *_, m in lineare(env.model)]
    env.zuruecksetzen()
    quantisiere(env.model, env.orig, "ID", 2, hs, TUNING_SEED)
    nk = all(torch.equal(a, m.weight) for a, (*_, m) in zip(wg, lineare(env.model)))
    env.zuruecksetzen()
    print(f"  NK Identitätsdrehung + GPTQ bitgleich G: {'ok' if nk else 'FEHLER'}", flush=True)
    ok &= nk
    # Drehung ohne Quantisierung (Hadamard 128 = 2^7, dicht, Kronecker d=192)
    for kind_arm, mk in (("HG", dict()), ("ZG", dict()), ("HG", dict(d=192, f=384, heads=3, kv=3))):
        e2 = env if not mk else _winzig_umgebung(train=False, n_woerter=4, **mk)
        n0 = nll_test(e2.model, e2.test)
        quantisiere(e2.model, e2.orig, kind_arm, 0, None, TUNING_SEED)
        n1 = nll_test(e2.model, e2.test)
        e2.zuruecksetzen()
        good = abs(n1 - n0) < 1e-3
        ok &= good
        print(f"  Drehung ohne Quantisierung {kind_arm} {'Kronecker d=192' if mk else 'd=128'}: |Delta NLL| = {abs(n1 - n0):.2e}: {'ok' if good else 'FEHLER'}",
              flush=True)
    # Laufzeit-Drehung gleich gefaltet
    info = quantisiere(env.model, env.orig, "HG", 2, hs, TUNING_SEED, behalte_rot=True)
    a = nll_test(env.model, env.test)
    alt = laufzeit_drehung_einsetzen(env.model, info["rot"])
    b = nll_test(env.model, env.test)
    laufzeit_drehung_entfernen(alt)
    env.zuruecksetzen()
    good = abs(a - b) < 1e-3
    ok &= good
    print(f"  Laufzeit-Drehung (schnelle WHT) gegen gefaltete Gewichte: |Delta NLL| = {abs(a - b):.2e}: {'ok' if good else 'FEHLER'}", flush=True)
    # Wortvervollständigung: kleines Modell kann den Wortschatz; F soll deutlich über Zufall liegen
    w = wort_genauigkeit(env.model, env.tok, env.texte, env.woerter)
    ok &= len(env.woerter) > 10 and w > 0.2
    print(f"  Wortvervollständigung F (Winzigmodell, {len(env.woerter)} Wörter): {w:.2f}", flush=True)
    # Wiederaufnahme + Gesamtlauf auf dem Tuning-Seed (alle Arme, 2 und 4 Bit)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        pfad = Path(tmp) / "zw.json"
        kennung = {"karte": KARTE, "test": 1}
        aufg = aufgabenliste((TUNING_SEED,), raten=(2,), arme=("G", "HG", "ZG", "R", "HR"))
        try:
            rechne_alle(env, aufg, pfad, kennung, abbruch_nach=2, mit_wort=False, log=lambda *a: None)
            ok = False
        except _Abbruch:
            pass
        n_vor = len(json.loads(pfad.read_text())["zeilen"])
        z2 = rechne_alle(env, aufg, pfad, kennung, mit_wort=False, log=lambda *a: None)
        pfad2 = Path(tmp) / "zw2.json"
        z3 = rechne_alle(env, aufg, pfad2, kennung, mit_wort=False, log=lambda *a: None)
        gleich = n_vor == 2 and len(z2) == len(aufg) and all(abs(z2[k]["nll"] - z3[k]["nll"]) < 1e-9 for k in z3)
        try:
            _lade_zwischen(pfad, {"karte": KARTE, "test": 2})
            gleich = False
        except ValueError:
            pass
        ok &= gleich
        print(f"  Wiederaufnahme (Abbruch nach 2 von {len(aufg)}, danach vollständig, identisch zu ununterbrochen, fremde Kennung abgelehnt): "
              f"{'ok' if gleich else 'FEHLER'}", flush=True)
        # Wiederaufnahme nach Prozessende liefert exakt dieselben NLL wie ein Durchlauf (Quantisierung ist deterministisch)
        r = z2[schluessel("G", 2, TUNING_SEED)]
        ok &= r["bytes"]["gesamt"] == 224512
        zgx = z2[schluessel("ZG", 2, TUNING_SEED)]["bytes"]["gesamt"] == z2[schluessel("HG", 2, TUNING_SEED)]["bytes"]["gesamt"] == 225024
        ok &= zgx
        # Kollapsregel mit echter Entscheidungsdatei im temporären Ordner
        ent = entscheide(env, Path(tmp) / "I-052" / "entscheidungspunkt.json", log=lambda *a: None)
        ok &= ent["rate"] in (2, 3) and (Path(tmp) / "I-052" / "entscheidungspunkt.json").exists()
        ent2 = entscheide(env, Path(tmp) / "I-052" / "entscheidungspunkt.json", log=lambda *a: None)
        ok &= ent2 == ent                                     # festgeschrieben, nicht neu gewürfelt
        print(f"  Gesamtlauf Tuning-Seed (G < R? NLL G {z2[schluessel('G', 2, TUNING_SEED)]['nll']:.3f}, R {z2[schluessel('R', 2, TUNING_SEED)]['nll']:.3f}, "
              f"ZG-Bytes = HG-Bytes: {zgx}); Entscheidungsdatei geschrieben und unveränderlich", flush=True)
    return bool(ok)


def _vortest_urteile():
    ok = True
    seeds = tuple(range(10))
    f = 3.0
    basis = {"R": f + 1.0, "HR": f + 0.8}

    def fall(g_minus_hg=0.05, hg_minus_zg=0.0, sd=0.003, sd2=None, pk_stoer=0.0, rate=2, mu_g=f + 0.4, hg_minus_hv=None):
        mu = {"G": mu_g, "HG": mu_g - g_minus_hg, "ZG": mu_g - g_minus_hg - hg_minus_zg, **basis}
        if hg_minus_hv is not None:
            mu["HV"] = mu["HG"] - hg_minus_hv
        z = _synth_zeilen(seeds, f, mu, sd, rate)
        if pk_stoer:
            for s in seeds:
                z[schluessel("G", 4, s)]["nll"] += pk_stoer
        return auswertung(z, seeds, {"rate": rate})
    erwartet = [
        ("BESSER", fall(0.05)["H1"]["urteil"]), ("KLEIN", fall(0.008, sd=0.0008)["H1"]["urteil"]),
        ("H0", fall(-0.05)["H1"]["urteil"]), ("HU", fall(0.002, sd=0.03)["H1"]["urteil"]),
        ("GLEICHWERTIG", fall(0.05, 0.001, sd=0.0008)["H2"]["urteil"]), ("ZG_BESSER", fall(0.05, 0.06, sd=0.0008)["H2"]["urteil"]),
        ("HG_BESSER", fall(0.05, -0.06, sd=0.0008)["H2"]["urteil"]), ("HU", fall(0.05, 0.015, sd=0.03)["H2"]["urteil"]),
    ]
    for soll, ist in erwartet:
        if soll != ist:
            ok = False
            print(f"  FEHLER Urteil: erwartet {soll}, erhalten {ist}", flush=True)
    for soll, kw in (("BESSER", dict(hg_minus_hv=0.05)), ("KLEIN", dict(hg_minus_hv=0.008, sd=0.0008)),
                     ("H0", dict(hg_minus_hv=-0.05)), ("HU", dict(hg_minus_hv=0.002, sd=0.03))):
        ist = fall(0.05, **kw)["H4"]["urteil"]
        if ist != soll:
            ok = False
            print(f"  FEHLER H4-Urteil: erwartet {soll}, erhalten {ist}", flush=True)
    ok &= fall(0.05)["H4"]["urteil"].startswith("HU (keine HV")
    h = fall(0.05, hg_minus_hv=0.05)                       # Holm über drei Hypothesen: adjustiertes p >= rohes p
    ok &= h["H4"]["p_holm"] >= h["H4"]["p"] and h["H1"]["p_holm"] >= h["H1"]["p"]
    ok &= fall(0.05, pk_stoer=0.2, hg_minus_hv=0.05)["H4"]["urteil"].startswith("HU (PK")
    ok &= hv_modus(2) == "orbit8" and hv_modus(3) == "e8" and hv_modus(2, 7201.0) == "e8"       # Fallback-Regel
    pk = fall(0.05, pk_stoer=0.2)
    ok &= not pk["PK"]["bestanden"] and pk["H1"]["urteil"].startswith("HU") and pk["H2"]["urteil"].startswith("HU")
    drei = fall(0.05, rate=3)
    ok &= drei["entscheidung"]["rate"] == 3 and drei["H1"]["urteil"] == "BESSER"
    ok &= "rho" in fall(0.05)["H3"] and fall(0.05)["PK"]["bestanden"]
    # Kollapsregel 2 -> 3
    k1, k2, k3 = kollapsregel(31.0, 10.0), kollapsregel(29.0, 10.0), kollapsregel(30.0001, 10.0)
    ok &= k1["rate"] == 3 and k1["kollaps"] and k2["rate"] == 2 and not k2["kollaps"] and k3["rate"] == 3
    print(f"  Urteilszweige H1 und H4 BESSER/KLEIN/H0/HU, Holm über 3, HV-Fallback, H2 GLEICHWERTIG/ZG_BESSER/HG_BESSER/HU, PK fällt -> alles HU, Kollapsregel 2->3: "
          f"{'ok' if ok else 'FEHLER'}", flush=True)
    return bool(ok)


def vortest() -> bool:
    """Vortest I-052: nur synthetische Daten, Winzig-Llama (zufällig initialisiert, kurz trainiert) und Tuning-Seed 3290; kein Download."""
    t0 = time.time()
    ok = True
    torch.manual_seed(TUNING_SEED)
    for teil in (_vortest_hadamard, _vortest_gptq, _vortest_positivkontrolle, _vortest_urteile, _vortest_bytes, _vortest_modell):
        r = teil()
        ok &= bool(r)
        if not r:
            print(f"  DURCHGEFALLEN in {teil.__name__}", flush=True)
    print(f"  Vortest I-052: {'bestanden' if ok else 'DURCHGEFALLEN'} ({time.time() - t0:.0f} s)", flush=True)
    return bool(ok)


if __name__ == "__main__":
    befehl = sys.argv[1] if len(sys.argv) > 1 else "vortest"
    if befehl == "vortest":
        sys.exit(0 if vortest() else 1)
    elif befehl == "daten":
        n_t = int(sys.argv[2]) if len(sys.argv) > 2 else N_TEST
        n_p = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
        print(json.dumps({k: v for k, v in baue_daten(n_test=n_t, n_pool=n_p).items() if not k.startswith("artikel")}, indent=1), flush=True)
        os._exit(0)             # der HF-Streaming-Leser hängt sonst beim Beenden
    elif befehl == "rauchtest":
        rauchtest()
    else:
        sys.exit(f"unbekannter Befehl {befehl}: vortest | daten [n_test n_pool] | rauchtest")
