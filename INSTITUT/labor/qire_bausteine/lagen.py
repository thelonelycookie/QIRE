"""Struktur-Lagen (torch nn.Module) für die QIRE-Werkbank: Fastfood, z², Born-Softmax, Strukturkopf,
Floquet-Stapel, Bit-Clifford-Lage. Alle rechnen die Hadamard-Transformation über `fwht.fwht_torch`
(Schmetterlinge, kein dichtes Matmul; Normierung 1/√n, wo nichts anderes gesagt ist).

Wirkung klassisch (I-038): „quanten-inspiriert“, kein Quantenvorteil.

Zählung (METHODIK 2): jede Lage hat `zaehlung()` -> dict(parameter, bytes, ideale_ops, matmul_flops), alles je EINE Eingabezeile
(ein Beispiel / ein Token), Vorwärtsrichtung:
  parameter    lernbare Skalare (requires_grad)
  bytes        gespeicherte Gewichte: Diagonalen/Gewichte fp32 = 4 B, Permutationsindizes int32 = 4 B, feste ±1-Diagonalen 1 Bit
               (Permutationen ließen sich aus dem Seed neu erzeugen; hier konservativ mitgezählt)
  ideale_ops   algorithmisch: Additionen/Subtraktionen der Schmetterlinge (n·log2 n je FWHT) + jede elementweise Operation
               (Vorzeichenwechsel, Multiplikation, Quadrat, Betrag, Normierung) als 1 Operation; Linear: 2·ein·aus (+aus für Bias)
  matmul_flops FLOPs der Matmuls, die in DIESER Umsetzung wirklich laufen (nn.Linear: 2·ein·aus; die FWHT-Teile sind
               Schmetterlinge, also 0). Das Gegenstück „wenn dicht gerechnet“ steht als Zusatzfeld `dicht_aequivalent`
               (2·ein·aus je ersetzter dichter Schicht).
Die Werte werden in den Tests gegen Handrechnung geprüft.

Quellen: Fastfood = Le, Sarlós, Smola (ICML 2013), S H G Π H B; Deep Fried Convnets = Yang u. a. (ICCV 2015); I-044/I-044-v2/v4
(Strukturkopf Ks: Fastfood 1024→4096, trainierte Diagonalen, z², LayerNorm, linear); W04/D8 (1-Bit-Fastfood, Vorzeichen-Eingang,
erkundung/W04.py); Born-Regel p ~ |z|² (I-041); Floquet-Idee P27 (eine Lage periodisch wiederverwendet).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from labor.qire_bausteine.fwht import fwht_torch

_FP32 = 4


def pad2(d: int) -> int:
    """Kleinste Zweierpotenz >= d."""
    return 1 << (int(d) - 1).bit_length()


def _z(parameter=0, bytes_=0.0, ideale_ops=0, matmul_flops=0, dicht_aequivalent=0) -> dict:
    return {"parameter": int(parameter), "bytes": float(bytes_), "ideale_ops": int(ideale_ops),
            "matmul_flops": int(matmul_flops), "dicht_aequivalent": int(dicht_aequivalent)}


def _addiere(*ds) -> dict:
    return {k: sum(d[k] for d in ds) for k in ds[0]}


# ------------------------------------------------------------------ Fastfood
class FastfoodLage(nn.Module):
    """Fastfood-Lage: ersetzt eine dichte Schicht n_ein -> n_aus durch Diagonalen und Hadamard-Transformationen.

    variante="shgphb": y = S H G Π H B x   (Le/Sarlós/Smola 2013), je Block der Breite D = pad2(n_ein); B, G, S lernbar
                       (B ±1, G normal, S Eins), Π feste Zufallspermutation je Block. Parameter 3·m·D.
    variante="hdhd":   y = H D2 H D1 x    (wie struktur_gross.Fastfood, I-044/Ks; gleiche Zufallsfolge bei gleichem
                       Generator -> bitgleiche Ausgabe). Parameter 2·m·D.
    m = ceil(n_aus / D) Blöcke (Original: abgerundet, identisch bei Vielfachen; Ausgabe wird auf n_aus gekürzt; bei n_aus < D wie im Original eine feste Zufallsauswahl idx).
    Eingang mit Nullen auf D aufgefüllt. H ist normiert (1/√D), die Skala von x bleibt im Mittel erhalten (G ~ N(0,1)).
    init="eins": alle Diagonalen = 1 (dann ist die Lage orthogonal: S H G Π H B = H Π H bzw. H H = I, mal S²-Skalierung).
    lernbar=False: Diagonalen als feste Puffer. bias: optionaler Bias der Länge n_aus.
    Kosten je Zeile und Block: shgphb 2·D·log2 D + 3·D, hdhd 2·D·log2 D + 2·D ideale Operationen; 0 Matmul-FLOPs."""

    def __init__(self, n_ein: int, n_aus: int | None = None, variante: str = "shgphb", lernbar: bool = True,
                 init: str = "gauss", seed: int = 0, bias: bool = False, generator: torch.Generator | None = None):
        super().__init__()
        if variante not in ("shgphb", "hdhd"):
            raise ValueError("variante: 'shgphb' oder 'hdhd'")
        if init not in ("gauss", "eins"):
            raise ValueError("init: 'gauss' oder 'eins'")
        self.n_ein = int(n_ein)
        self.D = pad2(n_ein)
        self.n_aus = int(n_aus) if n_aus is not None else self.D
        self.variante = variante
        self.lernbar = lernbar
        self.m = max(1, -(-self.n_aus // self.D))
        gen = generator if generator is not None else torch.Generator().manual_seed(int(seed))
        m, D = self.m, self.D
        pm1 = lambda: (torch.randint(0, 2, (m, D), generator=gen) * 2 - 1).float()

        def reg(name, wert):
            if lernbar:
                setattr(self, name, nn.Parameter(wert))
            else:
                self.register_buffer(name, wert)

        eins = torch.ones(m, D)
        if variante == "hdhd":
            d1, d2 = pm1(), pm1()
            reg("d1", eins.clone() if init == "eins" else d1)
            reg("d2", eins.clone() if init == "eins" else d2)
            self.register_buffer("idx", torch.randperm(D, generator=gen)[:self.n_aus] if self.n_aus < D else torch.arange(0))
            self.register_buffer("perm", torch.arange(0))
        else:
            b = pm1()
            g = torch.randn(m, D, generator=gen)
            reg("b", eins.clone() if init == "eins" else b)
            reg("g", eins.clone() if init == "eins" else g)
            reg("s", eins.clone())
            self.register_buffer("perm", torch.stack([torch.randperm(D, generator=gen) for _ in range(m)]))
            self.register_buffer("idx", torch.arange(0))
        self.bias = nn.Parameter(torch.zeros(self.n_aus)) if bias else None

    # --- Rechnung
    def _block(self, z, vz=None, perm=None):
        """z: (B, m, D). vz: optionale zusätzliche ±1-Diagonale (m,D) auf B bzw. D1 (Floquet); perm: optionaler Zusatz-Index auf Π."""
        if self.variante == "hdhd":
            d1 = self.d1 if vz is None else self.d1 * vz
            z = fwht_torch(z * d1)
            return fwht_torch(z * self.d2)
        b = self.b if vz is None else self.b * vz
        z = fwht_torch(z * b)
        p = self.perm if perm is None else torch.gather(self.perm, 1, perm.expand(self.m, -1) if perm.dim() == 1 else perm)
        z = torch.gather(z, 2, p.unsqueeze(0).expand(z.shape[0], -1, -1))
        z = fwht_torch(z * self.g)
        return z * self.s

    def forward(self, x, vz=None, perm=None):
        kopf = x.shape[:-1]
        if x.shape[-1] != self.n_ein:
            raise ValueError(f"Eingang hat {x.shape[-1]} statt {self.n_ein} Merkmale")
        x = x.reshape(-1, self.n_ein)
        if self.n_ein < self.D:
            x = F.pad(x, (0, self.D - self.n_ein))
        z = self._block(x.unsqueeze(1).expand(-1, self.m, -1), vz, perm).reshape(x.shape[0], self.m * self.D)
        if self.n_aus < self.D and self.variante == "hdhd":
            z = z[:, self.idx]
        else:
            z = z[:, :self.n_aus]
        if self.bias is not None:
            z = z + self.bias
        return z.reshape(*kopf, self.n_aus)

    def matrix(self):
        """Dichte Matrix W (n_aus, n_ein) der Lage (y = x @ W.T) – nur für Tests/Diagnose, ohne Bias."""
        with torch.no_grad():
            return self(torch.eye(self.n_ein)).T.contiguous()

    def zaehlung(self) -> dict:
        D, m = self.D, self.m
        lg = int(math.log2(D))
        if self.variante == "hdhd":
            n_diag, ops = 2 * m * D, m * (2 * D * lg + 2 * D)
            byt = n_diag * _FP32 + (self.n_aus * 4 if self.n_aus < D else 0)
        else:
            n_diag, ops = 3 * m * D, m * (2 * D * lg + 3 * D)
            byt = n_diag * _FP32 + m * D * 4                          # + Permutationen int32
        par = n_diag if self.lernbar else 0
        if self.bias is not None:
            par += self.n_aus
            byt += self.n_aus * _FP32
            ops += self.n_aus
        return _z(par, byt, ops, 0, 2 * self.n_ein * self.n_aus)


# ------------------------------------------------------------------ Aktivierungen
class Z2Aktivierung(nn.Module):
    """z² (elementweises Quadrat; Born-Aktivierung, I-041/I-042). n: optionale Breite nur für die Zählung.
    Kosten: n Multiplikationen, 0 Parameter."""

    def __init__(self, n: int | None = None):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x * x

    def zaehlung(self, n: int | None = None) -> dict:
        n = n if n is not None else self.n
        if n is None:
            raise ValueError("Breite n unbekannt (Konstruktor oder zaehlung(n))")
        return _z(0, 0, n, 0, 0)


class BornSoftmax(nn.Module):
    """Born-Softmax: p_k = z_k² / Σ_j z_j² (Born-Regel statt exp). Stabilisiert:
    z wird vor dem Quadrieren durch max|z| geteilt (p ist skaleninvariant, gleiches Ergebnis, aber kein Überlauf),
    eps im Zähler und Nenner (n·eps) vermeidet 0/0 und log(0). Gradient bei z = 0 ist 0 (z² hat dort Steigung 0).
    log=True gibt log p zurück (für nll_loss). Kosten: |z|, max, Teilen, Quadrat, Summe, Teilen = 5·n ideale Operationen."""

    def __init__(self, dim: int = -1, eps: float = 1e-12, log: bool = False, n: int | None = None):
        super().__init__()
        self.dim, self.eps, self.log, self.n = dim, eps, log, n

    def forward(self, z):
        mx = z.detach().abs().amax(dim=self.dim, keepdim=True).clamp_min(1e-30)
        q = (z / mx) ** 2 + self.eps
        s = q.sum(dim=self.dim, keepdim=True)
        return (q.log() - s.log()) if self.log else q / s

    def zaehlung(self, n: int | None = None) -> dict:
        n = n if n is not None else self.n
        if n is None:
            raise ValueError("Klassenzahl n unbekannt")
        return _z(0, 0, 5 * n, 0, 0)


_AKT = {"z2": lambda x: x * x, "abs": torch.abs, "relu": F.relu, "keine": lambda x: x}
_AKT_OPS = {"z2": 1, "abs": 1, "relu": 1, "keine": 0}


def _ln_ops(n: int) -> int:
    """LayerNorm ohne Parameter: Mittel (n), Varianz (2n), Normieren (2n) = 5n Operationen."""
    return 5 * n


# ------------------------------------------------------------------ Strukturkopf
class StrukturKopf(nn.Module):
    """Strukturkopf wie I-044-v4 (Ks): Fastfood n_ein -> n_breit (trainierte Diagonalen) -> z² -> LayerNorm (ohne Parameter)
    -> linear n_breit -> n_klassen. Kompatibel zu struktur_tief.Netz(„Ks“).breit/.kopf: Attribute `breit` (FastfoodLage, Variante
    „hdhd“) und `kopf` (nn.Linear); bei gleichem Seed ist die breite Schicht bitgleich zu struktur_tief.Breit (Generator seed·31 + N).
    Parameter für 1024 -> 4096 -> 10: 2·4·1024 + 4096·10 + 10 = 49.162 (I-044: ≈ 49 k).
    variante="shgphb" nimmt stattdessen die volle Fastfood-Folge S H G Π H B. akt: z2 | abs | relu | keine."""

    def __init__(self, n_ein: int, n_breit: int, n_klassen: int, akt: str = "z2", variante: str = "hdhd",
                 lernbar: bool = True, seed: int = 0):
        super().__init__()
        if akt not in _AKT:
            raise ValueError(f"akt muss in {sorted(_AKT)} liegen")
        self.akt, self.n_breit = akt, int(n_breit)
        gen = torch.Generator().manual_seed(int(seed) * 31 + int(n_breit))     # wie struktur_tief.Breit (i = 0)
        self.breit = FastfoodLage(n_ein, n_breit, variante=variante, lernbar=lernbar, generator=gen)
        self.kopf = nn.Linear(n_breit, n_klassen)

    def forward(self, x):
        z = _AKT[self.akt](self.breit(x))
        z = F.layer_norm(z, z.shape[-1:])
        return self.kopf(z)

    def zaehlung(self) -> dict:
        N, k = self.n_breit, self.kopf.out_features
        lin = _z(N * k + k, (N * k + k) * _FP32, 2 * N * k + k, 2 * N * k, 0)
        akt = _z(0, 0, _AKT_OPS[self.akt] * N + _ln_ops(N), 0, 0)
        return _addiere(self.breit.zaehlung(), akt, lin)


# ------------------------------------------------------------------ Floquet-Stapel
class FloquetStapel(nn.Module):
    """P27: L Lagen aus EINEM Gewichtssatz (Fastfood n -> n, Parameter 3·n unabhängig von L) mit periodischer Änderung:
    Lage l (t = l mod T) benutzt das Vorzeichenmuster σ_t auf B (σ_0 = 1) und die Permutation Π∘τ_t (τ_0 = Identität);
    σ_t, τ_t sind feste Zufallsmuster mit Periode T („Floquet-Takt“). Nach jeder Lage: Aktivierung (z² | abs | relu | keine),
    LayerNorm ohne Parameter (norm=True), optional Residual (x + f(x)).
    Parameter: nur der geteilte Fastfood-Satz. Kosten: L · (Fastfood + Aktivierung + LayerNorm) ideale Operationen,
    dichtes Gegenstück: L dichte n×n-Schichten (dicht_aequivalent = L·2n²). Muster-Bytes: T·(n Bit + n·4 B)."""

    def __init__(self, n: int, L: int, T: int = 2, akt: str = "z2", norm: bool = True, residual: bool = False, seed: int = 0):
        super().__init__()
        if akt not in _AKT:
            raise ValueError(f"akt muss in {sorted(_AKT)} liegen")
        self.n, self.L, self.T, self.akt, self.norm, self.residual = int(n), int(L), int(T), akt, norm, residual
        self.kern = FastfoodLage(n, n, variante="shgphb", seed=seed)
        D = self.kern.D
        gen = torch.Generator().manual_seed(int(seed) + 7919)
        sig = (torch.randint(0, 2, (self.T, 1, D), generator=gen) * 2 - 1).float()
        sig[0] = 1.0
        tau = torch.stack([torch.arange(D)] + [torch.randperm(D, generator=gen) for _ in range(self.T - 1)])
        self.register_buffer("sig", sig)
        self.register_buffer("tau", tau)

    def forward(self, x):
        for l in range(self.L):
            t = l % self.T
            y = self.kern(x, vz=self.sig[t], perm=self.tau[t])
            y = _AKT[self.akt](y)
            if self.norm:
                y = F.layer_norm(y, y.shape[-1:])
            x = x + y if self.residual else y
        return x

    def zaehlung(self) -> dict:
        n, D = self.n, self.kern.D
        kz = self.kern.zaehlung()
        je_lage = kz["ideale_ops"] + _AKT_OPS[self.akt] * n + (_ln_ops(n) if self.norm else 0) + (n if self.residual else 0)
        return _z(kz["parameter"], kz["bytes"] + self.T * (D / 8 + D * 4), self.L * je_lage, 0, self.L * 2 * n * n)


# ------------------------------------------------------------------ Bit-Clifford-Lage
class _VorzeichenSTE(torch.autograd.Function):
    """sign mit 0 -> +1; Rückwärts: Durchreichen, wo |x| <= 1 (Straight-Through, wie Binärnetze)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.where(x < 0, -torch.ones_like(x), torch.ones_like(x))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * (x.abs() <= 1).to(g.dtype)


def popcount_referenz(s) -> list:
    """Popcount-Äquivalent der (unnormierten) Hadamard-Stufe auf einem ±1-Vektor s der Länge D (D Zweierpotenz):
    z_i = D − 2·popcount(Zeile_i XOR Bits(s)), Zeile_i[j] = Parität von (i AND j), Bits(s)[j] = (s_j < 0).
    Reines Ganzzahl-/Bit-Verfahren (int.bit_count); gleich H·s. Nur Referenz für Tests (O(D²))."""
    D = len(s)
    sbits = sum(1 << j for j in range(D) if s[j] < 0)
    out = []
    for i in range(D):
        zeile = sum(1 << j for j in range(D) if (i & j).bit_count() & 1)
        out.append(D - 2 * (zeile ^ sbits).bit_count())
    return out


class BitCliffordLage(nn.Module):
    """Bit-Clifford-Lage (D8/W04, 1-Bit-Fastfood): Eingang nur als Vorzeichen s = sign(x) ∈ {±1}, feste ±1-Diagonalen,
    unnormierte Hadamard-Stufen (nur Vorzeichenwechsel und Additionen), Ausgabe |z| (≡ Born-Quadrat ohne Multiplikation).
    Nur H und Z (Pauli) = Clifford-Schaltkreis, klassisch simulierbar („ohne Magie“).
    Rechnung: s -> D1·s -> H -> [zwei_stufen: D2· -> H] -> ausgabe (abs | z2 | roh). Die erste Stufe ist exakt
    z_i = D − 2·popcount(Zeile_i XOR Bits(D1·s)) (Popcount-Äquivalent, `popcount_referenz`); alle Werte sind ganze Zahlen
    (exakt in float32 bis 2^24). Auffüllen auf D mit +1. m = ceil(n_aus/D) Blöcke mit eigenen Diagonalen, Ausgabe auf n_aus gekürzt.
    lernbar=True: Diagonalen als Latentgewichte, Vorzeichen per Straight-Through (Gradient fließt); sonst feste Puffer.
    Eingang: Gradient per Straight-Through (|x| <= 1). Kosten je Zeile: D (sign) + m·[ (D + D·log2 D)·Stufen + D (Ausgabe) ],
    0 Multiplikationen im Sinne echter Multiplikationen. Bytes im Einsatz: Diagonalen als Bits (m·D·Stufen/8)."""

    def __init__(self, n_ein: int, n_aus: int | None = None, zwei_stufen: bool = True, ausgabe: str = "abs",
                 lernbar: bool = False, seed: int = 0):
        super().__init__()
        if ausgabe not in ("abs", "z2", "roh"):
            raise ValueError("ausgabe: abs | z2 | roh")
        self.n_ein, self.D = int(n_ein), pad2(n_ein)
        self.n_aus = int(n_aus) if n_aus is not None else self.D
        self.m = max(1, -(-self.n_aus // self.D))
        self.zwei_stufen, self.ausgabe, self.lernbar = zwei_stufen, ausgabe, lernbar
        gen = torch.Generator().manual_seed(int(seed))
        v = lambda: (torch.randint(0, 2, (self.m, self.D), generator=gen) * 2 - 1).float()
        d1, d2 = v(), v()
        for name, w in (("d1", d1), ("d2", d2)):
            if name == "d2" and not zwei_stufen:
                break
            if lernbar:
                setattr(self, name, nn.Parameter(w))
            else:
                self.register_buffer(name, w)

    def forward(self, x):
        if x.shape[-1] != self.n_ein:
            raise ValueError(f"Eingang hat {x.shape[-1]} statt {self.n_ein} Merkmale")
        kopf = x.shape[:-1]
        x = x.reshape(-1, self.n_ein)
        s = _VorzeichenSTE.apply(x)
        if self.n_ein < self.D:
            s = F.pad(s, (0, self.D - self.n_ein), value=1.0)
        vz = (lambda d: _VorzeichenSTE.apply(d)) if self.lernbar else (lambda d: d)
        z = fwht_torch(s.unsqueeze(1) * vz(self.d1), normiert=False)
        if self.zwei_stufen:
            z = fwht_torch(z * vz(self.d2), normiert=False)
        z = z.reshape(x.shape[0], self.m * self.D)[:, :self.n_aus]
        if self.ausgabe == "abs":
            z = z.abs()
        elif self.ausgabe == "z2":
            z = z * z
        return z.reshape(*kopf, self.n_aus)

    def zaehlung(self) -> dict:
        D, m, st = self.D, self.m, (2 if self.zwei_stufen else 1)
        lg = int(math.log2(D))
        ops = D + m * ((D + D * lg) * st + (D if self.ausgabe != "roh" else 0))
        par = st * m * D if self.lernbar else 0
        byt = math.ceil(st * m * D / 8)
        return _z(par, byt, ops, 0, 2 * self.n_ein * self.n_aus)
