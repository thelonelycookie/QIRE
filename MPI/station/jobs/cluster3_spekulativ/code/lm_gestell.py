"""lm_gestell: kleines Byte-Sprachmodell-Prüfgestell (torch, CPU) für Cluster 1 und 3
(Low-Bit-LM, spekulatives Dekodieren, Frühausstieg, MoE). Kein Training über ein paar Schritte hinaus;
Rechnen und Zählen, nicht Messen (METHODIK 2: Kosten als Zählfunktionen).

Inhalt
  MiniLM / MiniKonfig     Byte-Vokabular (256), austauschbare FFN ('dicht' | 'fastfood' | 'niedrigrang' | 'moe'),
                          Aktivierung ('gelu' | 'z2'), Frühausstiegs-Köpfe je Lage (gebundene Einbettung, eigene LayerNorm).
  MoEFFN                  Top-k-Experten, Router 'softmax' oder 'born' (p ~ z^2 + eps); Zählung aktiver Parameter und Bytes.
  token_pro_s_schaetzung  Bandbreitenmodell (Pi: Token/s <= Bandbreite / gelesene Bytes je Token).
  entwurf / pruefen       Spekulatives Dekodieren (Leviathan et al. 2023, Chen et al. 2023), Verteilung exakt erhalten.
  spek_schritt            Reiner Verteilungs-Kern der Annahme/Ablehnung (für Monte-Carlo-Tests).
  fruehausstieg_*         Schwellen über Softmax- bzw. Born-Sicherheit, ehrliche FLOP-Zählung (Köpfe mitgezählt).
  quantisiere_modell      Hook: alle nn.Linear über eine Quantisierungsfunktion W -> W_hat ersetzen (später rotation_quant).
  bpc_aus_logits / bpc / token_pro_s_messung   Bewertung.
  lade_bytes              Datenlader (UD_German-GSD über abteilungen.struktur_sprache.daten, wie _w3lm2/I-045).

Wiederverwendet bzw. angelehnt: erkundung/_w3lm.py (BornAusgabe: log(z^2+eps), so dass cross_entropy = -log p_Born;
Zählung lage_flops), erkundung/_w3lm2.py (bpc = Bits / Bytes, hadamard), I-045-Bytemodell (Vokabular 256, gebundene Einbettung).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS_BORN = 1e-4
V_BYTE = 256


# ------------------------------------------------------------------ Hilfen
def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normierte Walsh-Hadamard-Transformation über die letzte Achse (Länge 2^k), O(d log d). H ist symmetrisch, H H = I.
    Kosten: d*log2(d) Additionen je Vektor."""
    d = x.shape[-1]
    assert d & (d - 1) == 0, "Länge muss Zweierpotenz sein"
    sh = x.shape
    y = x.reshape(-1, d)
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a, b = y[:, :, 0], y[:, :, 1]
        y = torch.stack([a + b, a - b], dim=2)
        h *= 2
    return (y.reshape(sh)) / math.sqrt(d)


def born_log(z: torch.Tensor, eps: float = EPS_BORN) -> torch.Tensor:
    """Born-'Logits' q = log(z^2 + eps): softmax(q) = (z^2+eps)/Summe (wie _w3lm.BornAusgabe, beta = s = 1)."""
    return torch.log(z * z + eps)


def _akt(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if name == "gelu":
        return F.gelu
    if name == "z2":
        return lambda z: z * z          # quanten-inspiriert: Längenquadrat statt GELU (vgl. Lagen z^2)
    raise ValueError(name)


# ------------------------------------------------------------------ FFN-Varianten
class FastfoodLinear(nn.Module):
    """Fastfood-Abbildung (Le, Sarlós, Smola 2013): W x ~ S H G P H B x, Blöcke d x d, m = d_aus/d Blöcke gestapelt.
    Gelernt: B, G, S (je d je Block). P fest (Zufallspermutation). Voraussetzung: d_ein = d Zweierpotenz, d_aus = m*d.
    Parameter: 3*d*m (statt d_ein*d_aus); FLOPs ~ m*(2 d log2 d + 4 d)."""

    def __init__(self, d_ein: int, d_aus: int, seed: int = 0):
        super().__init__()
        assert d_aus % d_ein == 0 and d_ein & (d_ein - 1) == 0
        self.d, self.m = d_ein, d_aus // d_ein
        g = torch.Generator().manual_seed(seed)
        self.B = nn.Parameter(torch.where(torch.rand(self.m, self.d, generator=g) < .5, -1., 1.))
        self.G = nn.Parameter(torch.randn(self.m, self.d, generator=g))
        self.S = nn.Parameter(torch.ones(self.m, self.d))
        self.register_buffer("P", torch.stack([torch.randperm(self.d, generator=g) for _ in range(self.m)]))

    def forward(self, x):
        y = fwht(x.unsqueeze(-2) * self.B)                           # (..., m, d)
        y = torch.gather(y, -1, self.P.expand(*y.shape[:-2], -1, -1))
        y = fwht(y * self.G) * self.S
        return y.reshape(*x.shape[:-1], self.m * self.d)

    def zaehle_param(self) -> int:
        return 3 * self.m * self.d

    def zaehle_flops(self) -> int:
        return int(self.m * (2 * self.d * math.log2(self.d) + 4 * self.d))


class _Abschneiden(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):
        return x[..., :self.d]


def _linear(art: str, d_ein: int, d_aus: int, rang: int, seed: int) -> nn.Module:
    if art == "fastfood":
        return FastfoodLinear(d_ein, d_aus, seed)
    if art == "niedrigrang":
        return nn.Sequential(nn.Linear(d_ein, rang, bias=False), nn.Linear(rang, d_aus))
    return nn.Linear(d_ein, d_aus)


def _flops_modul(m: nn.Module) -> int:
    """2*Gewichte je nn.Linear, Fastfood nach eigener Zählung."""
    f = 0
    for s in m.modules():
        if isinstance(s, nn.Linear):
            f += 2 * s.weight.numel()
        elif isinstance(s, FastfoodLinear):
            f += s.zaehle_flops()
    return f


class DichtFFN(nn.Module):
    """FFN d -> h -> d. art: 'dicht' | 'fastfood' | 'niedrigrang' (rang). Aktivierung 'gelu' | 'z2'."""

    def __init__(self, d, h, art="dicht", akt="gelu", rang=8, seed=0):
        super().__init__()
        self.auf = _linear(art, d, h, rang, seed)
        if art == "fastfood":      # h -> h (Fastfood-Block) und die ersten d Ausgaben behalten (Abschneiden, wie bei Fastfood üblich)
            self.ab = nn.Sequential(FastfoodLinear(h, h, seed + 1), _Abschneiden(d))
        else:
            self.ab = _linear(art, h, d, rang, seed + 1)
        self.akt = _akt(akt)

    def forward(self, x):
        return self.ab(self.akt(self.auf(x)))

    def flops_je_token(self) -> int:
        return _flops_modul(self)

    def param_aktiv(self) -> int:
        return sum(p.numel() for p in self.parameters())


class MoEFFN(nn.Module):
    """Mixture-of-Experts-FFN: n_exp Experten (je d -> h -> d), Router z = x Wr, Top-k je Token.
    router='softmax': p = softmax(z).  router='born': p_i = (z_i^2+eps)/Summe (Born-Regel, vgl. Gewicht ~ Betragsquadrat).
    Gewichte der gewählten k werden renormiert. Nur Top-k-Experten werden gerechnet.
    Zählung: aktive Parameter und gelesene Gewichts-Bytes je Token (bei `bits` Bit je Gewicht; Router immer gelesen)."""

    def __init__(self, d, h, n_exp=4, k=1, router="softmax", akt="gelu", seed=0):
        super().__init__()
        assert router in ("softmax", "born") and 1 <= k <= n_exp
        self.d, self.h, self.n_exp, self.k, self.router = d, h, n_exp, k, router
        self.wr = nn.Linear(d, n_exp, bias=False)
        self.exp = nn.ModuleList([DichtFFN(d, h, "dicht", akt, seed=seed + i) for i in range(n_exp)])
        self.akt = akt
        self.letzte_last: Optional[torch.Tensor] = None     # Token je Experte im letzten Aufruf

    def router_p(self, x):
        z = self.wr(x)
        return F.softmax(z, -1) if self.router == "softmax" else (z * z + EPS_BORN) / (z * z + EPS_BORN).sum(-1, keepdim=True)

    def forward(self, x):
        sh = x.shape
        xf = x.reshape(-1, sh[-1])
        p = self.router_p(xf)
        w, idx = p.topk(self.k, -1)
        w = w / w.sum(-1, keepdim=True)
        out = torch.zeros_like(xf)
        last = torch.zeros(self.n_exp, dtype=torch.long)
        for e in range(self.n_exp):
            m = (idx == e)
            tok = m.any(-1).nonzero(as_tuple=True)[0]
            last[e] = len(tok)
            if len(tok) == 0:
                continue
            we = (w * m)[tok].sum(-1, keepdim=True)
            out[tok] += we * self.exp[e](xf[tok])
        self.letzte_last = last
        return out.reshape(sh)

    # Zählung ---------------------------------------------------------------
    def param_je_experte(self) -> int:
        return sum(p.numel() for p in self.exp[0].parameters())

    def param_gesamt(self) -> int:
        return self.wr.weight.numel() + self.n_exp * self.param_je_experte()

    def param_aktiv(self) -> int:
        """Aktive Parameter je Token: Router + k Experten."""
        return self.wr.weight.numel() + self.k * self.param_je_experte()

    def bytes_je_token(self, bits: float = 16) -> float:
        """Gelesene Gewichtsbytes je Token (Batch 1, Dekodierung): aktive Parameter * bits / 8."""
        return self.param_aktiv() * bits / 8

    def flops_je_token(self) -> int:
        return 2 * self.wr.weight.numel() + self.k * self.exp[0].flops_je_token()


def token_pro_s_schaetzung(bytes_pro_token: float, bandbreite_gbs: float) -> float:
    """Bandbreitenmodell (speichergebundene Dekodierung, Batch 1, z. B. Raspberry Pi): obere Schranke
    Token/s = Bandbreite / gelesene Bytes je Token. bandbreite_gbs in GB/s (1e9 Byte/s)."""
    return bandbreite_gbs * 1e9 / bytes_pro_token


# ------------------------------------------------------------------ Modell
@dataclass
class MiniKonfig:
    d: int = 64
    lagen: int = 4
    koepfe: int = 4
    ffn_faktor: int = 4
    ffn: str = "dicht"            # 'dicht' | 'fastfood' | 'niedrigrang' | 'moe'
    akt: str = "gelu"             # 'gelu' | 'z2'
    rang: int = 8
    n_exp: int = 4
    top_k: int = 1
    router: str = "softmax"       # 'softmax' | 'born'
    ctx: int = 64
    fruehkoepfe: bool = True      # Ausgabekopf (LN + gebundene Einbettung) an jeder Lage
    seed: int = 0
    vokabular: int = V_BYTE


class Lage(nn.Module):
    def __init__(self, c: MiniKonfig, i: int):
        super().__init__()
        d, h = c.d, c.d * c.ffn_faktor
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.kp = c.koepfe
        if c.ffn == "moe":
            self.ffn = MoEFFN(d, h, c.n_exp, c.top_k, c.router, c.akt, seed=c.seed + 100 * i)
        else:
            self.ffn = DichtFFN(d, h, c.ffn, c.akt, c.rang, seed=c.seed + 100 * i)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1)
        q, k, v = (t.reshape(B, T, self.kp, d // self.kp).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d)
        x = x + self.proj(a)
        return x + self.ffn(self.n2(x))


class MiniLM(nn.Module):
    """Byte-LM: Einbettung (gebunden mit Ausgabe) + Positionseinbettung, `lagen` Pre-LN-Lagen, Kopf je Lage (LN + E^T).
    forward(idx) -> Logits der letzten Lage (B,T,V); forward_alle(idx) -> Liste der Logits je Lage (für Frühausstieg)."""

    def __init__(self, c: MiniKonfig = MiniKonfig()):
        super().__init__()
        torch.manual_seed(c.seed)
        self.c = c
        self.emb = nn.Embedding(c.vokabular, c.d)
        self.pos = nn.Embedding(c.ctx, c.d)
        self.lagen = nn.ModuleList([Lage(c, i) for i in range(c.lagen)])
        self.kopf_ln = nn.ModuleList([nn.LayerNorm(c.d) for _ in range(c.lagen if c.fruehkoepfe else 1)])
        nn.init.normal_(self.emb.weight, std=0.02)       # GPT-2-Konvention: Start nahe Gleichverteilung (bpc ~ 8)
        nn.init.normal_(self.pos.weight, std=0.02)

    def _kopf(self, h, i):
        ln = self.kopf_ln[i] if self.c.fruehkoepfe else self.kopf_ln[0]
        return ln(h) @ self.emb.weight.T

    def forward_alle(self, idx):
        T = idx.shape[1]
        x = self.emb(idx) + self.pos(torch.arange(T))
        out = []
        for i, L in enumerate(self.lagen):
            x = L(x)
            if self.c.fruehkoepfe or i == len(self.lagen) - 1:
                out.append(self._kopf(x, i))
        return out

    def forward(self, idx):
        return self.forward_alle(idx)[-1]

    # Zählung ---------------------------------------------------------------
    def flops_lage(self, i: int = 0, ctx: Optional[int] = None) -> int:
        """FLOPs je Token einer Lage: qkv 6d^2, proj 2d^2, Attention 4*(ctx/2)*d (wie _w3lm.lage_flops) + FFN."""
        d = self.c.d
        ctx = ctx or self.c.ctx
        return 8 * d * d + 4 * (ctx // 2) * d + self.lagen[i].ffn.flops_je_token()

    def flops_kopf(self) -> int:
        return 2 * self.c.vokabular * self.c.d

    def flops_voll(self) -> int:
        return sum(self.flops_lage(i) for i in range(self.c.lagen)) + self.flops_kopf()

    def param_aktiv_lage(self, i: int) -> int:
        f = self.lagen[i].ffn
        pf = f.param_aktiv() if hasattr(f, "param_aktiv") else 0
        return 4 * self.c.d ** 2 + pf

    def bytes_je_token(self, bits: float = 16, bits_emb: float = 16) -> float:
        """Gelesene Gewichts-Bytes je Token bei Batch-1-Dekodierung (aktive Parameter der Lagen + Einbettungs-/Ausgabematrix)."""
        p = sum(self.param_aktiv_lage(i) for i in range(self.c.lagen))
        return p * bits / 8 + self.c.vokabular * self.c.d * bits_emb / 8


def kurz_trainieren(modell: MiniLM, text: torch.Tensor, schritte: int = 20, batch: int = 4, lr: float = 3e-3, seed: int = 0):
    """Nur Rauchtest-Training (wenige Schritte, Adam). KEIN Messlauf."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(modell.parameters(), lr=lr)
    ctx = modell.c.ctx
    offs = torch.arange(ctx)
    for _ in range(schritte):
        i = torch.randint(0, len(text) - ctx - 1, (batch,), generator=g)
        x, y = text[i[:, None] + offs].long(), text[i[:, None] + offs + 1].long()
        l = sum(F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1)) for z in modell.forward_alle(x))
        opt.zero_grad()
        l.backward()
        opt.step()
    return float(l)


# ------------------------------------------------------------------ Bewertung
def bpc_aus_logits(logits: torch.Tensor, ziel: torch.Tensor, bytes_je_ziel: Optional[torch.Tensor] = None) -> float:
    """bpc = Summe(-log2 p(Ziel)) / Anzahl Bytes (bei Byte-Modell: Anzahl Ziele). logits (...,V), ziel (...)."""
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ziel.reshape(-1), reduction="sum") / math.log(2)
    n = ziel.numel() if bytes_je_ziel is None else float(bytes_je_ziel.sum())
    return float(nll) / n


@torch.no_grad()
def bpc(modell: nn.Module, text: torch.Tensor, ctx: Optional[int] = None, bs: int = 16, max_fenster: Optional[int] = None) -> float:
    """bpc auf nicht überlappenden Fenstern (wie _w3lm2.auswerten); text: Byte-Tensor."""
    ctx = ctx or modell.c.ctx
    t = text.long()
    n = (len(t) - 1) // ctx
    if max_fenster:
        n = min(n, max_fenster)
    x, y = t[:n * ctx].reshape(n, ctx), t[1:n * ctx + 1].reshape(n, ctx)
    modell.eval()
    s = 0.0
    for i in range(0, n, bs):
        lg = modell(x[i:i + bs])
        s += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[i:i + bs].reshape(-1), reduction="sum"))
    return s / math.log(2) / y.numel()


@torch.no_grad()
def token_pro_s_messung(modell: MiniLM, n_token: int = 32, ctx: int = 32, wiederholungen: int = 3) -> float:
    """Mikromessung (1 Thread, Zufallskontext): Token/s bei naiver Dekodierung (jeweils volle Vorwärtsrechnung, ohne KV-Cache).
    Nur zum Vergleich gleich gebauter Modelle, kein Absolutwert."""
    torch.set_num_threads(1)
    modell.eval()
    idx = torch.randint(0, modell.c.vokabular, (1, ctx))
    best = 0.0
    for _ in range(wiederholungen):
        t0 = time.perf_counter()
        x = idx
        for _ in range(n_token):
            nxt = modell(x[:, -modell.c.ctx:])[:, -1].argmax(-1, keepdim=True)
            x = torch.cat([x, nxt], 1)
        best = max(best, n_token / (time.perf_counter() - t0))
    return best


def lade_bytes(klein: bool = True):
    """(train, val, test) als uint8-Tensoren: UD_German-GSD über abteilungen.struktur_sprache.daten (klein = Rauchtest-Ausschnitt).
    Wirft FileNotFoundError/Importfehler, wenn die Daten fehlen."""
    import sys
    from pathlib import Path
    ins = str(Path(__file__).resolve().parents[2])
    if ins not in sys.path:
        sys.path.insert(0, ins)
    from abteilungen.struktur_sprache import daten
    return daten(klein)


# ------------------------------------------------------------------ Spekulatives Dekodieren
def spek_schritt(p: torch.Tensor, q: torch.Tensor, x: int, u: float, gen: torch.Generator):
    """Ein Annahme-/Ablehnungsschritt (Leviathan et al. 2023, Alg. 1; Chen et al. 2023): Entwurfstoken x ~ q.
    Annahme mit Wahrscheinlichkeit min(1, p[x]/q[x]) (u ~ U(0,1)); sonst Neuziehen aus norm(max(p - q, 0)).
    Die Ausgabe ist exakt p-verteilt. Rückgabe (token, angenommen)."""
    if u < min(1.0, float(p[x] / q[x])):
        return x, True
    r = (p - q).clamp(min=0)
    r = r / r.sum()
    return int(torch.multinomial(r, 1, generator=gen)), False


@torch.no_grad()
def _verteilung(modell, ids: torch.Tensor, temperatur: float = 1.0):
    """Verteilungen für alle Positionen (T,V) der Kontexte ids (1,T)."""
    lg = modell(ids[:, -modell.c.ctx:])[0] / temperatur
    return F.softmax(lg, -1)


@torch.no_grad()
def entwurf(model_klein, kontext: torch.Tensor, gamma: int, gen: torch.Generator, temperatur: float = 1.0):
    """Entwurf: das kleine Modell zieht gamma Token autoregressiv. kontext (1,T). Rückgabe (tokens (gamma,), q (gamma,V))."""
    x, toks, qs = kontext, [], []
    for _ in range(gamma):
        q = _verteilung(model_klein, x, temperatur)[-1]
        t = int(torch.multinomial(q, 1, generator=gen))
        toks.append(t)
        qs.append(q)
        x = torch.cat([x, torch.tensor([[t]])], 1)
    return torch.tensor(toks), torch.stack(qs)


@torch.no_grad()
def pruefen(model_gross, kontext: torch.Tensor, tokens: torch.Tensor, q: torch.Tensor, gen: torch.Generator, temperatur: float = 1.0):
    """Prüfen: EIN Vorwärtslauf des großen Modells über Kontext + Entwurf liefert p an allen gamma+1 Stellen.
    Token werden der Reihe nach angenommen/abgelehnt (spek_schritt); beim ersten Ablehnen endet die Runde mit dem Ersatztoken,
    sind alle angenommen, gibt es einen Bonus-Token aus p an der letzten Stelle.
    Rückgabe (neue Token (Liste), n_angenommen). Ausgabeverteilung = die des großen Modells (exakt)."""
    gamma = len(tokens)
    T = kontext.shape[1]
    ids = torch.cat([kontext, tokens[None]], 1)
    p_alle = _verteilung(model_gross, ids, temperatur)[-(gamma + 1):]     # Stelle j gehört zu Token j
    neu, n_ok = [], 0
    for j in range(gamma):
        t, ok = spek_schritt(p_alle[j], q[j], int(tokens[j]), float(torch.rand((), generator=gen)), gen)
        neu.append(t)
        if not ok:
            return neu, n_ok
        n_ok += 1
    neu.append(int(torch.multinomial(p_alle[gamma], 1, generator=gen)))
    return neu, n_ok


def spekulativ_erzeuge(model_klein, model_gross, kontext: torch.Tensor, n: int, gamma: int = 4, seed: int = 0, temperatur: float = 1.0):
    """Erzeugt >= n Token spekulativ. Rückgabe dict: tokens, annahmerate (angenommene/entworfene), runden,
    token_je_runde (mittlere Token je Prüf-Vorwärtslauf des großen Modells)."""
    gen = torch.Generator().manual_seed(seed)
    x = kontext
    angen = entw = runden = 0
    while x.shape[1] - kontext.shape[1] < n:
        toks, q = entwurf(model_klein, x, gamma, gen, temperatur)
        neu, ok = pruefen(model_gross, x, toks, q, gen, temperatur)
        x = torch.cat([x, torch.tensor([neu])], 1)
        angen += ok
        entw += gamma
        runden += 1
    gen_n = x.shape[1] - kontext.shape[1]
    return {"tokens": x[0, kontext.shape[1]:], "annahmerate": angen / entw, "runden": runden, "token_je_runde": gen_n / runden}


def erwartete_beschleunigung(alpha: float, gamma: int, c: float) -> float:
    """Leviathan et al. 2023, Satz 3.8: erwartete Beschleunigung der Wanduhrzeit = (1 - alpha^(gamma+1)) / ((1 - alpha)(gamma c + 1)),
    alpha = mittlere Annahmerate, c = Kosten Entwurfsschritt / Kosten Zielschritt. (alpha = 1: (gamma+1)/(gamma c + 1).)"""
    ew = (gamma + 1) if alpha >= 1 else (1 - alpha ** (gamma + 1)) / (1 - alpha)
    return ew / (gamma * c + 1)


def alpha_aus_verteilungen(p: torch.Tensor, q: torch.Tensor) -> float:
    """Erwartete Annahmerate an einer Stelle: sum_x min(p(x), q(x)) = 1 - TV(p, q) (Leviathan et al., Lemma 3.3)."""
    return float(torch.minimum(p, q).sum())


# ------------------------------------------------------------------ Frühausstieg
def sicherheit(logits: torch.Tensor, art: str = "softmax") -> torch.Tensor:
    """Sicherheit = größte Wahrscheinlichkeit. 'softmax': max softmax(z); 'born': max (z^2+eps)/Summe (Born-Regel)."""
    if art == "softmax":
        return F.softmax(logits, -1).amax(-1)
    if art == "born":
        z2 = logits * logits + EPS_BORN
        return (z2 / z2.sum(-1, keepdim=True)).amax(-1)
    raise ValueError(art)


@torch.no_grad()
def fruehausstieg_lage(modell: MiniLM, idx: torch.Tensor, schwelle: float, art: str = "softmax") -> dict:
    """Je Token die erste Lage, deren Kopf-Sicherheit >= schwelle ist (sonst die letzte). Rückgabe dict:
    lage (B,T; 0-basiert), logits (B,T,V, die des Ausstiegs-Kopfes), sicherheiten (Liste je Lage)."""
    alle = modell.forward_alle(idx)
    assert len(alle) == modell.c.lagen, "Frühausstieg braucht fruehkoepfe=True"
    L = len(alle)
    sich = torch.stack([sicherheit(z, art) for z in alle])                 # (L,B,T)
    ok = sich >= schwelle
    ok[-1] = True
    lage = ok.float().argmax(0)                                            # erste True
    lg = torch.stack(alle)                                                 # (L,B,T,V)
    ausw = torch.gather(lg, 0, lage[None, ..., None].expand(1, *lage.shape, lg.shape[-1]))[0]
    return {"lage": lage, "logits": ausw, "sicherheiten": sich}


def fruehausstieg_flops(modell: MiniLM, lage: torch.Tensor) -> dict:
    """Ehrliche FLOP-Zählung je Token bei Ausstieg nach Lage l (0-basiert): Lagen 0..l und (l+1) Kopf-Prüfungen (jede bis dahin
    besuchte Lage prüft ihren Kopf, 2*V*d je Prüfung; die letzte Lage ist ohnehin ein Kopf). Verglichen mit voller Tiefe + 1 Kopf.
    Rückgabe: mittlere FLOPs/Token mit Ausstieg, FLOPs/Token voll, eingespart (Anteil, kann negativ sein), mittlere Lagenzahl."""
    L = modell.c.lagen
    fl = torch.tensor([float(modell.flops_lage(i)) for i in range(L)])
    kopf = float(modell.flops_kopf())
    kum = torch.cumsum(fl, 0)
    l = lage.long().reshape(-1)
    mit = (kum[l] + kopf * (l + 1).float()).mean().item()
    voll = float(fl.sum()) + kopf
    return {"flops_mit": mit, "flops_voll": voll, "gespart": 1 - mit / voll, "mittlere_lagen": float((l + 1).float().mean())}


@torch.no_grad()
def fruehausstieg_bewerte(modell: MiniLM, text: torch.Tensor, schwelle: float, art: str = "softmax", ctx: Optional[int] = None, max_fenster: int = 8) -> dict:
    """bpc mit Frühausstieg, mittlere Ausstiegslage, FLOP-Einsparung (ehrlich, Köpfe mitgezählt)."""
    ctx = ctx or modell.c.ctx
    t = text.long()
    n = min((len(t) - 1) // ctx, max_fenster)
    x, y = t[:n * ctx].reshape(n, ctx), t[1:n * ctx + 1].reshape(n, ctx)
    modell.eval()
    r = fruehausstieg_lage(modell, x, schwelle, art)
    out = {"bpc": bpc_aus_logits(r["logits"], y)}
    out.update(fruehausstieg_flops(modell, r["lage"]))
    return out


# ------------------------------------------------------------------ Quantisierung
def quantisiere_modell(modell: nn.Module, quant: Callable[[torch.Tensor], torch.Tensor], einbettung: bool = False, kopie: bool = True) -> nn.Module:
    """Hook für Low-Bit-LM: ersetzt die Gewichte ALLER nn.Linear (inkl. Experten, Niedrigrang-Faktoren) durch quant(W) (Rückgabe: gleiche Form,
    'Fake-Quantisierung', dequantisierte Werte). quant bekommt die Matrix (aus, ein); z. B. rotation_quant-Quantisierer oder
    `lambda W: W.round()`. einbettung=True quantisiert zusätzlich die (gebundene) Einbettungsmatrix. Gibt das (kopierte) Modell zurück."""
    m = copy.deepcopy(modell) if kopie else modell
    with torch.no_grad():
        for s in m.modules():
            if isinstance(s, nn.Linear):
                w = quant(s.weight.data)
                assert w.shape == s.weight.shape
                s.weight.data = w.to(s.weight.dtype)
        if einbettung and hasattr(m, "emb"):
            m.emb.weight.data = quant(m.emb.weight.data).to(m.emb.weight.dtype)
    return m


def quant_gleichmaessig(bits: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """Einfache Referenz-Quantisierung (je Zeile symmetrisch, 2^bits Stufen ohne Null-Sonderfall: Mittelpunktsstufen). Platzhalter,
    bis rotation_quant angebunden ist."""
    def q(W):
        s = W.abs().amax(-1, keepdim=True).clamp(min=1e-12)
        n = 2 ** bits
        k = ((W / s + 1) / 2 * n - 0.5).round().clamp(0, n - 1)
        return ((k + 0.5) / n * 2 - 1) * s
    return q
