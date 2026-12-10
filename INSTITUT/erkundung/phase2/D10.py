"""D10 (Phase-2-Rauchtest, Erkundung, kein Befund): Pythagoras-Drehungen (rationales cos/sin = a/c, b/c, a^2+b^2=c^2) in Integer.
Teil A (Drift, ohne Training): Schmetterling-Netz (Stufen von Givens-Drehungen, Vektorlaenge 1024) mit zufaelligen Pythagoras-Winkeln, L = 1..30 Schichten (je 10 Stufen).
  Arme (Norm-Drift |‖y‖/‖x‖ - 1| und rel. Fehler gegen die EXAKTE rationale Rechnung (Python-Ganzzahlen/Fractions, 1 Vektor)):
    exakt_int      Ganzzahlen ohne Runden, Skala waechst um c je Drehung (Bits je Schicht ausgewiesen)               <- die Idee im strengen Sinn
    pyth_rund_i32  Ganzzahlen int32, nach jeder Stufe x <- round((a*x - b*y)/c) (Rundung je Stufe)
    fix16          Gleitkomma-Winkel als Festkomma Q14, int16-Werte, Rundung je Stufe                             (Kontrolle: gerundete Fixpunkt-Drehung)
    fp32, fp16     Gleitkomma-Drehung (Kontrolle: Gleitkomma, stark)
Teil B (Netz): trainiertes UNI-Netz aus D1 (3 Schichten, 15 360 Winkel; MNIST, Fashion), Winkel nach dem Training auf ein Gitter mit 2^k Winkeln gerundet:
    gleichgitter   2^k aequidistante Winkel;  pyth   2^k Winkel aus Pythagoras-Tripeln (c <= 1000, gierige Auswahl nach groesster Luecke; alle exakt rational)
    Bits je Winkel k = 3..8; Val-Acc; Kontrollen: gleichgitter, fp32 (Winkel unquantisiert). Differenz A - B, positiv = A besser.
Zaehlung: Winkelbits, Bytes der Winkel, Ops (Givens: 4 Mult + 2 Add je Paar), Bits je Schicht Wachstum.   Aufruf: python3 erkundung/phase2/D10.py --seed 950 [--schnell]"""
import sys, math, fractions
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F, rq, nn
import D1


def tripel(cmax=1000):
    out = []
    for m in range(2, 40):
        for n in range(1, m):
            if (m - n) % 2 == 1 and math.gcd(m, n) == 1:
                a, b, c = m * m - n * n, 2 * m * n, m * m + n * n
                if c <= cmax:
                    out.append((a, b, c))
    return out


def winkelmenge(cmax=1000):
    """Alle Pythagoras-Winkel (8-fach-Symmetrie + Achsen) als (cos_num, sin_num, c)."""
    s = {(1, 0, 1), (0, 1, 1), (-1, 0, 1), (0, -1, 1)}
    for a, b, c in tripel(cmax):
        for (x, y) in ((a, b), (b, a)):
            for sx in (1, -1):
                for sy in (1, -1):
                    s.add((sx * x, sy * y, c))
    L = sorted(s, key=lambda t: math.atan2(t[1], t[0]) % (2 * math.pi))
    return L


def waehle_gitter(menge, k):
    """2^k Winkel gleichmaessig verteilt: zu jedem Gitterpunkt k/2^k*2pi der naechste Pythagoras-Winkel (kleinstes c bei Gleichstand)."""
    n = 2 ** k
    w = np.array([math.atan2(t[1], t[0]) % (2 * math.pi) for t in menge])
    cs = np.array([t[2] for t in menge])
    ziel = np.arange(n) * 2 * math.pi / n
    sel = []
    for z in ziel:
        d = np.abs((w - z + math.pi) % (2 * math.pi) - math.pi)
        j = np.lexsort((cs, np.round(d, 12)))[0]
        sel.append(j)
    sel = sorted(set(sel))
    return [menge[j] for j in sel]


def snap(theta, grid_ang):
    d = (theta[..., None] - grid_ang + math.pi) % (2 * math.pi) - math.pi
    j = d.abs().argmin(-1)
    return grid_ang[j]


# ---------------------------------------------------------------- Teil A
def stufen_paare(n):
    i = np.arange(n)
    out = []
    for s in range(10):
        h = 1 << s
        lo = i[(i & h) == 0]
        out.append((lo, lo | h))
    return out


def drift_test(seed, schnell):
    rng = np.random.default_rng(seed)
    n = 1024
    paare = stufen_paare(n)
    menge = winkelmenge(60)                         # kleine Hypotenusen (c <= 60)
    Ls = (1, 3, 10, 30) if not schnell else (1, 3)
    out = {}
    x0 = rng.integers(-2000, 2000, n)               # ganzzahliger Startvektor (int16-artig, damit die Koeffizientenrundung Q14 sichtbar wird)
    # eine feste Folge von Winkeln (Indizes) fuer alle Arme
    Lmax = max(Ls)
    idx = rng.integers(0, len(menge), (Lmax * 10, n // 2))
    A = np.array([t[0] for t in menge]); B = np.array([t[1] for t in menge]); C = np.array([t[2] for t in menge])
    out["_hinweis"] = "exakte Rechnung mit Fractions; Winkel je Paar zufaellig aus Pythagoras-Winkeln c<=60"
    for L in Ls:
        xf = [fractions.Fraction(int(v)) for v in x0]
        x32 = x0.astype(np.float32)
        x16 = x0.astype(np.float16)
        xfix = x0.astype(np.int64)
        xpy = x0.astype(np.int64)
        xref = x0.astype(np.float64)
        for st in range(L * 10):
            lo, hi = paare[st % 10]
            ii = idx[st]
            a, b, c = A[ii], B[ii], C[ii]
            ca, sa = a / c, b / c
            # Fractions
            nf = list(xf)
            for jj, (p, q) in enumerate(zip(lo.tolist(), hi.tolist())):
                aa, bb, cc = int(a[jj]), int(b[jj]), int(c[jj])
                nf[p] = (aa * xf[p] - bb * xf[q]) / cc
                nf[q] = (bb * xf[p] + aa * xf[q]) / cc
            xf = nf
            # fp64-Referenz mit exakt demselben cos/sin
            nr = xref.copy()
            nr[lo] = ca * xref[lo] - sa * xref[hi]
            nr[hi] = sa * xref[lo] + ca * xref[hi]
            xref = nr
            # fp32
            c32, s32 = ca.astype(np.float32), sa.astype(np.float32)
            n32 = x32.copy()
            n32[lo] = c32 * x32[lo] - s32 * x32[hi]
            n32[hi] = s32 * x32[lo] + c32 * x32[hi]
            x32 = n32
            # fp16 (Rechnung in fp16)
            c16, s16 = ca.astype(np.float16), sa.astype(np.float16)
            n16 = x16.copy()
            n16[lo] = (c16 * x16[lo] - s16 * x16[hi]).astype(np.float16)
            n16[hi] = (s16 * x16[lo] + c16 * x16[hi]).astype(np.float16)
            x16 = n16
            # Festkomma Q14 (Koeffizienten gerundet; Werte int, Rundung je Stufe)
            cq, sq = np.round(ca * 16384).astype(np.int64), np.round(sa * 16384).astype(np.int64)
            nfx = xfix.copy()
            nfx[lo] = (cq * xfix[lo] - sq * xfix[hi] + 8192) >> 14
            nfx[hi] = (sq * xfix[lo] + cq * xfix[hi] + 8192) >> 14
            xfix = nfx
            # Pythagoras-int: round((a x - b y)/c)
            npy = xpy.copy()
            npy[lo] = np.round((a * xpy[lo] - b * xpy[hi]) / c).astype(np.int64)
            npy[hi] = np.round((b * xpy[lo] + a * xpy[hi]) / c).astype(np.int64)
            xpy = npy
        ex = np.array([float(v) for v in xf])
        n0 = float(np.linalg.norm(x0))
        def drift(v):
            return float(abs(np.linalg.norm(np.asarray(v, np.float64)) / n0 - 1))
        def fehl(v):
            return float(np.linalg.norm(np.asarray(v, np.float64) - ex) / np.linalg.norm(ex))
        # Bits der exakten Ganzzahl-Variante: Nenner = Produkt aller c je Eintrag -> Bits ~ sum log2 c
        bits = float(sum(math.log2(C[idx[s]].mean()) for s in range(L * 10)))
        out[f"L{L}"] = dict(
            drift_exakt_norm=drift(ex), bits_exakt_wachstum_gesamt=bits, bits_je_schicht=bits / L,
            drift={"fp32": drift(x32), "fp16": drift(x16), "fix16_Q14": drift(xfix), "pyth_rund_i32": drift(xpy)},
            fehler_gegen_exakt={"fp32": fehl(x32), "fp16": fehl(x16), "fix16_Q14": fehl(xfix), "pyth_rund_i32": fehl(xpy)})
    return out


# ---------------------------------------------------------------- Teil B
def teil_b(seed, schnell):
    out = {}
    menge = winkelmenge(1000)
    out["anzahl_pythagoras_winkel_c1000"] = len(menge)
    for ds in ("mnist", "fashion"):
        xva, yva = kb.bild_daten(ds, schnell)[2:4]
        u, lr, tab, rand = D1.hole_uni(ds, seed, schnell)
        fp = D1.acc(u, xva, yva)
        z = dict(fp=fp, lr=lr, randwarnung=rand, k={})
        th0 = [q.theta.data.clone() for q in u.q]
        for k in ((3, 4, 6) if schnell else (3, 4, 5, 6, 8)):
            n = 2 ** k
            gl = torch.arange(n) * 2 * math.pi / n
            sel = waehle_gitter(menge, k)
            pa = torch.tensor([math.atan2(t[1], t[0]) % (2 * math.pi) for t in sel])
            cmax = max(t[2] for t in sel)
            r = dict(n_pyth=len(sel), c_max=cmax, bits_exakt_je_schicht_max=10 * math.log2(cmax))
            for name, gr in (("gleichgitter", gl), ("pyth", pa)):
                for q, th in zip(u.q, th0):
                    q.theta.data = snap(th % (2 * math.pi), gr)
                r[name] = D1.acc(u, xva, yva)
            for q, th in zip(u.q, th0):
                q.theta.data = th
            z["k"][k] = r
        out[ds] = z
    return out


def main(seed, schnell=False):
    return dict(drift=drift_test(seed, schnell), netz=teil_b(seed, schnell))


def haupt_fn(r):
    ks = r["netz"]["mnist"]["k"]
    k = 4 if 4 in ks else sorted(ks)[0]
    idee = float(np.mean([100 * r["netz"][ds]["k"][k]["pyth"] for ds in ("mnist", "fashion")]))
    kon = float(np.mean([100 * r["netz"][ds]["k"][k]["gleichgitter"] for ds in ("mnist", "fashion")]))
    L = "L30" if "L30" in r["drift"] else "L3"
    return P.haupt(f"Pythagoras-Winkelgitter (k={k} Bit je Winkel) im UNI-Netz", ["Gleichgitter gleicher Bitzahl", "fp32-Winkel"], "Val-Acc pp (Mittel MNIST/Fashion)", False, 0.5,
                   idee, kon, "gleichgitter", k_bits=k, fp_acc_pp=float(np.mean([100 * r["netz"][ds]["fp"] for ds in ("mnist", "fashion")])),
                   drift=r["drift"][L], schichten_drift=L)


if __name__ == "__main__":
    P.lauf("D10", main, haupt_fn)
