"""V20 (Phase-2-Rauchtest, Erkundung, kein Befund): Entropiecodierung der Gewichts-Codes nach der Rotation.
Byte-LM d=128, 4 Lagen (normal trainiert, T=4000), PTQ der Linearschichten, Gruppenskala fp16 je 64 Gewichte (symmetrisch), Val-bpc.
Arme (Rotation had = Hadamard mit Zufallsvorzeichen, roh = ohne):
  fest_b   2^b Stufen, MSE-Skala je Gruppe (rotation_quant), feste Codebreite b       (Basis)
  ent_b    dieselben Codes, ENTROPIEcodiert (ideal = Plug-in-Entropie je Matrix; Huffman exakt als Obergrenze; Tabellenkosten gezaehlt) -> gleiche bpc, weniger Bytes
  ecsq_c   gleichabstaendiger Quantisierer, Schritt c*RMS je Gruppe (RMS-Skala fp16), Codes unbegrenzt (|q|<=15) und entropiecodiert; c-Gitter -> Kurve bpc gegen Bytes
Kontrolle (stark): Entropiecodierung OHNE Rotation (roh) und feste Breite MIT Rotation. Vergleich bei GLEICHEN Gesamt-Bytes (Interpolation der ECSQ-Kurve auf die Bytes von fest_had_b).
Bytes je Matrix: Codes + Skalen (2 B je Gruppe) + ceil(i/8) Vorzeichen (had) + Tabelle (Huffman-Laengen, 1 B je Symbol); Rest (Bias, Norm, Einbettung) fp16 in allen Armen gleich.
Ops: Entropie-Decodierung (ANS/Huffman) kostet Zeit je Gewicht, Matmul-FLOPs unveraendert; nicht gemessen (Hinweis).
Differenz A - B: positiv = A besser (bpc kleiner bei gleichen Bytes).  Aufruf: python3 erkundung/phase2/V20.py --seed 950 [--schnell]"""
import sys, heapq
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F, rq

CS = (2.0, 1.5, 1.1, 0.85, 0.65, 0.5, 0.4, 0.3)
LMAX = 15


def huffman_bits(counts):
    """Exakte mittlere Huffman-Codelaenge in Bit je Symbol; Gesamtbits = sum(count*len)."""
    c = [int(x) for x in counts if x > 0]
    if len(c) <= 1:
        return float(sum(c))                     # 1 Bit je Symbol (degeneriert)
    h = [(x, i) for i, x in enumerate(c)]
    heapq.heapify(h)
    tot, n = 0, len(c)
    while len(h) > 1:
        a = heapq.heappop(h)
        b = heapq.heappop(h)
        tot += a[0] + b[0]
        heapq.heappush(h, (a[0] + b[0], n))
        n += 1
    return float(tot)                            # Summe der inneren Knotengewichte = Gesamtbits


def ent_bits_total(codes):
    """(ideale Gesamtbits, Huffman-Gesamtbits, Alphabetgroesse)."""
    _, n_k = torch.unique(codes.reshape(-1), return_counts=True)
    N = float(n_k.sum())
    p = n_k.double() / N
    H = float(-(p * torch.log2(p)).sum())
    return N * H, huffman_bits(n_k.tolist()), int(len(n_k))


def ecsq(W, c):
    """Gleichabstaendig, Schritt = c * RMS je Gruppe (fp16). Rueckgabe (W_hat, codes, n_gruppen)."""
    o, i = W.shape
    g = 64
    Wg = W.reshape(o, i // g, g)
    s = Wg.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8).half().float()
    q = torch.round(Wg / (c * s)).clamp(-LMAX, LMAX)
    return (q * c * s).reshape(o, i), q.reshape(o, i).to(torch.int16), o * (i // g)


def lm_arm(netz, seed, rot, art, par, schnell):
    """art = 'fest' (par = bits) | 'ecsq' (par = c). Rueckgabe dict mit bpc und Bytes (fest, ideal, huffman)."""
    import copy
    nq = copy.deepcopy(netz)
    ideal = huff = tab = scal = sign = fest = 0
    ent_codes = []
    with torch.no_grad():
        for k, (n, m) in enumerate(P.lm_linears(nq)):
            W = m.weight.data
            o, i = W.shape
            dr = rq.Drehung(i, rot, seed * 131 + k)
            Wr = dr.vor(W.double()).float() if rot != "keine" else W.float()
            if art == "fest":
                q = rq.quantisieren(Wr, par, 64, True, "rtn")
                Wh, codes = q.Wq.float(), q.codes
                fest += rq.bytes_matrix(o, i, par, 64, True, False)["codes"]
                ng = o * (i // 64)
            else:
                Wh, codes, ng = ecsq(Wr, par)
            ib, hb, na = ent_bits_total(codes)
            ideal += int(np.ceil(ib / 8))
            huff += int(np.ceil(hb / 8))
            tab += na
            scal += 2 * ng
            sign += (-(-i // 8)) if rot != "keine" else 0
            m.weight.data = dr.zurueck(Wh.double()).float() if rot != "keine" else Wh
            ent_codes.append(float(ib) / codes.numel())
    rest = P.lm_rest_bytes(netz)
    base = scal + sign + rest
    return dict(bpc=P.val_bpc(nq, schnell), bytes_ideal=ideal + base + tab, bytes_huffman=huff + base + tab, bytes_fest=(fest + base) if art == "fest" else None,
                entropie_bit_je_code=float(np.mean(ent_codes)), skalen=scal, vorzeichen=sign, tabelle=tab, rest=rest)


def bpc_bei_bytes(kurve, ziel):
    """Interpoliert bpc (aufsteigende Bytes) bei `ziel` Bytes; None wenn ausserhalb."""
    k = sorted(kurve)
    xs, ys = [x for x, _ in k], [y for _, y in k]
    if ziel < xs[0] or ziel > xs[-1]:
        return None
    return float(np.interp(ziel, xs, ys))


def main(seed, schnell=False):
    T = 60 if schnell else P.T_LM
    netz = P.lm_fp(seed, T, schnell)
    out = dict(T=T, fp32=P.val_bpc(netz, schnell), arme={}, kurven={})
    for rot, rn in (("hadamard", "had"), ("keine", "roh")):
        for b in (2, 3, 4):
            r = lm_arm(netz, seed, rot, "fest", b, schnell)
            out["arme"][f"fest_{rn}{b}"] = r
        kv = []
        for c in CS:
            r = lm_arm(netz, seed, rot, "ecsq", c, schnell)
            out["arme"][f"ecsq_{rn}_c{c}"] = r
            kv.append((r["bytes_ideal"], r["bpc"]))
        out["kurven"][f"ecsq_{rn}_ideal"] = kv
        out["kurven"][f"ecsq_{rn}_huffman"] = [(out["arme"][f"ecsq_{rn}_c{c}"]["bytes_huffman"], out["arme"][f"ecsq_{rn}_c{c}"]["bpc"]) for c in CS]
        # Entropie der festen Codes -> Bytes bei gleicher bpc
    out["vergleich"] = {}
    for b in (2, 3, 4):
        ziel = out["arme"][f"fest_had{b}"]["bytes_fest"]
        v = dict(bytes_fest_had=ziel, bpc_fest_had=out["arme"][f"fest_had{b}"]["bpc"], bpc_fest_roh=out["arme"][f"fest_roh{b}"]["bpc"])
        for rn in ("had", "roh"):
            v[f"bpc_ecsq_{rn}_ideal_bei_gleichen_bytes"] = bpc_bei_bytes(out["kurven"][f"ecsq_{rn}_ideal"], ziel)
            v[f"bpc_ecsq_{rn}_huffman_bei_gleichen_bytes"] = bpc_bei_bytes(out["kurven"][f"ecsq_{rn}_huffman"], ziel)
        v["bytes_ent_fest_had_ideal"] = out["arme"][f"fest_had{b}"]["bytes_ideal"]
        v["bytes_ent_fest_roh_ideal"] = out["arme"][f"fest_roh{b}"]["bytes_ideal"]
        v["ersparnis_fest_had_durch_entropie_prozent"] = 100 * (1 - out["arme"][f"fest_had{b}"]["bytes_ideal"] / ziel)
        out["vergleich"][f"{b}bit"] = v
    return out


def haupt_fn(r):
    v = r["vergleich"]
    # Hauptzahl: bei den Bytes von fest_had3: bpc(ecsq_had, Huffman) gegen max(ecsq_roh, fest_had)
    z = v["3bit"]
    had = z["bpc_ecsq_had_huffman_bei_gleichen_bytes"]
    roh = z["bpc_ecsq_roh_huffman_bei_gleichen_bytes"]
    fest = z["bpc_fest_had"]
    kandidaten = {"ecsq_roh(Entropie ohne Rotation)": roh, "fest_had(feste Breite mit Rotation)": fest}
    kandidaten = {k: x for k, x in kandidaten.items() if x is not None}
    name = min(kandidaten, key=kandidaten.get)
    if had is None:
        had = 8.0
    return P.haupt("Entropiecodierung nach Rotation (ECSQ + Huffman, bei Bytes von fest_had3)", ["Entropie ohne Rotation", "feste Breite mit Rotation"],
                   "bpc", True, 0.01, had, kandidaten[name], name,
                   ersparnis_prozent_bei_fester_quantisierung={b: v[b]["ersparnis_fest_had_durch_entropie_prozent"] for b in v},
                   vergleich=v)


if __name__ == "__main__":
    P.lauf("V20", main, haupt_fn)
