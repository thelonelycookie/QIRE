"""L17 (Phase-2-Rauchtest, Erkundung, kein Befund): Bits nach Worthaeufigkeit (Zipf) fuer die Einbettung.
Modell: BPE-LM (Vokabular 4096 aus INSTITUT/daten/bpe4096_de_gsd.npz, d=128, 4 Lagen, gebundene Ein-/Ausgabe-Einbettung 4096x128 = 524 288 Parameter, ~40 % des Modells),
normal trainiert (T=3000, Batch 4x128 Token, lr 2e-3), danach PTQ NUR der Einbettung (Linearschichten bleiben fp16); Mass Val-bpc (Bits je BYTE, Tuning, nie Test).
Arme (Einbettungs-Bytes: alle auf die Bytes von 'gleich_b' (b Bit je Wert + fp16-Skala je Zeile (+Vorzeichen bei Drehung)) gedeckelt):
  gleich_b       b Bit fuer alle Woerter, Zeilenskala              (Basis)          b = 2, 3
  zipf           Bits je Zeile in {1,2,3,4,8} nach Haeufigkeit (gieriges Wasserfuellen auf f_k * Zeilenfehler), Bitkarte 3 Bit je Zeile mitgezaehlt   <- Idee
  zipf_perm      dieselbe Bitverteilung, aber zufaellig auf Woerter verteilt (Kontrolle: zaehlt die Haeufigkeit oder nur die Mischung?)
  klein_rang     Niedrigrang-Einbettung (SVD, fp16) mit gleichen Bytes (Kontrolle: weniger Parameter statt weniger Bits)
  jeweils roh und mit Hadamard-Drehung (Zufallsvorzeichen, d=128) je Zeile; der Rest des Modells bleibt unveraendert (fp16).
Mass: Val-bpc, Einbettungs-Bytes. Differenz A - B, positiv = A besser.   Aufruf: python3 erkundung/phase2/L17.py --seed 950 [--schnell]"""
import sys, math
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F, rq, nn
import _w3lm2 as W

BITS = (1, 2, 3, 4, 8)
T = 3000


def baue_bpe(V=4096, d=128):
    n = kb.LM(d, 4)
    n.emb = nn.Embedding(V, d)
    nn.init.normal_(n.emb.weight, std=0.02)
    return n


def hole(seed, strom, schnell):
    pf = P.CACHE / f"bpe_s{seed}_T{T}{'_k' if schnell else ''}.pt"
    P.CACHE.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    n = baue_bpe(strom.V)
    if pf.exists():
        n.load_state_dict(torch.load(pf))
        n.eval()
        return n
    Tt = 40 if schnell else T
    g = torch.Generator().manual_seed(seed + 5)
    opt = torch.optim.Adam(n.parameters(), lr=2e-3)
    warm = max(1, Tt // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, Tt - warm))))
    offs = torch.arange(strom.ctx)
    n.train()
    for _ in range(Tt):
        i = torch.randint(0, len(strom.tr) - strom.ctx - 1, (strom.batch,), generator=g)
        x, y = strom.tr[i[:, None] + offs], strom.tr[i[:, None] + offs + 1]
        l = F.cross_entropy(n(x).reshape(-1, strom.V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(n.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.save(n.state_dict(), pf)
    n.eval()
    return n


def bpc_bpe(n, strom):
    return float(W.auswerten(n, strom.va, strom.laengen, strom.ctx))


def zeilen_quant(E, bits_je_zeile, rot, seed):
    """E (V x d) Zeile fuer Zeile mit eigener Bitbreite quantisieren (je Zeile fp16-Skala, MSE-Suche via rotation_quant, symmetrisch).
    Rueckgabe (E_hat, fehler_je_zeile_je_bit dict nicht noetig)."""
    dr = rq.Drehung(E.shape[1], rot, seed)
    Er = dr.vor(E.double()).float() if rot != "keine" else E.float()
    out = torch.zeros_like(Er)
    for b in BITS:
        m = bits_je_zeile == b
        if m.any():
            out[m] = rq.quantisieren(Er[m], b, None, True, "rtn").Wq.float()
    return dr.zurueck(out.double()).float() if rot != "keine" else out


def fehler_tabelle(E, rot, seed):
    """Quadratischer Fehler je Zeile und Bitbreite (V x len(BITS)) in der (ggf. gedrehten) Basis."""
    dr = rq.Drehung(E.shape[1], rot, seed)
    Er = dr.vor(E.double()).float() if rot != "keine" else E.float()
    tab = torch.zeros(E.shape[0], len(BITS))
    for j, b in enumerate(BITS):
        Wq = rq.quantisieren(Er, b, None, True, "rtn").Wq.float()
        tab[:, j] = ((Er - Wq) ** 2).sum(1)
    return tab


def zipf_bits(freq, tab, budget_bits_total, d):
    """Gieriges Wasserfuellen: alle Zeilen starten bei 1 Bit; Aufwertung mit bestem (f_k * Fehlerabnahme) je zusaetzlichem Bit; Budget in Bits (Codes)."""
    V = len(freq)
    idx = torch.zeros(V, dtype=torch.long)      # Index in BITS
    kosten = freq[:, None] * tab                # (V, nb) gewichteter Fehler
    used = V * BITS[0] * d
    import heapq
    h = []
    for k in range(V):
        j = 0
        dg = (kosten[k, 0] - kosten[k, 1]).item() / ((BITS[1] - BITS[0]) * d)
        heapq.heappush(h, (-dg, k))
    while h and used < budget_bits_total:
        _, k = heapq.heappop(h)
        j = int(idx[k])
        nb = BITS[j + 1] - BITS[j]
        if used + nb * d > budget_bits_total:
            continue
        idx[k] = j + 1
        used += nb * d
        if j + 2 < len(BITS):
            dg = (kosten[k, j + 1] - kosten[k, j + 2]).item() / ((BITS[j + 2] - BITS[j + 1]) * d)
            heapq.heappush(h, (-dg, k))
    return torch.tensor(BITS)[idx], used


def emb_bytes_gleich(V, d, b, rot):
    return rq.bytes_matrix(V, d, b, None, True, rot != "keine")["gesamt"]


def main(seed, schnell=False):
    strom = W.bpe_strom(schnell, ctx=128, batch=4)
    n = hole(seed, strom, schnell)
    V, d = n.emb.weight.shape
    E0 = n.emb.weight.data.clone()
    out = dict(T=T, V=V, d=d, fp=bpc_bpe(n, strom), param=P.zaehle_param(n), emb_param=V * d, arme={})
    tr = strom.tr
    cnt = torch.bincount(tr, minlength=V).float() + 1.0
    freq = cnt / cnt.sum()
    out["tokens_top1pct_anteil"] = float(freq.sort(descending=True).values[: V // 100].sum())
    out["fp16_emb_bytes"] = 2 * V * d

    def setze(Eh):
        n.emb.weight.data = Eh

    def bpc_mit(Eh):
        setze(Eh)
        v = bpc_bpe(n, strom)
        setze(E0)
        return v

    g = torch.Generator().manual_seed(seed + 99)
    for rot, rn in (("keine", "roh"), ("hadamard", "had")):
        tab = fehler_tabelle(E0, rot, seed) * 1.0
        for b in (2, 3):
            by_ziel = emb_bytes_gleich(V, d, b, rot)
            # gleich_b
            Eh = zeilen_quant(E0, torch.full((V,), b), rot, seed)
            out["arme"][f"gleich{b}_{rn}"] = dict(bpc=bpc_mit(Eh), bytes=by_ziel)
            # zipf: Codebits-Budget = Bytes - Skalen(2 B je Zeile) - Vorzeichen - Bitkarte (3 Bit je Zeile)
            bitkarte = math.ceil(V * 3 / 8)
            skal = 2 * V
            vz = 0 if rot == "keine" else math.ceil(d / 8)
            code_bits = (by_ziel - skal - vz - bitkarte) * 8
            bits_z, used = zipf_bits(freq, tab, code_bits, d)
            by_z = math.ceil(used / 8) + skal + vz + bitkarte
            Eh = zeilen_quant(E0, bits_z, rot, seed)
            out["arme"][f"zipf{b}_{rn}"] = dict(bpc=bpc_mit(Eh), bytes=by_z, mittlere_bits=float(bits_z.float().mean()),
                                               bits_histogramm={int(k): int((bits_z == k).sum()) for k in BITS})
            # zipf_perm: gleiche Bits, zufaellig zugeordnet
            perm = torch.randperm(V, generator=g)
            Eh = zeilen_quant(E0, bits_z[perm], rot, seed)
            out["arme"][f"zipf_perm{b}_{rn}"] = dict(bpc=bpc_mit(Eh), bytes=by_z)
            # Niedrigrang gleiche Bytes (fp16): Rang r: 2 B * r * (V + d)
            r = max(1, int(by_ziel // (2 * (V + d))))
            U, S, Vt = torch.linalg.svd(E0.double(), full_matrices=False)
            Eh = ((U[:, :r] * S[:r]) @ Vt[:r]).float().half().float()
            out["arme"][f"rang{b}_{rn if False else 'fp16'}"] = dict(bpc=bpc_mit(Eh), bytes=2 * r * (V + d), rang=r)
    return out


def haupt_fn(r):
    a = r["arme"]
    res = {}
    for b in (2, 3):
        idee = min(a[f"zipf{b}_roh"]["bpc"], a[f"zipf{b}_had"]["bpc"])
        k = {"gleich_roh": a[f"gleich{b}_roh"]["bpc"], "gleich_had": a[f"gleich{b}_had"]["bpc"], "zipf_perm": min(a[f"zipf_perm{b}_roh"]["bpc"], a[f"zipf_perm{b}_had"]["bpc"]),
             "rang_fp16": a[f"rang{b}_fp16"]["bpc"]}
        res[b] = (idee, k)
    idee, k = res[2]
    name = min(k, key=k.get)
    return P.haupt("Zipf-Bits der Einbettung (2-Bit-Budget, BPE-4096)", ["gleich b Bit roh/gedreht", "zipf_perm", "Niedrigrang gleiche Bytes"], "bpc", True, 0.01, idee, k[name], name,
                   fp=r["fp"], bpc_zipf_roh_had={b: (a[f"zipf{b}_roh"]["bpc"], a[f"zipf{b}_had"]["bpc"]) for b in (2, 3)},
                   differenz_3bit_pos_besser=res[3][1][min(res[3][1], key=res[3][1].get)] - res[3][0],
                   bytes_zipf=a["zipf2_roh"]["bytes"], bytes_gleich=a["gleich2_roh"]["bytes"])


if __name__ == "__main__":
    P.lauf("L17", main, haupt_fn)
