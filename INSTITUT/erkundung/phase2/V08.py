"""V08 (Phase-2-Rauchtest, Erkundung, kein Befund): Quantisierer mit ECHTEN 2^b Stufen (I-048-Korrektur) wiederholt.
Teil A (Zaehlung): Stufen je Zeile bei 2/3/4 Bit: alter Quantisierer (alt=True: 2^b - 1) gegen korrigierten (2^b), und rotation_quant.
Teil B (Byte-LM d=128, 4 Lagen, normal trainiert T=4000): PTQ-Arme roh/had/orth x {alt, neu} bei 2/3/4 Bit (kb.QLinear, Zeilenskala per MSE-Suche).
  Kontrolle (stark): kleines DICHTES fp16-LM gleicher Linear-Bytes wie had-2Bit (Formen d=64 / d=48, beste nach Val), und fp32-Bezug.
Teil C (MLP 784-512-512-10, Fashion-MNIST, 2. Datensatz): dieselben Arme, Genauigkeit.
Mass: Val-bpc (Tuning-Seed, nie Test). Differenz A - B, positiv = besser. Haupt: bpc(had2 alt) - bpc(had2 neu) (Korrektur-Effekt) UND
neu-had2 gegen klein_fp16 (Ist die Kernaussage von I-048 nach der Korrektur noch tragfaehig?).
Aufruf: python3 erkundung/phase2/V08.py --seed 950 [--schnell]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
from _p2 import torch, np, kb, ss, F

BITS = (2, 3, 4)


def stufen_zaehlung():
    g = torch.Generator().manual_seed(1)
    W = torch.randn(64, 256, generator=g)
    out = {}
    for b in BITS:
        n_alt = len(torch.unique(kb.quant_rows(W[:1], b, alt=True)))
        n_neu = int(max(len(torch.unique(kb.quant_rows(W[i:i + 1], b))) for i in range(64)))
        n_alt_max = int(max(len(torch.unique(kb.quant_rows(W[i:i + 1], b, alt=True))) for i in range(64)))
        q = P.rq.quantisieren(W, b, None)
        out[f"{b}bit"] = dict(soll=2 ** b, alt_max=n_alt_max, neu_max=n_neu, rotation_quant=int(len(torch.unique(q.codes))))
    return out


class _AltPatch:
    """Zwingt kb.quant_rows (von kb.QLinear global aufgerufen) auf das alte Verhalten (2^b - 1 Stufen)."""
    def __enter__(self):
        self.orig = kb.quant_rows
        kb.quant_rows = lambda W, bits, alt=False: self.orig(W, bits, alt=True)

    def __exit__(self, *a):
        kb.quant_rows = self.orig


def quant_lm_kb(netz, bits, modus, seed, alt):
    if alt:
        with _AltPatch():
            q = kb.quantisiere(netz, bits, modus, seed)
    else:
        q = kb.quantisiere(netz, bits, modus, seed)
    by = sum(m.bytes() for m in q.modules() if isinstance(m, kb.QLinear)) + P.lm_rest_bytes(netz) - sum(2 * m.bias.numel() for _, m in P.lm_linears(netz))
    return q, float(by)


def main(seed, schnell=False):
    T = 60 if schnell else P.T_LM
    out = dict(stufen=stufen_zaehlung(), T=T)
    netz = P.lm_fp(seed, T, schnell)
    out["lm"] = dict(fp32=P.val_bpc(netz, schnell), param=P.zaehle_param(netz), macs=P.lm_macs(netz), arme={})
    for b in BITS:
        for modus in ("roh", "had", "orth"):
            for alt in (True, False):
                t = P.time.time()
                q, by = quant_lm_kb(netz, b, modus, seed, alt)
                out["lm"]["arme"][f"{modus}{b}_{'alt' if alt else 'neu'}"] = dict(bpc=P.val_bpc(q, schnell), bytes=by, sek=round(P.time.time() - t, 1))
    # starke Kontrolle: kleines dichtes fp16-Modell gleicher Linear-Bytes wie had-2Bit (Konvention kb.ziel_bytes)
    ziel = kb.ziel_bytes("lm", 2)
    kl, info = P.klein_lm(seed, ziel, schnell=schnell, T=T)
    out["lm"]["klein_fp16"] = info
    # zusaetzliche Kontrolle: 3-Bit-had bei gleichen Bytes ist groesser; Vergleich fuer 3/4 Bit mit eigenem Ziel
    for b in (3,):
        kl3, info3 = P.klein_lm(seed, kb.ziel_bytes("lm", 3), schnell=schnell, T=T)
        out["lm"][f"klein_fp16_{b}bit"] = info3
    # MLP Fashion
    ep = 2 if schnell else 15
    ds = "fashion"
    torch.manual_seed(seed)
    mlp = kb.baue_bild([512, 512])
    kb.trainiere_bild(mlp, ds, seed, 1e-3, ep, klein=schnell)
    out["mlp"] = dict(ds=ds, ep=ep, fp32=kb.bewerte_bild(mlp, ds, schnell, "val"), arme={})
    for b in BITS[:2]:
        for modus in ("roh", "had", "orth"):
            for alt in (True, False):
                if alt:
                    with _AltPatch():
                        q = kb.quantisiere(mlp, b, modus, seed, pad_to={784: 1024})
                else:
                    q = kb.quantisiere(mlp, b, modus, seed, pad_to={784: 1024})
                out["mlp"]["arme"][f"{modus}{b}_{'alt' if alt else 'neu'}"] = kb.bewerte_bild(q, ds, schnell, "val")
    return out


def haupt_fn(r):
    a = r["lm"]["arme"]
    kl = r["lm"]["klein_fp16"]["val_bpc"]
    korr = a["had2_alt"]["bpc"] - a["had2_neu"]["bpc"]           # positiv: Korrektur hilft
    h = P.haupt("Korrigierter Quantisierer (4 Stufen bei 2 Bit): had2 neu", ["had2 alt (ternaer)", "roh2 neu", "orth2 neu", "klein_fp16 gleiche Bytes"],
                "bpc", True, 0.02, a["had2_neu"]["bpc"], a["had2_alt"]["bpc"], "had2_alt (I-048-Quantisierer)",
                korrektur_effekt_bpc_2bit={b: a[f"had{b}_alt"]["bpc"] - a[f"had{b}_neu"]["bpc"] for b in BITS},
                had_minus_roh_neu_pos_besser={b: a[f"roh{b}_neu"]["bpc"] - a[f"had{b}_neu"]["bpc"] for b in BITS},
                had_minus_orth_neu_pos_besser={b: a[f"orth{b}_neu"]["bpc"] - a[f"had{b}_neu"]["bpc"] for b in BITS},
                had2neu_gegen_klein_pos_besser=kl - a["had2_neu"]["bpc"],
                had3neu_gegen_klein3_pos_besser=r["lm"]["klein_fp16_3bit"]["val_bpc"] - a["had3_neu"]["bpc"],
                fp32_bpc=r["lm"]["fp32"])
    return h


if __name__ == "__main__":
    P.lauf("V08", main, haupt_fn)
