"""E3 (Phase 2): Abkuehlen zur Quantisierung -- Wrapper um erkundung/E03.py (QAT-Familie: ptq, qat, zeno, lin, luecke, jeweils roh und had; plus klein_fp16 gleiche Bytes).
WICHTIGER Phase-2-Eingriff: E03 rechnet bei 2 Bit mit TERNAEREM Quantisierer (qmax = 2^(b-1) - 1 = 1; I-048-Fehler, siehe V08). Hier werden suche_f/quant_f auf die
korrigierten 2^b = 4 Stufen (Mittelpunktgitter) gesetzt (zur Laufzeit, Originaldatei bleibt unveraendert).
Idee "Abkuehlen" = weicher Uebergang (lin: linear 0->1 ueber 80 % der Schritte; luecke: Lueckenregel). Kontrollen: qat (hart von Schritt 0), ptq (Runden am Ende), zeno, klein_fp16 (gleiche Bytes), roh = ohne Rotation.
Mass: Val-Genauigkeit (Tuning, nie Test) des HART quantisierten Endmodells, 2 Bit, MNIST, 10 Epochen. Aufruf: python3 erkundung/phase2/E3.py --seed 950 [--schnell]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P
import numpy as np
import importlib
torch = P.torch


def suche_f4(Wr, bits):
    qmax = 2 ** (bits - 1) - 0.5
    amax = Wr.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best, bf = None, None
    for f in np.linspace(0.4, 1.0, 13):
        s = amax * float(f) / qmax
        Wq = (torch.floor(Wr / s) + 0.5).clamp(-qmax, qmax) * s
        e = ((Wr - Wq) ** 2).sum(1, keepdim=True)
        if best is None:
            best, bf = e, torch.full_like(e, float(f))
        else:
            m = e < best
            best, bf = torch.where(m, e, best), torch.where(m, torch.full_like(e, float(f)), bf)
    return bf


def quant_f4(Wr, bits, f):
    qmax = 2 ** (bits - 1) - 0.5
    s = Wr.abs().amax(1, keepdim=True).clamp_min(1e-12) * f / qmax
    return (torch.floor(Wr / s) + 0.5).clamp(-qmax, qmax) * s


def main(seed, schnell=False):
    m = importlib.import_module("E03")
    m.suche_f, m.quant_f = suche_f4, quant_f4
    r = m.main(seed, schnell)
    # Stufenkontrolle
    W = torch.randn(4, 64)
    f = suche_f4(W, 2)
    r["stufen_2bit_je_zeile"] = int(len(torch.unique(quant_f4(W[:1], 2, f[:1]))))
    return r


def haupt_fn(r):
    a = r["arme"]
    idee_arm = max(("lin_had", "luecke_had"), key=lambda k: a[k]["val"])
    kon = {k: a[k]["val"] for k in a if k not in ("lin_had", "luecke_had")}
    kon["klein_fp16"] = r["klein_fp16"]["val"]
    n = max(kon, key=kon.get)
    return P.haupt("Abkuehlen (weicher Uebergang lin/luecke, gedreht) auf 2 Bit", ["qat", "ptq", "zeno", "klein_fp16", "roh-Varianten"], "Val-Acc pp", False, 0.3,
                   100 * a[idee_arm]["val"], 100 * kon[n], n, idee_arm=idee_arm, fp32=100 * r["fp32"]["val"], alle={k: 100 * v["val"] for k, v in a.items()},
                   klein_fp16=100 * r["klein_fp16"]["val"], stufen_2bit=r["stufen_2bit_je_zeile"])


if __name__ == "__main__":
    P.lauf("E3", main, haupt_fn)
