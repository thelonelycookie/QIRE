"""K05 (Phase 2): Cache-Bytes (Rotation, 1-Bit-Skizze) -- Wrapper um erkundung/K05.py (Aufbau, Arme und Kontrollen dort beschrieben).
Byte-LM d=128, 4 Lagen, T=4000 (normal trainiert), K/V-Cache erst bei der Auswertung quantisiert/verkuerzt; Mass Test-bpc (Tuning-Seed, Erkundung) gegen Cache-Bits je Wert.
Arme: had (Hadamard + Rundung/1-Bit-Skizze), roh, roh_kanal, pca, zufallskanal, fenster, zufallfall, alter_haar, alter_bits. Hauptzahl: Ziel 2,25 Bit, had gegen beste Kontrolle.
Phase-2-Zusatz: 2 Threads, Ausgabe roh/phase2_K05_s<seed>.json mit Feld haupt. Aufruf: python3 erkundung/phase2/K05.py --seed 950 [--schnell]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P

KONTR = ("roh", "roh_kanal", "pca", "zufallskanal", "fenster", "zufallfall")


def haupt_fn(r):
    a = r["arme"]
    je = {}
    for z in ("1.25", "2.25", "3.25"):
        had = a[f"had@{z}"]["bpc"]
        k = {c: a[f"{c}@{z}"]["bpc"] for c in KONTR}
        bn = min(k, key=k.get)
        je[z] = dict(had=had, beste_kontrolle=bn, kontrolle=k[bn], differenz_pos_besser=k[bn] - had, had_minus_fp_pos_besser=a["fp"]["bpc"] - had)
    z = "2.25"
    return P.haupt("Cache gedreht (Hadamard) + 2,25 Bit je Wert", ["roh", "roh_kanal", "pca", "zufallskanal", "fenster", "zufallfall"], "bpc (Test, Tuning-Seed)", True, 0.01,
                   je[z]["had"], je[z]["kontrolle"], je[z]["beste_kontrolle"], fp=a["fp"]["bpc"], je_ziel=je)


if __name__ == "__main__":
    P.alt_lauf("K05", "K05", haupt_fn)
