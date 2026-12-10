"""K20 (Phase 2): Beschraenkte Schwellen-Aktivierung (Hill) bei 4-Bit-Aktivierungen -- Wrapper um erkundung/K20.py (Byte-LM d=128, 4 Lagen, T=4000, STE-Quantisierung der FFN-Mitte).
Arme: hill (festes Gitter [0,1]), gelu / z2 (Min-Max-Gitter je Token, 4 B Skala je Token und Lage), relu6 (fest [0,6]); Lernrate je Arm aus {1e-3, 3e-3} (250-Schritte-Kurzlauf, Randwarnung: Gitter hat nur 2 Werte).
Hauptzahl: Test-bpc bei 4 Bit (trainiert mit 4 Bit), hill gegen beste Kontrolle (gelu, z2, relu6) -- Bytes der Aktivierung ausgewiesen (hill/relu6 ohne Skala).
Aufruf: python3 erkundung/phase2/K20.py --seed 950 [--schnell]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import _p2 as P


def haupt_fn(r):
    a = r["arme"]
    if any(a[k]["instabil"] for k in a):
        return dict(fehler="instabiler Arm", arme={k: a[k]["instabil"] for k in a})
    idee = a["hill"]["bpc_test_trainierte_bits"]
    k = {c: a[c]["bpc_test_trainierte_bits"] for c in ("gelu", "z2", "relu6")}
    n = min(k, key=k.get)
    return P.haupt("Hill-Aktivierung z^2/(z^2+theta^2), 4 Bit festes Gitter", ["gelu Min-Max je Token", "z2", "relu6 festes Gitter"], "bpc (Test, Tuning-Seed)", True, 0.01, idee, k[n], n,
                   alle={c: a[c]["bpc_test_trainierte_bits"] for c in a}, lr={c: a[c]["lr"] for c in a}, nach_bits={c: a[c].get("bpc_test_nach_bits") for c in a},
                   akt_bytes_je_token={c: a[c]["aktivierungs_bytes_je_token"]["bits4"] for c in a}, param={c: a[c]["parameter"] for c in a},
                   randwarnung_lr="Gitter nur {1e-3, 3e-3}: Wahl am Rand moeglich")


if __name__ == "__main__":
    P.alt_lauf("K20", "K20", haupt_fn)
