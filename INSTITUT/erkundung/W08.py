"""W08 Quantenspaziergang als lokale Mischung (Erkundung Welle 3, kein Befund).
Idee: Kontinuierlicher Quantenwalk U = expm(-i·A·t) auf dem Pixelgitter (A = 0/1-Nachbarschaftsmatrix des 2D-Gitters 32x32, 4 Nachbarn, offener Rand; 1024 Knoten,
einmal per scipy.linalg.expm berechnet und in daten/walk_U_<seite>_t<t>.npy gecacht). Merkmale |Uψ|² mit ψ = Bild je Kanal, L2-normiert (CIFAR: 3 Kanäle -> 3072 Merkmale). 0 gelernte
Mischparameter; die Mischung ist LOKAL (Reichweite wächst mit t), anders als Fastfood (global). Ziel: lokale Mischung rettet Rohpixel (I-042-r: Fastfood verliert auf CIFAR-Rohpixeln -6,33 pp).
Quanten-Bild: Ein Teilchen läuft auf dem Gitter; |ψ(t)|² ist die Messwahrscheinlichkeit am Knoten (Interferenz benachbarter Pixel).
Arme je Datensatz (CIFAR-10 Rohpixel 3x32x32; Fashion 32x32; gleicher Kopf: LayerNorm + linear, nur der Kopf wird trainiert):
  walk_t0.5, walk_t1, walk_t2   Idee (drei feste t, kein Training der Mischung)
  Kontrollen: fastfood_z2 (Fastfood-2 fest, global, N = Merkmalzahl, z²) | block2x2_z2 (Walsh 2x2 je Kanal-Block, lokal, z²) | pixel_z2 (ψ², t = 0)
  Nebenarm: linear (ψ direkt).
Alle Arme erhalten dasselbe L2-normierte ψ. Idee in haupt = der Walk-Arm mit bester Validierung je Datensatz (Auswahl nicht auf Test); alle t stehen in varianten.
Hauptvergleich: bester Walk gegen max(fastfood_z2, block2x2_z2, pixel_z2), Test-Genauigkeit %, Mittel über CIFAR-10 und Fashion (je haupt_<ds>). Schwelle 0,5 pp. Vorab-P 25 %.
Daten: erste 20000 gemischte Trainingsbilder (davon 2000 Validierung), 5000 Test (Rauchtest: klein). 25 Epochen Adam, Batch 256, Lernrate aus (3e-4,1e-3,3e-3,1e-2) auf Validierung.
Rechenzeit je Seed auf 1 Kern: ca. 15 Minuten (Walk-Merkmale ca. 4 GFLOP-Matmuls je t einmal, dann nur lineare Köpfe); erste Ausführung +ca. 1 Minute für die expm-Caches.
Aufruf: python3 erkundung/W08.py --seed 950 [--schnell]   ->   erkundung/roh/W08_s<seed>.json"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W08"
TS = (0.5, 1.0, 2.0)
S = 32


def gitter_A(s):
    A = np.zeros((s * s, s * s))
    for i in range(s):
        for j in range(s):
            k = i * s + j
            if i + 1 < s:
                A[k, k + s] = A[k + s, k] = 1
            if j + 1 < s:
                A[k, k + 1] = A[k + 1, k] = 1
    return A


def walk_U(s, t):
    """U = expm(-i A t) (komplex), gecacht als complex64."""
    p = W.DATEN / f"walk_U_{s}_t{t}.npy"
    if not p.exists():
        from scipy.linalg import expm
        W.DATEN.mkdir(exist_ok=True)
        U = expm(-1j * t * gitter_A(s)).astype(np.complex64)
        tmp = p.with_suffix(f".{__import__('os').getpid()}.tmp.npy")
        np.save(tmp, U)
        tmp.replace(p)
    return np.load(p)


def psi(x, kan):
    """x flach (n, kan*S*S) -> L2-normiert je Kanal, (n,kan,S*S)."""
    x = x.reshape(len(x), kan, S * S)
    return x / (x.norm(dim=2, keepdim=True) + 1e-8)


def walsh2x2(x, kan):
    """x (n,kan,S*S) -> Walsh 2x2 je Block (4 Koeffizienten), Merkmale (n, kan*S*S)."""
    n = len(x)
    b = x.reshape(n, kan, S // 2, 2, S // 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(n, kan, (S // 2) ** 2, 4)
    H = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float32) / 2
    return (b @ H).reshape(n, -1)


def arme_fuer(ds, seed, schnell, ep, lrs):
    kan = 3 if ds == "cifar10" else 1
    nt, nv, ne = (1500, 500, 1000) if schnell else (18000, 2000, 5000)
    d = W.bild32(ds, schnell, n_train=nt, n_val=nv, n_test=ne)
    p = [psi(d[i], kan) if i % 2 == 0 else d[i] for i in range(6)]
    Ud = {t: torch.from_numpy(walk_U(S, t)) for t in TS}
    Fe = {}
    for t in TS:
        Ur, Ui = Ud[t].real.contiguous(), Ud[t].imag.contiguous()
        Fe[f"walk_t{t:g}"] = lambda x, Ur=Ur, Ui=Ui: ((x @ Ur.T) ** 2 + (x @ Ui.T) ** 2).reshape(len(x), -1)
    n_f = kan * S * S
    ff = W.sg.Fastfood(n_f, n_f, False, torch.Generator().manual_seed(seed * 31 + n_f))
    Fe["fastfood_z2"] = lambda x: ff(x.reshape(len(x), -1)) ** 2
    Fe["block2x2_z2"] = lambda x: walsh2x2(x, kan) ** 2
    Fe["pixel_z2"] = lambda x: (x ** 2).reshape(len(x), -1)
    Fe["linear"] = lambda x: x.reshape(len(x), -1)
    res = {}
    for k, f in Fe.items():
        z = tuple(W.feste_merkmale(f, p[i], 500) if i % 2 == 0 else p[i] for i in range(6))
        res[k] = W.kopf_auf_merkmalen(z, None, seed, ep, 10, lrs, ln=k != "linear", bs=256)
        res[k]["merkmale"] = n_f
    fl = {"walk": 2 * 2 * S * S * S * S * kan, "fastfood_z2": W.flops_fastfood(4096 if kan == 3 else 1024, n_f, 10),
          "block2x2_z2": 3 * n_f * 2, "pixel_z2": n_f, "linear": 0}
    for k in res:
        res[k]["flops"] = fl["walk" if k.startswith("walk") else k] + 2 * n_f * 10
        res[k]["param_mischung"] = 0
    return res


def main(seed: int, schnell: bool = False) -> dict:
    ep = 3 if schnell else 25
    lrs = (1e-3, 1e-2) if schnell else W.LR_GITTER
    je = {ds: arme_fuer(ds, seed, schnell, ep, lrs) for ds in ("cifar10", "fashion32")}
    KO = ("fastfood_z2", "block2x2_z2", "pixel_z2")
    out = {"beschreibung": __doc__, "arme": je, "epochen": ep, "t_werte": TS}
    sel = {}
    for ds, r in je.items():
        bt = max((f"walk_t{t:g}" for t in TS), key=lambda k: r[k]["acc_val"])
        sel[ds] = bt
        out[f"haupt_{ds}"] = W.haupt(r[bt]["acc_test"], {k: r[k]["acc_test"] for k in KO},
                                     varianten={**{f"walk_t{t:g}": r[f"walk_t{t:g}"]["acc_test"] for t in TS}, "linear": r["linear"]["acc_test"]}, gewaehlter_arm=bt)
    out["gewaehlt"] = sel
    mw = lambda f: float(np.mean([f(ds) for ds in je]))
    out["haupt"] = W.haupt(mw(lambda ds: out[f"haupt_{ds}"]["idee"]), {k: mw(lambda ds: je[ds][k]["acc_test"]) for k in KO},
                           varianten={"linear": mw(lambda ds: je[ds]["linear"]["acc_test"])}, gewaehlte_t=sel)
    return out


if __name__ == "__main__":
    B.rahmen(KID, main)
