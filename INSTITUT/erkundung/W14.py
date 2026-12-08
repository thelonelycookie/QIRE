"""W14 Born-Wichtigkeit fürs Ausdünnen (Erkundung Welle 3, kein Befund).
Idee: Ein Neuron ist so wichtig wie seine Messwahrscheinlichkeit: mittleres z² (Quadrat der Vor-Aktivierung, Mittel über Trainingsdaten). Die Neuronen mit dem kleinsten
mittleren z² werden ohne Nachtraining entfernt (Maske 0 = Neuron gestrichen), 50 % und 75 % je Schicht. Das Netz wird nur einmal voll trainiert; Statistik und Ausdünnen danach.
Quanten-Bild: Messstatistik -- Zustände (Neuronen) mit kleiner Aufenthaltswahrscheinlichkeit werden verworfen (Trunkierung wie bei Tensornetzen).
Aufgaben: (a) MNIST-MLP 784-512-512-10 (ReLU), 15 volle Epochen (55000 Bilder), Adam 1e-3, Batch 128; (b) Fashion-MLP gleich; (c) FFN eines Byte-LM (d = 128, 4 Lagen, FFN 512, GELU,
  deutscher Text UD_German-GSD, gebundene Einbettung, 4000 Schritte, Lernrate 2e-3, wie _basis.LMX). Es wird nur in beiden Zwischenschichten bzw. in den FFN-Zwischenschichten ausgedünnt.
Wichtigkeit je Neuron (größer = bleibt): born_z2 (Idee, mittleres z²) | gewicht (Kontrolle: L2-Norm der Spalte der ausgehenden Gewichte) | zufall (Kontrolle, Mittel über 3 Ziehungen) |
  aktiv_betrag (Kontrolle: mittleres |a| der Aktivierung nach ReLU/GELU). Nebenarme (nicht in kontrollen): aktiv_quadrat (mittleres a²), gewicht_ein_aus (Norm eingehend x Norm ausgehend).
  Statistik aus den ersten 10000 Trainingsbildern bzw. 64 Zufallsfenstern (8 x 128 Bytes) des Trainingstextes; alle Statistiken am unausgedünnten Netz (Ausdünnen in einem Schritt).
Hauptwert: Test-Genauigkeit % (MLP) bzw. Val-bpc (LM) bei 75 % Ausdünnung. `haupt` = Mittel der beiden Bild-MLPs (pp), `haupt_mnist`, `haupt_fashion`, `haupt_lm` (bpc, kleiner besser),
  jeweils auch bei 50 % (`haupt_50`, `haupt_mnist_50`, `haupt_fashion_50`, `haupt_lm_50`). Idee gegen die beste Kontrolle. Schwelle 0,5 pp bzw. 0,010 bpc. Vorab-P 35 %.
Ausgewiesen: Genauigkeit/bpc des vollen Netzes, verbleibende Neuronen, Parameter und FLOPs je Stufe, Wichtigkeits-Rangkorrelation Born vs. Gewicht vs. |a| (Spearman, Schicht 1).
Rechenzeit je Seed auf 1 Kern: ca. 10 Minuten (gemessen: MLP-Epoche 3,8 s, LM 4000 Schritte ca. 5,5 Min, Ausdünnungsauswertungen ca. 2 Min).
Aufruf: python3 erkundung/W14.py --seed 950 [--schnell]   ->   erkundung/roh/W14_s<seed>.json"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _basis as B  # noqa: E402
import _w3b2 as X  # noqa: E402
import _w3bild as W  # noqa: E402

KID = "W14"
ALLE = X.METHODEN + X.NEBEN_METHODEN
KONTR = ("gewicht", "zufall", "aktiv_betrag")


def rang_korr(a, b):
    ra, rb = torch.argsort(torch.argsort(a)).float(), torch.argsort(torch.argsort(b)).float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm() + 1e-12))


def tabelle(stufen_ergebnis):
    return {f"{int(s * 100)}": {m: v for m, v in d.items()} for s, d in stufen_ergebnis.items()}


def mlp_aufgabe(ds, seed, schnell):
    xtr, ytr, xva, yva, xte, yte = B.kb.bild_daten(ds, schnell)
    ep = 2 if schnell else 15
    torch.manual_seed(seed)
    n = X.StatMLP()
    B.mlp_trainiere(n, ds, seed, ep, lr=1e-3, klein=schnell)
    voll = 100 * B.acc(n, xte, yte)
    st = X.sammle_stat_mlp(n, xtr[:10000])
    schichten = {1: (n.l1.weight, n.l2.weight), 2: (n.l2.weight, n.l3.weight)}
    out = {"voll": {"acc_test": voll, "param": B.zaehle_param(n), "flops": X.mlp_flops(784, 512, 512)}, "stufen": {}}
    for s in X.STUFEN:
        res = {}
        for meth in ALLE:
            ziehungen = 3 if meth == "zufall" else 1
            accs = []
            for z in range(ziehungen):
                gen = torch.Generator().manual_seed(seed * 13 + z)
                m = {i: X.maske_aus(X.wichtigkeit(meth, st[i], *schichten[i], gen), s) for i in (1, 2)}
                n.m1.copy_(m[1])
                n.m2.copy_(m[2])
                accs.append(100 * B.acc(n, xte, yte))
            h1, h2 = int(m[1].sum()), int(m[2].sum())
            res[meth] = {"acc_test": sum(accs) / len(accs), "einzel": accs, "neuronen": [h1, h2], "flops": X.mlp_flops(784, h1, h2),
                         "param": 784 * h1 + h1 + h1 * h2 + h2 + h2 * 10 + 10}
        out["stufen"][f"{int(s * 100)}"] = res
    n.m1.fill_(1.0)
    n.m2.fill_(1.0)
    gen = torch.Generator().manual_seed(seed)
    w = {m: X.wichtigkeit(m, st[1], n.l1.weight, n.l2.weight, gen) for m in ("born_z2", "gewicht", "aktiv_betrag")}
    out["rangkorrelation_schicht1"] = {"born_vs_gewicht": rang_korr(w["born_z2"], w["gewicht"]), "born_vs_aktiv": rang_korr(w["born_z2"], w["aktiv_betrag"])}
    return out


def lm_aufgabe(seed, schnell):
    d, T = (64, 60) if schnell else (128, 4000)
    torch.manual_seed(seed)
    ffns = [X.FFNMaske(d, 4 * d) for _ in range(4)]
    netz = B.LMX(ffns, d=d)
    tr = B.lm_trainiere(netz, seed, T, lr=B.LM_LR, schnell=schnell)
    va = B.ss.daten(schnell)[1]
    voll = B.lm_val(netz, va)
    # Statistik: 64 Zufallsfenster des Trainingstextes
    trd = B.ss.daten(schnell)[0]
    g = torch.Generator().manual_seed(seed + 77)
    for f in ffns:
        f.stat = {}
    netz.eval()
    with torch.no_grad():
        for _ in range(8):
            i = torch.randint(0, len(trd) - B.KONTEXT - 1, (8,), generator=g)
            netz(trd[i[:, None] + torch.arange(B.KONTEXT)].long())
    st = [f.stat[0] for f in ffns]
    for f in ffns:
        f.stat = None
    out = {"voll": {"bpc_val": voll, "bpc_val_training": tr["bpc"], "param": B.zaehle_param(netz), "d": d, "schritte": T}, "stufen": {}}
    for s in X.STUFEN:
        res = {}
        for meth in ALLE:
            ziehungen = 3 if meth == "zufall" else 1
            bpcs = []
            for z in range(ziehungen):
                gen = torch.Generator().manual_seed(seed * 13 + z)
                for l, f in enumerate(ffns):
                    f.maske.copy_(X.maske_aus(X.wichtigkeit(meth, st[l], f.a.weight, f.b.weight, gen), s))
                bpcs.append(B.lm_val(netz, va))
            res[meth] = {"bpc_val": sum(bpcs) / len(bpcs), "einzel": bpcs, "ffn_neuronen_je_lage": int(ffns[0].maske.sum()), "ffn_flops_je_token_lage": 4 * d * int(ffns[0].maske.sum())}
        out["stufen"][f"{int(s * 100)}"] = res
    for f in ffns:
        f.maske.fill_(1.0)
    return out


def main(seed: int, schnell: bool = False) -> dict:
    ds_l = ("mnist", "fashion_mnist")
    mlp = {ds: mlp_aufgabe(ds, seed, schnell) for ds in ds_l}
    lm = lm_aufgabe(seed, schnell)
    out = {"beschreibung": __doc__, "mlp": mlp, "lm": lm}
    for st in ("75", "50"):
        suf = "" if st == "75" else "_50"
        akk = lambda ds, k: mlp[ds]["stufen"][st][k]["acc_test"]
        mw = lambda k: sum(akk(ds, k) for ds in ds_l) / len(ds_l)
        neben = ("aktiv_quadrat", "gewicht_ein_aus")
        out[f"haupt{suf}"] = W.haupt(mw("born_z2"), {k: mw(k) for k in KONTR}, varianten={k: mw(k) for k in neben}, stufe=st)
        for ds, nm in (("mnist", "mnist"), ("fashion_mnist", "fashion")):
            out[f"haupt_{nm}{suf}"] = W.haupt(akk(ds, "born_z2"), {k: akk(ds, k) for k in KONTR}, varianten={k: akk(ds, k) for k in neben}, stufe=st)
        bp = lambda k: lm["stufen"][st][k]["bpc_val"]
        out[f"haupt_lm{suf}"] = W.haupt(bp("born_z2"), {k: bp(k) for k in KONTR}, einheit="bpc", kleiner_besser=True, schwelle=0.010,
                                         varianten={k: bp(k) for k in neben}, stufe=st)
    return out


if __name__ == "__main__":
    B.rahmen(KID, main)
