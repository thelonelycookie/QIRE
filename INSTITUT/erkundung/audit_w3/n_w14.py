"""Audit Welle 3, Nachrechnung auf Tuning-Seeds (kein Befund). W14: Ausdünn-Kriterien inkl. a²·‖w_aus‖² (Seeds 959-961). Aufruf: python3 n_w14.py"""
import sys
from pathlib import Path
ERK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ERK), str(ERK.parent)]
import torch, _basis as B, _w3b2 as X
for ds in ('mnist','fashion_mnist'):
    res={}
    for seed in (959,960,961):
        xtr,ytr,xva,yva,xte,yte=B.kb.bild_daten(ds,False)
        torch.manual_seed(seed); n=X.StatMLP(); B.mlp_trainiere(n,ds,seed,15,lr=1e-3)
        st=X.sammle_stat_mlp(n,xtr[:10000]); out={1:n.l2.weight,2:n.l3.weight}; ein={1:n.l1.weight,2:n.l2.weight}
        for s in (0.5,0.75):
            for m in ('born_z2','aktiv_quadrat','aktiv_betrag','gewicht','zufall','a2_w2'):
                g=torch.Generator().manual_seed(seed*13)
                mk={}
                for i in (1,2):
                    if m=='a2_w2': w=(st[i]['a2']/st[i]['n'])*out[i].detach().pow(2).sum(0)
                    else: w=X.wichtigkeit(m,st[i],ein[i],out[i],g)
                    mk[i]=X.maske_aus(w,s)
                n.m1.copy_(mk[1]); n.m2.copy_(mk[2]); res.setdefault((s,m),[]).append(100*B.acc(n,xte,yte))
            n.m1.fill_(1); n.m2.fill_(1)
    for k,v in res.items(): print(ds,k,round(sum(v)/len(v),2),[round(a,1) for a in v],flush=True)
