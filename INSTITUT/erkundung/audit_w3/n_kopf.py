"""Audit Welle 3, Nachrechnung auf Tuning-Seeds (kein Befund). Aufruf: python3 n_kopf.py w01 512 1024 4096 8192 (Seeds 959, 960)  |  python3 n_kopf.py w03 (Born-eps auf MNIST, Seed 959)"""
import sys
from pathlib import Path
ERK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ERK), str(ERK.parent)]
import torch, torch.nn.functional as F, _basis as B, _w3bild as W, _w3lm as L
if sys.argv[1]=='w01':
    d=W.merkmale_split('cifar10',False)
    for N in (int(a) for a in sys.argv[2:]):
        r=[W.kopf_trainiere(lambda:W.FastfoodNetz(512,N,10,True,s),d,s,30,(1e-4,3e-4,1e-3)) for s in (959,960)]
        print(N,[x['acc_test'] for x in r],[x['lr'] for x in r],r[0]['param'],flush=True)
else:
    xtr,ytr,xva,yva,xte,yte=B.kb.bild_daten('mnist',False)
    import W03
    for eps in (None,1e-4,1e-2,0.3,1.0):
        out=[]
        for lr in (3e-4,1e-3,3e-3,1e-2):
            torch.manual_seed(959)
            n=W03.MLP('softmax' if eps is None else 'born')
            if eps is not None: n.um.eps=eps
            B.mlp_trainiere(n,'mnist',959,20,lr=lr)
            out.append((100*B.acc(n,xva,yva),100*B.acc(n,xte,yte),lr))
        print(eps,max(out),flush=True)
