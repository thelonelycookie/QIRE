"""Audit Welle 3, Nachrechnung auf Tuning-Seeds (kein Befund). Budgetkurven und Skalenprobe. Aufruf: python3 n_budget.py w02|w04|w09|w01|w08"""
import sys
from pathlib import Path
ERK = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ERK), str(ERK.parent)]
import torch, _basis as B, _w3bild as W
seeds=(959,960,961); LRS=W.LR_GITTER
def merk(f,d): return tuple(W.feste_merkmale(f,d[i]) if i%2==0 else d[i] for i in range(6))
def vorz(seed,tag,D=256): return (torch.randint(0,2,(D,),generator=torch.Generator().manual_seed(seed*101+tag))*2-1).float()
part=sys.argv[1]
if part=='w02':
    D=256
    for ds in ('mnist','fashion_mnist'):
        res={}
        for seed in seeds:
            d=W.bild16(ds,seed)
            Q=[torch.linalg.qr(torch.randn(D,D,generator=torch.Generator().manual_seed(seed*7+j)))[0] for j in (1,2)]
            had=lambda x,s:B.fwht(x*s)**2
            for k in (32,64,128,256):
                idx=torch.randperm(D,generator=torch.Generator().manual_seed(seed+k))[:k]
                arme={'idee':lambda x:torch.cat([(x**2)[:,idx],had(x,vorz(seed,1))[:,idx]],1),
                      'zwei_hadamard':lambda x:torch.cat([had(x,vorz(seed,1))[:,idx],had(x,vorz(seed,2))[:,idx]],1),
                      'zwei_zufall':lambda x:torch.cat([((x@Q[0])**2)[:,idx],((x@Q[1])**2)[:,idx]],1)}
                for a,f in arme.items():
                    res.setdefault((2*k,a),[]).append(W.kopf_auf_merkmalen(merk(f,d),None,seed,40,10,(1e-3,3e-3,1e-2))['acc_test'])
        for k,v in res.items(): print(ds,k,round(sum(v)/3,2),flush=True)
if part=='w04':
    D,N=256,1024
    for ds in ('mnist','fashion_mnist'):
        res={}
        for seed in seeds:
            d=W.bild16(ds,seed)
            ff=W.sg.Fastfood(D,N,False,torch.Generator().manual_seed(seed*31+N))
            vz=lambda x:torch.where(x>=0,1.0,-1.0)
            R=torch.where(torch.randn(D,N,generator=torch.Generator().manual_seed(seed*97))>=0,1.0,-1.0)/16
            for a,f in {'idee':lambda x:ff(vz(x)).abs(),'zufall_binaer_fest':lambda x:(vz(x)@R).abs()}.items():
                for n in (64,256,1024):
                    res.setdefault((a,n),[]).append(W.kopf_auf_merkmalen(merk(lambda x:f(x)[:,:n],d),None,seed,30,10,LRS)['acc_test'])
        for k,v in res.items(): print(ds,k,round(sum(v)/3,2),flush=True)
if part=='w09':
    d=W.merkmale_split('cifar10',False)
    import torch.nn.functional as F
    ln=lambda x:F.layer_norm(x,x.shape[-1:]); l2=lambda x:x/x.norm(dim=1,keepdim=True)
    res={}
    for seed in seeds:
        ff=W.sg.Fastfood(512,2048,False,torch.Generator().manual_seed(seed*31+2048))
        for a,nf in {'ohne':lambda x:x,'ln_davor':ln,'ln_davor/sqrt(d)':lambda x:ln(x)/512**.5,'l2':l2,'l2*sqrt(d)':lambda x:l2(x)*512**.5}.items():
            z=merk(lambda x:ff(nf(x))**2,d)
            r=W.kopf_auf_merkmalen(z,None,seed,30,10,(1e-5,3e-5,1e-4,3e-4,1e-3))
            res.setdefault(a,[]).append((r['acc_test'],r['lr'],float(z[0].var(1).mean())))
    for k,v in res.items(): print(k,round(sum(a[0] for a in v)/3,2),[a[1] for a in v],v[0][2],flush=True)
if part=='w01':
    d=W.merkmale_split('cifar10',False)
    res={}
    for seed in seeds:
        lrs=(3e-5,1e-4,3e-4,1e-3)
        for a,bau in {'Ks':lambda:W.FastfoodNetz(512,2048,10,True,seed),'Klin':lambda:torch.nn.Linear(512,10)}.items():
            r=W.kopf_trainiere(bau,d,seed,30,lrs); res.setdefault(a,[]).append((r['acc_test'],r['lr']))
    for k,v in res.items(): print(k,round(sum(a[0] for a in v)/len(v),2),[a[1] for a in v],flush=True)
if part=='w08':
    import W08
    for ds,kan in (('cifar10',3),('fashion32',1)):
        d=W.bild32(ds,False,n_train=18000,n_val=2000,n_test=5000)
        p=[W08.psi(d[i],kan) if i%2==0 else d[i] for i in range(6)]
        for t in (2.0,4.0,8.0):
            U=torch.from_numpy(W08.walk_U(32,t)) if t==2.0 else None
            if U is None:
                from scipy.linalg import expm
                U=torch.from_numpy(expm(-1j*t*W08.gitter_A(32)).astype('complex64'))
            Ur,Ui=U.real.contiguous(),U.imag.contiguous()
            z=tuple(W.feste_merkmale(lambda x:((x@Ur.T)**2+(x@Ui.T)**2).reshape(len(x),-1),p[i],500) if i%2==0 else p[i] for i in range(6))
            r=W.kopf_auf_merkmalen(z,None,959,25,10,W.LR_GITTER,bs=256)
            print(ds,t,r['acc_test'],r['acc_val'],r['lr'],flush=True)
