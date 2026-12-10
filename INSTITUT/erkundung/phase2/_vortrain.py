import sys; sys.path.insert(0,'.')
import _p2 as P, time
for s in (950,951,952):
    t=time.time(); n=P.lm_fp(s); print(s, P.val_bpc(n), time.time()-t, flush=True)
