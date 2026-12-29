import glob, sys, numpy as np, followup as F
from concurrent.futures import ProcessPoolExecutor
d="PREFILL_DIR"
def one(a):
    bits,N,most,w=a
    E={r:np.load(f"{d}/{r}.npz")["E"][:,:,:8].mean(2) for r in ("5","f0","f1","f2")}
    return a,F.serve("mistral-7b-instruct-v0.3",bits,N,E,"5",["f0","f1","f2"],w,most)
if __name__=="__main__":
    jobs=[(b,N,m,w) for b,N in ((3.5,3386),(3.0,3808)) for m in (4,8,16) for w in (1,4,8,16)]
    with ProcessPoolExecutor(5) as p:
        for a,r in p.map(one,jobs): print(a,["evicted" if x is None else {b:round(float((x==b).mean()),2) for b in (2,4,8)} for x in r],flush=True)
