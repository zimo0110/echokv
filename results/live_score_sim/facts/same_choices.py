import sys,time; sys.path.insert(0,'.'); sys.path.insert(0,sys.argv[1])
import numpy as np, old_pool, echokv_vllm.pool as new_pool
from echokv_vllm.write_plan import SharedState
from echokv_vllm.scores import load_scores
def go(M,seed,bits,n=3386):
    r=np.random.default_rng(seed); sh=SharedState(n,64,32,64,kref_window=32,device="cpu")
    p=M.ChunkPool(sh,32,int((bits/2-1)*32*n),load_scores("mistral-7b-instruct-v0.3",32,64),True,reuse=False); T=0; tags=[]
    runs=[]; free=list(range(n))
    for s in range(120):
        sh.planner.step+=1; k=int(r.integers(4,129))
        while len(free)<k: free+=runs.pop(0).tolist()
        b=np.array(free[:k]); del free[:k]; runs.append(b); p.place(b,np.arange(k),np.full(k,k))
        t=time.perf_counter(); p.open(b,8,protect=b); T+=time.perf_counter()-t; sh.fill_h[b]=64; sh.last_h[b]=sh.planner.step; p.take_shrinks()
        if s%16==0: p.quote()
        tags.append(p.tag.copy())
    return np.stack(tags),T/120*1e3
for bits in (2.5,3,3.5,4,5):
    for seed in range(3):
        (a,ta),(b,tb)=go(old_pool,seed,bits),go(new_pool,seed,bits); print(bits,seed,"same tiers:",np.array_equal(a,b),"ms per open old %.2f new %.2f"%(ta,tb))
