"""Host time of the pool's steps at Llama-8B size, 8 GiB at 3.5 bits."""
import sys, time, numpy as np
sys.path.insert(0,".")
from echokv_vllm.pool import ChunkPool; from echokv_vllm.spare import SpareCopies
from echokv_vllm.scores import load_scores, load_live
from echokv_vllm.tiered_cache import TieredLayout
from echokv_vllm.write_plan import SharedState
from echokv_vllm.kernels import shrink
L,N,T=32,3386,"llama-3.1-8b-instruct"
sh=SharedState(N,64,32,64,kref_window=32,device="cpu"); pool=ChunkPool(sh,L,int(.75*L*N),load_scores(T,L,64),True,True,load_live(T,L,64))
lay=TieredLayout(8,128,64,3.5); pool.spare=SpareCopies(lay,L,N,12*2**30)
def t(f,n=20):
    x=[]
    for _ in range(n): a=time.perf_counter(); f(); x.append(time.perf_counter()-a)
    return "%.2f ms"%(1e3*np.median(x))
def ops():
    o=pool.take_shrinks()
    if len(o): pool.spare.plan_saves(*o[:,:3].T)
    return len(o)
R=[np.arange(i*128,(i+1)*128) for i in range(26)]
for r in R:
    sh.planner.step+=1; pool.place(r,np.arange(128),np.full(128,128)); pool.open(r,8,protect=r); sh.fill_h[r]=64; ops()
def use(k): 
    sh.planner.step+=1; b=np.concatenate(k); pool.refresh(b,np.tile(np.arange(128),len(k)),np.full(b.size,128))
use(R[18:]); pool.quote()
for r in R[:8]: sh.planner.step+=1; pool.place(r,np.arange(128),np.full(128,128)); pool.open(r,8,protect=r); sh.fill_h[r]=64; ops()
use(R[18:]+R[:8]); 
print("tiers of a cached document",{b:round(float((pool.tag[:,R[12]]==b).mean()),2) for b in (2,4,8)})
print("refresh",t(lambda:use(R[18:]+R[:8])),"quote",t(pool.quote),"available",t(pool.spare.available))
use(R[18:]+R[:8]+[R[12]]); pool.hold(R[12],4)
none=np.zeros(0,dtype=np.int64); a=time.perf_counter(); n=pool.grow(none,among=R[12]); b=time.perf_counter(); m=ops(); c=time.perf_counter()
print("grow one 8K document: %d blocks, %.1f ms; %d shrink for it, planned in %.1f ms"%(n,1e3*(b-a),m,1e3*(c-b)),"MiB in %.0f"%(sum(pool.spare.entry(int(x[3])) for x in pool.take_grown()[0][0])/2**20))
print("nothing to grow",t(lambda:pool.grow(none)))
