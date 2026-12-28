"""Llama-3.1-8B, drift passage by passage: live scores before and after per-request scaling."""
import json,glob,numpy as np
L=lambda d: json.load(open(glob.glob(f"results/echokv_gpu/{d}/*/tasks.json")[0]))["results"]
o,n,t=L("20261227_172318"),L("20261227_190411"),L("20261227_162715"); k=lambda r,c:np.array(r[c]["drift"]["kl"])*1e3
print(list(t))
R={"INT4":k(o,"echokv-int4"),"old live 3.5":k(o,"echokv-3.5bit-live"),"old live 3":k(o,"echokv-3bit-live"),"NEW live 3.5":k(n,"echokv-3.5bit-live"),"NEW live 3":k(n,"echokv-3bit-live")}
if "echokv-3.5bit" in t: R["table 3.5"]=k(t,"echokv-3.5bit")
i=np.random.default_rng(0).integers(0,32,(20000,32))
for m,x in R.items():
    out="%-13s mean %.2f ± %.2f median %.2f max %.1f"%(m,x.mean(),x.std(ddof=1)/32**.5,np.median(x),x.max())
    for ref in ("INT4","old live 3.5","table 3.5"):
        if ref in R: b=R[ref]; q=b[i].mean(1)/x[i].mean(1); out+=" | %s/this %.2f [%.2f, %.2f] worse %d"%(ref,b.mean()/x.mean(),*np.percentile(q,[5,95]),(x>b).sum())
    print(out)
for c in ("echokv-3.5bit-live","echokv-3bit-live"): print(c,"retrieval misses",[j for j,v in enumerate(n[c]["retrieval"]["right"]) if not v],"before",[j for j,v in enumerate(o[c]["retrieval"]["right"]) if not v])
