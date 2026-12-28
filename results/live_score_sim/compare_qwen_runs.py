import json,glob,numpy as np
o=json.load(open(glob.glob("results/echokv_gpu/20261227_180627/*/tasks.json")[0]))["results"]; n=json.load(open(glob.glob("results/echokv_gpu/20261227_185012/*/tasks.json")[0]))["results"]
rng=np.random.default_rng(0); k=lambda r,c:np.array(r[c]["drift"]["kl"])*1e3
R={"INT4":k(o,"echokv-int4"),"table 3.5":k(o,"echokv-3.5bit-qwen3"),"old live 3.5":k(o,"echokv-3.5bit-live-qwen3"),"old live 3":k(o,"echokv-3bit-live-qwen3"),"NEW live 3.5":k(n,"echokv-3.5bit-live-qwen3"),"NEW live 3":k(n,"echokv-3bit-live-qwen3")}
i=rng.integers(0,32,(20000,32))
for m,x in R.items():
    out="%-13s mean %.2f ± %.2f median %.2f max %.1f"%(m,x.mean(),x.std(ddof=1)/32**.5,np.median(x),x.max())
    for ref in ("INT4","table 3.5","old live 3.5"):
        b=R[ref]; q=b[i].mean(1)/x[i].mean(1); out+=" | %s/this %.2f [%.2f, %.2f] worse %d"%(ref,b.mean()/x.mean(),*np.percentile(q,[5,95]),(x>b).sum())
    print(out)
for c in ("echokv-3.5bit-live-qwen3","echokv-3bit-live-qwen3"):
    for r in (o,n): print(c, {a:r[c]["drift"]["cache"][a] for a in ("squeezed_blocks","demoted_blocks","live_scores","blocks_now")}, sum(r[c]["retrieval"]["right"]), "nll %.4f"%np.mean(np.array(r[c]["drift"]["nll"])-np.array(r["stock"]["drift"]["nll"])))
