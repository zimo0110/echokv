"""Every version of live scores at 3.5 bits on the H100, passage by passage. LLAMA-RUN QWEN-RUN (globs) with the floor."""
import sys,json,glob,numpy as np
L=lambda d: json.load(open(glob.glob(f"results/echokv_gpu/{d}/tasks.json")[0]))["results"]
rng=np.random.default_rng(0)
def cmp(title,V,part):
    X={m:np.array(L(d)[c][part]["kl"])*1e3 for m,(d,c) in V.items()}; n=len(X["floor (now)"]); i=rng.integers(0,n,(20000,n)); print(title,part)
    for m,x in X.items():
        o=f"  {m:12s} {x.mean():.3f} ± {x.std(ddof=1)/n**.5:.3f} max {x.max():.1f}"
        for ref in ("INT4","table","per request"):
            b=X[ref]; q=b[i].mean(1)/x[i].mean(1); o+=" | %s/this %.2f [%.2f, %.2f] worse %d"%(ref,b.mean()/x.mean(),*np.percentile(q,[5,95]),(x>b).sum())
        print(o)
for part in ("drift","retrieval"):
    if sys.argv[1] != "-":
        cmp("Llama-3.1-8B",{"INT4":("20261227_172318/*","echokv-int4"),"table":("20261227_195946/*Llama*","echokv-3.5bit"),"per request":("20261227_190411/*","echokv-3.5bit-live"),"cautious":("20261227_195946/*Llama*","echokv-3.5bit-live"),"floor (now)":(sys.argv[1],"echokv-3.5bit-live")},part)
    if len(sys.argv)>2:
        cmp("Qwen3-8B",{"INT4":("20261227_180627/*","echokv-int4"),"table":(sys.argv[2],"echokv-3.5bit-qwen3"),"table, old":("20261227_180627/*","echokv-3.5bit-qwen3"),"per request":("20261227_185012/*","echokv-3.5bit-live-qwen3"),"cautious":("20261227_195946/*Qwen*","echokv-3.5bit-live-qwen3"),"floor (now)":(sys.argv[2],"echokv-3.5bit-live-qwen3")},part)
