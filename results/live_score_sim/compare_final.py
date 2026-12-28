"""3.5 bits on the H100, passage by passage. RUN/FOLDER live-config table-config RUN/FOLDER-with-INT4 (globs)"""
import sys,json,glob,numpy as np
L=lambda d: json.load(open(glob.glob(f"results/echokv_gpu/{d}/tasks.json")[0]))["results"]
r,i4=L(sys.argv[1]),L(sys.argv[4]); live,table=sys.argv[2:4]
for part in ("drift","retrieval"):
    k=lambda x,c:np.array(x[c][part]["kl"])*1e3
    X={"INT4":k(i4,"echokv-int4"),"table":k(r,table),"live":k(r,live)}; n=len(X["live"]); i=np.random.default_rng(0).integers(0,n,(20000,n))
    for m,x in X.items():
        o=f"{part:9s} {m:6s} mean {x.mean():.3f} ± {x.std(ddof=1)/n**.5:.3f} median {np.median(x):.3f} max {x.max():.1f}"
        for ref in ("INT4","table"): b=X[ref]; q=b[i].mean(1)/x[i].mean(1); o+=" | %s/this %.2f [%.2f, %.2f] worse %d/%d"%(ref,b.mean()/x.mean(),*np.percentile(q,[5,95]),(x>b).sum(),n)
        print(o)
print("retrieval", {c:sum(v["retrieval"]["right"]) for c,v in r.items()})
