import json,glob,numpy as np,sys
sys.path[:0]=["."]
for f in glob.glob("results/echokv_gpu/20261227_180627/*/tasks.json")+glob.glob("results/echokv_gpu/20261227_172318/*/tasks.json"):
    d=json.load(open(f)); r=d["results"]; print(f, {k:v for k,v in d["args"].items() if k in("fillers","lead_fillers","context","forced")})
    for n,x in r.items():
        for part in ("drift",):
            c=x[part].get("cache")
            if c: print(" ",n,part,c)
        if n!="stock": k=np.array(x["drift"]["kl"])*1e3; print("   worst passages",[(int(i),round(float(k[i]),1)) for i in np.argsort(-k)[:7]])
from echokv_vllm.scores import *
B=128; cl=block_class(np.arange(B)==0,B-np.arange(B))
for t,f in (("llama-3.1-8b-instruct","llama8_table"),("qwen3-8b","qwen3_8b_table")):
    z=np.load(f"evaluation/quality_contract/results/{f}_budget_calibration.npz"); C,E=z["C"],z["E"]; L=C.shape[1]
    tab=load_scores(t,L,64)[:,cl]; fac,w2=load_live(t,L,64); s=np.stack([(fac[:,:,cl]*e**w2).sum(1) for e in E]); c=C.sum(2)
    q=lambda x: np.round(x,2)
    print(t,"live/table: median %.2f, geo %.2f, summed %.2f | true/table geo %.2f sum %.2f | live/true sum %.2f"%(np.median(s/tab),np.exp(np.log(s/tab).mean()),s.sum()/tab.sum()/8,np.exp(np.log(c/tab).mean()),c.sum()/tab.sum()/8,s.sum()/c.sum()))
    print("  per text geo live/table",q(np.exp(np.log(s/tab).mean((1,2)))),"true/table",q(np.exp(np.log(c/tab).mean((1,2)))))
    print("  by layer quarter",[round(float(np.exp(np.log(s/tab)[:,a].mean())),2) for a in np.array_split(np.arange(L),4)])
