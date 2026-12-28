"""How close was the token that changed? Replays test_checks_change_nothing_for_clients' prompts with INT4 KV in HF."""
import sys, importlib.util, torch
R=sys.argv[1] if len(sys.argv) > 1 else "."  # repo root, at commit 86d3ada (the prompts come from RESULTS.md)
spec=importlib.util.spec_from_file_location("q",f"{R}/echokv_vllm/quant.py"); q=importlib.util.module_from_spec(spec); spec.loader.exec_module(q)
from transformers import AutoTokenizer, AutoModelForCausalLM
name="Qwen/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(name); m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float32).eval()
ids=tok("\n".join(open(f"{R}/{f}").read() for f in ("RESULTS.md","README.md","HANDOFF.md"))).input_ids
prompts=[ids[i*420:i*420+388] for i in range(12)]
@torch.no_grad()
def run(p,noise=0.0,seed=0,n=32,quant=True,force=None):
    g=torch.Generator().manual_seed(seed)
    o=m(torch.tensor([p]),use_cache=True); c=o.past_key_values; out=[];gaps=[];logits=o.logits[0,-1]
    raw=[(l.keys.clone(),l.values.clone()) for l in c.layers]
    for s in range(n):
        lp=logits.log_softmax(-1); t=lp.topk(2); nxt=int(t.indices[0]) if force is None or s>=len(force) else force[s]
        out.append(nxt); gaps.append((float(t.values[0]-t.values[1]),t.indices.tolist()))
        if tok.decode([nxt]).find(".")>=0: break
        if quant:
            for l,(k,v) in zip(c.layers,raw):
                nk=k*(1+noise*torch.randn(k.shape,generator=g)); nv=v*(1+noise*torch.randn(v.shape,generator=g))
                l.keys=q.fake_quant_channels(nk.transpose(1,2),4,32).transpose(1,2); l.values=q.fake_quant(nv,4,32)
        o=m(torch.tensor([[nxt]]),past_key_values=c,use_cache=True); logits=o.logits[0,-1]
        raw=[(torch.cat([k,l.keys[:,:,-1:]],2),torch.cat([v,l.values[:,:,-1:]],2)) for l,(k,v) in zip(c.layers,raw)]
    return out,gaps
for i,p in enumerate(prompts):
    o,g=run(p); j=min(range(len(g)),key=lambda x:g[x][0])
    print(i,o,"closest call: token",j,"gap %.4f"%g[j][0],g[j][1])
p=prompts[10]
print("prompt 10, full precision:",run(p,quant=False,force=[220,17],n=3))
print("prompt 10, INT4:",run(p,force=[220,17],n=3))
for noise in (1e-6,1e-5,1e-4):
    r=[run(p,noise,s,n=3,force=[220,17]) for s in range(12)]
    print("noise",noise,"third token:",[x[0][2] for x in r],["%.3f"%x[1][2][0] for x in r])
print("--- larger noise")
for noise in (1e-3,2e-3,4e-3):
    r=[run(p,noise,s,n=3,force=[220,17]) for s in range(40)]
    d=[x[1][2] for x in r]; sg=[a if t[0]==17 else -a for a,t in d]
    print("noise",noise,"flips to 16:",sum(x[0][2]==16 for x in r),"of 40; gap mean %.3f sd %.3f"%(sum(sg)/40, torch.tensor(sg).std()))
