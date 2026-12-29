"""Real 7-8B models on a small machine: one layer in memory at a time (Llama, Mistral, Qwen2, Qwen3 families).

    prefill MODEL OUT REQ...    exact prompt cache of each request on disk (~1 GB each, bf16) and what the live scores would measure
    score(OUT, tiers)           KL to the exact cache on the answer, with bits[layer, block] per variant

Requests are named as in echokv_task_quality.py: 2 i is needle i, 2 i + 1 lookup i; fN is random-token filler N; qN asks for another
fact of N's document.
"""
import glob, json, os, random, sys, time
import numpy as np, torch
ROOT = __file__.rsplit("/results/", 1)[0]
sys.path.insert(0, ROOT)
from evaluation.quality_contract import model as M
from huggingface_hub import snapshot_download
from safetensors import safe_open
CTX, TAIL, DEV, DT = 8192, 32, "mps", torch.bfloat16  # the prompt's last TAIL tokens arrive in a second chunk and read the quantized cache
PRE = CTX - TAIL

class Net:
    def __init__(self, name):
        self.dir = snapshot_download(name, allow_patterns=["*.json", "model*.safetensors", "tokenizer*"], local_files_only=True)
        self.c = c = json.load(open(self.dir + "/config.json"))
        self.L, self.H, self.KV = c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
        self.D = c.get("head_dim") or c["hidden_size"] // self.H
        self.files = {k: f for f in glob.glob(self.dir + "/model*.safetensors") for k in safe_open(f, "pt").keys()}
        assert not (c.get("rope_scaling") or {}).get("rope_type") or c["rope_scaling"]["rope_type"] == "llama3"
        inv = 1.0 / (c.get("rope_theta", 1e4) ** (torch.arange(0, self.D, 2).double() / self.D))
        s = c.get("rope_scaling")
        if s:
            w = 2 * np.pi / inv; lo, hi, n, f = s["low_freq_factor"], s["high_freq_factor"], s["original_max_position_embeddings"], s["factor"]
            m = (n / w - lo) / (hi - lo); inv = torch.where(w > n / lo, inv / f, torch.where(w < n / hi, inv, (1 - m) * inv / f + m * inv))
        a = torch.arange(CTX + 512).double()[:, None] * inv[None]
        self.cos, self.sin = (torch.cat([x, x], 1).to(torch.float32).to(DEV) for x in (a.cos(), a.sin()))
    def get(self, k):
        with safe_open(self.files[k], "pt") as f: return f.get_tensor(k).to(DT).to(DEV)
    def layer(self, i):
        p = f"model.layers.{i}."
        return {k[len(p):]: self.get(k) for k in self.files if k.startswith(p)}
    def norm(self, x, w):
        x = x.float(); return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.c["rms_norm_eps"]) * w.float()).to(DT)
    def lin(self, w, n, x): return torch.nn.functional.linear(x, w[n + ".weight"], w.get(n + ".bias"))
    def qkv(self, w, h, start):  # h [b, t, E]
        x = self.norm(h, w["input_layernorm.weight"]); b, t, _ = x.shape
        q, k, v = (self.lin(w, f"self_attn.{n}_proj", x).view(b, t, -1, self.D) for n in "qkv")
        if "self_attn.q_norm.weight" in w: q, k = self.norm(q, w["self_attn.q_norm.weight"]), self.norm(k, w["self_attn.k_norm.weight"])
        q, k, v = (y.transpose(1, 2) for y in (q, k, v)); c, s = self.cos[start : start + t], self.sin[start : start + t]
        rot = lambda y: (y.float() * c + torch.cat([-y[..., self.D // 2 :], y[..., : self.D // 2]], -1).float() * s).to(DT)
        return rot(q), rot(k), v
    def attend(self, q, k, v, start, chunk=1024):
        r, out = self.H // self.KV, []
        k, v = k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)
        for i in range(0, q.shape[2], chunk):
            qi = q[:, :, i : i + chunk]; e = start + i + qi.shape[2]
            mask = torch.arange(e, device=DEV)[None] <= torch.arange(start + i, e, device=DEV)[:, None]
            out.append(torch.nn.functional.scaled_dot_product_attention(qi, k[:, :, :e], v[:, :, :e], attn_mask=mask[None, None]))
        return torch.cat(out, 2)
    def rest(self, w, h, o):
        h = h + self.lin(w, "self_attn.o_proj", o.transpose(1, 2).flatten(2)); x = self.norm(h, w["post_attention_layernorm.weight"])
        return h + self.lin(w, "mlp.down_proj", torch.nn.functional.silu(self.lin(w, "mlp.gate_proj", x)) * self.lin(w, "mlp.up_proj", x))
    def logits(self, h):
        return torch.nn.functional.linear(self.norm(h, self.get("model.norm.weight")), self.get("lm_head.weight" if "lm_head.weight" in self.files else "model.embed_tokens.weight")).float()

def energy(q, k, v, pos, scale, bs=64):
    """What kernels/score.py measures (K, V per block, at 1 bit) for query rows q [Hq, n, D]; pos: tokens each sees."""
    r, P = q.shape[0] // k.shape[0], k.shape[1] // bs * bs; T = k.shape[1]
    q, k, v = q.float(), k.float(), v.float()
    a = (q @ k.repeat_interleave(r, 0).transpose(1, 2) * scale).masked_fill(torch.arange(T, device=DEV)[None] >= pos[:, None], -1e9).softmax(-1)
    vr = v.repeat_interleave(r, 0); o = a @ vr
    vg = v[:, :P].unflatten(2, (-1, 32)); varv = ((vg.amax(3) - vg.amin(3)) ** 2).sum(2) * 32 / 12
    kg = k[:, :P].unflatten(1, (-1, 32)); vark = ((kg.amax(2) - kg.amin(2)) ** 2 / 12).repeat_interleave(r, 0)
    vl = (torch.einsum("hqd,hgd->hqg", q**2, vark) * scale**2).repeat_interleave(32, 2)
    a, vr = a[:, :, :P], vr[:, :P]
    dist = (vr**2).sum(2)[:, None] - 2 * o @ vr.transpose(1, 2) + (o**2).sum(2)[..., None]
    n = q.shape[1]
    ek = (a**2 * vl * dist).sum(0) ; ev = (a**2 * varv.repeat_interleave(r, 0)[:, None]).sum(0)
    return torch.stack([e.view(n, -1, bs).sum(2) for e in (ek, ev)]).cpu().numpy()  # [2, rows, blocks]

def ids_of(tok, r):
    if r[0] == "f":
        g = random.Random(900 + int(r[1:])); return [g.randrange(100, 30000) for _ in range(CTX + 32)]
    if r[0] == "w":  # WikiText: a passage and its true next 128 tokens
        from datasets import load_dataset
        x = tok("".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])).input_ids; i = int(r[1:]) * CTX
        return x[i : i + CTX + 128]
    if r[0] == "q": return M.other_question(tok, ids_of(tok, r[1:])[:CTX], 7000 + int(r[1:]))
    r = int(r); x = (M.lookup if r % 2 else M.needle)(tok, 200 + r // 2, CTX)[0].tolist()
    return x if r % 2 else x[:-1]

@torch.no_grad()
def prefill(name, out, reqs):
    from transformers import AutoTokenizer
    os.makedirs(out, exist_ok=True); tok = AutoTokenizer.from_pretrained(name, local_files_only=True); net = Net(name); t0 = time.time()
    reqs = [r for r in reqs if not os.path.exists(f"{out}/{r}.npz")]
    ids = {r: ids_of(tok, r) for r in reqs}; emb = net.get("model.embed_tokens.weight").cpu()
    h = {r: emb[torch.tensor(ids[r])][None] for r in reqs}; del emb  # on the CPU
    E = {r: [] for r in reqs}; ref = {}
    files = {r: open(f"{out}/{r}.kv.tmp", "wb") for r in reqs}
    for l in range(net.L):
        w = net.layer(l)
        for r in reqs:
            x = h[r].to(DEV); q, k, v = net.qkv(w, x, 0); o = net.attend(q, k, v, 0); h[r] = net.rest(w, x, o).cpu()
            n = len(ids[r]); rows = torch.arange(CTX - 8, n, device=DEV)  # the last 8 prompt queries, then each answer token's
            E[r].append(energy(q[0, :, rows], k[0], v[0], rows + 1, net.D**-0.5)[:, :, : CTX // 64])
            for y in (k, v): files[r].write(y[0, :, :CTX].contiguous().view(torch.int16).cpu().numpy().tobytes())
        torch.mps.empty_cache(); print(l, "%.0fs" % (time.time() - t0), flush=True)
    for r in reqs:
        files[r].close(); os.rename(f"{out}/{r}.kv.tmp", f"{out}/{r}.kv")
        lg = net.logits(h[r][:, CTX - 1 : -1].to(DEV))[0]; a = torch.tensor(ids[r][CTX:], device=DEV)
        np.savez(f"{out}/{r}.npz", ids=ids[r], E=np.stack(E[r]).astype(np.float32), right=(lg.argmax(-1) == a).all().item())
        print(r, "stock right:", (lg.argmax(-1) == a).all().item(), flush=True)

@torch.no_grad()
def score(name, out, r, variants):
    """variants: {name: bits [layers, 128] (0: exact)} -> {name: (KL per answer token, right)}. The first is the reference."""
    net = Net(name); z = np.load(f"{out}/{r}.npz"); ids = z["ids"]; names = ["exact"] + list(variants); V = len(names)
    bits = np.stack([np.zeros((net.L, 128), int)] + [np.asarray(variants[n]) for n in names[1:]])
    kv = np.memmap(f"{out}/{r}.kv", np.int16, "r").reshape(net.L, 2, net.KV, CTX, net.D)
    h = net.get("model.embed_tokens.weight")[torch.tensor(ids[PRE:].astype(np.int64), device=DEV)][None].expand(V, -1, -1)
    for l in range(net.L):
        w = net.layer(l); k0, v0 = (torch.from_numpy(kv[l, s, :, :PRE].copy()).view(DT).to(DEV)[None] for s in (0, 1))
        m = torch.tensor(bits[:, l], device=DEV).repeat_interleave(64, 1)[:, None, :PRE, None]; k, v = k0.expand(V, -1, -1, -1), v0.expand(V, -1, -1, -1)
        F = PRE // 32 * 32
        for b in (2, 4, 8): k, v = torch.where(m == b, M.quant_k(k0[:, :, :F], b), k), torch.where(m == b, M.quant_v(v0, b), v)
        q, kn, vn = net.qkv(w, h, PRE); h = net.rest(w, h, net.attend(q, torch.cat([k, kn], 2), torch.cat([v, vn], 2), PRE))
    lp = torch.log_softmax(net.logits(h[:, TAIL - 1 : -1]), -1); a = torch.tensor(ids[CTX:].astype(np.int64), device=DEV)
    d = lp - lp[:1]; kl = (lp[:1].exp() * (torch.expm1(d) - d)).sum(-1).cpu().numpy(); ok = (lp.argmax(-1) == a).all(1).cpu().numpy()
    return {n: (kl[i], bool(ok[i])) for i, n in enumerate(names)}

if __name__ == "__main__" and sys.argv[1] == "prefill": prefill(sys.argv[2], sys.argv[3], sys.argv[4:])
