"""True sensitivity C and live scores E under different query samples (1B model, local)."""
import sys, numpy as np, torch, time
sys.path.insert(0, ".")
from evaluation.quality_contract import model as M
from echokv_vllm.quant import fake_quant
P, DEC, G = 4096, 64, 32
VAR = {"128": (128, 128, None), "last1": (1, 1, 4), "last2": (2, 2, 4), "last4": (4, 4, 4), "last8": (8, 8, 4), "last16": (16, 16, 4), "last32": (32, 32, 4), "16of128": (128, 16, 4)}

def energies(module, q, k, v, span, n, bits):
    P = k.shape[2]; rep = q.shape[1] // k.shape[1]
    rows = torch.linspace(P - span, P - 1, n).round().long().to(q.device) if n > 1 else torch.tensor([P - 1], device=q.device)
    kg = k[0].unflatten(1, (-1, G)); vk = ((kg.amax(2) - kg.amin(2)) ** 2 / 12).repeat_interleave(rep, 0)
    vg = v[0].unflatten(2, (-1, G)); vv = ((vg.amax(3) - vg.amin(3)) ** 2).sum(2) * G / 12
    if bits: k, v = M.quant_k(k, bits), M.quant_v(v, bits)
    kr, vr = k[0].repeat_interleave(rep, 0), v[0].repeat_interleave(rep, 0)
    qi = q[0, :, rows]
    a = qi @ kr.transpose(1, 2) * module.scaling
    t = torch.arange(P, device=q.device)
    a = a.masked_fill(t[None] > rows[:, None], -1e9).softmax(-1)
    ev = (a**2 * vv.repeat_interleave(rep, 0)[:, None]).sum((0, 1)) / n
    vl = (torch.einsum("hqd,hgd->hqg", qi**2, vk) * module.scaling**2).repeat_interleave(G, 2)
    o = a @ vr
    d = (vr**2).sum(2)[:, None] - 2 * o @ vr.transpose(1, 2) + (o**2).sum(2)[..., None]
    ek = (a**2 * vl * d).sum((0, 1)) / n
    return torch.stack([ek.view(-1, 64).sum(1), ev.view(-1, 64).sum(1)]).cpu().numpy()

class R(M.Request):
    def _score(self, layer, module, q, k, v):
        for n, a in VAR.items(): self.E[n][layer] = energies(module, q, k, v, *a)
        return k, v
model, tok = M.load("unsloth/Llama-3.2-1B-Instruct")
tests = [("wiki", x) for x in M.passages(tok, "wiki", 7, P + DEC, seed=5)] + [("math", x) for x in M.passages(tok, "math", 7, P + DEC, seed=5)]
tests += [("needle", M.needle(tok, 300 + i, P)[0]) for i in range(5)] + [("lookup", M.lookup(tok, 300 + i, P)[0]) for i in range(5)]
C, E, kinds = [], [], []
for w, x in tests:
    t = time.time(); L = model.config.num_hidden_layers
    R.E = {n: np.zeros((L, 2, P // 64)) for n in VAR}
    r = R(model, x[None], P, 64, keep_tiers=False)
    C.append(r.fisher()); E.append(np.stack([R.E[n] for n in VAR])); kinds.append(w); del r; M.free()
    print(w, "%.1fs" % (time.time() - t), C[-1].sum() / 225, flush=True)
    np.savez(sys.argv[1], C=np.stack(C), E=np.stack(E), kinds=kinds, names=list(VAR))
