"""Fake-quantised KV attention, output KL and Fisher noise coefficients (HF models, batch 1)."""

import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

# transformers imports the pip package `kernels`, which this repo's kernels/ would shadow.
_path, _root = sys.path[:], Path(__file__).resolve().parents[2]
sys.path[:] = [p for p in _path if Path(p or ".").resolve() != _root]
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache  # noqa: E402
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: E402

sys.path[:] = _path

from echokv_vllm.canary import canary_kl  # noqa: E402
from echokv_vllm.quant import fake_quant, fake_quant_channels  # noqa: E402

GROUP = 32
QUERIES = 128  # trailing prefix queries that score the blocks
WORKLOADS = ("wiki", "math", "code", "chat")
_state = {"bits": None, "hook": None}


def quant_k(k, bits):
    return fake_quant_channels(k.transpose(1, 2), bits, GROUP).transpose(1, 2).to(k.dtype)


def quant_v(v, bits):
    return fake_quant(v, bits, GROUP).to(v.dtype)


def _attention(module, query, key, value, mask, **kw):
    layer = module.layer_idx
    if _state["hook"]:
        key, value = _state["hook"](layer, module, query, key, value)
    if _state["bits"]:
        bk, bv = _state["bits"].get((layer, "k")), _state["bits"].get((layer, "v"))
        key = quant_k(key, bk) if bk else key
        value = quant_v(value, bv) if bv else value
    nq, nk = query.shape[2], key.shape[2]
    if mask is None and nq != nk:
        # HF gives a custom attention no mask, and sdpa's is_causal is aligned to the top left.
        last = torch.arange(nk - nq, nk, device=query.device)[:, None]
        mask = (torch.arange(nk, device=query.device)[None] <= last)[None, None]
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    if torch.is_grad_enabled() and key.requires_grad:
        # sdpa repeats K and V once per query head; rebuild that in the backward pass instead of storing it.
        return checkpoint(sdpa, module, query, key, value, mask, use_reentrant=False, **kw)
    return sdpa(module, query, key, value, mask, **kw)


ALL_ATTENTION_FUNCTIONS.register("echo", _attention)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def free():
    {"cuda": torch.cuda.empty_cache, "mps": getattr(torch.mps, "empty_cache", None)}.get(device(), lambda: None)()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="sdpa")
    model = model.to(device()).eval().requires_grad_(False)
    model.config._attn_implementation = "echo"
    return model, tok


def _wiki(split):
    from datasets import load_dataset

    text = "".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"])
    return [x for x in text.split("\n = ") if len(x) > 200]


def texts(workload, calibration=False, disjoint=False):
    """disjoint: calibration text never appears in test text (needed at long lengths, where a few
    requests use up a whole split). Off by default because the archived 1,536-token runs shared it."""
    from datasets import load_dataset

    cal = calibration and disjoint
    if workload == "wiki":
        return _wiki("validation" if calibration else "test")
    if workload == "math":
        d = load_dataset("openai/gsm8k", "main", split="train" if cal else "test")
        return [f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in d]
    if workload == "code":
        d = load_dataset("google-research-datasets/mbpp", "full", split="train+validation" if cal else "test")
        return [f"# {r['text']}\n{r['code']}\n{chr(10).join(r['test_list'])}\n\n" for r in d]
    d = load_dataset("databricks/databricks-dolly-15k", split="train")
    d = [f"User: {r['instruction']}\n{r['context']}\nAssistant: {r['response']}\n\n" for r in d]
    return d[int(cal) :: 2] if disjoint else d


def prefix_ids(tok):
    return [tok.bos_token_id] if tok.bos_token_id is not None and tok("a").input_ids[0] == tok.bos_token_id else []


def passages(tok, workload, n, length, seed, calibration=False, disjoint=False, partial=False):
    """partial: return fewer than n when the text runs out."""
    pool, pre, out, buf = texts(workload, calibration, disjoint), prefix_ids(tok), [], []
    random.Random(seed).shuffle(pool)
    for text in pool:
        buf += tok(text, add_special_tokens=False).input_ids
        if len(buf) >= length - len(pre):
            out.append(pre + buf[: length - len(pre)])
            buf = []
        if len(out) == n:
            return torch.tensor(out)
    if partial and out:
        return torch.tensor(out)
    raise ValueError(f"not enough {workload} text")


CITIES = "Paris Tokyo Cairo Lima Oslo Delhi Rome Quito Seoul Havana Dublin Athens Nairobi Lisbon Vienna Toronto".split()


def needle(tok, i, prefill):
    """Six city codes at random positions in WikiText; the prompt ends by asking for one."""
    rng, pool = random.Random(1000 + i), _wiki("test")
    enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
    filler = pool[rng.randrange(5, 40)] + "\n".join(pool[(40 + 3 * i + j) % len(pool)] for j in range(100))
    filler, cities = enc(filler), rng.sample(CITIES, 6)
    code = {c: str(rng.randrange(1000000, 9999999)) for c in cities}
    asked = cities[rng.randrange(6)]
    facts = [enc(f"\nThe secret code for {c} is {code[c]}.\n") for c in cities]
    tail = enc(f"\nQuestion: What is the secret code for {asked}?\nAnswer: The secret code for {asked} is")
    pre = prefix_ids(tok)
    room = prefill - len(pre) - len(tail) - sum(map(len, facts))
    ids, last = list(pre), 0
    for fact, cut in zip(facts, sorted(rng.sample(range(40, room - 40), 6))):
        ids += filler[last:cut] + fact
        last = cut
    ids += filler[last:room] + tail
    assert len(ids) == prefill
    return torch.tensor([ids + enc(f" {code[asked]}.")])


def lookup(tok, i, prefill):
    """A long list of records with random 32-character values; the prompt ends by asking for one."""
    rng, pre = random.Random(5000 + i), prefix_ids(tok)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
    names = rng.sample(range(10000, 100000), prefill // 16)
    lines = [(n, "%032x" % rng.getrandbits(128)) for n in names]
    head = enc("Each record below has an id and a value.\n")
    tail = lambda n: enc(f"\nQuestion: What is the value of record {n}?\nAnswer: The value of record {n} is")  # noqa: E731
    room, body, kept = prefill - len(pre) - len(head) - len(tail(names[0])), [], []
    for n, v in lines:
        ids = enc(f"Record {n}: {v}\n")
        if len(body) + len(ids) > room:
            break
        body += ids
        kept.append((n, v))
    asked, value = kept[rng.randrange(len(kept))]
    pad = enc("\n")[-1:] * (room - len(body) + len(tail(names[0])) - len(tail(asked)))
    ids = pre + head + body + pad + tail(asked)
    assert len(ids) == prefill
    return torch.tensor([ids + enc(f" {value}")])


def other_question(tok, ids, seed):
    """The document of a ``needle`` or ``lookup`` prompt ``ids`` with a question about another of its facts, as long as before, and
    the answer. Only the last few tokens before the question may differ."""
    enc = lambda s: tok(s, add_special_tokens=False).input_ids  # noqa: E731
    doc, question = tok.decode(ids).rsplit("\nQuestion:", 1)
    lines, rng = [x.strip() for x in doc.split("\n")], random.Random(seed)
    if "value of record" in question:
        facts = [x[len("Record ") :].split(": ") for x in lines if x.startswith("Record ")]
        facts, what, end = [f for f in facts if len(f) == 2 and len(f[1]) == 32], "value of record", ""
    else:
        what, end = "secret code for", "."
        facts = [x[len("The secret code for ") :].rstrip(".").split(" is ") for x in lines if x.startswith("The secret code for ")]
    ask = lambda n: enc(f"\nQuestion: What is the {what} {n}?\nAnswer: The {what} {n} is")  # noqa: E731
    old = next(n for n, _ in facts if f" {n}?" in question)
    new, value = rng.choice([f for f in facts if f[0] != old])
    n, tail = len(ids) - len(ask(old)), ask(new)
    assert list(ids[n:]) == ask(old)
    room = len(ids) - len(tail)
    body = list(ids[: min(n, room)])
    return body + enc("\n")[-1:] * (room - len(body)) + tail + enc(f" {value}{end}")[: -1 if end else None]


@torch.no_grad()
def hidden(model, ids, bits=None, hook=None):
    _state.update(bits=bits, hook=hook)
    try:
        return model.model(ids.to(device()), use_cache=False).last_hidden_state
    finally:
        _state.update(bits=None, hook=None)


@torch.no_grad()
def output_kl(model, ref, new, chunk=256):
    """KL(ref || new) of the next-token distributions, nats/token, per batch row."""
    a, b, out = ref.flatten(0, 1), new.flatten(0, 1), []
    for i in range(0, len(a), chunk):
        p = torch.log_softmax(model.lm_head(a[i : i + chunk]), -1)
        d = torch.log_softmax(model.lm_head(b[i : i + chunk]), -1) - p
        out.append((p.exp() * (torch.expm1(d) - d)).sum(-1))  # stable near zero
    return torch.cat(out).view(ref.shape[:2]).mean(1).cpu().numpy()


def _score_grad(model, h, chunk=256):
    """d log p(y)/d h with y sampled from the model itself (true Fisher, not empirical)."""
    w, out = model.lm_head.weight, []
    with torch.no_grad():
        for i in range(0, len(h), chunk):
            p = torch.softmax(model.lm_head(h[i : i + chunk]), -1)
            out.append(w[torch.multinomial(p, 1)[:, 0]] - p @ w)
    return torch.cat(out)


class Request:
    """One request: a full-precision prefix cache, demoted by blocks, then a continuation."""

    def __init__(self, model, ids, prefill, block, keep_tiers=True):
        """keep_tiers=False quantises on demand: slower, but one spare copy of the cache instead of three."""
        self.model, self.ids, self.prefill, self.block = model, ids, prefill, block
        self.layers, self.blocks = model.config.num_hidden_layers, prefill // block
        self.local = np.zeros((self.layers, 2, self.blocks))  # E: local output-error energy at g=1
        self.canary = np.zeros((self.layers, 3))
        cache = DynamicCache()
        _state["hook"] = self._score
        try:
            with torch.no_grad():
                model.model(ids[:, :prefill].to(device()), past_key_values=cache, use_cache=True)
        finally:
            _state["hook"] = None
        self.kv = [(y.keys, y.values) for y in cache.layers]
        with torch.no_grad():
            self.reference = self.decode(self.kv)
            self.tiers = [self._quantized(layer) for layer in range(self.layers)] if keep_tiers else None

    def _quantized(self, layer):
        k, v = self.kv[layer]
        return [(quant_k(k, b), quant_v(v, b)) for b in (8, 4, 2)]

    def _score(self, layer, module, q, k, v):
        P, rep = self.prefill, q.shape[1] // k.shape[1]
        qi, kr, vr = q[0, :, P - QUERIES : P], k[0].repeat_interleave(rep, 0), v[0].repeat_interleave(rep, 0)
        a = qi @ kr.transpose(1, 2) * module.scaling
        t = torch.arange(P, device=q.device)
        a = a.masked_fill(t[None] > t[P - QUERIES :, None], -1e9).softmax(-1)
        # V: error of the output is sum_t a_t e_t, so energy = a^2 * Var(e).
        vg = v[0].unflatten(2, (-1, GROUP))
        var_v = ((vg.amax(3) - vg.amin(3)) ** 2).sum(2) * GROUP / 12
        ev = (a**2 * var_v.repeat_interleave(rep, 0)[:, None]).sum((0, 1)) / QUERIES
        # K: a logit error e_t moves the output by a_t e_t (v_t - o).
        kg = k[0].unflatten(1, (-1, GROUP))
        var_k = ((kg.amax(2) - kg.amin(2)) ** 2 / 12).repeat_interleave(rep, 0)
        var_logit = (torch.einsum("hqd,hgd->hqg", qi**2, var_k) * module.scaling**2).repeat_interleave(GROUP, 2)
        o = a @ vr
        dist = (vr**2).sum(2)[:, None] - 2 * o @ vr.transpose(1, 2) + (o**2).sum(2)[..., None]
        ek = (a**2 * var_logit * dist).sum((0, 1)) / QUERIES
        for side, e in enumerate((ek, ev)):
            self.local[layer, side] = e.view(self.blocks, -1).sum(1).cpu().numpy()
        ends = range(P - 448, P + 1, 64)
        self.canary[layer] = np.mean(
            [canary_kl(q[:, :, e - 8 : e].transpose(1, 2), k[:, :, e - 64 : e].transpose(1, 2), (2, 4, 8), GROUP, module.scaling)
             .view(-1).cpu().numpy() for e in ends], axis=0)
        return k, v

    def decode(self, kv):
        cache = DynamicCache()
        for layer, (k, v) in enumerate(kv):
            cache.update(k, v, layer)
        return self.model.model(self.ids[:, self.prefill :].to(device()), past_key_values=cache, use_cache=True).last_hidden_state

    @torch.no_grad()
    def exact(self, h):
        """True if greedy decoding would reproduce the whole continuation after its first token."""
        want = self.ids[0, self.prefill + 1 :].to(h.device)
        return bool((self.model.lm_head(h[0, :-1]).argmax(-1) == want).all())

    @torch.no_grad()
    def damage(self, bits, exact=False):
        """Measured output KL with bits[layer, block] in {2, 4, 8}; with exact=True, (KL, exact match)."""
        kv = []
        for layer in range(self.layers):
            m = torch.tensor(np.asarray(bits[layer]), device=device()).repeat_interleave(self.block)[None, None, :, None]
            t8, t4, t2 = self.tiers[layer] if self.tiers else self._quantized(layer)
            kv.append(tuple(torch.where(m == 2, c, torch.where(m == 4, b, a)) for a, b, c in zip(t8, t4, t2)))
        h = self.decode(kv)
        kl = float(output_kl(self.model, self.reference, h)[0])
        return (kl, self.exact(h)) if exact else kl

    def fisher(self, samples=3):
        """C[layer, side, block]: KL ~ sum C * g(bits), from the continuation's gradients."""
        leaf = [(k.detach().requires_grad_(True), v.detach().requires_grad_(True)) for k, v in self.kv]
        h, C = self.decode(leaf), np.zeros((self.layers, 2, self.blocks))
        flat, n = [t for pair in leaf for t in pair], h.shape[1]
        for s in range(samples):
            grads = torch.autograd.grad(h, flat, _score_grad(self.model, h.detach()[0])[None], retain_graph=s < samples - 1)
            for layer, (k, v) in enumerate(self.kv):
                for side, (x, dim) in enumerate(((k, 1), (v, 2))):
                    groups = x[0].unflatten(dim, (-1, GROUP))
                    r2 = (groups.amax(dim + 1) - groups.amin(dim + 1)) ** 2
                    c = (grads[2 * layer + side][0].unflatten(dim, (-1, GROUP)) ** 2).sum(dim + 1) * r2
                    c = c.sum((0, 2)).view(self.blocks, -1).sum(1)
                    C[layer, side] += c.cpu().numpy() / (24 * samples * n)
        return C
