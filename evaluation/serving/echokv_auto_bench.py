"""Does a server that sets its own bits (ECHOKV_AUTO=1) keep its promise while the work changes, and what does it cost?

``--clients`` clients ask again as soon as they have their answer, more of them than the cache holds, so that memory is always short.
The work changes twice: articles (compression hurts them most), then worked math and chats, then other articles. The answers are the
texts' real continuations (echokv_force.py), so every configuration predicts the same tokens, and the drift of EVERY request is measured
against stock vLLM: KL(stock || config) over the top 20 tokens. The server knows nothing of this. It only has its own checks, a few
percent of the requests, which this compares with the truth too.

The promise: at most a tenth of the requests drift more than the limit, once the server has had time to adapt (second half of each phase).
With the few dozen checks of a phase, the share still swings by about 6 points around that, so at most 15% counts as kept. The report also
says what the first requests after each change get, before the server can know. All requests ask for 20 log-probabilities, which only checked ones
would need in production: every configuration pays that alike.

    python evaluation/serving/echokv_auto_bench.py --configs stock echokv-int4 echokv-4bit-live-auto echokv-auto echokv-auto-low --out auto.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
from echokv_common import CONFIGS, is_echokv, kv_cache_bytes

TOP = 20
PHASES = ("articles", "math and chat", "articles again")
LIMITS = (0.0015, 0.002, 0.003)
KEPT = 0.15


def make_jobs(args) -> list:
    """(phase, prompt ids, answer ids) in the order in which they are asked. No text is used twice."""
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok, rng = AutoTokenizer.from_pretrained(args.model), random.Random(0)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    sizes = [[(rng.randint(args.context // 2, args.context * 3 // 2), rng.randint(args.answer // 2, args.answer * 3 // 2))
              for _ in range(args.requests)] for _ in PHASES]
    need = lambda s: sum(p + a for p, a in s)  # noqa: E731

    def stream(pieces, count):
        out = []
        for i in range(0, len(pieces), 1000):
            for ids in tok(pieces[i : i + 1000], add_special_tokens=False).input_ids:
                out += ids
            if len(out) >= count:
                return out
        raise ValueError(f"not enough text: {len(out)} of {count} tokens")

    wiki = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    wiki = stream([x for x in wiki[: args.requests * 200]["text"] if x], need(sizes[0]) + need(sizes[2]))
    math = [f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for s in ("train", "test") for r in load_dataset("openai/gsm8k", "main", split=s)]
    chat = [f"User: {r['instruction']}\n{r['context']}\nAssistant: {r['response']}\n\n" for r in load_dataset("databricks/databricks-dolly-15k", split="train")]
    math, chat = stream(math, need(sizes[1][::2])), stream(chat, need(sizes[1][1::2]))
    jobs = []
    for phase, s in enumerate(sizes):
        for i, (p, a) in enumerate(s):
            text = wiki if phase != 1 else chat if i % 2 else math
            ids = bos + text[: p + a - len(bos)]
            del text[: p + a - len(bos)]
            jobs.append((phase, ids[:p], ids[p:]))
    return jobs


def child(args) -> None:
    import torch
    from vllm import LLM, SamplingParams

    echokv = os.environ.get("ECHOKV_ENABLE") == "1"
    kw = {}
    if torch.cuda.is_available():
        kw["gpu_memory_utilization"] = float(os.environ.get("ECHOKV_GPU_UTIL", "0.7"))  # the backend: plugin.py chooses it
    with open(args.jobs) as f:
        jobs = json.load(f)
    if "BENCH_KV_DTYPE" in os.environ:  # vLLM's own compressed caches
        kw["kv_cache_dtype"] = os.environ["BENCH_KV_DTYPE"]
    llm = LLM(model=args.model, dtype=args.dtype, max_model_len=args.context * 2 + args.answer * 2, block_size=64, max_num_seqs=args.clients,
              kv_cache_memory_bytes=kv_cache_bytes(args.child_config, args.kv_cache_gib, args.model, args.clients), enable_prefix_caching=False,
              enforce_eager=args.enforce_eager, logits_processors=["echokv_force:ForceTokens"], **kw)
    engine, cache = llm.llm_engine, llm.llm_engine.vllm_config.cache_config
    if echokv:
        from echokv_vllm import control
    ids, lps, track = [None] * len(jobs), [None] * len(jobs), []
    asked, first, ended = (np.zeros(len(jobs)) for _ in range(3))
    todo, out, looked, start = iter(range(len(jobs))), 0, 0.0, time.perf_counter()
    now = lambda: time.perf_counter() - start  # noqa: E731

    def ask() -> int:
        i = next(todo, None)
        if i is None:
            return 0
        _, p, a = jobs[i]
        asked[i] = now()
        engine.add_request(f"r{i}", {"prompt_token_ids": p}, SamplingParams(
            temperature=0, max_tokens=len(a), logprobs=TOP, flat_logprobs=True, ignore_eos=True, detokenize=False, extra_args={"force": a, "start": len(p)}))
        return 1

    out = sum(ask() for _ in range(args.clients))
    while engine.has_unfinished_requests():
        for o in engine.step():
            i = int(o.request_id[1:])
            first[i] = first[i] or now()
            if o.finished:
                c = o.outputs[0]
                assert list(c.token_ids) == jobs[i][2], "vLLM did not generate the forced text"
                ids[i], lps[i] = table(c.logprobs, c.token_ids)
                ended[i] = now()
                out += ask() - 1
        if echokv and now() - looked > 1:
            looked, s = now(), control.engine_state(llm)
            track.append({"time": looked, "asked": int((asked > 0).sum()), "ended": int((ended > 0).sum()), **(s["capacity"] or {}), "tuner": s["tuner"],
                          "checks": s["check"] and s["check"]["checks"]})
    res = {"kv_capacity_tokens": (cache.num_gpu_blocks or 0) * cache.block_size, "phase": [j[0] for j in jobs], "tokens": [len(p) + len(a) for _, p, a in jobs],
           "asked": asked.tolist(), "first": first.tolist(), "ended": ended.tolist(), "track": track}
    if echokv:
        st = llm.apply_model(control.get_state)[0]
        assert all(x["tiers_in_sync"] for x in st["layers"]), "the device does not hold the tiers the host believes"
        if track[-1]["tuner"]:
            res["check"] = control.finish_checks(llm)
        res["end"] = {k: v for k, v in control.engine_state(llm).items() if k != "check"}
    np.savez(args.child_out + ".npz", ids=np.concatenate(ids), lps=np.concatenate(lps))
    with open(args.child_out, "w") as f:
        json.dump(res, f)


def table(flat, tokens) -> tuple[np.ndarray, np.ndarray]:
    """One row per token: the token itself, then the top ones, as ``check.drift`` wants them."""
    ids, lps = np.full((len(tokens), 1 + TOP), -1, np.int32), np.full((len(tokens), 1 + TOP), -np.inf, np.float32)
    for i, (a, b, t) in enumerate(zip(flat.start_indices, flat.end_indices, tokens)):
        for tok, lp, rank in zip(flat.token_ids[a:b], flat.logprobs[a:b], flat.ranks[a:b]):
            if tok == t:
                ids[i, 0], lps[i, 0] = tok, lp
            if rank <= TOP:
                ids[i, rank], lps[i, rank] = tok, lp
    return ids, lps


def drifts(ref, new, sizes) -> list[float]:
    from echokv_vllm.check import drift

    kl = np.concatenate([drift(*(tuple(x[i : i + 50_000] for x in side) for side in (ref, new)))[0] for i in range(0, sum(sizes), 50_000)])
    return [float(x.mean()) for x in np.split(kl, np.cumsum(sizes)[:-1])]


def interval(over: np.ndarray, block: int = 20) -> list[float]:
    """90% bootstrap interval of a share. Whole runs of neighbours are drawn, as those may come from one article."""
    parts = [over[i : i + block].mean() for i in range(0, len(over), block)]
    draws = np.random.default_rng(0).choice(parts, (2000, len(parts))).mean(1)
    return [float(x) for x in np.quantile(draws, (0.05, 0.95))]


def rows(name: str, r: dict, limit: float) -> list[dict]:
    """One per phase."""
    phase, ended, tokens = (np.array(r[k]) for k in ("phase", "ended", "tokens"))
    kl, out = np.array(r["kl"]) if "kl" in r else None, []
    for p, title in enumerate(PHASES):
        mine = np.flatnonzero(phase == p)
        half = mine[len(mine) // 2 :]
        a, b = np.quantile(ended[mine], (0.1, 0.9))
        inside = (ended > a) & (ended <= b)
        bits = [t["bits"] for t in r["track"] if "bits" in t and a <= t["time"] <= b]
        late = [t.get("real_bits", t["bits"]) for t in r["track"] if "bits" in t and ended[half].min() <= t["time"] <= ended[half].max()]
        out.append({"phase": title, "over_all": None if kl is None else float((kl[mine] > limit).mean()),
                    "over": None if kl is None else float((kl[half] > limit).mean()), "kl": None if kl is None else float(kl[half].mean()),
                    "interval": None if kl is None else interval(kl[half] > limit), "first": None if kl is None else float((kl[mine[:100]] > limit).mean()),
                    "bits": float(np.mean(late)) if late else None, "bits_range": [min(bits), max(bits)] if bits else None,
                    "requests_s": float(inside.sum() / (b - a)), "tokens_s": float(tokens[inside].sum() / (b - a))})
    return out


def report(results: dict) -> str:
    n = len(next(r for r in results.values() if "phase" in r)["phase"]) // len(PHASES)
    pct = lambda x: "" if x is None else f"{x:.0%}"  # noqa: E731
    fine = {k: r for k, r in results.items() if "error" not in r}
    out = [f"{n} requests per kind of work. KV tokens: what the cache holds (for EchoKV with changing bits: at the lowest). "
           "Bits: what running requests really have.", "",
           "| config | KV tokens | " + " | ".join(f"{p}: tokens/s, bits, drift x 1000" for p in PHASES) + " | all requests, s | preempted |",
           "|---|---:|" + "---:|" * (len(PHASES) + 2)]
    for name, r in results.items():
        if "error" in r:
            out.append(f"| {name} | FAILED ({r['error']}) |")
            continue
        cells = [f"{x['tokens_s']:,.0f}, {'-' if x['bits'] is None else format(x['bits'], '.2f')}, {'-' if x['kl'] is None else format(x['kl'] * 1e3, '.2f')}"
                 for x in rows(name, r, 1)]
        out.append(f"| {name} | {r['kv_capacity_tokens']:,} | " + " | ".join(cells) + f" | {max(r['ended']):.0f} | {r['track'][-1].get('preempted', '') if r['track'] else ''} |")
    for limit in LIMITS:
        out += ["", f"Requests that drift more than {limit:g} nats per token: second half of each phase (90% interval), and the first 100 requests after the change", "",
                "| config | " + " | ".join(PHASES) + f" | at most {KEPT:.0%} everywhere |", "|---|" + "---:|" * (len(PHASES) + 1)]
        for name, r in fine.items():
            if "kl" in r and name != "stock":
                x = rows(name, r, limit)
                out.append(f"| {name} | " + " | ".join(f"{pct(y['over'])} ({pct(y['interval'][0])[:-1]}-{pct(y['interval'][1])}), first {pct(y['first'])}" for y in x)
                           + f" | {'yes' if all(y['over'] <= KEPT for y in x) else 'no'} |")
    out.append("")
    checks = [(n, r) for n, r in results.items() if r.get("checks")]
    if checks:
        out += ["| the server's own checks | checks | their mean KL x 1000 | the same requests against stock | verdicts that agree |", "|---|---:|---:|---:|---:|"]
        for name, r in checks:
            c = [x for x in r["checks"] if x["kl"] is not None]
            a, b, lim = np.array([x["kl"] for x in c]), np.array([r["kl"][x["request"]] for x in c]), r["check"]["limit"]
            out.append(f"| {name} | {len(c)} | {a.mean() * 1e3:.2f} | {b.mean() * 1e3:.2f} | {((a > lim) == (b > lim)).mean():.0%} |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--kv-cache-gib", type=float, default=8)
    p.add_argument("--configs", nargs="+", default=["stock", "echokv-int4", "echokv-3.5bit-live-auto", "echokv-4bit-live-auto", "echokv-auto-low", "echokv-auto"])
    p.add_argument("--requests", type=int, default=600, help="per phase")
    p.add_argument("--clients", type=int, default=256)
    p.add_argument("--context", type=int, default=1024, help="tokens per prompt, on average (half to one and a half times)")
    p.add_argument("--answer", type=int, default=512, help="tokens per answer, likewise")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--out", default="echokv_auto.json")
    p.add_argument("--jobs")
    p.add_argument("--child-out")
    p.add_argument("--child-config")
    args = p.parse_args()
    if args.child_out:
        child(args)
        return
    here, results, ref = os.path.dirname(os.path.abspath(__file__)), {}, None
    jobs = make_jobs(args)
    sizes = [len(a) for _, _, a in jobs]
    with open(args.out + ".jobs.tmp", "w") as f:
        json.dump(jobs, f)
    for name in args.configs:
        tmp, log = f"{args.out}.{name}.tmp", f"{args.out.removesuffix('.json')}_checks_{name}.jsonl"
        if os.path.exists(log):  # the server appends
            os.remove(log)
        env = dict(os.environ, VLLM_ALLOW_INSECURE_SERIALIZATION="1", **CONFIGS[name])
        if env.get("ECHOKV_AUTO") == "1":
            env.setdefault("ECHOKV_CHECK_SEED", "0")
            env["ECHOKV_CHECK_LOG"] = os.path.abspath(log)
        env["PYTHONPATH"] = os.pathsep.join([here, os.path.join(here, "..", ".."), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        proc = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--jobs", args.out + ".jobs.tmp", "--child-out", tmp, "--child-config", name], env=env)
        if not os.path.exists(tmp):
            results[name] = {"error": f"exit {proc.returncode}"}
            continue
        with open(tmp) as f:
            results[name] = r = json.load(f)
        z = np.load(tmp + ".npz")
        top = (z["ids"], z["lps"])
        os.remove(tmp)
        os.remove(tmp + ".npz")
        if name == "stock":
            ref = top
        if ref is not None:
            r["kl"] = drifts(ref, top, sizes)
        if is_echokv(name) and os.path.exists(log):
            with open(log) as f:
                r["checks"] = [x | {"request": int(x["request"].split("-")[0][1:])} for x in map(json.loads, f)]
        with open(args.out, "w") as f:  # a run that hits its time limit keeps what it has
            json.dump({"args": vars(args), "results": results}, f)
        print("\n" + report(results), flush=True)
    os.remove(args.out + ".jobs.tmp")
    if any("error" in r for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
