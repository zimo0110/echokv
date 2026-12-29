"""A second question about documents that are still cached: is the answer as good, and how long does it take?

Prefix caching keeps a finished request's blocks for the next one with the same start. While nobody reads them, EchoKV takes
their precision for the requests that are running. This asks: ``--docs`` documents (needle and lookup prompts, as in
echokv_task_quality.py) get a first question, other requests then fill the rest of the cache, at most ``--running`` at a time,
and each document gets another question, one after the other. The answers are forced; KL is to stock vLLM's predictions.

    python evaluation/serving/echokv_again.py --configs stock echokv-int4 echokv-3.5bit-live-auto echokv-3.5bit-live-auto-spare

``--drop``: more documents than the GPU can hold, and no other requests. Every document gets its second question, in random order and
``--running`` at a time, so what vLLM dropped must be read again or come back from the CPU's memory. Then some get a third, one by one.

    python evaluation/serving/echokv_again.py --drop --docs 40 --configs stock stock-offload echokv-int4 echokv-int4-spare echokv-3.5bit-live-auto-spare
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
from echokv_common import CONFIGS, kv_cache_bytes, offload_args
from echokv_task_quality import TOP, kl, retrieval_prompts


def child(args) -> None:
    import torch
    from vllm import LLM, SamplingParams

    from evaluation.quality_contract.model import other_question

    echokv = os.environ.get("ECHOKV_ENABLE") == "1"
    kw = {}
    if torch.cuda.is_available():
        kw["gpu_memory_utilization"] = float(os.environ.get("ECHOKV_GPU_UTIL", "0.7"))
        if echokv:
            kw["attention_config"] = {"backend": "CUSTOM"}
    llm = LLM(model=args.model, dtype=args.dtype, max_model_len=args.context + 512, block_size=64, max_num_seqs=args.running,
              kv_cache_memory_bytes=kv_cache_bytes(args.child_config, args.kv_cache_gib, args.model, args.running),
              enable_prefix_caching=True, logits_processors=["echokv_force:ForceTokens"], **offload_args(), **kw)
    tok, cache = llm.get_tokenizer(), llm.llm_engine.vllm_config.cache_config
    capacity = cache.num_gpu_blocks * cache.block_size

    def ask(jobs):
        return llm.generate([{"prompt_token_ids": p} for p, _ in jobs], [
            SamplingParams(temperature=0, max_tokens=len(a), logprobs=TOP, ignore_eos=True, detokenize=False, extra_args={"force": a, "start": len(p)})
            for p, a in jobs], use_tqdm=False)

    def pool():
        if not echokv:
            return {}
        from echokv_vllm import control

        st = llm.apply_model(control.get_state)[0]
        assert all(x["tiers_in_sync"] for x in st["layers"]), "the device does not hold the tiers the host believes"
        return {"bits": st["avg_bits_now"], "grown": st["grown_blocks"], "spare": st["spare"],
                "blocks": {b: sum(x["blocks_now"][b] for x in st["layers"]) for b in ("2", "4", "8")}}

    first = retrieval_prompts(tok, args.docs // 2, args.context)
    ending = lambda seed: [(x[: args.context], x[args.context :]) for x in (other_question(tok, p, seed + i) for i, (p, _) in enumerate(first))]
    second = ending(7000)
    rng = random.Random(0)
    random_prompt = lambda: [rng.randrange(100, 30000) for _ in range(args.context)]  # noqa: E731
    warm = random_prompt()  # compile and warm up everything a cached prompt needs
    for _ in range(2):
        ask([(warm, warm[:8])])
    llm.reset_prefix_cache()
    t = time.perf_counter()
    ask(first)
    first_wall = time.perf_counter() - t
    if args.drop:
        order = random.Random(1).sample(range(len(second)), len(second))
        t = time.perf_counter()
        outs = ask([second[i] for i in order])
        res = {"wall_first": first_wall, "wall_second": time.perf_counter() - t}
        outs, wall = [outs[order.index(i)] for i in range(len(order))], []
        third = ending(9000)
        for i in order[: args.alone]:
            t = time.perf_counter()
            ask([third[i]])
            wall.append(time.perf_counter() - t)
        host = None
        if echokv:
            from echokv_vllm import control

            host = control.engine_state(llm)["host"]
        save(args, capacity, 0, outs, second, wall, {}, pool(), host=host, **res)
        return
    # As many others as leave the documents cached, and an 8K prompt's room for what comes after.
    others = max(0, min(args.others, (capacity - args.context) // (args.context + 192) - args.docs))
    llm.generate([{"prompt_token_ids": random_prompt()} for _ in range(others)],
                 SamplingParams(temperature=0, max_tokens=64, ignore_eos=True), use_tqdm=False)
    before, outs, wall = pool(), [], []
    for job in second:
        t = time.perf_counter()
        outs += ask([job])
        wall.append(time.perf_counter() - t)
    save(args, capacity, others, outs, second, wall, before, pool())


def save(args, capacity, others, outs, second, wall, before, after, **more) -> None:
    for o, (_, a) in zip(outs, second):
        assert list(o.outputs[0].token_ids) == a, "vLLM did not generate the forced text"
    top = [[{int(t): x.logprob for t, x in d.items()} for d in o.outputs[0].logprobs] for o in outs]
    res = {"kv_capacity_tokens": capacity, "context": args.context, "others": others, "top": top, "wall_s": wall, "answer_tokens": [len(a) for _, a in second],
           "cached": [o.num_cached_tokens for o in outs], "right": [all(max(d, key=d.get) == t for d, t in zip(x, a)) for x, (_, a) in zip(top, second)],
           "before": before, "after": after, **more}
    with open(args.child_out, "w") as f:
        json.dump(res, f)


def report_drop(results: dict) -> str:
    out = ["| config | KV tokens | first questions, s | second questions, s | tokens not read again | right | KL x 1000: mean / worst | one alone, median ms |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        if "error" in r:
            out.append(f"| {name} | FAILED ({r['error']}) |")
            continue
        n, k = len(r["right"]), np.array(r.get("kl", [np.nan])) * 1e3
        out.append(f"| {name} | {r['kv_capacity_tokens']:,} | {r['wall_first']:.1f} | {r['wall_second']:.1f} | {sum(r['cached']) / n / r['context']:.0%} | "
                   f"{sum(r['right'])} of {n} | {k.mean():.2f} / {k.max():.1f} | {np.median(r['wall_s']) * 1e3:.0f} |")
    return "\n".join(out)


def report(results: dict) -> str:
    if any("wall_second" in r for r in results.values()):
        return report_drop(results)
    out = ["| config | KV tokens | others | documents still cached | bits before | second answer right | KL x 1000: mean / worst | answer time, median ms | read back, MiB per document |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        if "error" in r:
            out.append(f"| {name} | FAILED ({r['error']}) |")
            continue
        spare, n = r["after"].get("spare"), len(r["right"])
        was = (r["before"].get("spare") or {}).get("read", 0)
        k = np.array(r.get("kl", [np.nan])) * 1e3
        bits = f"{r['before']['bits']:.2f}" if r["before"] else ""
        out.append(f"| {name} | {r['kv_capacity_tokens']:,} | {r['others']} | {sum(c > 0 for c in r['cached'])} of {n} | {bits} | {sum(r['right'])} of {n} | "
                   f"{k.mean():.2f} / {k.max():.1f} | {np.median(r['wall_s']) * 1e3:.0f} | {f'{(spare['read'] - was) / n / 2**20:.0f}' if spare else ''} |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--kv-cache-gib", type=float, default=8)
    p.add_argument("--configs", nargs="+", default=["stock", "echokv-int4", "echokv-3.5bit-live-auto", "echokv-3.5bit-live-auto-spare"])
    p.add_argument("--docs", type=int, default=12)
    p.add_argument("--others", type=int, default=1000, help="at most so many requests in between (as many as fit)")
    p.add_argument("--running", type=int, default=8, help="requests at a time")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--drop", action="store_true", help="more documents than fit instead of other requests")
    p.add_argument("--alone", type=int, default=8, help="--drop: documents that get a third question")
    p.add_argument("--out", default="echokv_again.json")
    p.add_argument("--child-out")
    p.add_argument("--child-config")
    args = p.parse_args()
    if args.child_out:
        child(args)
        return
    results = {}
    here = os.path.dirname(os.path.abspath(__file__))
    for name in args.configs:
        tmp = f"{args.out}.{name}.tmp"
        env = dict(os.environ, VLLM_ALLOW_INSECURE_SERIALIZATION="1", **CONFIGS[name])
        env["PYTHONPATH"] = os.pathsep.join([here, os.path.join(here, "..", ".."), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        proc = subprocess.run([sys.executable, __file__, "--child-out", tmp, "--child-config", name] + sys.argv[1:], env=env)
        if not os.path.exists(tmp):
            results[name] = {"error": f"exit {proc.returncode}"}
            continue
        with open(tmp) as f:
            results[name] = json.load(f)
        os.remove(tmp)
        ref = results.get("stock", {}).get("top")
        if ref:
            results[name]["kl"] = [float(np.mean([kl(a, b) for a, b in zip(s, t)])) for s, t in zip(ref, results[name]["top"])]
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": {k: {x: y for x, y in v.items() if x != "top"} for k, v in results.items()}}, f)
    print("\n" + report(results))
    if any("error" in r for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
