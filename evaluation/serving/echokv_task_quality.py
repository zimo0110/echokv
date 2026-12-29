"""Does the plugin still answer correctly when its cache is full? Stock vLLM against EchoKV settings.

Every configuration gets its own engine with the same total KV memory, far less than the requests want,
so blocks are chosen, shrunk and reused all the time, as in a busy server. Three measurements:

  gsm8k      grade-school math with long worked-example prompts (different examples for every question),
             greedy, scored on the final number. Exercises prefill, decode and shrinking together.
  retrieval  needle and lookup prompts (evaluation/quality_contract/model.py), made to generate the right answer:
             it counts if every token of it was the most likely one, i.e. greedy decoding gives exactly it. Also drift, below.
  drift      real text: vLLM is made to generate the true continuation of a long passage (echokv_force.py), one
             token per step, and KL(stock || config) of its predictions is averaged. From the top 20 tokens;
             the rest counts as one. Prompt logprobs would not do: a prompt chunk reads its own tokens exactly.

Retrieval and drift requests take few tokens and would never fill the cache by themselves, so they
are mixed with "fillers": random prompts of the same length that keep generating.

``--check`` also sends every forced request through the live check (echokv_vllm/check.py), which has no stock server to
compare with, and prints its KL next to the one measured here: stock should read about 0, the others the same as here.

    python evaluation/serving/echokv_task_quality.py --configs stock echokv-int4 echokv-3bit --out quality.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time

import numpy as np
from echokv_common import CONFIGS, kv_cache_bytes

TOP = 20


def gsm8k_prompts(tok, n: int, tokens: int):
    from datasets import load_dataset

    test, train = (load_dataset("openai/gsm8k", "main", split=s) for s in ("test", "train"))
    shots = [f"Question: {r['question']}\nAnswer: {re.sub(r'<<.*?>>', '', r['answer'])}\n\n" for r in train]
    sizes = [len(tok(s, add_special_tokens=False).input_ids) for s in shots]
    out = []
    for i, r in enumerate(test.shuffle(seed=0).select(range(n))):
        rng, text, used = random.Random(i), "", 0
        while used < tokens:
            j = rng.randrange(len(shots))
            text, used = text + shots[j], used + sizes[j]
        out.append((text + f"Question: {r['question']}\nAnswer:", r["answer"].split("####")[1].strip().replace(",", "")))
    return out


def gsm8k_right(text: str, want: str) -> bool:
    m = re.search(r"####\s*\$?(-?[\d,]+(?:\.\d+)?)", text)
    try:
        return m is not None and float(m.group(1).replace(",", "")) == float(want)
    except ValueError:
        return False


def retrieval_prompts(tok, n: int, tokens: int):
    """(prompt ids, answer ids) of ``n`` needle and ``n`` lookup requests."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
    from evaluation.quality_contract.model import lookup, needle

    out = []
    for i in range(n):
        for make in (needle, lookup):
            ids = make(tok, 200 + i, tokens)[0].tolist()
            out.append((ids[:tokens], ids[tokens:-1] if make is needle else ids[tokens:]))
    return out


def passages(tok, n: int, tokens: int):
    from datasets import load_dataset

    ids = tok("".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])).input_ids
    return [ids[i * tokens : (i + 1) * tokens] for i in range(min(n, len(ids) // tokens))]


def child(args) -> None:
    import torch
    from vllm import LLM, SamplingParams

    echokv = os.environ.get("ECHOKV_ENABLE") == "1"
    kw = dict(
        model=args.model, dtype=args.dtype, max_model_len=args.context + 512, block_size=64, max_num_seqs=args.max_num_seqs,
        kv_cache_memory_bytes=kv_cache_bytes(args.child_config, args.kv_cache_gib, args.model, args.max_num_seqs),
        enable_prefix_caching=False, enforce_eager=args.enforce_eager, logits_processors=["echokv_force:ForceTokens"],
    )
    if torch.cuda.is_available():
        kw["gpu_memory_utilization"] = float(os.environ.get("ECHOKV_GPU_UTIL", "0.7"))
        if echokv:
            kw["attention_config"] = {"backend": "CUSTOM"}
    if "BENCH_KV_DTYPE" in os.environ:  # vLLM's own compressed caches
        kw["kv_cache_dtype"] = os.environ["BENCH_KV_DTYPE"]
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    cache = llm.llm_engine.vllm_config.cache_config
    res = {"kv_capacity_tokens": (cache.num_gpu_blocks or 0) * cache.block_size}
    if echokv:
        from echokv_vllm import control

        capacity = control.engine_state(llm)["capacity"]
        if capacity:  # some blocks may be held back (ECHOKV_START_BITS)
            res["kv_capacity_tokens"] = capacity["blocks_in_use"] * cache.block_size

    def state(name):
        if echokv:
            from echokv_vllm import control

            st = llm.apply_model(control.get_state)[0]
            assert all(x["tiers_in_sync"] for x in st["layers"]), "the device does not hold the tiers the host believes"
            res[name]["cache"] = {
                "avg_bits_now": st["avg_bits_now"], "price": st["price"], "pool_free": st["pool_free"], "pool_size": st["pool_size"],
                **{k: sum(x[k] for x in st["layers"]) for k in ("squeezed_blocks", "demoted_blocks", "downgraded_blocks")},
                "live_scores": st["live_scores"], "blocks_measured": st["blocks_measured"],
                "blocks_now": {b: sum(x["blocks_now"][b] for x in st["layers"]) for b in ("2", "4", "8")},
            }
            llm.apply_model(control.reset_counters)

    if args.gsm8k:
        data = gsm8k_prompts(tok, args.gsm8k, args.shot_tokens)
        t = time.perf_counter()
        outs = llm.generate([p for p, _ in data], SamplingParams(temperature=0, max_tokens=320, stop=["Question:"]))
        wall = time.perf_counter() - t
        right = [gsm8k_right(o.outputs[0].text, a) for o, (_, a) in zip(outs, data)]
        res["gsm8k"] = {"accuracy": float(np.mean(right)), "right": right, "wall_s": wall,
                        "req_s": len(data) / wall, "output_tok_s": sum(len(o.outputs[0].token_ids) for o in outs) / wall}
        state("gsm8k")
    rng = random.Random(0)

    def under_load(jobs):
        """Run (prompt, params) jobs scattered among the fillers; returns the jobs' outputs in order."""
        fill = [([rng.randrange(100, 30000) for _ in range(args.context)],
                 SamplingParams(temperature=0, max_tokens=rng.randrange(64, 512), ignore_eos=True)) for _ in range(args.fillers)]
        lead = min(len(fill), args.lead_fillers)  # these go first, so that the cache is full before the first job
        order = [(None, f) for f in fill[lead:]] + list(enumerate(jobs))
        rng.shuffle(order)
        order = [(None, f) for f in fill[:lead]] + order
        outs = llm.generate([{"prompt_token_ids": p} for _, (p, _) in order], [sp for _, (_, sp) in order])
        done = {i: o for (i, _), o in zip(order, outs)}
        return [done[i] for i in range(len(jobs))]

    def forced_top(data, task):
        """Make vLLM generate ``text`` after ``prompt``; its top log-probabilities at every token."""
        outs = under_load([(p, SamplingParams(temperature=0, max_tokens=len(a), logprobs=TOP, ignore_eos=True, detokenize=False,
                                              extra_args={"force": a, "start": len(p), "echokv_check": args.check, "echokv_task": task}))
                           for p, a in data])
        for o, (_, a) in zip(outs, data):
            assert list(o.outputs[0].token_ids) == a, "vLLM did not generate the forced text"
        return [[{int(t): x.logprob for t, x in d.items()} for d in o.outputs[0].logprobs] for o in outs]

    if args.retrieval:
        data = retrieval_prompts(tok, args.retrieval, args.context)
        top = forced_top(data, "retrieval")
        right = [all(max(d, key=d.get) == t for d, t in zip(x, a)) for x, (_, a) in zip(top, data)]
        res["retrieval"] = {"accuracy": float(np.mean(right)), "right": right, "top": top, "tokens": [a for _, a in data]}
        state("retrieval")
    if args.passages:
        n = args.context - args.forced
        data = [(p[:n], p[n:]) for p in passages(tok, args.passages, args.context)]
        res["drift"] = {"top": forced_top(data, "drift"), "tokens": [t for _, t in data]}
        state("drift")
    if args.check:
        from echokv_vllm import control

        res["check"] = control.finish_checks(llm)
    with open(args.child_out, "w") as f:
        json.dump(res, f)


def kl(ref: dict, new: dict) -> float:
    """KL over the tokens both list, with everything else as one more outcome."""
    both = [t for t in ref if t in new]
    p, q = (np.exp(np.array([d[t] for t in both])) for d in (ref, new))
    p, q = np.append(p, max(1 - p.sum(), 1e-9)), np.append(q, max(1 - q.sum(), 1e-9))
    return float((p * np.log(p / q)).sum())


def add_drift(results: dict) -> None:
    for part in ("retrieval", "drift"):
        ref = results["stock"].get(part)
        for r in results.values():
            if ref and part in r:
                x = r[part]
                x["kl"] = [float(np.mean([kl(a, b) for a, b in zip(s, t)])) for s, t in zip(ref["top"], x["top"])]
                x["nll"] = [-float(np.mean([d[str(t)] for d, t in zip(s, u)])) for s, u in zip(x["top"], ref["tokens"])]
        for r in results.values():
            r.get(part, {}).pop("top", None)
            r.get(part, {}).pop("tokens", None)


def report(results: dict) -> str:
    out = ["| config | KV tokens | GSM8K | right where stock is wrong / wrong where right | retrieval | its drift: needle / lookup | drift, KL x 1000 | extra loss, nats | GSM8K req/s | bits in the full cache |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    ref = results.get("stock", {})
    for name, r in results.items():
        if "error" in r:
            out.append(f"| {name} | FAILED ({r['error']}) |")
            continue
        g, q, d = r.get("gsm8k"), r.get("retrieval"), r.get("drift")
        cell = [name, f"{r['kv_capacity_tokens']:,}"]
        cell.append(f"{g['accuracy']:.1%}" if g else "")
        if g and "gsm8k" in ref:
            a, b = np.array(g["right"]), np.array(ref["gsm8k"]["right"])
            cell.append(f"{(a & ~b).sum()} / {(b & ~a).sum()}")
        else:
            cell.append("")
        cell.append(f"{sum(q['right'])} of {len(q['right'])}" if q else "")
        cell.append(" / ".join(f"{np.mean(q['kl'][i::2]) * 1e3:.2f}" for i in (0, 1)) if q and "kl" in q else "")
        if d and "kl" in d:
            x = np.array(d["kl"]) * 1e3
            dn = np.array(d["nll"]) - np.array(ref["drift"]["nll"])
            se = lambda v: v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else float("nan")  # noqa: E731
            cell += [f"{x.mean():.2f} ± {se(x):.2f}", f"{dn.mean():+.4f} ± {se(dn):.4f}"]
        else:
            cell += ["", ""]
        cell.append(f"{g['req_s']:.2f}" if g else "")
        c = (g or q or d or {}).get("cache")
        cell.append(f"{c['avg_bits_now']:.2f}" if c else "")
        out.append("| " + " | ".join(cell) + " |")
    checks = [(name, part, r["check"]["by_task"][part], r[part].get("kl")) for name, r in results.items() if r.get("check")
              for part in ("retrieval", "drift") if part in r["check"]["by_task"]]
    if checks:
        out += ["", "| live check | requests | its KL x 1000 | measured against stock | its 90% mark | top token changed |", "|---|---:|---:|---:|---:|---:|"]
        out += [f"| {name}, {part} | {c['checks']} | {c['kl'] * 1e3:.2f} | {np.mean(kl_) * 1e3:.2f} | {c['kl_90'] * 1e3:.2f} | {c['changed']} of {c['tokens']} |"
                for name, part, c, kl_ in checks if kl_]
    return "\n".join(out)


def save(args, results: dict) -> None:
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "results": results}, f)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--kv-cache-gib", type=float, default=8)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--configs", nargs="+", default=["stock", "echokv-int4", "echokv-3bit"])
    p.add_argument("--gsm8k", type=int, default=256, help="questions")
    p.add_argument("--shot-tokens", type=int, default=4000, help="worked examples before each question")
    p.add_argument("--retrieval", type=int, default=32, help="needle and lookup requests each")
    p.add_argument("--passages", type=int, default=32)
    p.add_argument("--forced", type=int, default=128, help="tokens of each passage that are generated and scored")
    p.add_argument("--fillers", type=int, default=64, help="extra requests that keep the cache full, per measurement")
    p.add_argument("--lead-fillers", type=int, default=32, help="how many of them start first")
    p.add_argument("--context", type=int, default=8192, help="tokens per retrieval prompt and passage")
    p.add_argument("--check", action="store_true", help="compare the live check's KL with this one")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--out", default="echokv_task_quality.json")
    p.add_argument("--child-out")
    p.add_argument("--child-config")
    args = p.parse_args()
    if args.child_out:
        child(args)
        return
    results = {}
    for name in args.configs:
        tmp = f"{args.out}.{name}.tmp"
        env = dict(os.environ, VLLM_ALLOW_INSECURE_SERIALIZATION="1", **CONFIGS[name])
        if args.check:
            env["ECHOKV_CHECK_RATE"] = "0"  # only the requests that ask
        env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.abspath(__file__)), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        proc = subprocess.run([sys.executable, __file__, "--child-out", tmp, "--child-config", name] + sys.argv[1:], env=env)
        if not os.path.exists(tmp):  # vLLM can abort during teardown after finishing: the file is the success signal
            print(f"[{name}] FAILED (exit {proc.returncode})")
            results[name] = {"error": f"exit {proc.returncode}"}
            continue
        with open(tmp) as f:
            results[name] = json.load(f)
        os.remove(tmp)
        save(args, results)  # a run that hits its time limit keeps what it has
    if "error" not in results.get("stock", {"error": 1}):
        add_drift(results)
    save(args, results)
    print("\n" + report(results))
    if any("error" in r for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
