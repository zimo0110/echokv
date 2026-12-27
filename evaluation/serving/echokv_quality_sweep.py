"""Quality vs. memory sweep for the EchoKV vLLM plugin (CPU or CUDA).

Since prefill reads a chunk's own tokens exactly, prompt NLL only shows the damage from *earlier* chunks:
for passages that fit in one chunk it is near zero whatever the tier. Use echokv_task_quality.py to judge
quality; this sweep still shows what the controller chooses.

Each configuration runs in its own engine (subprocess) and is scored by
prompt NLL on WikiText-103 test passages, against stock vLLM:

  stock        unmodified vLLM attention
  int{8,4,2}   EchoKV store pinned to one tier (ECHOKV_FIXED_BITS)
  tau=X        live controller: warm up on a generation workload so the
               tiers converge, reset counters, then score the passages with
               the controller still running

Reported per config: ΔNLL vs stock, average bits of the K/V tokens stored
during scoring, and the tier vector at the end. The JSON also holds each
layer's canary KL per tier and its demoted blocks (docs/IMPROVING_THE_CONTROLLER.md).

    python evaluation/serving/echokv_quality_sweep.py \
        --model unsloth/Llama-3.2-1B-Instruct --taus 0.005 0.01 0.02 0.05
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

WARMUP_PROMPTS = [
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Explain step by step how to compute the derivative of x^3 * sin(x).",
    "List ten facts about the planet Mars.",
    "Describe the water cycle to a ten year old.",
    "Summarize the causes of the First World War.",
    "Write a Python function that checks whether a string is a palindrome, and explain it.",
    "What are the main differences between TCP and UDP?",
    "Plan a three-day trip to Kyoto.",
]


def load_passages(n: int, tokens: int, tokenizer, join: bool = False) -> list[list[int]]:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    articles = "".join(ds["text"]).split("\n = ")
    if join:  # few articles are this long: cut passages from all of them back to back
        ids = tokenizer("\n = ".join(articles)).input_ids
        return [ids[i * tokens : (i + 1) * tokens] for i in range(min(n, len(ids) // tokens))]
    out = []
    for a in articles:
        ids = tokenizer(a).input_ids
        if len(ids) >= tokens:
            out.append(ids[:tokens])
        if len(out) == n:
            break
    return out


def child(args) -> None:
    import torch
    from vllm import LLM, SamplingParams

    kw = dict(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.passage_tokens + 512,
        enforce_eager=True,
        kv_cache_memory_bytes=args.kv_cache_mib * 2**20,
        enable_prefix_caching=False,
        block_size=args.block_size,
        tensor_parallel_size=args.tp,
    )
    if torch.cuda.is_available():
        # vLLM refuses to start unless free memory covers this fraction of the
        # device, even with an explicit KV cache size. Its 0.92 default fails on
        # shared/unified-memory machines (DGX Spark) and busy GPUs.
        kw["gpu_memory_utilization"] = float(os.environ.get("ECHOKV_GPU_UTIL", "0.7"))
    echokv = os.environ.get("ECHOKV_ENABLE") == "1"
    if echokv and torch.cuda.is_available():
        kw["attention_config"] = {"backend": "CUSTOM"}
    llm = LLM(**kw)
    result = {}
    if echokv:
        from echokv_vllm import control

        if args.warmup_tokens:
            llm.generate(WARMUP_PROMPTS, SamplingParams(temperature=0.0, max_tokens=args.warmup_tokens))
        llm.apply_model(control.reset_counters)
    passages = load_passages(args.passages, args.passage_tokens, llm.get_tokenizer(), args.join_articles)
    outs = llm.generate(
        [{"prompt_token_ids": p} for p in passages],
        SamplingParams(max_tokens=1, prompt_logprobs=0),
    )
    lps = [lp for o in outs for d in o.prompt_logprobs if d is not None for lp in [next(iter(d.values())).logprob]]
    result["nll"] = -sum(lps) / len(lps)
    if echokv:
        st = llm.apply_model(control.get_state)[0]
        result["avg_stored_bits"] = st["avg_stored_bits"]
        result["tier_vector"] = st["tier_vector"]
        # Per layer: the KL the controller saw at each tier ("ema"), and the blocks memory
        # pressure shrank to INT4 ("squeezed_blocks") or INT2 ("demoted_blocks") or that opened
        # below their target ("downgraded_blocks").
        keep = ("layer", "bits", "ema", "fires", "transitions", "squeezed_blocks", "demoted_blocks", "downgraded_blocks")
        result["layers"] = [{k: e[k] for k in keep if k in e} for e in st["layers"]]
    with open(args.child_out, "w") as f:
        json.dump(result, f)


def run(args, name: str, env_extra: dict) -> dict:
    """Run one configuration in its own engine; on failure return {"error": ...}.

    With --quiet the engine's output goes to <out>.<name>.log instead of the
    terminal, and its last lines are printed if it fails.
    """
    out = f"{args.out}.{name}.tmp"
    log_path = f"{args.out}.{name}.log"
    env = dict(os.environ, VLLM_ALLOW_INSECURE_SERIALIZATION="1", **env_extra)
    cmd = [sys.executable, __file__, "--child-out", out] + [
        a for a in sys.argv[1:] if a != "--child-out"
    ]
    with open(log_path, "w") if args.quiet else open(os.devnull, "w") as log:
        stream = log if args.quiet else None
        proc = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT if args.quiet else None)
    # vLLM can abort while tearing down after the work is done ("terminate
    # called without an active exception"): the result file is the success signal.
    if not os.path.exists(out):
        print(f"[{name}] FAILED (exit {proc.returncode})" + (f", log: {log_path}" if args.quiet else ""))
        if args.quiet:
            with open(log_path) as f:
                print("".join(f.readlines()[-25:]))
        return {"error": f"exit {proc.returncode}"}
    with open(out) as f:
        res = json.load(f)
    os.remove(out)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--kv-cache-mib", type=int, default=512)
    p.add_argument("--passages", type=int, default=8)
    p.add_argument("--passage-tokens", type=int, default=768)
    p.add_argument("--join-articles", action="store_true",
                   help="cut passages from consecutive articles (needed past ~4K tokens)")
    p.add_argument("--warmup-tokens", type=int, default=128)
    p.add_argument("--static", type=int, nargs="*", default=[8, 4, 2])
    p.add_argument("--taus", type=float, nargs="*", default=[0.005, 0.01, 0.02, 0.05])
    p.add_argument("--canary-interval", type=int, default=8)
    p.add_argument("--mem-bits", type=int, nargs="*", default=[8],
                   help="memory budgets (ECHOKV_MEM_BITS) to run each live tau under")
    p.add_argument("--out", default="echokv_quality_sweep.json")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--child-out")
    args = p.parse_args()
    if args.child_out:
        child(args)
        return

    on = {"ECHOKV_ENABLE": "1", "ECHOKV_CANARY_INTERVAL": str(args.canary_interval)}
    results = {"stock": run(args, "stock", {"ECHOKV_ENABLE": "0"})}
    for b in args.static:
        results[f"int{b}"] = run(args, f"int{b}", {**on, "ECHOKV_FIXED_BITS": str(b), "ECHOKV_MEM_BITS": str(b)})
    for mb in args.mem_bits:
        for t in args.taus:
            name = f"tau={t}" if args.mem_bits == [8] else f"tau={t},mem={mb}"
            results[name] = run(args, name.replace("=", "").replace(",", "_"),
                                {**on, "ECHOKV_TAU0": str(t), "ECHOKV_MEM_BITS": str(mb)})
    if "error" in results["stock"]:
        sys.exit("stock vLLM failed to run, so nothing can be compared; see its log above")
    base = results["stock"]["nll"]
    print(f"\n{args.model}   stock NLL {base:.4f}")
    print(f"{'config':<18} {'ΔNLL':>8} {'bits':>6}  tiers")
    for name, r in results.items():
        if name == "stock":
            continue
        if "error" in r:
            print(f"{name:<12} FAILED ({r['error']})")
            continue
        r["delta_nll"] = r["nll"] - base
        tiers = r.get("tier_vector") or []
        mix = " ".join(f"{b}:{tiers.count(b)}" for b in (2, 4, 8) if tiers.count(b))
        bits = r.get("avg_stored_bits")
        print(f"{name:<18} {r['delta_nll']:>+8.4f} {bits if bits is None else round(bits, 2):>6}  {mix}")
    with open(args.out, "w") as f:
        json.dump({"model": args.model, "results": results}, f, indent=1)
    if any("error" in r for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
