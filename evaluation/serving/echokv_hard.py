"""Is there work that 4 bits answer worse? Math, code and long reasoning: stock vLLM against compressed caches.

One engine per configuration, all with the same KV memory. The formats compared here are fixed (stock, vLLM's FP8, EchoKV INT4), so how
full the cache is does not change their answers; a large cache only makes the run shorter. Three parts:

  short     MATH-500, HumanEval and MBPP, answered without thinking, greedy. Many questions: small losses show.
  thinking  the hardest math (AIME 2024 and 2025, MATH-500 level 5) and HumanEval, thinking first, sampled as Qwen3's authors advise
            (greedy loops). Fewer questions, long answers: only large losses show.
  drift     every configuration is made to write the same texts (echokv_force.py): stock's own reasoning about math and code, and articles.
            KL(stock || config) per token, by kind of text and by how far into the text. Shows damage long before answers change.

The code that the model writes is run, each program in its own process with limits on time and memory. Use a throwaway machine (Modal).

    python evaluation/serving/echokv_hard.py --configs stock vllm-fp8 echokv-int4 --out hard.json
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
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from echokv_common import CONFIGS, kv_cache_bytes
from echokv_task_quality import TOP, kl, passages

PARTS = 3  # the forced texts are reported in this many stretches


# -- questions ---------------------------------------------------------------------------


def _math(rows, kind):
    ask = "{}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    return [{"kind": kind, "ask": ask.format(r["problem"]), "answer": str(r["answer"])} for r in rows]


def humaneval():
    from datasets import load_dataset

    ask = "Complete this Python function. Answer with the whole function, imports included, in one ```python block.\n\n```python\n{}```"
    return [{"kind": "humaneval", "ask": ask.format(r["prompt"]), "before": r["prompt"], "tests": f"{r['test']}\ncheck({r['entry_point']})\n"}
            for r in load_dataset("openai/openai_humaneval", split="test")]


def mbpp():
    from datasets import load_dataset

    ask = "{}\nYour code must pass this test:\n{}\nAnswer with the code in one ```python block."
    return [{"kind": "mbpp", "ask": ask.format(r["prompt"], r["test_list"][0]), "before": "", "tests": "\n".join(r["test_imports"] + r["test_list"])}
            for r in load_dataset("google-research-datasets/mbpp", "sanitized", split="test")]


def questions(short: int, thinking: int):
    """Two lists. At most so many of each kind of question; 0 leaves a part out."""
    from datasets import load_dataset

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    pick = lambda q, n: random.Random(0).sample(q, min(n, len(q)))  # noqa: E731
    first = [x for q in (_math(m500, "math"), humaneval(), mbpp()) for x in pick(q, short)] if short else []
    if not thinking:
        return first, []
    aime = [*load_dataset("HuggingFaceH4/aime_2024", split="train"), *load_dataset("math-ai/aime25", split="test")]
    hard = [_math(aime, "aime"), _math([r for r in m500 if int(r["level"]) == 5], "math level 5"), humaneval()]
    return first, [x for q in hard for x in pick(q, thinking)]


# -- grading -----------------------------------------------------------------------------


def boxed(text: str) -> str | None:
    """What the last \\boxed{...} holds."""
    at = text.rfind("\\boxed{")
    if at < 0:
        return None
    depth, start = 1, at + len("\\boxed{")
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if not depth:
            return text[start:i]
    return None


def plain(x: str) -> str:
    """The same for different ways to write one answer. Not perfect, but equally so for every configuration."""
    x = re.sub(r"\\(?:text|mbox|mathrm|textbf)\s*\{([^{}]*)\}", r"\1", x)
    x = re.sub(r"\\d?t?frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", x).replace("dfrac", "frac").replace("tfrac", "frac")
    x = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", x)
    x = re.sub(r"\((\w+)\)/\((\w+)\)", r"\1/\2", x)
    x = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\ |\\\$|\$|\\%|%|\^\{?\\circ\}?|\s", "", x)
    x = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", x).rstrip(".")
    x = re.sub(r"^[a-zA-Z]=", "", x)
    try:
        return repr(float(x))
    except ValueError:
        return x


def passes(program: str, seconds: float = 10) -> bool:
    """Run a program the model wrote, with its tests: apart from us, in an empty folder, with limits."""

    def limits():
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (int(seconds), int(seconds) + 1))
        if sys.platform == "linux":
            resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2**20, 2**20))

    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", program + "\nprint('all tests passed')"], cwd=d, env={}, timeout=seconds + 5, preexec_fn=limits,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return False
    return p.returncode == 0 and p.stdout.rstrip().endswith(b"all tests passed")


def right(q: dict, text: str, thinking: bool) -> bool:
    if thinking and "</think>" not in text:
        return False  # ran out of tokens
    text = text.rsplit("</think>", 1)[-1]
    if "answer" in q:
        got = boxed(text)
        return got is not None and plain(got) == plain(q["answer"])
    code = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return bool(code) and passes("\n".join([q["before"] + "    pass\n" if q["before"] else "", code[-1], q["tests"]]))


# -- one configuration -------------------------------------------------------------------


def child(args) -> None:
    import torch
    from vllm import LLM, SamplingParams

    echokv = os.environ.get("ECHOKV_ENABLE") == "1"
    kw = dict(
        model=args.model, dtype=args.dtype, max_model_len=args.think_tokens + 1536, block_size=64, max_num_seqs=args.max_num_seqs,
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

    def prompt(q, thinking):
        text = tok.apply_chat_template([{"role": "user", "content": q["ask"]}], tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        return tok(text, add_special_tokens=False).input_ids

    short, hard = questions(args.short, args.thinking)
    traces = []
    for name, qs, thinking in (("short", short, False), ("thinking", hard, True)):
        if not qs:
            continue
        ids = [prompt(q, thinking) for q in qs]
        how = dict(temperature=0.6, top_p=0.95, top_k=20, max_tokens=args.think_tokens) if thinking else dict(temperature=0, max_tokens=args.short_tokens)
        t = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": p} for p in ids], [SamplingParams(seed=i, **how) for i in range(len(ids))])
        res[name] = {"wall_s": time.perf_counter() - t, "text": [o.outputs[0].text for o in outs], "tokens": [len(o.outputs[0].token_ids) for o in outs]}
        if thinking:
            traces = [(q["kind"], p, list(o.outputs[0].token_ids)) for q, p, o in zip(qs, ids, outs)]

    if args.texts:
        path = args.out + ".texts.json"
        if args.child_config == args.configs[0]:  # the reference writes the texts that all are then made to write
            jobs = []
            for name, kinds in (("math", ("aime", "math level 5")), ("code", ("humaneval",))):
                jobs += [(name, p, a[: args.forced]) for k, p, a in traces if k in kinds and len(a) >= min(args.forced, 512)][: args.texts]
            jobs += [("articles", p[:1024], p[1024:]) for p in passages(tok, args.texts, 1024 + args.forced)]
            with open(path, "w") as f:
                json.dump(jobs, f)
        with open(path) as f:
            jobs = json.load(f)
        t = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": p} for _, p, _ in jobs],
                            [SamplingParams(temperature=0, max_tokens=len(a), logprobs=TOP, ignore_eos=True, detokenize=False,
                                            extra_args={"force": a, "start": len(p)}) for _, p, a in jobs])
        for o, (_, _, a) in zip(outs, jobs):
            assert list(o.outputs[0].token_ids) == a, "vLLM did not generate the forced text"
        res["drift"] = {"kind": [k for k, _, _ in jobs], "wall_s": time.perf_counter() - t,
                        "top": [[{int(t): x.logprob for t, x in d.items()} for d in o.outputs[0].logprobs] for o in outs]}
    with open(args.child_out, "w") as f:
        json.dump(res, f)


# -- the numbers -------------------------------------------------------------------------


def grade(args, res: dict) -> None:
    for (name, thinking), qs in zip((("short", False), ("thinking", True)), questions(args.short, args.thinking)):
        if name in res:
            with ThreadPoolExecutor(os.cpu_count() or 4) as ex:
                res[name]["right"] = list(ex.map(lambda x: right(x[0], x[1], thinking), zip(qs, res[name]["text"])))
            res[name]["kind"] = [q["kind"] for q in qs]


def compare(a, b) -> tuple[float, float, float]:
    """Share of right answers of ``b`` minus ``a``, half its 90% interval, and McNemar's exact p."""
    a, b = np.array(a, bool), np.array(b, bool)
    lost, won, n = int((a & ~b).sum()), int((b & ~a).sum()), len(a)
    d, m = (won - lost) / n, lost + won
    p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(lost, won) + 1)) / 2**m) if m else 1.0
    return d, 1.645 * math.sqrt(max(m / n - d * d, 0) / n), p


def report(results: dict) -> str:
    names = [n for n, r in results.items() if "error" not in r]
    out = [f"{n}: FAILED ({r['error']})" for n, r in results.items() if "error" in r]
    ref = results[names[0]] if names else {}
    for part in ("short", "thinking"):
        if part not in ref:
            continue
        kinds = sorted(set(ref[part]["kind"]))
        out += ["", f"**{part}**, {len(ref[part]['right'])} questions, compared with {names[0]} (90% interval, McNemar's p)", "",
                "| config | " + " | ".join(kinds) + " | all | difference, points | lost / gained | p | tokens per answer | cut off | wall, s |", "|---" + "|---:" * (len(kinds) + 7) + "|"]
        for n in names:
            r = results[n].get(part)
            if not r:
                continue
            k, ok, was = np.array(r["kind"]), np.array(r["right"]), np.array(ref[part]["right"])
            d, half, p = compare(was, ok)
            cut = sum("</think>" not in x for x in r["text"]) if part == "thinking" else ""
            out.append(f"| {n} | " + " | ".join(f"{ok[k == x].mean():.1%} of {(k == x).sum()}" for x in kinds) + f" | {ok.mean():.1%} | "
                       + ("| | " if n == names[0] else f"{100 * d:+.1f} +- {100 * half:.1f} | {(was & ~ok).sum()} / {(ok & ~was).sum()} | {p:.3f} ")
                       + f"| {np.mean(r['tokens']):,.0f} | {cut} | {r['wall_s']:.0f} |")
    if "drift" in ref:
        kinds = list(dict.fromkeys(ref["drift"]["kind"]))
        out += ["", "**drift** on the same texts, KL x 1000 per token (standard error), and by stretch from start to end", "",
                "| config | " + " | ".join(f"{k} ({ref['drift']['kind'].count(k)} texts)" for k in kinds) + " |", "|---" + "|---:" * len(kinds) + "|"]
        for n in names[1:]:
            d = results[n].get("drift")
            if not d or "kl" not in d:
                continue
            cells = []
            for k in kinds:
                x = np.array([v for v, y in zip(d["kl"], d["kind"]) if y == k]) * 1e3  # [texts, stretches]
                m = x.mean(1)
                cells.append(f"{m.mean():.2f} ({m.std(ddof=1) / math.sqrt(len(m)) if len(m) > 1 else math.nan:.2f}); " + " / ".join(f"{v:.2f}" for v in x.mean(0)))
            out.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--kv-cache-gib", type=float, default=40)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--configs", nargs="+", default=["stock", "vllm-fp8", "echokv-int4"], help="the first is the reference")
    p.add_argument("--short", type=int, default=500, help="questions of each kind without thinking, at most")
    p.add_argument("--short-tokens", type=int, default=2048)
    p.add_argument("--thinking", type=int, default=100, help="questions of each kind with thinking, at most")
    p.add_argument("--think-tokens", type=int, default=8192)
    p.add_argument("--texts", type=int, default=24, help="forced texts of each kind")
    p.add_argument("--forced", type=int, default=3072, help="tokens of each, at most")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--out", default="echokv_hard.json")
    p.add_argument("--child-out")
    p.add_argument("--child-config")
    args = p.parse_args()
    if args.child_out:
        child(args)
        return
    results, reference = {}, None

    def save():
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f)

    for name in args.configs:
        tmp = f"{args.out}.{name}.tmp"
        env = dict(os.environ, VLLM_ALLOW_INSECURE_SERIALIZATION="1", **CONFIGS[name])
        env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.abspath(__file__)), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        proc = subprocess.run([sys.executable, __file__, "--child-out", tmp, "--child-config", name] + sys.argv[1:], env=env)
        if not os.path.exists(tmp):  # vLLM can abort during teardown after finishing: the file is the success signal
            print(f"[{name}] FAILED (exit {proc.returncode})")
            results[name] = {"error": f"exit {proc.returncode}"}
            save()
            if name == args.configs[0]:
                break  # nothing to compare the others with: do not pay for them
            continue
        with open(tmp) as f:
            r = results[name] = json.load(f)
        os.remove(tmp)
        grade(args, r)
        if "drift" in r:
            top = r["drift"].pop("top")
            reference = reference or top
            r["drift"]["kl"] = [[float(np.mean(x)) for x in np.array_split([kl(a, b) for a, b in zip(s, t)], PARTS)] for s, t in zip(reference, top)]
        save()  # a run that hits its time limit keeps what it has
        print("\n" + report(results), flush=True)
    if any("error" in r for r in results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
