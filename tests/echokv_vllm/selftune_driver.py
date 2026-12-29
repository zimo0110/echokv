"""Child process of test_self_tuning.py's slow tests: one real vLLM engine, driven step by step.

    capacity  fill the cache with requests, optionally change the bits half way, report what fits
    cached    change the bits of an idle server whose blocks hold cached prompts, and reset that cache
    check     serve prompts with every request checked; "force" makes vLLM generate given texts
    tune      serve texts from a pool of clients that is always waiting, and let the checks move the bits (ECHOKV_AUTO)
    again     serve documents, then other requests that need their memory, then the documents again with another ending
"""

import json
import os
import random
import sys

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def engine(**kw):
    import torch
    from vllm import LLM

    if torch.cuda.is_available():
        kw["gpu_memory_utilization"] = float(os.environ.get("ECHOKV_GPU_UTIL", "0.7"))
        if os.environ.get("ECHOKV_ENABLE") == "1":
            kw["attention_config"] = {"backend": "CUSTOM"}
    return LLM(MODEL, **{**dict(dtype="float32", block_size=64, enforce_eager=True, enable_prefix_caching=False), **kw})


def capacity(a) -> dict:
    from vllm import SamplingParams

    from echokv_vllm import control

    llm = engine(max_model_len=640, max_num_seqs=16, kv_cache_memory_bytes=a["mib"] * 2**20)
    eng, rng = llm.llm_engine, random.Random(0)
    n = [0]

    def add(tokens, new):
        n[0] += 1
        eng.add_request(f"r{n[0]}", {"prompt_token_ids": [rng.randrange(100, 30000) for _ in range(tokens)]},
                        SamplingParams(temperature=0, max_tokens=new, ignore_eos=True))

    core = eng.engine_core.engine_core
    out = {"kv_bytes": a["mib"] * 2**20, "phases": []}

    def phase(name, count, bits=None):
        """``count`` requests, more than fit; the most tokens in the cache at once, and the bits they had."""
        for _ in range(count):
            add(rng.randrange(150, 260), rng.randrange(40, 160))
        before = control.engine_state(llm)["capacity"]["preempted"]
        step = most = changed = during = 0
        full = []
        while eng.has_unfinished_requests():
            eng.step()
            step += 1
            if bits is not None and step == a["change_at"]:
                running, at_change = len(core.scheduler.running), control.engine_state(llm)["capacity"]["preempted"]
                control.set_bits(llm, bits)
            cap = control.engine_state(llm)["capacity"]
            if bits is not None and step >= a["change_at"] and not changed and not cap["changing"]:
                changed, during = step, cap["preempted"] - at_change
            tokens = sum(r.num_computed_tokens for r in core.scheduler.running)
            used = sum(len(core.scheduler.kv_cache_manager.get_block_ids(r.request_id)[0]) for r in core.scheduler.running)
            most = max(most, tokens)
            if core.scheduler.waiting:  # the cache is as full as it gets
                st = llm.apply_model(control.get_state)[0]
                assert all(x["tiers_in_sync"] for x in st["layers"])
                full.append((step, tokens, used, st["avg_bits_now"], cap["blocks_in_use"], st["pool_free"]))
        out["phases"].append({"name": name, "steps": step, "most_tokens": most, "preempted_by_change": during, "changed_after": changed, "full": full,
                              "running_at_change": running if bits is not None else None, "capacity": control.engine_state(llm)["capacity"],
                              "preempted": control.engine_state(llm)["capacity"]["preempted"] - before})

    for p in a["phases"]:
        phase(**p)
    return out


def cached(a) -> dict:
    from vllm import SamplingParams

    from echokv_vllm import control

    llm = engine(max_model_len=640, max_num_seqs=4, kv_cache_memory_bytes=a["mib"] * 2**20, enable_prefix_caching=True)
    sp, prompts = SamplingParams(temperature=0, max_tokens=24), [{"prompt_token_ids": p} for p in a["prompts"]]
    out = []

    def serve():
        outs = llm.generate(prompts, sp)
        st = llm.apply_model(control.get_state)[0]
        assert all(x["tiers_in_sync"] for x in st["layers"])
        out.append({"texts": [list(o.outputs[0].token_ids) for o in outs], "cached": [o.num_cached_tokens for o in outs],
                    "avg_bits": st["avg_bits_now"], "lent": st["blocks_lent"], **control.engine_state(llm)["capacity"]})

    for bits in a["bits"]:
        if bits is not None:
            control.set_bits(llm, bits)
        serve()
    ok = llm.reset_prefix_cache()
    serve()
    return {"serves": out, "reset": ok}


def check(a) -> dict:
    from vllm import SamplingParams

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "evaluation", "serving"))
    from echokv_vllm import control

    kw = {k: a[k] for k in ("max_model_len", "max_num_batched_tokens", "enable_prefix_caching", "dtype") if k in a}
    llm = engine(max_num_seqs=a.get("seqs", 8), kv_cache_memory_bytes=int(a["mib"] * 2**20), logits_processors=["echokv_force:ForceTokens"], **kw)
    params = [SamplingParams(temperature=0, max_tokens=len(f), ignore_eos=True, logprobs=a.get("logprobs"),
                             extra_args={"force": f, "start": len(p)}) if f else
              SamplingParams(temperature=0, max_tokens=a.get("max_tokens", 48), logprobs=a.get("logprobs"), stop=a.get("stop"))
              for p, f in a["jobs"]]
    outs = llm.generate([{"prompt_token_ids": p} for p, _ in a["jobs"]], params)
    res = {"texts": [list(o.outputs[0].token_ids) for o in outs], "finish": [o.outputs[0].finish_reason for o in outs],
           "top": [o.outputs[0].logprobs and [{int(t): x.logprob for t, x in d.items()} for d in o.outputs[0].logprobs] for o in outs]}
    if os.environ.get("ECHOKV_CHECK_RATE"):
        res["check"] = control.finish_checks(llm)
    if os.environ.get("ECHOKV_ENABLE") == "1":
        st = llm.apply_model(control.get_state)[0]
        assert all(x["tiers_in_sync"] for x in st["layers"])
        res["avg_bits_now"] = st["avg_bits_now"]
    return res


def tune(a) -> dict:
    from vllm import SamplingParams

    from echokv_vllm import control

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "evaluation", "serving"))
    llm = engine(max_model_len=640, max_num_seqs=16, kv_cache_memory_bytes=int(a["mib"] * 2**20), logits_processors=["echokv_force:ForceTokens"])
    eng, steps, ends, todo, done = llm.llm_engine, [], {}, list(enumerate(a["jobs"])), 0
    while todo or eng.has_unfinished_requests():
        while todo and len(eng.engine_core.engine_core.scheduler.waiting) < a["queue"]:
            i, (p, f) = todo.pop(0)
            eng.add_request(f"r{i}", {"prompt_token_ids": p}, SamplingParams(
                temperature=0, max_tokens=len(f), ignore_eos=True, extra_args={"force": f, "start": len(p)}))
        for o in eng.step():
            if o.finished:
                done += 1
                ends[o.request_id] = list(o.outputs[0].token_ids) == a["jobs"][int(o.request_id[1:])][1] and o.outputs[0].logprobs is None
        s = control.engine_state(llm)
        st = llm.apply_model(control.get_state)[0]
        assert all(x["tiers_in_sync"] for x in st["layers"])
        steps.append((done, s["tuner"]["bits"], s["capacity"]["bits"], s["capacity"]["real_bits"], st["avg_bits_now"], s["check"]["waiting"]))
    check = control.finish_checks(llm)
    return {"right": sum(ends.values()), "steps": steps, "check": check, **control.engine_state(llm)}


def again(a) -> dict:
    from vllm import SamplingParams

    from echokv_vllm import control

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "evaluation", "serving"))
    kw = dict(logits_processors=["echokv_force:ForceTokens"], enable_prefix_caching=a.get("cache", True),
              **{k: a[k] for k in ("max_num_batched_tokens",) if k in a})
    llm = engine(max_model_len=640, max_num_seqs=a.get("seqs", 4), kv_cache_memory_bytes=int(a["mib"] * 2**20), **kw)
    rng, on = random.Random(0), os.environ.get("ECHOKV_ENABLE") == "1"

    def serve(jobs):
        outs = llm.generate([{"prompt_token_ids": p} for p, _ in jobs], [
            SamplingParams(temperature=0, max_tokens=len(f), ignore_eos=True, logprobs=20, extra_args={"force": f, "start": len(p)}) for p, f in jobs])
        st = llm.apply_model(control.get_state)[0] if on else None
        assert not on or all(x["tiers_in_sync"] for x in st["layers"])
        return {"top": [[{int(t): x.logprob for t, x in d.items()} for d in o.outputs[0].logprobs] for o in outs],
                "cached": [o.num_cached_tokens for o in outs], "host": control.engine_state(llm)["host"] if on else None, "bits": st and st["avg_bits_now"], "grown": st and st["grown_blocks"], "spare": st and st["spare"]}

    first = serve(a["first"])
    others = [[rng.randrange(100, 30000) for _ in range(a["other_tokens"])] for _ in range(a["others"])]
    llm.generate([{"prompt_token_ids": p} for p in others], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True))
    if a.get("bits"):
        control.set_bits(llm, a["bits"])
    second = serve(a["second"])
    llm.reset_prefix_cache()
    return {"first": first, "second": second, "after_reset": serve(a["second"][:2])["cached"]}


if __name__ == "__main__":
    a = json.loads(open(sys.argv[2]).read())
    os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.update(a.get("env", {}))
    result = {"capacity": capacity, "cached": cached, "check": check, "again": again, "tune": tune}[sys.argv[1]](a)
    with open(sys.argv[3], "w") as f:
        json.dump(result, f)
