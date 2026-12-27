"""Child process of ``test_policy_picks_shrinks_in_vllm``: vLLM with a policy that shrinks the newest blocks."""

import json
import os
import sys
from functools import partial

import numpy as np

os.environ.update(
    ECHOKV_ENABLE="1", ECHOKV_MEM_BITS="4", ECHOKV_INIT_BITS="8", ECHOKV_FROZEN="1",
    ECHOKV_CHECK_HOST_SLOTS="1", VLLM_ALLOW_INSECURE_SERIALIZATION="1",
)


def newest_to_int2(pool, chunks):
    """Drop the blocks nearest their request's end to INT2, in every layer."""
    extra = np.array([0, 0, 0, 0, 1, 0, 0, 0, 3])  # chunks a block gives back when it drops to INT2
    blocks = pool.candidates()
    blocks = blocks[np.argsort(pool.dist[blocks], kind="stable")]
    layers, i = np.nonzero(pool.tag[:, blocks] > 2)
    order = np.argsort(i, kind="stable")
    layers, i = layers[order], i[order]
    freed = np.cumsum(extra[pool.tag[layers, blocks[i]]])
    take = int(np.searchsorted(freed, chunks)) + 1
    return layers[:take], blocks[i[:take]], 2


if __name__ == "__main__":
    import torch
    from vllm import LLM, SamplingParams

    from echokv_vllm import control

    kw = {"attention_config": {"backend": "CUSTOM"}, "gpu_memory_utilization": float(os.environ.get("ECHOKV_GPU_UTIL", "0.7"))}
    llm = LLM(
        "Qwen/Qwen2.5-0.5B-Instruct", dtype="float32", block_size=64, max_model_len=512, max_num_seqs=4,
        kv_cache_memory_bytes=5 * 2**20, enable_prefix_caching=False, enforce_eager=True,
        **(kw if torch.cuda.is_available() else {}),
    )
    llm.apply_model(partial(control.set_shrink_policy, policy=newest_to_int2))  # before any request
    prompts = ["Explain how rain forms. " * 12, "List the planets. " * 15, "Write about trees. " * 14]
    llm.generate(prompts, SamplingParams(temperature=0, max_tokens=150, ignore_eos=True))
    with open(sys.argv[1], "w") as f:
        json.dump(llm.apply_model(control.get_state)[0], f)
