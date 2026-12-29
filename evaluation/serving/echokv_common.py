"""What the EchoKV benchmark drivers share: configurations and the memory budget."""

from __future__ import annotations

import os
import sys

# "live" = the controller picks each layer's tier under a memory budget, default tau.
CONFIGS = {
    "stock": {"ECHOKV_ENABLE": "0"},
    "echokv-int8": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "8", "ECHOKV_FIXED_BITS": "8"},
    "echokv-int4": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "4", "ECHOKV_FIXED_BITS": "4"},
    # Everything is written at INT8 under a 6-bit budget, so a full cache shrinks old blocks all the time.
    "echokv-shrink-mem6": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "6", "ECHOKV_INIT_BITS": "8", "ECHOKV_FROZEN": "1"},
    "echokv-live-mem6": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "6"},
    "echokv-live-mem4": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "4"},
    # Tiers per block, chosen by price from the Llama-3.1-8B score table, memory shared by all layers.
    **{f"echokv-{b}bit": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": b, "ECHOKV_SCORES": "llama-3.1-8b-instruct"}
       for b in ("2.5", "3", "3.5", "4")},
    # The same, corrected by measuring what the running requests' own queries read.
    **{f"echokv-{b}bit-live": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": b, "ECHOKV_SCORES": "llama-3.1-8b-instruct", "ECHOKV_LIVE": "1"}
       for b in ("2.5", "3", "3.5", "4")},
    # ... and by the queries of generated tokens too, every 64 steps.
    **{f"echokv-{b}bit-live-all": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": b, "ECHOKV_SCORES": "llama-3.1-8b-instruct",
                                       "ECHOKV_LIVE": "1", "ECHOKV_LIVE_INTERVAL": "64"} for b in ("3", "3.5")},
    # For Qwen/Qwen3-8B: its own table, alone and with live scores.
    **{f"echokv-{b}bit{live}-qwen3": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": b, "ECHOKV_SCORES": "qwen3-8b", "ECHOKV_LIVE": on}
       for b in ("3", "3.5") for live, on in (("", "0"), ("-live", "1"))},
    # For any calibrated model: the table named like the model.
    **{f"echokv-{b}bit{live}-auto": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": b, "ECHOKV_SCORES": "auto", "ECHOKV_LIVE": on}
       for b in ("3", "3.5", "4") for live, on in (("", "0"), ("-live", "1"))},
    # As 3.5bit-live-auto, but with the blocks of a 3-bit server, some held back (capacity.py): should behave the same.
    "echokv-3to3.5bit-live-auto": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "3", "ECHOKV_START_BITS": "3.5", "ECHOKV_SCORES": "auto", "ECHOKV_LIVE": "1"},
    # The same as live-auto, with copies of what blocks give up in the CPU's memory (spare.py).
    **{f"echokv-{b}bit-live-auto-spare": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": b, "ECHOKV_SCORES": "auto", "ECHOKV_LIVE": "1", "ECHOKV_HOST_GIB": "12"}
       for b in ("3", "3.5")},
    # The server sets its own bits (tuner.py): as a user would start it, and with a limit that INT4 misses on most articles, so that the
    # bits have to move. The latter twice, as it depends on which requests are checked. 5% checks, since a phase lasts minutes, not hours.
    "echokv-auto": {"ECHOKV_ENABLE": "1", "ECHOKV_AUTO": "1"},
    **{f"echokv-auto-low{again}": {"ECHOKV_ENABLE": "1", "ECHOKV_AUTO": "1", "ECHOKV_MEM_BITS": "3", "ECHOKV_CHECK_LIMIT": "0.0015",
                                   "ECHOKV_CHECK_RATE": "0.05", "ECHOKV_CHECK_SEED": seed} for again, seed in (("", "0"), ("-again", "1"))},
    # vLLM's own compressed caches.
    "vllm-fp8": {"ECHOKV_ENABLE": "0", "BENCH_KV_DTYPE": "fp8"},
    "vllm-int4": {"ECHOKV_ENABLE": "0", "BENCH_KV_DTYPE": "int4_per_token_head"},
    "vllm-turboquant4": {"ECHOKV_ENABLE": "0", "BENCH_KV_DTYPE": "turboquant_4bit_nc"},
    # What a prefix cache in the CPU's memory is worth without the rest: INT4 everywhere, and stock vLLM with its own offloading.
    "echokv-int4-spare": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "4", "ECHOKV_FIXED_BITS": "4", "ECHOKV_HOST_GIB": "12"},
    "echokv-int4-spare16": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "4", "ECHOKV_FIXED_BITS": "4", "ECHOKV_HOST_GIB": "16"},
    "echokv-3.5bit-live-auto-spare16": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": "3.5", "ECHOKV_SCORES": "auto", "ECHOKV_LIVE": "1", "ECHOKV_HOST_GIB": "16"},
    "stock-offload": {"ECHOKV_ENABLE": "0", "BENCH_OFFLOAD_GIB": "12"},
    **{f"echokv-{b}bit-generic": {"ECHOKV_ENABLE": "1", "ECHOKV_MEM_BITS": b, "ECHOKV_SCORES": "generic"} for b in ("3", "3.5")},
}


def offload_args() -> dict:
    """Engine arguments for vLLM's own offloading, if this process's configuration asks for it."""
    gib = os.environ.get("BENCH_OFFLOAD_GIB")
    return {"kv_offloading_size": float(gib)} if gib else {}


def is_echokv(config: str) -> bool:
    return CONFIGS[config]["ECHOKV_ENABLE"] == "1"


def residual_bytes(model: str, max_num_seqs: int, tp: int = 1, k_group: int = 32) -> int:
    """Bytes per GPU of EchoKV's full-precision buffer for open K groups (outside vLLM's KV pool)."""
    from transformers import AutoConfig

    c = AutoConfig.from_pretrained(model)
    c = getattr(c, "text_config", None) or c
    head = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    return (max_num_seqs + 17) * k_group * max(1, heads // tp) * head * 2 * c.num_hidden_layers


def kv_cache_bytes(config: str, gib: float, model: str, max_num_seqs: int, tp: int = 1) -> int:
    """vLLM's KV cache size for ``config``, so every configuration uses ``gib`` GiB in total.

    EchoKV also keeps the residual buffer, so that much is taken off its cache.
    """
    total = int(gib * 2**30)
    return total - residual_bytes(model, max_num_seqs, tp) if is_echokv(config) else total


def vllm_bin() -> str:
    return os.path.join(os.path.dirname(sys.executable), "vllm")
