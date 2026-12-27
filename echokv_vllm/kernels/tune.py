"""Pick the decode kernel's launch config by timing it on a realistic synthetic cache.

Triton's own autotuner times whatever call happens to come first, which in
vLLM is a warmup batch of length-1 sequences: its ranking says nothing about
real decode steps. Here every candidate runs on a full cache instead, once
per process and kernel shape, before vLLM captures CUDA graphs.
"""

from __future__ import annotations

import logging
import os

import torch

from echokv_vllm._util import to_device
from echokv_vllm.kernels import decode
from echokv_vllm.tiered_cache import TieredKVCache, TieredLayout

logger = logging.getLogger("vllm.echokv")

# Warps per program, and a register cap that lets more programs share an SM.
CANDIDATES = [
    dict(num_warps=2),
    dict(num_warps=4),
    dict(num_warps=2, maxnreg=128),
    dict(num_warps=4, maxnreg=128),
]


def synthetic_cache(layout: TieredLayout, seqs: int, ctx: int, bits: int, dtype, device, only_int4=False, seed=0):
    """A store holding ``seqs`` random sequences of ``ctx`` tokens in scattered blocks, and its block table."""
    bs, h, d = layout.block_size, layout.num_kv_heads, layout.head_size
    nb = -(-ctx // bs)
    g = torch.Generator(device=device).manual_seed(seed)
    per_token = TieredLayout.per_token_bytes(h, d, layout.mem_bits, layout.k_group, layout.v_group)
    pages = torch.empty(seqs * nb, bs * per_token, dtype=torch.uint8, device=device)
    store = TieredKVCache(layout, pages, residual_slots=seqs + 2, residual_dtype=dtype, only_int4=only_int4)
    table = torch.randperm(seqs * nb, device=device, generator=g).view(seqs, nb)
    pos = torch.arange(ctx, device=device)
    step = max(1, 8192 // ctx)
    for s in range(0, seqs, step):
        slots = (table[s : s + step, pos // bs] * bs + pos % bs).reshape(-1)
        k = torch.randn(slots.numel(), h, d, device=device, generator=g, dtype=dtype)
        v = torch.randn(slots.numel(), h, d, device=device, generator=g, dtype=dtype)
        store.write(k, v, slots, bits)
    return store, table.to(torch.int32)


def can_time(device) -> bool:
    return torch.device(device).type == "cuda"


def time_graph(fn, iters: int = 20) -> float:
    """Microseconds of GPU time per call of ``fn``.

    The calls replay from one CUDA graph, back to back: launched from Python,
    kernels this short would be timed at the speed of the launches.
    """
    for _ in range(3):  # compile outside the graph
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    best = float("inf")
    for _ in range(4):
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record()
        graph.replay()
        t1.record()
        torch.cuda.synchronize()
        best = min(best, t0.elapsed_time(t1) * 1e3 / iters)
    return best


def time_decode(store, table, ctx: int, num_heads: int, num_splits: int, dtype, iters: int = 20) -> float:
    """Microseconds per decode call over every sequence of ``table``, called as the backend does."""
    s, d, dev = table.shape[0], store.layout.head_size, table.device
    q = torch.randn(s, num_heads, d, device=dev, dtype=dtype)
    rows = torch.arange(s, device=dev)
    lens = torch.full((s,), ctx, device=dev)
    out = torch.empty_like(q)
    return time_graph(
        lambda: decode.decode_attention(store, q, table, lens, d**-0.5, q_rows=rows, bt_rows=rows, out=out,
                                        num_splits=num_splits),
        iters,
    )


def tune_decode(layout: TieredLayout, num_heads: int, bits: int, only_int4: bool, num_splits: int, dtype, device,
                seqs: int = 64, ctx: int = 1000) -> dict | None:
    """Time every candidate and make the fastest the launch config for this shape.

    Returns microseconds per candidate; None when there is nothing to tune
    (already done, no CUDA, or ``ECHOKV_AUTOTUNE=0``). Failures (for example
    too little free memory) keep the default config.
    """
    key = decode.launch_key(layout, num_heads, only_int4)
    if key in decode.LAUNCH or not can_time(device) or os.environ.get("ECHOKV_AUTOTUNE", "1") != "1":
        return None
    times: dict[str, float] = {}
    best = None
    try:
        store, table = synthetic_cache(layout, seqs, ctx, bits, dtype, device, only_int4)
        for cfg in CANDIDATES:
            decode.LAUNCH[key] = cfg
            name = ",".join(f"{k.removeprefix('num_')}={v}" for k, v in cfg.items())
            try:
                times[name] = time_decode(store, table, ctx, num_heads, num_splits, dtype)
            except torch.OutOfMemoryError:
                raise
            except Exception as e:  # noqa: BLE001 - e.g. too much shared memory for this GPU
                logger.warning("EchoKV: decode config %s failed: %r", name, e)
                continue
            if best is None or times[name] < best[0]:
                best = (times[name], cfg)
    except Exception as e:  # noqa: BLE001
        logger.warning("EchoKV: decode tuning stopped: %r", e)
    decode.LAUNCH[key] = best[1] if best else decode.DEFAULT_LAUNCH
    logger.info("EchoKV decode kernel, us per call of %dx%d tokens: %s -> %s", seqs, ctx,
                {k: round(v, 1) for k, v in times.items()}, decode.LAUNCH[key])
    return times


def warm_prefill(store: TieredKVCache, num_heads: int, softmax_scale: float, dtype) -> None:
    """Compile the prefill path on the real cache (it only reads), so no request waits for it."""
    from echokv_vllm.kernels.prefill import DensePrefill, prefill_attention_dense

    L, dev = store.layout, store.device
    n = min(32, L.block_size)
    q = torch.zeros(n, num_heads, L.head_size, device=dev, dtype=dtype)
    table = to_device(torch.zeros(1, 8, dtype=torch.int32), dev)
    prefill_attention_dense(store, q, torch.empty_like(q), table, softmax_scale,
                            DensePrefill([(0, n, n, 0)], [0], L.block_size, dev))
