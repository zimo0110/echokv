"""Decode kernel time on caches that mix INT8, INT4 and INT2 blocks, and the cost of shrinking blocks.

Every cache here has a 4-bit budget, so it takes the memory of plain INT4. At that size each INT8
block is paid for by two INT2 blocks. Mixes give the share of blocks at INT8 / INT4 / INT2:

  int4-pinned  INT4 everywhere, kernel compiled for INT4 only (ECHOKV_FIXED_BITS=4)
  int4         INT4 everywhere, kernel that reads each block's tier at run time (live)
  mix-light    1/8, 5/8, 2/8
  mix-heavy    1/3, 0, 2/3

"scattered" places tiers at random inside every sequence; "runs" gives each tier one stretch of the
sequence. The launch config is tuned on INT4, as the backend does; the other candidates are timed on
the mixed caches too, to see whether that choice still holds.

"shrink" times one step in which every one of 32 layers shrinks its oldest blocks (kernels/shrink.py): the
CPU's time, and the span on the GPU's clock from before the CPU starts until the kernels finish.

    python evaluation/serving/echokv_mixed_bench.py --out mixed.json
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from echokv_vllm.kernels import decode, shrink, tune
from echokv_vllm.kernels.decode import BLOCKS_PER_SPLIT
from echokv_vllm.tiered_cache import NEXTRA, TieredKVCache, TieredLayout
from echokv_vllm.write_plan import SharedState

H, HQ, D, BS = 8, 32, 128, 64
MAX_SPLITS = 32  # backend.MAX_DECODE_SPLITS
MIXES = {"int4": (0, 1), "mix-light": (1 / 8, 5 / 8), "mix-heavy": (1 / 3, 0)}  # shares at INT8, INT4


def block_tiers(seqs: int, nb: int, shares: tuple, runs: bool, seed: int = 0) -> torch.Tensor:
    """Tier of each block ``[seqs, nb]``, within the 4-bit budget."""
    n = seqs * nb
    n8 = int(n * shares[0])
    n2 = 2 * n8  # what the INT8 blocks borrow
    tiers = torch.tensor([8] * n8 + [4] * (n - n8 - n2) + [2] * n2)
    g = torch.Generator().manual_seed(seed)
    tiers = tiers[torch.randperm(n, generator=g)].view(seqs, nb)
    return tiers.sort(dim=1).values if runs else tiers


def build(seqs: int, ctx: int, tiers: torch.Tensor, only_int4: bool, device: str, dtype, seed: int = 0):
    """A full 4-bit-budget cache with the given block tiers, and its block table."""
    g = torch.Generator(device=device).manual_seed(seed)
    nb = tiers.shape[1]
    layout = TieredLayout(num_kv_heads=H, head_size=D, block_size=BS, mem_bits=4)
    pages = torch.zeros(seqs * nb, BS * TieredLayout.per_token_bytes(H, D, 4), dtype=torch.uint8, device=device)
    store = TieredKVCache(layout, pages, residual_slots=seqs + 2, residual_dtype=dtype, only_int4=only_int4)
    table = torch.randperm(seqs * nb, device=device, generator=g).view(seqs, nb)
    for bits in (2, 4, 8):
        blocks = table[(tiers == bits).to(device)]
        for part in blocks.split(128):
            slots = (part[:, None] * BS + torch.arange(BS, device=device)).view(-1)
            k = torch.randn(slots.numel(), H, D, device=device, generator=g, dtype=dtype)
            store.write(k, torch.randn_like(k), slots, bits)
    got = store.tag[table].cpu().long()
    assert torch.equal(got, tiers), "the cache does not hold the tiers asked for"
    assert store.demoted_blocks == store.downgraded_blocks == 0
    return store, table.to(torch.int32)


def bench_shape(seqs: int, ctx: int) -> dict:
    from echokv_decode_bench import bench_flash

    dtype, nb = torch.bfloat16, ctx // BS
    max_blocks = -(-(ctx + 512) // BS)
    splits = max(1, min(-(-max_blocks // BLOCKS_PER_SPLIT), MAX_SPLITS))
    row = {"shape": f"{seqs}x{ctx}", "num_splits": splits, "flash_bf16": bench_flash(seqs, ctx)["us"], "us": {}, "candidates": {}}
    layout = TieredLayout(num_kv_heads=H, head_size=D, block_size=BS, mem_bits=4)
    for only_int4 in (True, False):
        tune.tune_decode(layout, HQ, 4, only_int4, splits, dtype, "cuda")
    store, table = build(seqs, ctx, block_tiers(seqs, nb, (0, 1), False), True, "cuda", dtype)
    row["us"]["int4-pinned"] = tune.time_decode(store, table, ctx, HQ, splits, dtype)
    del store
    key = decode.launch_key(layout, HQ, False)
    chosen = decode.LAUNCH[key]
    row["launch"] = str(chosen)
    for name, shares in MIXES.items():
        for place in ("scattered",) if name == "int4" else ("scattered", "runs"):
            torch.cuda.empty_cache()
            store, table = build(seqs, ctx, block_tiers(seqs, nb, shares, place == "runs"), False, "cuda", dtype)
            label = name if name == "int4" else f"{name}, {place}"
            row["us"][label] = tune.time_decode(store, table, ctx, HQ, splits, dtype)
            row["candidates"][label] = {}
            for cfg in tune.CANDIDATES:
                decode.LAUNCH[key] = cfg
                row["candidates"][label][str(cfg)] = tune.time_decode(store, table, ctx, HQ, splits, dtype)
            decode.LAUNCH[key] = chosen
            del store
    torch.cuda.empty_cache()
    return row


def bench_shrink(counts=(1, 8, 64), reps: int = 8, device: str = "cuda", layers: int = 32) -> dict:
    """One step shrinks ``n`` blocks in every layer; milliseconds, median of ``reps``.

    host: choosing blocks, bookkeeping, upload and launches. gpu: from the start of that
    until the kernels are done, by the GPU's clock.
    """
    cuda = device == "cuda"
    layout = TieredLayout(num_kv_heads=H, head_size=D, block_size=BS, mem_bits=6)
    row = BS * TieredLayout.per_token_bytes(H, D, 6)
    nb = 2 * sum(counts) * (reps + 1)  # INT8 blocks (first half) and INT4 blocks
    buf = torch.zeros(layers * nb, row, dtype=torch.uint8, device=device)  # one allocation, as in vLLM
    shared, res = SharedState(nb, BS, layout.k_group, 16, layout.k_group, device), torch.zeros(17, 32, H, D, device=device)
    stores = [TieredKVCache(layout, buf[i * nb : (i + 1) * nb], residual=res, shared=shared) for i in range(layers)]
    for st in stores:
        for bits, ids in ((8, np.arange(nb // 2)), (4, np.arange(nb // 2, nb))):
            blocks, headers = st.open_blocks(ids, bits)
            st.write_headers(torch.from_numpy(blocks).to(device), torch.from_numpy(headers).to(device))
        assert st.downgraded_blocks == 0
    shared.fill_h[:] = BS
    if cuda:
        shrink.warm(stores[0])
    out = {}
    for old, new in ((8, 4), (4, 2)):
        for n in counts:
            host, gpu = [], []
            for _ in range(reps + 1):
                shared.planner.step += 1  # a new step: the LRU order is computed again
                if cuda:
                    torch.cuda.synchronize()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                t = time.perf_counter()
                for st in stores:
                    st._shrink_lru(old, new, n * (NEXTRA[old] - NEXTRA[new]), np.zeros(0, dtype=np.int64))
                batches = shrink.collect(stores)
                for batch in batches:
                    shrink.apply(batch)
                host.append((time.perf_counter() - t) * 1e3)
                assert sum(len(b.rows) for b in batches) == n * layers and len(batches) == 1
                if cuda:
                    end.record()
                    torch.cuda.synchronize()
                    gpu.append(start.elapsed_time(end))
            mid = lambda x: sorted(x[1:])[reps // 2] if x else None  # noqa: E731
            out[f"int{old}->int{new} x{n}"] = {"host_ms": mid(host), "gpu_ms": mid(gpu)}
        shared.last_h[: nb // 2] = 1  # the blocks just made INT4 are not the oldest ones
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shapes", nargs="*", default=["64x1024", "16x8192", "32x8192", "4x32768"],
                   help="SEQSxCTX decode batches; none times shrinking only")
    p.add_argument("--out", default="")
    args = p.parse_args()

    res = {"gpu": torch.cuda.get_device_name(), "shrink": bench_shrink(), "rows": []}
    print("one step, blocks shrunk in each of 32 layers:")
    for what, r in res["shrink"].items():
        print(f"  {what:<16} CPU {r['host_ms']:.2f} ms   until GPU done {r['gpu_ms']:.2f} ms", flush=True)
    print(f"\nmixed-precision decode on {res['gpu']}, us per call (x plain INT4 with the same kernel)")
    for shape in args.shapes:
        row = bench_shape(*map(int, shape.split("x")))
        res["rows"].append(row)
        print(f"\n{shape}  flash-attention {row['flash_bf16']:.1f}  launch {row['launch']}")
        for name, us in row["us"].items():
            best = min(row["candidates"].get(name, {"": us}).items(), key=lambda kv: kv[1])
            print(f"  {name:<22} {us:8.1f}  {us / row['us']['int4']:.2f}x" + (f"   best {best[1]:.1f} {best[0]}" if best[0] else ""), flush=True)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(res, f, indent=1)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
