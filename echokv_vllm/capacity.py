"""Trade tokens for bits while the server runs: the worker side (engine.py decides when).

vLLM fixes the number of blocks when it starts, at the lowest budget (``ECHOKV_MEM_BITS``). For more bits per token it
must hold some back, but a block's page (header, scaling data and INT2 codes) is there whether vLLM uses the block or
not. On Llama-3.1-8B, started at 3 bits with the blocks of a 4-bit server, the rest would average 3.26 bits. So the blocks held
back are always the ones with the highest ids, ``limit`` and up, and each layer's run of their pages becomes chunks of the pool.
The kernels need not know: a chunk is found by its distance from the pool's start, here a negative one.

Going back, the chunks in those pages that are in use move elsewhere. If too few are free, stored blocks shrink first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from echokv_vllm._util import to_device
from echokv_vllm.kernels import shrink

MOVE_BYTES = 16 * 2**20  # chunks moved at a time: they pass through a temporary buffer outside vLLM's memory


@dataclass
class Message:
    """What the scheduler sends along with a step (engine.py)."""

    limit: int | None  # see ``set_limit``; None: not managed
    keep: list[int] = field(default_factory=list)  # a check's blocks: they give up precision last
    low: list[int] = field(default_factory=list)  # ... first: nobody reads them
    done: list[int] = field(default_factory=list)  # ... no longer needed. They may have a new owner in this step
    evicted: list[tuple] = field(default_factory=list)  # block vLLM gives away, slot for what it holds, may the slot have it already?
    loads: list[tuple] = field(default_factory=list)  # for a request: blocks to fill, their slots, their numbers, its block count


message: Message | None = None  # of the step being executed


@torch.inference_mode()  # as vLLM's own steps: the cache is made of inference tensors
def set_limit(stores, limit: int) -> bool:
    """Only blocks below ``limit`` are in use from now on. False, and nothing changes, if there is no room to return the
    pages lent. Call between steps: device work of the last step may still run, none of the next may have started."""
    lead, pool = stores[0], stores[0].pool
    n = lead.num_blocks
    if lead.only_int4:
        raise ValueError("a cache pinned to INT4 cannot use other tiers (ECHOKV_FIXED_BITS)")
    if not 1 < limit <= n:
        raise ValueError(f"cannot use {limit} of {n} blocks")
    if limit < pool.limit:
        blocks = pool.lend(limit)
        lead.block_res[limit : limit + blocks.size] = -1
    elif limit > pool.limit:
        old = pool.limit
        moves = pool.take_back(limit)
        if moves is None:
            return False
        shrink.flush(stores)
        _move(lead, *moves)
        back = (np.arange(pool.layers)[:, None] * n + np.arange(old, limit)).reshape(-1)
        lead.all_headers.index_fill_(0, to_device(torch.from_numpy(back), lead.device), 0)  # never opened
    return True


def _move(lead, ls, bs, js, src, dst) -> None:
    """Copy chunks ``src`` to ``dst`` (none is both) and enter the new ids in the page headers."""
    if not src.size:
        return
    L, pool, chunks = lead.layout, lead.pool, lead.chunks
    cells = torch.as_strided(
        chunks, (pool.before + chunks.shape[0], L.chunk_bytes), (L.chunk_bytes, 1),
        chunks.storage_offset() - pool.before * L.chunk_bytes,
    )
    row = ls * lead.num_blocks + bs
    plan = np.stack([src + pool.before, dst + pool.before, row, js + 1, dst]).astype(np.int64)
    a, b, row, col, new = to_device(torch.from_numpy(plan), lead.device)
    for x, y in zip(a.split(max(1, MOVE_BYTES // L.chunk_bytes)), b.split(max(1, MOVE_BYTES // L.chunk_bytes))):
        cells[y] = cells[x]
    lead.all_headers.view(torch.int32)[row, col] = new.int()
