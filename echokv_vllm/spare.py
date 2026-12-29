"""Spare copies: what a block gives up goes to the CPU's memory, so that it can have it back.

Shrinking alone is one-way. That is wrong whenever the work changes: a cached document gives up precision while nobody reads
it, or gives up what its *first* question did not need, and then a second question comes; or the server gets room (requests
finished, ``control.set_bits``) and the running requests stay as damaged as before. With ``ECHOKV_HOST_GIB`` set, the data a shrink
is about to destroy (scaling data and codes, as stored) is first copied to the host, and ``ChunkPool.grow`` lets a block return
to it, bit for bit, when that is worth more than what other blocks have. Of an INT8 block the host gets what INT4 would have kept.

The host memory is a ring: every step's copies are written behind those of the last one, over the oldest. So a step needs one
transfer, a block that is reused leaves nothing to clean up, and what is lost first is what was given up longest ago. Positions
count bytes ever written. Nothing here waits for the GPU: copies out and back run in stream order, and the host never looks inside.

**Blocks vLLM drops.** When it needs a cached block for something else, that block's content moves to a *slot*: a name the
scheduler gives it (host_tier.py). To the bookkeeping, slots are more columns after the blocks. ``evict`` fills one, from the copies the
block already has and a transfer for the rest; a request that needs the content again gets it in new blocks (``ChunkPool.open``).

The bookkeeping depends on the batches alone, so tensor-parallel ranks stay alike.
"""

from __future__ import annotations

import numpy as np
import torch

from echokv_vllm._util import to_device
from echokv_vllm.quant import dequantize, dequantize_with, pack, quantize, quantize_with, stats_along, unpack

PIECE = 32 * 2**20  # bytes moved per transfer: they pass through a buffer outside vLLM's memory
# Copies are kept at most at this tier. INT8 copies take twice the room, and pushed older documents out of the ring (H100: 36% of
# the dropped tokens found again, INT4 88%). Second answers: no worse on Mistral-7B (replay), worse on a 0.5B model (RESULTS.md).
BEST = 4


class SpareCopies:
    def __init__(self, layout, layers: int, num_blocks: int, size: int, device=None) -> None:
        o = layout.offsets
        self.layout, self.n = layout, num_blocks
        self.stats = o["data"] - o["v_stats"]
        size = size // 64 * 64
        if size < 32 * self.entry(BEST):
            raise ValueError(f"spare copies need at least {32 * self.entry(BEST)} bytes, got {size}")
        self.size, self.head = size, 0
        self.piece = min(PIECE, size // 8)
        self.tier = np.zeros((layers, num_blocks), dtype=np.uint8)  # of each block's copy (0: none), then of each slot's
        self.at = np.zeros((layers, num_blocks), dtype=np.int64)
        self._base: int | None = None  # ``head`` at the start of the step, once ``evict`` has begun to write in it
        self.buf = None  # device None: bookkeeping only (simulations)
        if device is not None:
            self.buf = torch.empty(size, dtype=torch.uint8, pin_memory=torch.device(device).type == "cuda")
        self.saved = self.restored = self.skipped = 0  # blocks (of one layer), and bytes moved
        self.bytes_out = self.bytes_in = 0

    def entry(self, bits: int) -> int:
        """Bytes of a copy: the page's scaling data, then the codes chunk by chunk."""
        return self.stats + bits // 2 * self.layout.chunk_bytes

    def state(self) -> dict:
        now = self.available()
        slots = self._alive(self.tier[:, self.n :], self.at[:, self.n :]).all(0)
        return {"bytes": self.size, "written": self.bytes_out, "read": self.bytes_in, "saved": self.saved, "restored": self.restored,
                "skipped": self.skipped, "available": int((now > 0).sum()), "slots": int(slots.sum())}

    # -- bookkeeping -------------------------------------------------------

    def _alive(self, tier: np.ndarray, at: np.ndarray, part: float = 0.75) -> np.ndarray:
        """Which of these copies were among the newest ``part`` of the ring when the step began?"""
        return (tier > 0) & (at >= self._start() - part * self.size)

    def _start(self) -> int:
        return self.head if self._base is None else self._base

    def end_step(self) -> None:
        self._base = None

    def available(self) -> np.ndarray:
        """Tier ``[layers, blocks]`` each block could go back to now. This step's own copies may overwrite the oldest
        quarter of the ring first (``plan_saves``), so that does not count."""
        tier, at = self.tier[:, : self.n], self.at[:, : self.n]  # of the blocks only: there can be many more slots
        return np.where(self._alive(tier, at), tier, 0)

    def forget(self, blocks) -> None:
        self.tier[:, blocks] = 0

    def tiers_of(self, slots: np.ndarray) -> np.ndarray:
        """Tier ``[layers, slots]`` that each slot's content could be loaded at in the coming step (0: gone)."""
        cols = self.n + np.asarray(slots, dtype=np.int64)
        known = cols < self.tier.shape[1]
        cols = np.where(known, cols, 0)
        tier, at = self.tier[:, cols], self.at[:, cols]
        return np.where(known & self._alive(tier, at), tier, 0)

    def adopt(self, blocks: np.ndarray, slots: np.ndarray) -> None:
        """``blocks`` hold the content of ``slots`` from now on: they share its copies."""
        cols = self.n + np.asarray(slots, dtype=np.int64)
        self.tier[:, blocks], self.at[:, blocks] = self.tier[:, cols], self.at[:, cols]

    def evict(self, lead, blocks: np.ndarray, slots: np.ndarray, again: np.ndarray | None = None) -> None:
        """vLLM gives ``blocks`` away: keep what they hold in ``slots``, at the best precision there is. Call at the start of a step,
        before anything changes the blocks. Counts towards what the step's copies may use of the ring, until ``end_step``.
        ``again[i]``: slot i was for the same content before. A copy it still has stays unless there is a better one: this very step
        may be about to load it."""
        self._base = self._start()
        cols = self.n + np.asarray(slots, dtype=np.int64)
        if cols.max(initial=0) >= self.tier.shape[1]:
            more = 2 * int(cols.max()) - self.tier.shape[1]
            self.tier = np.pad(self.tier, ((0, 0), (0, more)))
            self.at = np.pad(self.at, ((0, 0), (0, more)))
        self.tier[:, cols if again is None else cols[~np.asarray(again, dtype=bool)]] = 0
        ok = lead.shared.full_blocks()[blocks]
        blocks, cols = np.asarray(blocks, dtype=np.int64)[ok], cols[ok]
        (tier, at), (tier0, at0) = ((self.tier[:, x], self.at[:, x]) for x in (blocks, cols))
        take = self._alive(tier, at) & (~self._alive(tier0, at0) | (tier > tier0) | ((tier == tier0) & (at > at0)))
        self.tier[:, cols], self.at[:, cols] = np.where(take, tier, tier0), np.where(take, at, at0)
        layers = self.tier.shape[0]
        ls, bs = np.repeat(np.arange(layers), blocks.size), np.tile(blocks, layers)
        self.save(lead, ls, bs, self.plan_saves(ls, np.tile(cols, layers), lead.pool.on_device[ls, bs], 0))

    def plan_saves(self, ls: np.ndarray, bs: np.ndarray, old: np.ndarray, new: np.ndarray | int) -> list[tuple[int, np.ndarray, int]]:
        """Decide which of the blocks about to go from tier ``old`` to ``new`` (0: away) are copied, and where to. Returns
        transfers ``(tier on the device, their indices, position)``; the copy's tier is that or ``BEST``. A slot is given as the
        column it has."""
        have, at = self.tier[ls, bs], self.at[ls, bs]
        fresh, there = self._alive(have, at, 0.5), self._alive(have, at)
        keep = np.minimum(old, BEST)
        need = (keep > new) & ~(((have == keep) & fresh) | ((have > keep) & there))
        # Beyond ``stop`` lie copies that ``grow`` or the scheduler may just have been promised.
        out, stop = [], self._start() + self.size // 4
        for bits in (8, 4, 2):  # INT2: evicted blocks only
            keep = min(bits, BEST)
            size = self.entry(keep)
            todo = np.flatnonzero(need & (old == bits))
            while todo.size:
                left = self.size - self.head % self.size
                if left < size:  # no copy may straddle the end
                    self.head += left
                    left = self.size
                count = min(todo.size, max(1, self.piece // size), left // size, (stop - self.head) // size)
                if count <= 0:
                    self.skipped += todo.size
                    break
                part, todo = todo[:count], todo[count:]
                n = count * size
                self.tier[ls[part], bs[part]] = keep
                self.at[ls[part], bs[part]] = self.head + np.arange(part.size) * size
                out.append((bits, part, self.head))
                self.head += n
                self.saved += part.size
                self.bytes_out += n
        return out

    # -- data ----------------------------------------------------------------

    def _views(self, lead):
        """All layers' pages from the scaling data to the end of their own chunk, and every chunk, as rows of int64."""
        L, o = self.layout, self.layout.offsets
        whole = lead._bytes  # from the first layer's pages to the last chunk
        rows = lead.pool.layers * self.n
        end = o["data"] + L.chunk_bytes
        words = whole.view(torch.int64)
        pages = torch.as_strided(words, (rows, (end - o["v_stats"]) // 8), (L.page_bytes // 8, 1), words.storage_offset() + o["v_stats"] // 8)
        before = lead.pool.before
        first = lead.chunks.storage_offset() - before * L.chunk_bytes
        chunks = torch.as_strided(words, (before + lead.chunks.shape[0], L.chunk_bytes // 8), (L.chunk_bytes // 8, 1), first // 8)
        return pages, chunks

    def save(self, lead, ls: np.ndarray, bs: np.ndarray, plan) -> None:
        """Copy the blocks out as they are on the device now, before anything of this step touches them."""
        if not plan:
            return
        pages, chunks = self._views(lead)
        rows = to_device(torch.from_numpy(np.concatenate([ls[i] * self.n + bs[i] for _, i, _ in plan]).astype(np.int64)), lead.device)
        table = lead.all_headers.view(torch.int32)  # its own chunk ids: the host's may already be the next ones
        for (bits, i, pos), r in zip(plan, rows.split([i.size for _, i, _ in plan])):
            ids = table[r, 1 : bits // 2].long() + lead.pool.before
            data = torch.cat([pages[r], chunks[ids.reshape(-1)].view(i.size, -1)], 1)
            if bits > BEST:
                data = torch.cat([requantize(self.layout, x, bits, BEST) for x in data.split(64)])
            at = pos % self.size
            self.buf[at : at + i.size * self.entry(min(bits, BEST))].view(torch.int64).view(i.size, -1).copy_(data, non_blocking=True)

    def restore(self, lead, ops: np.ndarray, tables: np.ndarray) -> None:
        """Write blocks back. ``ops [n, 5]``: layer, block, new tier, tier of the copy, its position; ``tables [n, 3]``: the
        block's chunk ids. Everything of the block is replaced, whatever it held."""
        pages, chunks = self._views(lead)
        L = self.layout
        order = np.lexsort((ops[:, 4], ops[:, 3], ops[:, 2]))
        ops, tables = ops[order], tables[order]
        for new, old in np.unique(ops[:, 2:4], axis=0).tolist():
            pick = np.flatnonzero((ops[:, 2] == new) & (ops[:, 3] == old))
            size = self.entry(old)
            step = max(1, self.piece // size)
            for i in range(0, pick.size, step):
                part = pick[i : i + step]
                at = ops[part, 4] % self.size
                data = torch.empty(part.size, size // 8, dtype=torch.int64, device=lead.device)
                cuts = np.r_[0, 1 + np.flatnonzero(np.diff(at) != size), part.size]  # copies that lie side by side travel together
                flat = data.view(-1)
                for a, b in zip(cuts[:-1].tolist(), cuts[1:].tolist()):
                    src = self.buf[int(at[a]) : int(at[a]) + (b - a) * size].view(torch.int64)
                    flat[a * size // 8 : b * size // 8].copy_(src, non_blocking=True)
                if new < old:
                    data = torch.cat([requantize(L, x, old, new) for x in data.split(64)])
                meta = np.concatenate([(ops[part, 0] * self.n + ops[part, 1])[:, None], tables[part]], 1).astype(np.int64)
                meta = to_device(torch.from_numpy(meta), lead.device)
                r, ids = meta[:, 0], meta[:, 1 : new // 2]
                pages[r] = data[:, : pages.shape[1]]
                chunks[(ids + lead.pool.before).reshape(-1)] = data[:, pages.shape[1] :].reshape(-1, chunks.shape[1])
                lead.all_headers.view(torch.int32)[r, 1:4] = meta[:, 1:4].int()
                lead.all_headers[r, 0] = new
                self.restored += part.size
                self.bytes_in += part.size * size


def requantize(L, data: torch.Tensor, old: int, new: int) -> torch.Tensor:
    """Copies ``[n, words]`` at tier ``old`` as they would be after shrinking to ``new`` (the same bytes as kernels/shrink.py)."""
    n, h, d, bs, kg = data.shape[0], L.num_kv_heads, L.head_size, L.block_size, L.k_group
    groups, raw = bs // kg, data.contiguous().view(torch.uint8).view(n, -1)
    v_bytes, k_bytes = bs * h * 2 * L.v_groups * 2, groups * h * d * 2
    half = lambda a, b: raw[:, a:b].contiguous().view(torch.float16)
    v_stats = half(0, v_bytes).view(n, h, bs, 2, L.v_groups)
    k_scale, k_min = (half(v_bytes + i * k_bytes, v_bytes + (i + 1) * k_bytes).view(n, groups, h, 1, d).transpose(1, 2) for i in (0, 1))

    def codes(bits, x):  # [n, chunk, side, head, token, bytes] <-> [side, n, head, token, bytes]
        return x.view(n, bits // 2, 2, h, 2 * bs // bits, d * bits // 8).permute(2, 0, 3, 1, 4, 5).reshape(2, n, h, bs, -1)

    kc, vc = unpack(codes(old, raw[:, v_bytes + 2 * k_bytes :]), old).unbind(0)
    k = dequantize_with(kc.view(n, h, groups, kg, d), k_scale, k_min)
    v = dequantize(vc, v_stats[:, :, :, 0], v_stats[:, :, :, 1], L.v_group)
    k_scale, k_min = stats_along(k, new, dim=3)
    kc = quantize_with(k, k_scale.unsqueeze(3), k_min.unsqueeze(3), new).view(n, h, bs, d)
    vc, v_scale, v_min = quantize(v, new, L.v_group)
    out = pack(torch.stack([kc, vc]), new).view(2, n, h, new // 2, 2 * bs // new, d * new // 8).permute(1, 3, 0, 2, 4, 5)
    parts = [torch.stack([v_scale, v_min], 3), k_scale.transpose(1, 2), k_min.transpose(1, 2), out]
    return torch.cat([p.contiguous().view(n, -1).contiguous().view(torch.uint8).view(n, -1) for p in parts], 1).view(torch.int64)
