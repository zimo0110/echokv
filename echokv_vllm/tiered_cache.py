"""Per-block mixed-precision paged KV store inside a vLLM page budget.

Quantization (chosen by measurement, see docs/ECHOKV_VLLM_PLUGIN.md):

* V is quantized per token, in groups of ``v_group`` along head_dim.
* K is quantized per channel, over consecutive groups of ``k_group``
  tokens (KIVI). A K group can only be quantized once all its tokens exist,
  so each block's open group lives in a full-precision *residual* buffer
  until it fills.

Both store an fp16 scale and an fp16 min per group (``code * scale + min``).

Each layer receives its slice of vLLM's paged KV buffer as raw bytes. Every
page (one vLLM block of ``bs`` tokens) is laid out as:

    header     bs bytes. [0] block tier (0 = never opened, else 2/4/8),
               [1] bitmask of K groups sealed early, [4:16] int32 ids of up
               to 3 extra pool chunks.
    V stats    fp16 [H, bs, 2, D / v_group]: each token's scales, then its mins
    K stats    fp16 scale, fp16 min, each [bs / k_group, H, D]
    data       k_c = mem_bits // 2 chunks of bs*H*D/2 bytes. One chunk holds
               a whole block's K+V codes at INT2.

Chunk ``j`` of a block holds tokens ``[j * tpc, (j + 1) * tpc)``,
``tpc = 2 * bs / bits``, laid out ``[K or V, head, token, code bytes]``. An
attention program reads one head, so its codes and V stats are contiguous.
Every tier has the same ``head_bytes`` per chunk, side and head.

A block's tier is fixed when its first token (offset 0) is written, using
the layer's tier at that moment. That is the forward-only rule: changing a
layer's tier never touches blocks already written. An INT2 block uses chunk
0 of its own page; INT4 needs 1 extra chunk and INT8 needs 3, popped from a
per-layer pool made of chunk slots 1..k_c-1 of every page. ``mem_bits`` is a
hard memory budget: when the pool runs dry, the oldest full INT8 blocks shrink
to INT4, and a new block opens at the best tier that fits (see ``open_blocks``). When vLLM reassigns a block (offset 0 is
written again), its old extra chunks and residual slot are released first.

Residual slots are a fixed side buffer per layer (plus one spare row); the
slot map is shared by all layers. A request has at most one open K group,
so ``max_num_seqs`` slots plus slack are enough. Slots of finished requests
are reclaimed when their block is reused, or by LRU eviction under
pressure. Eviction *seals* the group: the tokens present are quantized now,
and any later tokens in that group reuse the sealed stats (clamped). That
is slightly lossy but never corrupts data.

Writes are split into a host-side ``WritePlan`` (see write_plan.py: which
blocks open, which groups complete, residual slot assignment), a host-side
``prepare`` per layer (seals, chunk allocation; returns the page headers
to write) and a device-side ``apply`` that only launches kernels
(kernels/write.py: Triton on CUDA, PyTorch elsewhere), so a CUDA graph can
capture it. ``write`` does all three in one call.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.profiler import record_function

from echokv_vllm.quant import (
    SUPPORTED_BITS,
    dequantize,
    dequantize_with,
    pack,
    quantize_with,
    stats_along,
    unpack,
)
from echokv_vllm.write_plan import Eviction, SharedState, WriteMeta, WritePlan, stage_plan

# Extra pool chunks a block of each tier needs beyond its in-page chunk 0.
NEXTRA = {0: 0, 2: 0, 4: 1, 8: 3}  # 0: never opened


@dataclass(frozen=True)
class TieredLayout:
    num_kv_heads: int
    head_size: int
    block_size: int
    mem_bits: int
    k_group: int = 32
    v_group: int = 32

    def __post_init__(self) -> None:
        if self.mem_bits not in (2, 4, 6, 8):
            raise ValueError(f"mem_bits must be one of 2/4/6/8, got {self.mem_bits}")
        if self.block_size % 16 != 0:
            raise ValueError(f"block_size must be a multiple of 16, got {self.block_size}")
        if self.block_size % self.k_group != 0 or self.block_size // self.k_group > 8:
            raise ValueError(
                f"block_size {self.block_size} must be 1-8 multiples of k_group {self.k_group}"
            )
        if self.head_size % self.v_group != 0 or self.head_size % 4 != 0:
            raise ValueError(
                f"head_size {self.head_size} must be divisible by v_group {self.v_group} and by 4"
            )

    @staticmethod
    def per_token_bytes(
        num_kv_heads: int, head_size: int, mem_bits: int, k_group: int = 32, v_group: int = 32
    ) -> int:
        """Bytes per token vLLM must budget: header + stats + data at mem_bits."""
        h, d = num_kv_heads, head_size
        raw = 1 + 4 * h * (d // v_group) + 4 * h * d // k_group + (mem_bits // 2) * h * d // 2
        return -(-raw // 4) * 4  # whole number of fp32 elements

    @property
    def k_groups_per_block(self) -> int:
        return self.block_size // self.k_group

    @property
    def v_groups(self) -> int:
        return self.head_size // self.v_group

    @property
    def chunks_per_page(self) -> int:
        return self.mem_bits // 2

    @property
    def offsets(self) -> dict[str, int]:
        bs, h, d = self.block_size, self.num_kv_heads, self.head_size
        o = {"v_stats": bs}
        o["k_scale"] = o["v_stats"] + bs * h * 2 * self.v_groups * 2
        o["k_min"] = o["k_scale"] + self.k_groups_per_block * h * d * 2
        o["data"] = o["k_min"] + self.k_groups_per_block * h * d * 2
        o["end"] = o["data"] + self.chunks_per_page * self.chunk_bytes
        return o

    @property
    def chunk_bytes(self) -> int:
        return self.block_size * self.num_kv_heads * self.head_size // 2

    @property
    def page_bytes(self) -> int:
        return self.offsets["end"]

    @property
    def head_bytes(self) -> int:
        """Bytes of one head's K (or V) codes in a chunk, the same at every tier."""
        return self.block_size * self.head_size // 4

    def tokens_per_chunk(self, bits: int) -> int:
        return 2 * self.block_size // bits


class TieredKVCache:
    """One layer's tiered store over ``pages``: a uint8 ``[num_blocks, >=page_bytes]`` view.

    ``shared`` is the ``SharedState`` of the layer's KV cache group (planner,
    residual map, per-block bookkeeping); a standalone store makes its own.
    ``only_int4`` promises that every block opens at INT4, which lets the
    decode kernel compile without the other tiers.
    """

    def __init__(
        self,
        layout: TieredLayout,
        pages: torch.Tensor,
        residual_slots: int = 256,
        residual_dtype: torch.dtype = torch.float32,
        residual: torch.Tensor | None = None,
        shared: SharedState | None = None,
        only_int4: bool = False,
    ) -> None:
        if pages.dtype != torch.uint8 or pages.dim() != 2:
            raise ValueError("pages must be a 2-D uint8 tensor")
        if pages.shape[1] < layout.page_bytes:
            raise ValueError(f"page has {pages.shape[1]} bytes, layout needs {layout.page_bytes}")
        if pages.stride(1) != 1 or pages.stride(0) % 16 != 0:
            raise ValueError("pages must be byte-contiguous with a 16-byte aligned row stride")
        L = layout
        n = pages.shape[0]
        h, d, bs = L.num_kv_heads, L.head_size, L.block_size
        o = L.offsets
        dev = pages.device
        if only_int4 and L.chunks_per_page < 2:
            raise ValueError("only_int4 needs mem_bits >= 4")
        self.layout = L
        self.only_int4 = only_int4
        self.num_blocks = n
        self.device = dev
        self.pages = pages
        self.header = pages[:, :16]
        self.tag = pages[:, 0]
        self.sealed = pages[:, 1]
        self.table = pages[:, 4:16].view(torch.int32)

        def f16(name, nxt, *shape):
            return pages[:, o[name] : o[nxt]].view(torch.float16).view(n, *shape)

        v_stats = f16("v_stats", "k_scale", h, bs, 2, L.v_groups)
        self.v_scale = v_stats[:, :, :, 0].transpose(1, 2)  # [n, bs, H, G] views
        self.v_min = v_stats[:, :, :, 1].transpose(1, 2)
        self.k_scale = f16("k_scale", "k_min", L.k_groups_per_block, h, d)
        self.k_min = f16("k_min", "data", L.k_groups_per_block, h, d)
        self.data = pages[:, o["data"] : o["end"]].view(n, L.chunks_per_page, L.chunk_bytes)
        pages[:, :bs].zero_()

        # Chunk pool, managed on the host: every input to an allocation decision
        # (blocks opened, target tier, old tier, fill, recency) is host-known, so
        # the device only receives page-header updates and nothing syncs.
        k = L.chunks_per_page
        self._free: list[int] = (
            np.arange(n * k).reshape(n, k)[:, 1:].reshape(-1)[::-1].tolist()
        )
        self.pool_size = len(self._free)
        self._tag_h = np.zeros(n, dtype=np.uint8)
        self._table_h = np.zeros((n, 3), dtype=np.int64)
        self._pending: dict[int, tuple[int, int]] = {}  # block -> (tier on the device, new tier): queued shrinks

        if residual is None:
            residual = torch.zeros(residual_slots + 1, L.k_group, h, d, dtype=residual_dtype, device=dev)
        if residual.shape[1:] != (L.k_group, h, d) or residual.shape[0] < 2:
            raise ValueError(f"residual buffer shape {tuple(residual.shape)} does not match layout")
        r = residual.shape[0] - 1  # slots 0..r-1 (the last row is spare)
        if shared is None:
            shared = SharedState(n, bs, L.k_group, r, kref_window=L.k_group, device=dev)
        if shared.num_blocks != n or shared.planner.num_slots > r:
            raise ValueError("shared state does not match this layer's cache")
        self.shared = shared
        self.res_k = residual
        self.res_group = shared.res_group
        self.block_res = shared.block_res
        self.planner = shared.planner

        # Tokens written per tier, settled whenever a block's tier changes:
        # tokens since the last settlement are cum_h - _mark_h at the current tag.
        self._mark_h = np.zeros(n, dtype=np.int64)
        self._tok_tier = np.zeros(9, dtype=np.int64)
        self.reset_counters()
        # Policy hook, asked before the oldest-first rule when chunks run out:
        # (store, chunks missing, candidate blocks oldest first) -> (blocks, new tier of each).
        self.choose_shrinks = None

    # -- counters ----------------------------------------------------------

    def _settle(self, blocks: np.ndarray) -> None:
        cum = self.shared.cum_h[blocks]
        np.add.at(self._tok_tier, self._tag_h[blocks], cum - self._mark_h[blocks])
        self._mark_h[blocks] = cum

    @property
    def tokens_written(self) -> dict[int, int]:
        pending = np.bincount(self._tag_h, weights=self.shared.cum_h - self._mark_h, minlength=9)
        return {b: int(self._tok_tier[b] + pending[b]) for b in SUPPORTED_BITS}

    def reset_counters(self) -> None:
        self._tok_tier[:] = 0
        self._mark_h[:] = self.shared.cum_h
        self.blocks_opened = {b: 0 for b in SUPPORTED_BITS}
        self.downgraded_blocks = 0
        self.squeezed_blocks = 0  # INT8 -> INT4
        self.demoted_blocks = 0  # -> INT2
        self.sealed_groups = 0

    @property
    def pool_free(self) -> int:
        return len(self._free)

    @property
    def residual_free(self) -> int:
        return len(self.planner.free)

    # -- chunk pool (host-side decisions) ---------------------------------

    def open_blocks(self, blocks, target_bits: int, protect=None) -> tuple[np.ndarray, np.ndarray]:
        """(Re)open ``blocks`` (unique ids) at ``target_bits`` or the best tier that fits.

        Old extra chunks go back to the pool first. If it still cannot give
        every block ``target_bits``, the least recently written full blocks
        shrink: INT8 to INT4 first, and INT4 to INT2 only as far as the new
        blocks could not even open at INT4. Never ``protect`` blocks or blocks
        opened here. If ``choose_shrinks`` is set it picks first, and oldest-first
        only covers what its choice did not free. Whatever chunks are missing then come off the new blocks'
        own tiers: all get INT4 before any gets INT8.

        Decides on the host and returns ``(blocks, headers)``: the new 16-byte
        page header of each block (tier, no sealed groups, chunk ids), for
        ``write_headers``. The shrinks it queued must run first
        (``kernels.shrink``): the new blocks may own the freed chunks.
        """
        if target_bits not in SUPPORTED_BITS:
            raise ValueError(f"unsupported target bits {target_bits}")
        if self.only_int4 and target_bits != 4:
            raise ValueError("this cache is pinned to INT4 (ECHOKV_FIXED_BITS)")
        blocks = np.asarray(blocks.cpu() if torch.is_tensor(blocks) else blocks, dtype=np.int64)
        self._settle(blocks)
        for b in blocks.tolist():
            self._free.extend(self._table_h[b, : NEXTRA[int(self._tag_h[b])]].tolist())
            self._pending.pop(b, None)  # its old contents are dead
        self._tag_h[blocks] = 0
        n = blocks.size
        if NEXTRA[target_bits] * n > len(self._free):
            keep = blocks if protect is None else np.union1d(blocks, protect)
            if self.choose_shrinks is not None:
                self._shrink_chosen(NEXTRA[target_bits] * n - len(self._free), keep)
            self._shrink_lru(8, 4, NEXTRA[target_bits] * n - len(self._free), keep)
            self._shrink_lru(4, 2, NEXTRA[min(target_bits, 4)] * n - len(self._free), keep)
        free = len(self._free)
        n8 = min(n, max(0, free - n) // 2) if target_bits == 8 else 0  # 2 chunks more than INT4 each
        n4 = min(n - n8, free - 3 * n8) if target_bits >= 4 else 0
        tiers = np.full(n, 2, dtype=np.int64)
        start = 0
        for bits, take in ((8, n8), (4, n4)):
            ne = NEXTRA[bits]
            if take:
                sel = blocks[start : start + take]
                ids = self._free[len(self._free) - take * ne :][::-1]
                del self._free[len(self._free) - take * ne :]
                self._table_h[sel, :ne] = np.asarray(ids, dtype=np.int64).reshape(take, ne)
                tiers[start : start + take] = bits
                start += take
        for bits in SUPPORTED_BITS:
            self.blocks_opened[bits] += int((tiers == bits).sum())
        self.downgraded_blocks += int((tiers < target_bits).sum())
        self._tag_h[blocks] = tiers
        headers = np.zeros((n, 16), dtype=np.uint8)
        headers[:, 0] = tiers
        headers[:, 4:] = np.ascontiguousarray(self._table_h[blocks].astype(np.int32)).view(np.uint8)
        return blocks, headers

    def write_headers(self, blocks: torch.Tensor, headers: torch.Tensor) -> None:
        """Apply ``open_blocks`` headers (device ``[n]`` ids, ``[n, 16]`` uint8)."""
        self.header[blocks] = headers

    def shrink_blocks(self, blocks, bits) -> None:
        """Queue full blocks to be requantized to ``bits`` (4 or 2; one number, or one per block).

        That frees their chunks. For policies that choose blocks themselves. The host side takes effect
        now, the data moves with the next step's writes (or ``kernels.shrink.flush``).
        """
        if self.only_int4:
            raise ValueError("this cache is pinned to INT4 (ECHOKV_FIXED_BITS)")
        self._shrink_to(blocks, bits, self.shared.full_blocks_lru())

    def _shrink_to(self, blocks, bits, allowed: np.ndarray) -> None:
        """Check a policy's choice, all of it before any of it takes effect, and shrink."""
        blocks = np.asarray(blocks, dtype=np.int64).reshape(-1)
        bits = np.asarray(bits)
        bits = np.full(blocks.size, bits) if bits.ndim == 0 else bits.reshape(-1)
        if bits.size != blocks.size:
            raise ValueError(f"got {bits.size} tiers for {blocks.size} blocks")
        if not np.isin(bits, (2, 4)).all():
            raise ValueError(f"blocks shrink to 4 or 2 bits, got {sorted(set(bits.tolist()))}")
        if np.unique(blocks).size != blocks.size:
            raise ValueError("a block is listed twice")
        ok = np.isin(blocks, allowed)
        ok[ok] = self._tag_h[blocks[ok]] > bits[ok]
        if not ok.all():
            raise ValueError(f"only full, unprotected blocks above their new tier can shrink, not {sorted(blocks[~ok].tolist())}")
        for new in (4, 2):
            if (bits == new).any():
                self._shrink(blocks[bits == new], new)

    def _shrink_chosen(self, chunks: int, keep: np.ndarray) -> None:
        """Let the policy free ``chunks`` pool chunks from the blocks that may shrink now."""
        lru = self.shared.full_blocks_lru()
        cand = lru[(self._tag_h[lru] > 2) & ~np.isin(lru, keep)]
        if cand.size:
            self._shrink_to(*self.choose_shrinks(self, chunks, cand), cand)

    def _shrink_lru(self, old: int, new: int, chunks: int, keep: np.ndarray) -> None:
        """Free ``chunks`` pool chunks, or as many as there are, from the oldest full ``old``-bit blocks."""
        if chunks <= 0:
            return
        want = -(-chunks // (NEXTRA[old] - NEXTRA[new]))
        lru = self.shared.full_blocks_lru()
        cand = lru[np.flatnonzero(self._tag_h[lru] == old)[: want + keep.size]]
        cand = cand[~np.isin(cand, keep)][:want]
        if cand.size:
            self._shrink(cand, new)

    def _shrink(self, blocks: np.ndarray, new: int) -> None:
        """Host side of shrinking: free the chunks a ``new``-bit block does not keep, queue the rest."""
        self._settle(blocks)
        for b in blocks.tolist():
            old = int(self._tag_h[b])
            self._free.extend(self._table_h[b, NEXTRA[new] : NEXTRA[old]].tolist())
            # Shrunk twice before the queue ran: the device still holds the first tier.
            self._pending[b] = (self._pending[b][0] if b in self._pending else old, new)
        self._tag_h[blocks] = new
        if new == 2:
            self.demoted_blocks += blocks.size
        else:
            self.squeezed_blocks += blocks.size

    def take_shrinks(self) -> np.ndarray:
        """The queued shrinks ``[n, 3]``: block, tier on the device, new tier. Empties the queue."""
        if not self._pending:
            return np.zeros((0, 3), dtype=np.int64)
        ops = np.array([(b, old, new) for b, (old, new) in self._pending.items()], dtype=np.int64)
        self._pending.clear()
        return ops

    def tiers_in_sync(self) -> bool:
        """Does every page on the device hold the tier the host believes (a check: waits for the GPU)?"""
        want = self._tag_h.copy()
        for b, (old, _) in self._pending.items():
            want[b] = old
        return bool(np.array_equal(self.tag.cpu().numpy(), want))

    # -- addressing -------------------------------------------------------

    def _index(self, blk: torch.Tensor, off: torch.Tensor, bits: int, side: int):
        """Index into ``data`` of each token's K (side=0) or V (side=1) codes: ``[n, H, bytes]``."""
        L = self.layout
        dev = self.device
        tpc = L.tokens_per_chunk(bits)
        j = off // tpc
        ids = self.table[blk, (j - 1).clamp_min(0)].long()
        ext = j > 0
        page = torch.where(ext, ids // L.chunks_per_page, blk)
        slot = torch.where(ext, ids % L.chunks_per_page, torch.zeros_like(blk))
        nb = L.head_size * bits // 8  # code bytes per token and head
        head = side * L.chunk_bytes // 2 + torch.arange(L.num_kv_heads, device=dev) * L.head_bytes
        cols = ((off % tpc) * nb).view(-1, 1, 1) + head.view(1, -1, 1) + torch.arange(nb, device=dev)
        return page.view(-1, 1, 1), slot.view(-1, 1, 1), cols

    def _write_side(self, blk, off, bits: int, codes: torch.Tensor, side: int) -> None:
        """Pack and store ``codes [n, H, D]`` as the K (side=0) or V (side=1) of each token."""
        if blk.numel():
            self.data[self._index(blk, off, bits, side)] = pack(codes, bits)

    def _read_side(self, blk, off, bits: int, side: int) -> torch.Tensor:
        return unpack(self.data[self._index(blk, off, bits, side)], bits)

    # -- write ------------------------------------------------------------

    def _seal(self, ev: Eviction) -> None:
        """Quantize the ``fill`` tokens of an evicted residual slot against their own stats."""
        if ev.fill <= 0:
            return
        g = self.layout.k_group
        bits = int(self._tag_h[ev.block]) or 2
        ks = self.res_k[ev.slot, : ev.fill].float()
        scale, mn = stats_along(ks, bits, dim=0)
        self.k_scale[ev.block, ev.group] = scale
        self.k_min[ev.block, ev.group] = mn
        blk = torch.full((ev.fill,), ev.block, device=self.device)
        off = ev.group * g + torch.arange(ev.fill, device=self.device)
        self._write_side(blk, off, bits, quantize_with(ks, scale, mn, bits), side=0)
        mask = self.planner.sealed.get(ev.block, 1 << ev.group)
        self.sealed.index_fill_(0, blk[:1], mask)
        self.sealed_groups += 1

    def prepare(self, plan: WritePlan, target_bits: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Host side of a step's writes: seal evicted groups, open blocks.

        Runs once per step for every layer before any of the step's kernels.
        Returns the page headers of opened blocks (see ``open_blocks``), or None.
        """
        for ev in plan.evictions:  # rare; before the slot is reused below
            self._seal(ev)
        opens = plan.open_np
        if plan.touched_np.size:
            # A write into a block that was never opened (no offset-0 write seen,
            # e.g. vLLM warmup batches): open it rather than write with tier 0.
            fresh = plan.touched_np[self._tag_h[plan.touched_np] == 0]
            if fresh.size:
                opens = np.union1d(opens, fresh)
        if not opens.size:
            return None
        return self.open_blocks(opens, target_bits, protect=plan.touched_np)

    def apply(self, meta: WriteMeta, key: torch.Tensor, value: torch.Tensor,
              kref: torch.Tensor | None = None, capturing: bool = False) -> None:
        """Device side: quantize and store ``key``/``value`` ``[*, H, D]`` as ``meta`` says.

        ``kref`` is the layer's K_ref ring. ``capturing`` launches every kernel
        at its full grid (masked by the counts in ``meta``), as a CUDA graph
        must replay any batch of the captured size.
        """
        from echokv_vllm.kernels.write import finalize_k, write_tokens

        # Finalize before the token writes: the planner may hand a slot freed
        # by a completing group to a new group in the same step.
        if capturing or meta.n_fin:
            with record_function("echokv.write.k_finalize"):
                finalize_k(self, key, meta, full_grid=capturing)
        if meta.n_rows:
            with record_function("echokv.write.tokens"):
                write_tokens(self, key, value, meta, kref)

    def write(self, key: torch.Tensor, value: torch.Tensor, slots: torch.Tensor, target_bits: int,
              kref: torch.Tensor | None = None) -> None:
        """Quantize and store ``key``/``value`` ``[n, H, D]`` at ``slots`` (-1 = skip).

        The standalone path (tests, tools): plan, prepare and apply in one call.
        """
        from echokv_vllm.kernels.shrink import flush

        plan = self.planner.plan(slots.detach().cpu())
        opened = self.prepare(plan, target_bits)
        self.shared.commit(plan)
        meta, extra = stage_plan(plan, self.device, opened)
        self.shared.apply_res_map(*extra[:4])
        flush([self])
        if opened is not None:
            self.write_headers(extra[4], extra[5])
        self.apply(meta, key, value, kref)

    # -- read -------------------------------------------------------------

    def gather(self, blk: torch.Tensor, off: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantized K and V (float32 ``[n, H, D]``) for tokens at (blk, off)."""
        from echokv_vllm.quant import dequantize

        L = self.layout
        n = blk.numel()
        h, d, g = L.num_kv_heads, L.head_size, L.k_group
        k_out = torch.zeros(n, h, d, device=self.device)
        v_out = torch.zeros(n, h, d, device=self.device)
        tags = self.tag[blk]
        grp = off // g
        slot = self.block_res[blk]
        in_res = (slot >= 0) & (self.res_group[slot.clamp_min(0)] == grp)
        for bits in SUPPORTED_BITS:
            m = tags == bits
            if not bool(m.any()):
                continue
            bm, om = blk[m], off[m]
            vc = self._read_side(bm, om, bits, side=1)
            v_out[m] = dequantize(vc, self.v_scale[bm, om], self.v_min[bm, om], L.v_group)
            mk = m & ~in_res
            if bool(mk.any()):
                bk, ok = blk[mk], off[mk]
                kc = self._read_side(bk, ok, bits, side=0)
                k_out[mk] = dequantize_with(kc, self.k_scale[bk, ok // g], self.k_min[bk, ok // g])
        if bool(in_res.any()):
            k_out[in_res] = self.res_k[slot[in_res], off[in_res] % g].float()
        return k_out, v_out

    def tier_histogram(self) -> dict[int, int]:
        """Blocks currently tagged at each tier (includes blocks vLLM has freed)."""
        return {b: int((self.tag == b).sum()) for b in SUPPORTED_BITS}
