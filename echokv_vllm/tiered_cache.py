"""Per-block mixed-precision paged KV store inside a vLLM page budget.

Quantization (chosen by measurement, see docs/ECHOKV_VLLM_PLUGIN.md):

* V is quantized per token, in groups of ``v_group`` along head_dim.
* K is quantized per channel, over consecutive groups of ``k_group``
  tokens (KIVI). A K group can only be quantized once all its tokens exist,
  so each block's open group lives in a full-precision *residual* buffer
  until it fills.

Both store an fp16 scale and an fp16 min per group (``code * scale + min``).

vLLM allocates one buffer for all layers and never looks inside it, so it is
carved up here (``carve``): first a fixed-size page per layer and block, then
one pool of chunks that all layers share. A page holds, for ``bs`` tokens:

    header     bs bytes. [0] block tier (0 = never opened, else 2/4/8),
               [1] bitmask of K groups sealed early, [4:16] int32 ids of up
               to 3 pool chunks.
    V stats    fp16 [H, bs, 2, D / v_group]: each token's scales, then its mins
    K stats    fp16 scale, fp16 min, each [bs / k_group, H, D]
    data       chunk 0: bs*H*D/2 bytes, a whole block's K+V codes at INT2.

Chunk ``j`` of a block holds tokens ``[j * tpc, (j + 1) * tpc)``,
``tpc = 2 * bs / bits``, laid out ``[K or V, head, token, code bytes]``. An
attention program reads one head, so its codes and V stats are contiguous.
Every tier has the same ``head_bytes`` per chunk, side and head.

An INT2 block needs only its own page; INT4 needs 1 pool chunk and INT8 needs
3. ``mem_bits`` is a hard budget, the average over all layers and blocks: any
value from 2 to 8, so 3 or 3.5 work. When the pool runs dry, stored blocks
shrink, or new ones open lower, wherever that costs the least (pool.py). A
block's tier is otherwise fixed when its first token (offset 0) is written.
When vLLM reassigns a block (offset 0 is written again), its old chunks and
residual slot are released first.

Residual slots are a fixed side buffer per layer (plus one spare row); the
slot map is shared by all layers. A request has at most one open K group,
so ``max_num_seqs`` slots plus slack are enough. Slots of finished requests
are reclaimed when their block is reused, or by LRU eviction under
pressure. Eviction *seals* the group: the tokens present are quantized now,
and any later tokens in that group reuse the sealed stats (clamped). That
is slightly lossy but never corrupts data.

Writes are split into a host-side ``WritePlan`` (see write_plan.py: which
blocks open, which groups complete, residual slot assignment), a host-side
``prepare`` for all layers (seals, chunk allocation; returns the page headers
to write) and a device-side ``apply`` per layer that only launches kernels
(kernels/write.py: Triton on CUDA, PyTorch elsewhere), so a CUDA graph can
capture it. ``write_layers`` does all three in one call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.profiler import record_function

from echokv_vllm.pool import NEXTRA, ChunkPool
from echokv_vllm.quant import (
    SUPPORTED_BITS,
    dequantize,
    dequantize_with,
    pack,
    quantize_with,
    stats_along,
    unpack,
)
from echokv_vllm.spare import SpareCopies
from echokv_vllm.write_plan import Eviction, SharedState, WriteMeta, WritePlan, stage_plan

ALIGN = 64  # bytes; pages and the pool start at multiples of it, and the kernels take the pool's offset in it


@dataclass(frozen=True)
class TieredLayout:
    num_kv_heads: int
    head_size: int
    block_size: int
    mem_bits: float  # average bits per value: the budget, not a tier
    k_group: int = 32
    v_group: int = 32

    def __post_init__(self) -> None:
        if not 2 <= self.mem_bits <= 8:
            raise ValueError(f"mem_bits must be from 2 to 8, got {self.mem_bits}")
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
        num_kv_heads: int, head_size: int, mem_bits: float, k_group: int = 32, v_group: int = 32
    ) -> int:
        """Bytes per token and layer vLLM must budget: header + stats + data at mem_bits."""
        h, d = num_kv_heads, head_size
        raw = 1 + 4 * h * (d // v_group) + 4 * h * d // k_group + math.ceil(mem_bits * h * d / 4)
        return -(-raw // 4) * 4  # whole number of fp32 elements

    @property
    def k_groups_per_block(self) -> int:
        return self.block_size // self.k_group

    @property
    def v_groups(self) -> int:
        return self.head_size // self.v_group

    @property
    def offsets(self) -> dict[str, int]:
        bs, h, d = self.block_size, self.num_kv_heads, self.head_size
        o = {"v_stats": bs}
        o["k_scale"] = o["v_stats"] + bs * h * 2 * self.v_groups * 2
        o["k_min"] = o["k_scale"] + self.k_groups_per_block * h * d * 2
        o["data"] = o["k_min"] + self.k_groups_per_block * h * d * 2
        o["end"] = o["data"] + self.chunk_bytes
        return o

    @property
    def chunk_bytes(self) -> int:
        return self.block_size * self.num_kv_heads * self.head_size // 2

    @property
    def page_bytes(self) -> int:
        """Size of a page: the part of a block that does not depend on its tier."""
        return -(-self.offsets["end"] // ALIGN) * ALIGN

    @property
    def head_bytes(self) -> int:
        """Bytes of one head's K (or V) codes in a chunk, the same at every tier."""
        return self.block_size * self.head_size // 4

    def tokens_per_chunk(self, bits: int) -> int:
        return 2 * self.block_size // bits


def carve(buf: torch.Tensor, layout: TieredLayout, layers: int, num_blocks: int) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Split ``buf`` (contiguous bytes) into pages ``[num_blocks, page_bytes]`` per layer and the pool's chunks."""
    if buf.dtype != torch.uint8 or buf.dim() != 1 or (buf.numel() > 1 and buf.stride(0) != 1):
        raise ValueError("the cache must be one contiguous run of bytes")
    if buf.storage_offset() % ALIGN:
        raise ValueError(f"the cache must start at a multiple of {ALIGN} bytes")
    page = layout.page_bytes
    fixed = layers * num_blocks * page
    if fixed > buf.numel():
        raise ValueError(f"{buf.numel()} bytes cannot hold {layers} x {num_blocks} pages of {page}")
    pages = buf[:fixed].view(layers, num_blocks, page)
    n = (buf.numel() - fixed) // layout.chunk_bytes
    return list(pages.unbind(0)), buf[fixed : fixed + n * layout.chunk_bytes].view(n, layout.chunk_bytes)


def make_stores(layout: TieredLayout, buf: torch.Tensor, num_blocks: int, residuals: list[torch.Tensor],
                shared: SharedState | None = None, only_int4: bool = False, scores: np.ndarray | None = None,
                priced: bool = False, reuse: bool = True, live=None, host_bytes: int = 0) -> list["TieredKVCache"]:
    """One store per layer (= per residual buffer) over ``buf``, sharing its chunk pool."""
    layers = len(residuals)
    pages, chunks = carve(buf, layout, layers, num_blocks)
    if only_int4 and chunks.shape[0] < layers * num_blocks:
        raise ValueError("only_int4 needs mem_bits >= 4")
    if shared is None:
        shared = SharedState(num_blocks, layout.block_size, layout.k_group, residuals[0].shape[0] - 1,
                             kref_window=layout.k_group, device=buf.device)
    pool = ChunkPool(shared, layers, chunks.shape[0], scores, priced, reuse, live)
    stores = [TieredKVCache(layout, p, chunks, r, pool, i, only_int4) for i, (p, r) in enumerate(zip(pages, residuals))]
    # Every layer's page headers, layer by layer: one write opens blocks in all of them.
    row = layout.page_bytes
    headers = torch.as_strided(pages[0], (layers * num_blocks, 16), (row, 1), pages[0].storage_offset())
    for st in stores:
        st.all_headers = headers
    pool.stores = stores
    pool.set_pages(layout.page_bytes, layout.chunk_bytes)
    if host_bytes:
        pool.spare = SpareCopies(layout, layers, num_blocks, host_bytes, buf.device)
    return stores


def new_stores(layout: TieredLayout, num_blocks: int, layers: int = 1, residual_slots: int = 256,
               residual_dtype: torch.dtype = torch.float32, device="cpu", **kw) -> list["TieredKVCache"]:
    """``make_stores`` over a new buffer of the size vLLM would allocate (tests, tuning, benchmarks)."""
    L = layout
    per_token = L.per_token_bytes(L.num_kv_heads, L.head_size, L.mem_bits, L.k_group, L.v_group)
    buf = torch.zeros(layers * num_blocks * L.block_size * per_token, dtype=torch.uint8, device=device)
    residuals = [
        torch.zeros(residual_slots + 1, L.k_group, L.num_kv_heads, L.head_size, dtype=residual_dtype, device=device)
        for _ in range(layers)
    ]
    return make_stores(layout, buf, num_blocks, residuals, **kw)


class TieredKVCache:
    """One layer's tiered store: its pages, and the chunks of the pool it shares with the other layers.

    Built by ``make_stores``. ``pool.shared`` is the ``SharedState`` of the layers' KV cache group
    (planner, residual map, per-block bookkeeping). ``only_int4`` promises that every block
    opens at INT4, which lets the decode kernel compile without the other tiers.
    """

    def __init__(self, layout: TieredLayout, pages: torch.Tensor, chunks: torch.Tensor, residual: torch.Tensor,
                 pool: ChunkPool, layer: int, only_int4: bool = False) -> None:
        L = layout
        n = pages.shape[0]
        h, d, bs = L.num_kv_heads, L.head_size, L.block_size
        o = L.offsets
        self.layout = L
        self.only_int4 = only_int4
        self.num_blocks = n
        self.device = pages.device
        self.pool, self.layer = pool, layer
        self.pages = pages
        self.header = pages[:, :16]
        self.tag = pages[:, 0]
        self.sealed = pages[:, 1]
        self.chunk_table = pages[:, 4:16].view(torch.int32)

        def f16(name, nxt, *shape):
            return pages[:, o[name] : o[nxt]].view(torch.float16).view(n, *shape)

        v_stats = f16("v_stats", "k_scale", h, bs, 2, L.v_groups)
        self.v_scale = v_stats[:, :, :, 0].transpose(1, 2)  # [n, bs, H, G] views
        self.v_min = v_stats[:, :, :, 1].transpose(1, 2)
        self.k_scale = f16("k_scale", "k_min", L.k_groups_per_block, h, d)
        self.k_min = f16("k_min", "data", L.k_groups_per_block, h, d)
        pages[:, :bs].zero_()
        # Bytes from this layer's pages to a block's own chunk are ``blk * page + offsets["data"]``, and to pool
        # chunk ``c`` they are ``pool_off * ALIGN + c * chunk_bytes``. (In units of ALIGN, so it fits 32 bits.)
        self.chunks = chunks
        gap = chunks.storage_offset() - pages.storage_offset()
        assert gap % ALIGN == 0
        self.pool_off = gap // ALIGN
        # The PyTorch path counts from the start of the buffer: a chunk may lie before this layer's pages (``ChunkPool.lend``).
        self._start = layer * n * L.page_bytes
        self._bytes = torch.as_strided(pages, (self._start + gap + chunks.numel(),), (1,), pages.storage_offset() - self._start)

        shared = pool.shared
        if residual.shape[1:] != (L.k_group, h, d) or residual.shape[0] < 2:
            raise ValueError(f"residual buffer shape {tuple(residual.shape)} does not match layout")
        # Slots 0..r-1; the last row is spare.
        if shared.num_blocks != n or shared.planner.num_slots > residual.shape[0] - 1:
            raise ValueError("shared state does not match this layer's cache")
        self.shared = shared
        self.res_k = residual
        self.res_group = shared.res_group
        self.block_res = shared.block_res
        self.planner = shared.planner
        self.sealed_groups = 0

    # -- this layer's part of the pool's bookkeeping -------------------------

    @property
    def tiers(self) -> np.ndarray:
        """Each block's tier as the host sees it (0: never opened)."""
        return self.pool.tag[self.layer]

    @property
    def tokens_written(self) -> dict[int, int]:
        return self.pool.tokens_written(self.layer)

    @property
    def blocks_opened(self) -> dict[int, int]:
        return {b: int(self.pool.opened[self.layer, b]) for b in SUPPORTED_BITS}

    @property
    def downgraded_blocks(self) -> int:
        return int(self.pool.downgraded[self.layer])

    @property
    def squeezed_blocks(self) -> int:
        return int(self.pool.squeezed[self.layer])

    @property
    def demoted_blocks(self) -> int:
        return int(self.pool.demoted[self.layer])

    @property
    def residual_free(self) -> int:
        return len(self.planner.free)

    def shrink_blocks(self, blocks, bits) -> None:
        """Lower full blocks of this layer to ``bits`` (4 or 2; one number, or one per block)."""
        if self.only_int4:
            raise ValueError("this cache is pinned to INT4 (ECHOKV_FIXED_BITS)")
        self.pool.shrink(self.layer, blocks, bits)

    def tiers_in_sync(self) -> bool:
        """Does every page on the device hold the tier the host believes (a check: waits for the GPU)?"""
        n = self.pool.limit  # the pages after it hold chunks
        return bool(np.array_equal(self.tag[:n].cpu().numpy(), self.pool.on_device[self.layer, :n]))

    def write_headers(self, rows: torch.Tensor, headers: torch.Tensor) -> None:
        """Apply ``header_rows`` (device index and int64 ``[rows, 2]`` tensors): in every layer, not just this one."""
        self.all_headers[rows] = headers.contiguous().view(torch.uint8)

    # -- addressing -------------------------------------------------------

    def _index(self, blk: torch.Tensor, off: torch.Tensor, bits: int, side: int):
        """Byte positions (in ``_bytes``) of each token's K (side=0) or V (side=1) codes: ``[n, H, bytes]``."""
        L = self.layout
        dev = self.device
        tpc = L.tokens_per_chunk(bits)
        j = off // tpc
        ids = self.chunk_table[blk, (j - 1).clamp_min(0)].long()
        chunk = torch.where(j > 0, self.pool_off * ALIGN + ids * L.chunk_bytes, blk * L.page_bytes + L.offsets["data"])
        nb = L.head_size * bits // 8  # code bytes per token and head
        head = side * L.chunk_bytes // 2 + torch.arange(L.num_kv_heads, device=dev) * L.head_bytes
        return (self._start + chunk + (off % tpc) * nb).view(-1, 1, 1) + head.view(1, -1, 1) + torch.arange(nb, device=dev)

    def _write_side(self, blk, off, bits: int, codes: torch.Tensor, side: int) -> None:
        """Pack and store ``codes [n, H, D]`` as the K (side=0) or V (side=1) of each token."""
        if blk.numel():
            self._bytes[self._index(blk, off, bits, side)] = pack(codes, bits)

    def _read_side(self, blk, off, bits: int, side: int) -> torch.Tensor:
        return unpack(self._bytes[self._index(blk, off, bits, side)], bits)

    # -- write ------------------------------------------------------------

    def _seal(self, ev: Eviction) -> None:
        """Quantize the ``fill`` tokens of an evicted residual slot against their own stats."""
        if ev.fill <= 0:
            return
        g = self.layout.k_group
        bits = int(self.pool.on_device[self.layer, ev.block]) or 2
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
        """``write_layers`` for a store on its own."""
        write_layers([self], [key], [value], slots, target_bits, [kref])

    # -- read -------------------------------------------------------------

    def gather(self, blk: torch.Tensor, off: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantized K and V (float32 ``[n, H, D]``) for tokens at (blk, off)."""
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


def prepare(stores: list[TieredKVCache], plan: WritePlan, want, live=None, load=None) -> tuple[np.ndarray, np.ndarray] | None:
    """Host side of a step's writes in every layer: seal evicted groups, open blocks.

    ``want`` is the tier to open at, per layer or one for all. Returns the blocks opened and their page
    headers ``[layers, n, 16]`` (see ``ChunkPool.open``, also for ``load``), or None.
    """
    pool = stores[0].pool
    if len(stores) != pool.layers:
        raise ValueError("all layers of a pool are written together")
    if stores[0].only_int4 and np.any(np.asarray(want) != 4):
        raise ValueError("this cache is pinned to INT4 (ECHOKV_FIXED_BITS)")
    for ev in plan.evictions:  # rare; before the slot is reused
        for st in stores:
            st._seal(ev)
    opens = plan.open_np
    if plan.touched_np.size:
        # A write into a block that was never opened (no offset-0 write seen, e.g. vLLM warmup
        # batches): open it rather than write with tier 0. The same blocks in every layer.
        fresh = plan.touched_np[pool.tag[0, plan.touched_np] == 0]
        if fresh.size:
            opens = np.union1d(opens, fresh)
    if load is not None:
        opens = np.union1d(opens, load[0])
    if not opens.size:
        return None
    return opens, pool.open(opens, want, protect=plan.touched_np, live=live, load=load)


def header_rows(stores: list[TieredKVCache], opened: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``prepare``'s result as rows of ``all_headers`` and their contents (int64 ``[rows, 2]``)."""
    blocks, headers = opened
    rows = (np.arange(len(stores))[:, None] * stores[0].num_blocks + blocks).reshape(-1)
    return rows, headers.reshape(-1).view(np.int64).reshape(-1, 2)


def write_layers(stores: list[TieredKVCache], keys, values, slots: torch.Tensor, want, krefs=None, load=None) -> None:
    """Quantize and store ``keys[i]``/``values[i]`` ``[n, H, D]`` of every layer at ``slots`` (-1 = skip).

    The standalone path (tests, tools): plan, prepare and apply in one call. ``load``: see ``ChunkPool.open``.
    """
    from echokv_vllm.kernels.shrink import flush, grow

    shared, loaded = stores[0].shared, None if load is None else load[0]
    plan = shared.planner.plan(slots.detach().cpu(), loaded)
    opened = prepare(stores, plan, want, load=load)
    shared.commit(plan, loaded)
    meta, extra = stage_plan(plan, stores[0].device, None if opened is None else header_rows(stores, opened))
    shared.apply_res_map(*extra[:4])
    flush(stores)
    if opened is not None:
        stores[0].write_headers(extra[4], extra[5])
    if load is not None:
        grow(stores)
    for st, k, v, r in zip(stores, keys, values, krefs or [None] * len(stores)):
        st.apply(meta, k, v, r)
