"""Shrink stored blocks to a lower tier (INT8 -> INT4 or INT2, INT4 -> INT2), all layers in one launch.

The host side (``ChunkPool``) only does bookkeeping: it picks blocks, frees
their chunks and queues them. Once per step ``collect`` turns the queue into rows
and ``apply`` runs them, before anything else touches the cache in that step:
the freed chunks may already belong to blocks opened in it.

A shrunk block keeps a prefix of its own chunks, so source and destination
overlap. Two kernels keep that safe: the first requantizes into a scratch buffer
shaped like the kept part of a block, the second copies it back. All layers
live in one buffer, so each row carries the byte offset of its layer's pages
and one launch covers them all.

Numerics match ``echokv_vllm.quant`` exactly: dequantize, then quantize the
result as if it were new. (Every ``code * scale`` is exact in fp32, so fusing
the multiply and add changes nothing.) Uses Triton when possible, else PyTorch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from echokv_vllm._util import to_device
from echokv_vllm.kernels.decode import HAS_TRITON, _use_triton
from echokv_vllm.kernels.write import _FP16_TINY, _consts, _triton_shapes_ok
from echokv_vllm.quant import dequantize, dequantize_with, quantize, quantize_with, stats_along
from echokv_vllm.tiered_cache import ALIGN

if HAS_TRITON:
    import triton
    import triton.language as tl

    from echokv_vllm.kernels.common import load_codes, pool_base
    from echokv_vllm.kernels.write import _round_half_even, _row_base, _store_codes

SCRATCH_BYTES = 32 * 2**20  # outside vLLM's KV pool, so bounded; larger batches take several launches


@dataclass
class ShrinkBatch:
    """Blocks to shrink in stores that share one pool."""

    stores: list
    layer: np.ndarray  # [n] index into ``stores``
    rows: np.ndarray  # [n, 4] int64: byte offset of the layer's pages, block, tier now, new tier
    saves: list = field(default_factory=list)  # which of them to copy to the host first (spare.py)


def collect(stores) -> ShrinkBatch | None:
    """Take what the pool of ``stores`` (all its layers) has queued; None if nothing is."""
    ops = stores[0].pool.take_shrinks()
    if not len(ops):
        return None
    starts = np.array([st.pages.storage_offset() for st in stores], dtype=np.int64)
    pool, saves = stores[0].pool, []
    if pool.spare is not None:
        at = np.arange(len(ops)) if pool.reuse else np.flatnonzero(~pool.idle(ops[:, 1]))  # nobody will read those again
        saves = [(bits, at[i], pos) for bits, i, pos in pool.spare.plan_saves(*ops[at, :3].T)]
    return ShrinkBatch(stores, ops[:, 0], np.concatenate([starts[ops[:, 0]][:, None], ops[:, 1:]], 1), saves)


def apply(batch: ShrinkBatch, rows: torch.Tensor | None = None) -> None:
    """Run a batch. ``rows`` is ``batch.rows`` on the device, if the caller already uploaded it."""
    lead = batch.stores[0]
    if batch.saves:
        lead.pool.spare.save(lead, batch.layer, batch.rows[:, 1], batch.saves)
    if _use_triton(lead.device) and _triton_shapes_ok(lead):
        if rows is None:
            rows = to_device(torch.from_numpy(batch.rows), lead.device)
        _apply_triton(lead, rows)
    else:
        _apply_torch(batch)


def grow(stores) -> None:
    """Write back the blocks ``ChunkPool.grow`` raised, after the step's shrinks: they may own chunks those freed."""
    pool = stores[0].pool
    for ops, tables in pool.take_grown():
        pool.spare.restore(stores[0], ops, tables)


def flush(stores) -> None:
    """``collect`` and ``apply`` in one call (standalone stores; the backend uploads the rows itself)."""
    batch = collect(stores)
    if batch is not None:
        apply(batch)


def warm(store) -> None:
    """Compile the kernels and allocate the scratch buffer, so no request waits for either."""
    _apply_triton(store, torch.zeros(1, 4, dtype=torch.long, device=store.device))  # tier 0: does nothing


# -- PyTorch -----------------------------------------------------------------


def _apply_torch(batch: ShrinkBatch) -> None:
    for i, st in enumerate(batch.stores):
        rows = batch.rows[batch.layer == i]
        for old, new in np.unique(rows[:, 2:], axis=0).tolist():
            pick = (rows[:, 2] == old) & (rows[:, 3] == new)
            _shrink_torch(st, to_device(torch.from_numpy(rows[pick, 1]), st.device), old, new)


def _shrink_torch(st, vb: torch.Tensor, old: int, new: int) -> None:
    L = st.layout
    n, bs, g, h, d = vb.numel(), L.block_size, L.k_group, L.num_kv_heads, L.head_size
    blk = vb.repeat_interleave(bs)
    off = torch.arange(bs, device=st.device).repeat(n)
    k = dequantize_with(st._read_side(blk, off, old, side=0), st.k_scale[blk, off // g], st.k_min[blk, off // g])
    v = dequantize(st._read_side(blk, off, old, side=1), st.v_scale[blk, off], st.v_min[blk, off], L.v_group)
    kg = k.view(n, bs // g, g, h, d)
    k_scale, k_min = stats_along(kg, new, dim=2)
    k_codes = quantize_with(kg, k_scale.unsqueeze(2), k_min.unsqueeze(2), new).view(-1, h, d)
    v_codes, v_scale, v_min = quantize(v, new, L.v_group)
    st.k_scale[vb], st.k_min[vb] = k_scale, k_min
    st.v_scale[blk, off], st.v_min[blk, off] = v_scale, v_min
    st._write_side(blk, off, new, k_codes, side=0)  # the kept chunk ids do not change
    st._write_side(blk, off, new, v_codes, side=1)
    st.tag.index_fill_(0, vb, new)


# -- Triton ------------------------------------------------------------------
#
# Scratch entry of one block: the page's bytes [O_V, O_DATA) (V and K stats),
# then the codes of its first two chunks.

if HAS_TRITON:

    # The rows sit at any offset of the step's upload: specializing on their
    # alignment would compile again while serving.
    @triton.jit(do_not_specialize=["rows_ptr", "PA"])
    def _requantize_kernel(
        pages_ptr, PS, PA, rows_ptr, out_ptr, SB, tiny,
        H: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, KG: tl.constexpr, VG: tl.constexpr,
        O_V: tl.constexpr, O_KS: tl.constexpr, O_KM: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr,
    ):
        """One K group of one head: read it at the old tier, write it to scratch at the new one. ``PA``: where the
        pool starts in the allocation, in units of ALIGN."""
        i = tl.program_id(0)
        h = tl.program_id(1)
        grp = tl.program_id(2)
        G: tl.constexpr = D // VG
        old = tl.load(rows_ptr + i * 4 + 2).to(tl.int32)
        new = tl.load(rows_ptr + i * 4 + 3).to(tl.int32)
        if old == 0:  # warmup
            return
        start = tl.load(rows_ptr + i * 4)
        layer_ptr = pages_ptr + start
        PO = PA - start // 64
        blk = tl.load(rows_ptr + i * 4 + 1)
        page_ptr = layer_ptr + blk * PS
        entry_ptr = out_ptr + i.to(tl.int64) * SB
        levels = ((1 << new) - 1).to(tl.float32)
        off = grp * KG + tl.arange(0, KG)
        src = _row_base(layer_ptr, PS, PO, blk, off, old, h, D, BS, O_DATA, CB)
        tpc = (2 * BS) // new
        dst = (O_DATA - O_V) + (off // tpc) * CB + h * ((BS * D) // 4) + (off % tpc) * ((D * new) // 8)

        # K: per channel over the group.
        if old == 8:
            kc = load_codes(layer_ptr, src, D, 8)
        else:
            kc = load_codes(layer_ptr, src, D, 4)
        elem = (grp * H + h) * D + tl.arange(0, D)
        ks = tl.load((page_ptr + O_KS).to(tl.pointer_type(tl.float16)) + elem).to(tl.float32)
        km = tl.load((page_ptr + O_KM).to(tl.pointer_type(tl.float16)) + elem).to(tl.float32)
        k = kc.to(tl.float32) * ks[None, :] + km[None, :]
        kmn16 = tl.min(k, axis=0).to(tl.float16)
        kmn = kmn16.to(tl.float32)
        ksc16 = tl.maximum(tl.math.div_rn(tl.max(k, axis=0) - kmn, levels), tiny).to(tl.float16)
        kq = _round_half_even(tl.math.div_rn(k - kmn[None, :], ksc16.to(tl.float32)[None, :]))
        kq = tl.minimum(tl.maximum(kq, 0.0), levels).to(tl.int32)
        tl.store((entry_ptr + (O_KS - O_V)).to(tl.pointer_type(tl.float16)) + elem, ksc16)
        tl.store((entry_ptr + (O_KM - O_V)).to(tl.pointer_type(tl.float16)) + elem, kmn16)
        _store_codes(entry_ptr, dst, kq, new, KG, D)

        # V: per token, groups of VG channels.
        if old == 8:
            vc = load_codes(layer_ptr, src + CB // 2, D, 8)
        else:
            vc = load_codes(layer_ptr, src + CB // 2, D, 4)
        at = ((h * BS + off) * (2 * G))[:, None] + tl.arange(0, G)[None, :]
        vstats = (page_ptr + O_V).to(tl.pointer_type(tl.float16))
        vs = tl.load(vstats + at).to(tl.float32)
        vm = tl.load(vstats + at + G).to(tl.float32)
        v = tl.reshape(vc, [KG, G, VG]).to(tl.float32) * vs[:, :, None] + vm[:, :, None]
        vmn16 = tl.min(v, axis=2).to(tl.float16)
        vmn = vmn16.to(tl.float32)
        vsc16 = tl.maximum(tl.math.div_rn(tl.max(v, axis=2) - vmn, levels), tiny).to(tl.float16)
        vq = _round_half_even(tl.math.div_rn(v - vmn[:, :, None], vsc16.to(tl.float32)[:, :, None]))
        vq = tl.minimum(tl.maximum(vq, 0.0), levels).to(tl.int32)
        out_stats = entry_ptr.to(tl.pointer_type(tl.float16))
        tl.store(out_stats + at, vsc16)
        tl.store(out_stats + at + G, vmn16)
        _store_codes(entry_ptr, dst + CB // 2, tl.reshape(vq, [KG, D]), new, KG, D)

    @triton.jit(do_not_specialize=["rows_ptr", "PA"])
    def _copy_back_kernel(
        pages_ptr, PS, PA, rows_ptr, in_ptr, SB,
        WORDS: tl.constexpr, O_V: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr,
    ):
        """``WORDS`` 32-bit words of one scratch entry back into the block, then its new tier."""
        i = tl.program_id(0)
        rel = tl.program_id(1) * (WORDS * 4)
        old = tl.load(rows_ptr + i * 4 + 2)
        new = tl.load(rows_ptr + i * 4 + 3)
        second = rel >= (O_DATA - O_V) + CB  # the second chunk's codes: INT4 only
        if (old == 0) | (second & (new != 4)):
            return
        page = tl.load(rows_ptr + i * 4) + tl.load(rows_ptr + i * 4 + 1) * PS
        chunk = tl.load((pages_ptr + page + 4).to(tl.pointer_type(tl.int32)))
        extra = pool_base(PA, chunk, CB) + (rel - (O_DATA - O_V) - CB)
        w = tl.arange(0, WORDS)
        x = tl.load((in_ptr + i.to(tl.int64) * SB + rel).to(tl.pointer_type(tl.int32)) + w)
        tl.store((pages_ptr + tl.where(second, extra, page + O_V + rel)).to(tl.pointer_type(tl.int32)) + w, x)
        if rel == 0:
            tl.store(pages_ptr + page, new.to(tl.uint8))


def _apply_triton(lead, rows: torch.Tensor) -> None:
    L, o = lead.layout, lead.layout.offsets
    stats, cb = o["data"] - o["v_stats"], L.chunk_bytes
    entry = stats + 2 * cb
    scratch = getattr(lead.shared, "shrink_scratch", None)
    if scratch is None or scratch.shape[1] != entry:
        scratch = lead.shared.shrink_scratch = torch.empty(
            max(1, SCRATCH_BYTES // entry), entry, dtype=torch.uint8, device=lead.device
        )
    # The whole allocation: rows address every layer's pages from its start.
    pages = torch.as_strided(lead.pages, (lead.pages.untyped_storage().nbytes(),), (1,), 0)
    # Largest power of two that divides both the (stats + chunk 0) and the chunk 1 region.
    piece = min((stats + cb) & -(stats + cb), cb & -cb, 4096)
    c = _consts(lead)
    ps = lead.pages.stride(0)
    pa = lead.chunks.storage_offset() // ALIGN
    for part in rows.split(scratch.shape[0]):
        n = part.shape[0]
        _requantize_kernel[(n, L.num_kv_heads, L.k_groups_per_block)](
            pages, ps, pa, part, scratch, entry, _FP16_TINY, VG=L.v_group, O_V=o["v_stats"], **c,
        )
        _copy_back_kernel[(n, entry // piece)](
            pages, ps, pa, part, scratch, entry,
            WORDS=piece // 4, O_V=o["v_stats"], O_DATA=c["O_DATA"], CB=cb,
        )
