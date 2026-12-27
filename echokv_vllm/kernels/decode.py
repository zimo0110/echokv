"""Paged decode attention over a TieredKVCache (one query token per sequence).

``decode_attention`` is the entry point. It dispatches to the Triton kernel
when Triton is usable for the query's device (CUDA, or anything under
``TRITON_INTERPRET=1``) and to a batched PyTorch implementation otherwise.
The PyTorch path is also the oracle the kernel is tested against.

Kernel layout: one program per (sequence, KV head, split). It owns the KV
head's GQA group of query heads and walks its share of the sequence's
blocks with an online softmax (flash-decoding). A second kernel merges the
splits and writes each sequence's rows of the output directly. Each block's
tier is read from its page header at runtime; the kernel branches on it
once per block into code compiled for that tier, which reads each token's
packed codes as one vector and unpacks them in registers. The next block's
header and residual mapping are loaded while the current block is
processed. K for a block's open group is taken from the full-precision
residual buffer.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from echokv_vllm.kernels.common import FP16_ONES, HAS_TRITON, layout_consts
from echokv_vllm.tiered_cache import TieredKVCache

if HAS_TRITON:
    import triton
    import triton.language as tl

    from echokv_vllm.kernels.common import block_header, load_ones, tile_rows


def _use_triton(device: torch.device) -> bool:
    if not HAS_TRITON or os.environ.get("ECHOKV_DISABLE_TRITON") == "1":
        return False
    return device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1"


# Minimum blocks per split. Small, so even ~1K-token sequences spread over
# several programs; each split costs one fp32 partial row per query head.
BLOCKS_PER_SPLIT = 4

# Launch configs, one per kernel shape, chosen by kernels/tune.py on a GPU.
DEFAULT_LAUNCH = dict(num_warps=2)
LAUNCH: dict[tuple, dict] = {}


def launch_key(layout, num_heads: int, only_int4: bool) -> tuple:
    return (layout.num_kv_heads, num_heads, layout.head_size, layout.block_size, only_int4)


def decode_attention(
    store: TieredKVCache,
    query: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
    blocks_per_split: int = BLOCKS_PER_SPLIT,
    q_rows: torch.Tensor | None = None,
    bt_rows: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    max_len: int | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    """Attention of one query token per sequence over each sequence's cache.

    Sequence ``i`` uses query row ``q_rows[i]`` and block-table row
    ``bt_rows[i]`` (default: row ``i`` of each), with cache length
    ``seq_lens[i]`` (including the query token's own K/V), as in vLLM.
    Without ``out`` returns float32 ``[S, Hq, D]``; with ``out`` writes
    sequence ``i`` to ``out[q_rows[i]]`` (in ``out``'s dtype) and returns
    ``out``; sequences of length 0 (CUDA-graph padding) leave their row as is.

    The kernel cuts each sequence into at most ``num_splits`` splits of
    ``max(blocks_per_split, ceil(blocks / num_splits))`` blocks, a function
    of the sequence alone, so a sequence's result does not depend on which
    other sequences share the batch (batch-invariant). ``num_splits`` fixes
    the grid (as a CUDA graph needs); by default it is just enough for
    ``max_len`` (an upper bound on ``seq_lens`` known on the host, else the
    block table's width) at ``blocks_per_split``. The PyTorch path reduces
    each sequence on its own.
    """
    L = store.layout
    pow2 = not (query.shape[-1] & (query.shape[-1] - 1) or L.block_size & (L.block_size - 1))
    if _use_triton(query.device) and pow2:
        return _decode_triton(
            store, query, block_table, seq_lens, softmax_scale, blocks_per_split, q_rows, bt_rows, out, max_len,
            num_splits,
        )
    q = query if q_rows is None else query[q_rows]
    bt = block_table if bt_rows is None else block_table[bt_rows]
    live = seq_lens > 0
    if not bool(live.all()):  # CUDA-graph padding rows
        q, bt, seq_lens = q[live], bt[live], seq_lens[live]
        q_rows = (torch.arange(live.numel(), device=live.device) if q_rows is None else q_rows)[live]
    res = decode_attention_torch(store, q, bt, seq_lens, softmax_scale) if seq_lens.numel() else q.float()
    if out is None:
        return res
    out[torch.arange(res.shape[0], device=res.device) if q_rows is None else q_rows] = res.to(out.dtype)
    return out


def decode_attention_torch(
    store: TieredKVCache,
    query: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Reference: one gather for every sequence, then attention per sequence.

    The gather is batched; the reductions are per sequence (unpadded), so
    results do not depend on the rest of the batch.
    """
    s, hq, d = query.shape
    bs = store.layout.block_size
    h = store.layout.num_kv_heads
    lens = seq_lens.to(query.device).long()
    lens_l = lens.tolist()
    max_len = max(lens_l)
    pos = torch.arange(max_len, device=query.device)
    valid = pos.unsqueeze(0) < lens.unsqueeze(1)  # [S, maxL]
    blocks = block_table[:, : -(-max_len // bs)].long()
    blk = torch.gather(blocks, 1, (pos // bs).unsqueeze(0).expand(s, -1))
    off = (pos % bs).unsqueeze(0).expand(s, -1)
    kv, vv = store.gather(blk[valid], off[valid])
    rep = hq // h
    out = torch.empty(s, hq, d, device=query.device)
    start = 0
    for i, n in enumerate(lens_l):
        k = kv[start : start + n].repeat_interleave(rep, dim=1).transpose(0, 1)  # [Hq, n, D]
        v = vv[start : start + n].repeat_interleave(rep, dim=1).transpose(0, 1)
        out[i] = F.scaled_dot_product_attention(
            query[i].float().unsqueeze(1), k, v, scale=softmax_scale
        ).squeeze(1)
        start += n
    return out


if HAS_TRITON:

    @triton.jit
    def _scan_block(
        q, s_res, in_res, valid, m_i, l_i, acc, off_v,
        pages_ptr, PS, PO, blk, id0, id1, id2, h, ones,
        BITS: tl.constexpr, H: tl.constexpr, GP: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, KG: tl.constexpr,
        VG: tl.constexpr, O_V: tl.constexpr, O_KS: tl.constexpr, O_KM: tl.constexpr,
        O_DATA: tl.constexpr, CB: tl.constexpr,
    ):
        """One block, stored at ``BITS``, folded into the running softmax ``(m_i, l_i, acc, off_v)``."""
        G: tl.constexpr = D // VG  # V groups per token
        NG: tl.constexpr = BS // KG  # K groups per block
        KP: tl.constexpr = max(1, 16 // (GP * NG))
        KM: tl.constexpr = KP * GP * NG
        VP: tl.constexpr = max(1, 16 // (GP * G))
        VM: tl.constexpr = VP * GP * G
        WS: tl.constexpr = 16.0  # as in _decode_kernel
        offs_d = tl.arange(0, D)
        offs_t = tl.arange(0, BS)
        offs_n = tl.arange(0, NG)
        LEVELS: tl.constexpr = 1 << BITS
        stats = pages_ptr + blk * PS

        # Scores. K = min + scale * levels * (x - 1) with x = 1 + code / levels, and
        # one scale and min per channel for a whole K group, so
        #   q . K = (q * scale * LEVELS) . x + sum(q * min - q * scale * LEVELS),
        # which needs no per-element dequantization. Each K group has its own rows
        # of scaled queries; a token takes its score from its group's.
        kst = (offs_n[:, None] * H + h) * D + offs_d[None, :]
        k_scale = tl.load((stats + O_KS).to(tl.pointer_type(tl.float16)) + kst).to(tl.float32)
        k_min = tl.load((stats + O_KM).to(tl.pointer_type(tl.float16)) + kst).to(tl.float32)
        qs = (q[:, None, :] * (k_scale * LEVELS)[None, :, :]).to(tl.float16)  # [GP, NG, D]
        # Subtract the rounded operand, so the 1s cancel exactly.
        off_k = tl.sum(q[:, None, :] * k_min[None, :, :] - qs.to(tl.float32), axis=2)  # [GP, NG]
        qs = tl.where((tl.arange(0, KP) == 0)[:, None, None, None], qs[None, :, :, :], 0.0).to(tl.float16)
        qs = tl.reshape(qs, [KM, D])
        rows = tile_rows(PS, PO, blk, id0, id1, id2, h, 0, BS, BITS, D, BS, O_DATA, CB)
        s_pad = tl.dot(qs, tl.trans(load_ones(pages_ptr, rows, ones, D, BITS)))
        s = tl.sum(tl.reshape(s_pad, [KP, GP, NG, BS]), axis=0) + off_k[:, :, None]
        s = tl.sum(tl.where((offs_t[None, :] // KG == offs_n[:, None])[None, :, :], s, 0.0), axis=1)

        s = tl.where(in_res[None, :], s_res, s)
        s = tl.where(valid[None, :], s, float("-inf"))

        # Online softmax.
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

        # Values, the same way: V has one scale and min per token and group of
        # VG channels, so the scale moves into the weights.
        vst = (stats + O_V).to(tl.pointer_type(tl.float16)) + (h * BS + offs_t)[:, None] * (2 * G)
        v_stats = tl.load(vst + tl.arange(0, 2 * G)[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        v_stats = tl.reshape(v_stats, [BS, 2, G])
        v_scale = tl.sum(tl.where((tl.arange(0, 2) == 0)[None, :, None], v_stats, 0.0), axis=1)
        v_min = tl.sum(tl.where((tl.arange(0, 2) == 1)[None, :, None], v_stats, 0.0), axis=1)
        v_range = tl.minimum(v_scale * (LEVELS * WS), 65504.0)  # fp16's largest: never inf
        w = p[:, None, :] * tl.trans(v_range)[None, :, :]  # [GP, G, BS]
        w16 = w.to(tl.float16)
        off_v = off_v * alpha[:, None] + tl.sum(
            p[:, None, :] * tl.trans(v_min)[None, :, :] - w16.to(tl.float32) * (1.0 / WS), axis=2
        )
        w_pad = tl.where((tl.arange(0, VP) == 0)[:, None, None, None], w16[None, :, :, :], 0.0).to(tl.float16)
        w_pad = tl.reshape(w_pad, [VM, BS])
        a_pad = tl.reshape(tl.broadcast_to(alpha[None, :, None], [VP, GP, G]), [VM])
        acc = acc * a_pad[:, None]
        acc = tl.dot(w_pad, load_ones(pages_ptr, rows + CB // 2, ones, D, BITS), acc)
        return m_i, l_i, acc, off_v

    @triton.jit(do_not_specialize=["PO"])
    def _decode_kernel(
        q_ptr, q_s0, q_s1, q_rows_ptr,
        bt_ptr, bt_s0, bt_rows_ptr,
        lens_ptr,
        pages_ptr, PS, PO,
        res_ptr, res_s0, res_s1, res_s2,
        block_res_ptr, res_group_ptr,
        acc_ptr, ml_ptr,
        softmax_scale,
        ones,
        num_splits,
        blocks_per_split,
        H: tl.constexpr, GQA: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
        BS: tl.constexpr, KG: tl.constexpr, VG: tl.constexpr,
        O_V: tl.constexpr, O_KS: tl.constexpr, O_KM: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr,
        TIERS: tl.constexpr,
    ):
        """``TIERS=4``: every block is INT4 (a pinned tier), so only that code is compiled; 0: any tier."""
        G: tl.constexpr = D // VG  # V groups per token
        NG: tl.constexpr = BS // KG  # K groups per block
        # Rows of the two dot products, padded to the 16 that tensor cores need:
        # (query head, K group) pairs for K, (query head, V group) pairs for V.
        KP: tl.constexpr = max(1, 16 // (GP * NG))
        KM: tl.constexpr = KP * GP * NG
        VP: tl.constexpr = max(1, 16 // (GP * G))
        VM: tl.constexpr = VP * GP * G
        WS: tl.constexpr = 16.0  # keeps small softmax weights out of fp16's subnormals

        seq = tl.program_id(0)
        h = tl.program_id(1)
        split = tl.program_id(2)

        seq_len = tl.load(lens_ptr + seq).to(tl.int32)
        n_blocks = tl.cdiv(seq_len, BS)
        bps = tl.maximum(blocks_per_split, tl.cdiv(n_blocks, num_splits))
        b_start = split * bps
        if b_start >= n_blocks:  # no blocks here; the merge skips this split
            return
        b_end = tl.minimum(b_start + bps, n_blocks)
        q_row = tl.load(q_rows_ptr + seq).to(tl.int64)
        bt = bt_ptr + tl.load(bt_rows_ptr + seq).to(tl.int64) * bt_s0

        offs_d = tl.arange(0, D)
        offs_t = tl.arange(0, BS)
        offs_g = tl.arange(0, G)
        offs_n = tl.arange(0, NG)
        heads = tl.arange(0, GP)
        q = tl.load(
            q_ptr + q_row * q_s0 + (h * GQA + heads)[:, None] * q_s1 + offs_d[None, :],
            mask=(heads < GQA)[:, None],
            other=0.0,
        ).to(tl.float32) * softmax_scale
        m_i = tl.full([GP], float("-inf"), tl.float32)
        l_i = tl.zeros([GP], tl.float32)
        acc = tl.zeros([VM, D], tl.float32)  # sum of weight * scale * (1 + code / 2**bits)
        off_v = tl.zeros([GP, G], tl.float32)  # the rest of V: sum of weight * min, less the 1s

        # Only a sequence's last block can have an open K group: its keys are
        # unquantized, in the residual. Their scores are computed here, once, to
        # keep that tile out of the loop's registers.
        s_res = tl.zeros([GP, BS], tl.float32)
        rgrp = tl.full([], -1, tl.int64)
        if b_end == n_blocks:
            rslot = tl.load(block_res_ptr + tl.load(bt + n_blocks - 1).to(tl.int64))
            if rslot >= 0:
                rgrp = tl.load(res_group_ptr + rslot)
                k_res = tl.load(
                    res_ptr + rslot * res_s0 + (offs_t % KG)[:, None] * res_s1 + h * res_s2 + offs_d[None, :],
                    mask=(offs_t // KG == rgrp)[:, None], other=0.0,
                ).to(tl.float16)
                q_pad = tl.where((tl.arange(0, KP * NG) == 0)[:, None, None], q[None, :, :], 0.0)
                s_res = tl.dot(tl.reshape(q_pad, [KM, D]).to(tl.float16), tl.trans(k_res))
                s_res = tl.sum(tl.reshape(s_res, [KP * NG, GP, BS]), axis=0)

        blk = tl.load(bt + b_start).to(tl.int64)
        bits, id0, id1, id2 = block_header(pages_ptr, PS, blk)
        for bi in range(b_start, b_end):
            # The next block's header now (block 0 past the end), so these
            # dependent loads overlap this block's work instead of preceding it.
            blk_n = tl.load(bt + bi + 1, mask=bi + 1 < b_end, other=0).to(tl.int64)
            bits_n, id0_n, id1_n, id2_n = block_header(pages_ptr, PS, blk_n)
            valid = offs_t < seq_len - bi * BS
            in_res = (bi == n_blocks - 1) & (offs_t // KG == rgrp)
            if TIERS == 4 or bits == 4:
                m_i, l_i, acc, off_v = _scan_block(
                    q, s_res, in_res, valid, m_i, l_i, acc, off_v, pages_ptr, PS, PO, blk, id0, id1, id2, h, ones,
                    4, H, GP, D, BS, KG, VG, O_V, O_KS, O_KM, O_DATA, CB,
                )
            elif bits == 8:
                m_i, l_i, acc, off_v = _scan_block(
                    q, s_res, in_res, valid, m_i, l_i, acc, off_v, pages_ptr, PS, PO, blk, id0, id1, id2, h, ones,
                    8, H, GP, D, BS, KG, VG, O_V, O_KS, O_KM, O_DATA, CB,
                )
            else:
                m_i, l_i, acc, off_v = _scan_block(
                    q, s_res, in_res, valid, m_i, l_i, acc, off_v, pages_ptr, PS, PO, blk, id0, id1, id2, h, ones,
                    2, H, GP, D, BS, KG, VG, O_V, O_KS, O_KM, O_DATA, CB,
                )
            blk, bits, id0, id1, id2 = blk_n, bits_n, id0_n, id1_n, id2_n

        # Channel d belongs to V group d // VG: keep that row of each head.
        a5 = tl.reshape(acc, [VP * GP, G, G, VG])
        a5 = tl.where((offs_g[:, None] == offs_g[None, :])[None, :, :, None], a5, 0.0)
        out = tl.reshape(tl.sum(a5, axis=1), [VP, GP, G, VG])
        out = tl.sum(out, axis=0) * (1.0 / WS) + off_v[:, :, None]
        out_row = (seq * (H * GQA) + h * GQA + heads) * num_splits + split
        ok = heads < GQA
        tl.store(acc_ptr + out_row[:, None] * D + offs_d[None, :], tl.reshape(out, [GP, D]), mask=ok[:, None])
        tl.store(ml_ptr + out_row * 2, m_i, mask=ok)
        tl.store(ml_ptr + out_row * 2 + 1, l_i, mask=ok)

    @triton.jit
    def _merge_kernel(
        acc_ptr, ml_ptr, lens_ptr, out_rows_ptr, o_ptr, o_s0, o_s1,
        num_splits, blocks_per_split,
        HQ: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, SB: tl.constexpr,
    ):
        """out[out_rows[seq], head] = splits of (seq, head) merged in split order."""
        seq = tl.program_id(0)
        head = tl.program_id(1)
        seq_len = tl.load(lens_ptr + seq).to(tl.int32)
        if seq_len == 0:  # CUDA-graph padding: leave the row alone
            return
        # Only splits that hold blocks; their size and count depend on this
        # sequence alone, so the result is independent of the batch.
        n_blocks = tl.cdiv(seq_len, BS)
        used = tl.cdiv(n_blocks, tl.maximum(blocks_per_split, tl.cdiv(n_blocks, num_splits)))
        offs_d = tl.arange(0, D)
        base = (seq * HQ + head) * num_splits
        m_run = tl.max(tl.full([SB], float("-inf"), tl.float32), axis=0)
        l_run = tl.sum(tl.zeros([SB], tl.float32), axis=0)
        acc = tl.zeros([D], tl.float32)
        for c in range(0, used, SB):
            sp = c + tl.arange(0, SB)
            ok = sp < used
            m = tl.load(ml_ptr + (base + sp) * 2, mask=ok, other=float("-inf"))
            l = tl.load(ml_ptr + (base + sp) * 2 + 1, mask=ok, other=0.0)
            a = tl.load(acc_ptr + (base + sp)[:, None] * D + offs_d[None, :], mask=ok[:, None], other=0.0)
            m_new = tl.maximum(m_run, tl.max(m, axis=0))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            w = tl.exp(m - m_safe)  # empty splits: m = -inf -> 0
            scale = tl.exp(m_run - m_safe)
            l_run = l_run * scale + tl.sum(l * w, axis=0)
            acc = acc * scale + tl.sum(a * w[:, None], axis=0)
            m_run = m_new
        o_row = tl.load(out_rows_ptr + seq).to(tl.int64)
        res = acc / l_run
        tl.store(o_ptr + o_row * o_s0 + head * o_s1 + offs_d, res.to(o_ptr.dtype.element_ty))


def _decode_triton(store, query, block_table, seq_lens, softmax_scale, blocks_per_split,
                   q_rows=None, bt_rows=None, out=None, max_len=None, num_splits=None):
    L = store.layout
    hq, d = query.shape[1], query.shape[2]
    s = seq_lens.shape[0]
    h = L.num_kv_heads
    gqa = hq // h
    dev = query.device
    if q_rows is None:
        q_rows = torch.arange(s, device=dev)
    if bt_rows is None:
        bt_rows = torch.arange(s, device=dev)
    if out is None:
        out = torch.empty(query.shape[0], hq, d, device=dev, dtype=torch.float32)
    # Split sizes are a function of each sequence's own length (see
    # decode_attention); shorter sequences' extra splits exit at once and
    # are skipped by the merge.
    if num_splits is None:
        max_blocks = block_table.shape[1] if max_len is None else min(block_table.shape[1], -(-max_len // L.block_size))
        num_splits = max(1, -(-max_blocks // blocks_per_split))
    if query.stride(2) != 1:
        query = query.contiguous()
    lens = seq_lens if seq_lens.is_contiguous() else seq_lens.contiguous()
    acc = torch.empty(s, hq, num_splits, d, device=query.device, dtype=torch.float32)
    ml = torch.empty(s, hq, num_splits, 2, device=query.device, dtype=torch.float32)
    res = store.res_k
    launch = LAUNCH.get(launch_key(L, hq, store.only_int4), DEFAULT_LAUNCH)
    _decode_kernel[(s, h, num_splits)](
        query, query.stride(0), query.stride(1), q_rows,
        block_table, block_table.stride(0), bt_rows,
        lens,
        store.pages, store.pages.stride(0), store.pool_off,
        res, res.stride(0), res.stride(1), res.stride(2),
        store.block_res, store.res_group,
        acc, ml,
        softmax_scale,
        FP16_ONES,
        num_splits,
        blocks_per_split,
        GQA=gqa,
        GP=triton.next_power_of_2(gqa),
        TIERS=4 if store.only_int4 else 0,
        num_stages=1,
        **layout_consts(store),
        **launch,
    )
    _merge_kernel[(s, hq)](
        acc, ml, lens, q_rows, out, out.stride(0), out.stride(1),
        num_splits, blocks_per_split,
        HQ=hq, D=d, BS=L.block_size, SB=16,
    )
    return out
