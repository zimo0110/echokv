"""Prefill (chunked-prefill) attention over a TieredKVCache.

A prefill chunk's queries attend to the request's whole context: earlier
chunks from the cache, and the chunk's own tokens as the exact keys and values
just computed (``key``/``value``). Reading those back from the cache would build
the hidden states of a prompt on quantized neighbours, at the tier that suits a
reader at the *end* of the prompt: at 3 bits on average, INT2 for most of them. Two paths:

* dense (Triton): one kernel dequantizes every prefill context into a packed
  buffer, then a single varlen flash-attention call covers all prefill
  requests. Dequantization is linear in context length.
* PyTorch (CPU / fallback): gather, dequantize, SDPA per request.

A chunk of a few tokens does not need this: the backend hands its tokens to
the decode kernel, one entry per token (see ``TAIL_CHUNK`` in host_slots.py).
A prefill kernel that reads the quantized pages directly was tried and
dropped: every query tile dequantizes the whole context again.
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from echokv_vllm._util import to_device
from echokv_vllm.kernels.common import HAS_TRITON, layout_consts
from echokv_vllm.kernels.decode import _use_triton
from echokv_vllm.tiered_cache import TieredKVCache

if HAS_TRITON:
    import triton
    import triton.language as tl

    from echokv_vllm.kernels.common import block_header, load_codes, tile_rows


# Context tokens dequantized at once (256 MB of K and V at 8B). Requests that
# share a long cached prefix each need their own dense copy, so a step's total
# has no other bound.
MAX_DENSE_TOKENS = 65536


class DensePrefill:
    """Inputs of one dequantize + attention pass, built once per step for all layers.

    ``prefill`` holds (q_start, q_end, ctx, _) per request and ``req_of`` its
    block-table row. Contexts are packed back to back in that order. ``exact``: the
    chunks' own tokens will come from ``key``/``value``, so only what precedes them is dequantized.
    """

    def __init__(self, prefill: list[tuple[int, int, int, int]], req_of: list[int], block_size: int, device,
                 exact: bool = False) -> None:
        nqs = [qe - qs for qs, qe, _, _ in prefill]
        ctxs = [ctx for _, _, ctx, _ in prefill]
        cu_q = np.array([0, *itertools.accumulate(nqs)], dtype=np.int32)
        cu_k = np.array([0, *itertools.accumulate(ctxs)], dtype=np.int32)
        # Dequantization work: (request, block index, dense row of the block's start, context length).
        read = np.array(ctxs) - np.array(nqs) if exact else np.array(ctxs)
        nb = -(-read // block_size)
        bi = np.concatenate([np.arange(x) for x in nb])
        work = np.stack(
            [np.repeat(req_of, nb), bi, np.repeat(cu_k[:-1], nb) + bi * block_size, np.repeat(read, nb)], 1
        ).astype(np.int32)
        flat = to_device(torch.from_numpy(np.concatenate([work.reshape(-1), cu_q, cu_k])), device)
        w, n = work.size, len(prefill) + 1
        self.work = flat[:w].view(-1, 4)
        self.cu_q, self.cu_k = flat[w : w + n], flat[w + n :]
        self.total_ctx = int(cu_k[-1])
        self.max_q, self.max_k = max(nqs), max(ctxs)
        # vLLM puts a step's prefills next to each other, so their query rows are
        # normally one slice; anything else is gathered.
        self.span = (prefill[0][0], prefill[-1][1])
        self.rows = None
        if any(a[1] != b[0] for a, b in itertools.pairwise(prefill)):
            rows = np.concatenate([np.arange(qs, qe) for qs, qe, _, _ in prefill])
            self.rows = to_device(torch.from_numpy(rows), device)
        self.exact = exact
        self.own = None  # dense rows of the chunks' own tokens; None: they are all there is
        if exact and read.any():
            own = np.concatenate([np.arange(e - n, e) for e, n in zip(cu_k[1:].tolist(), nqs)])
            self.own = to_device(torch.from_numpy(own), device)


def dense_passes(prefill, req_of, block_size: int, device, exact: bool = False) -> list[DensePrefill]:
    """A step's prefills, in passes of at most ``MAX_DENSE_TOKENS`` context tokens (or one request)."""
    passes, start, total = [], 0, 0
    for i, (_, _, ctx, _) in enumerate(prefill):
        if i > start and total + ctx > MAX_DENSE_TOKENS:
            passes.append((start, i))
            start, total = i, 0
        total += ctx
    passes.append((start, len(prefill)))
    return [DensePrefill(prefill[a:b], req_of[a:b], block_size, device, exact) for a, b in passes]


def dequant_dense(store, dense: DensePrefill, block_table, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense ``[total_ctx, H, D]`` K and V of the contexts in ``dense``."""
    L = store.layout
    h, d = L.num_kv_heads, L.head_size
    k = torch.empty(dense.total_ctx, h, d, device=store.device, dtype=dtype)
    v = torch.empty_like(k)
    res = store.res_k
    _dequant_kernel[(dense.work.shape[0], h)](
        k, v,
        dense.work,
        block_table, block_table.stride(0),
        store.pages, store.pages.stride(0), store.pool_off,
        res, res.stride(0), res.stride(1), res.stride(2),
        store.block_res, store.res_group,
        num_warps=4,
        **layout_consts(store),
    )
    return k, v


def _flash_varlen():
    """vLLM's flash-attention varlen entry point and version, or None."""
    try:
        from vllm.v1.attention.backends.fa_utils import (
            flash_attn_varlen_func,
            get_flash_attn_version,
            is_flash_attn_varlen_func_available,
        )
    except ImportError:
        return None
    if not is_flash_attn_varlen_func_available():
        return None
    return flash_attn_varlen_func, get_flash_attn_version


def prefill_attention_dense(store, query, output, block_table, softmax_scale, dense: DensePrefill,
                            key=None, value=None) -> None:
    """Dequantize all prefill contexts once, then one varlen flash-attention call (SDPA without it)."""
    a, b = dense.span
    pick = lambda x: x[a:b] if dense.rows is None else x[dense.rows]  # noqa: E731
    q = pick(query)
    if dense.exact and dense.own is None:
        k, v = pick(key), pick(value)
    else:
        k, v = dequant_dense(store, dense, block_table, query.dtype)
        if dense.exact:
            k.index_copy_(0, dense.own, pick(key).to(k.dtype))
            v.index_copy_(0, dense.own, pick(value).to(v.dtype))
    fa = _flash_varlen()
    if fa is not None and query.dtype in (torch.float16, torch.bfloat16):
        fn, version = fa
        kw = {}
        ver = version(head_size=query.shape[-1])
        if ver is not None:
            kw["fa_version"] = ver
        out = fn(
            q=q, k=k, v=v, cu_seqlens_q=dense.cu_q, cu_seqlens_k=dense.cu_k, max_seqlen_q=dense.max_q,
            max_seqlen_k=dense.max_k, softmax_scale=softmax_scale, causal=True, **kw,
        )
    else:
        out = torch.empty_like(q)
        cq, ck = dense.cu_q.tolist(), dense.cu_k.tolist()
        for i in range(len(cq) - 1):
            nq, ctx = cq[i + 1] - cq[i], ck[i + 1] - ck[i]
            o = F.scaled_dot_product_attention(
                q[cq[i] : cq[i + 1]].transpose(0, 1).unsqueeze(0),
                k[ck[i] : ck[i + 1]].transpose(0, 1).unsqueeze(0),
                v[ck[i] : ck[i + 1]].transpose(0, 1).unsqueeze(0),
                attn_mask=causal_lower_right(nq, ctx), scale=softmax_scale, enable_gqa=True,
            )
            out[cq[i] : cq[i + 1]] = o.squeeze(0).transpose(0, 1)
    out = out.view(out.shape[0], *output.shape[1:])
    if dense.rows is None:
        output[a:b] = out
    else:
        output[dense.rows] = out.to(output.dtype)


def prefill_attention(
    store: TieredKVCache,
    query: torch.Tensor,
    output: torch.Tensor,
    prefill: list[tuple[int, int, int, int]],
    req_of: list[int],
    block_table: torch.Tensor,
    softmax_scale: float,
    gather: tuple[torch.Tensor, torch.Tensor] | None = None,
    dense: list[DensePrefill] | None = None,
    key: torch.Tensor | None = None,
    value: torch.Tensor | None = None,
) -> None:
    """Write attention for every prefill chunk into ``output [T, Hq, D]``.

    ``key``/``value`` ``[T, H, D]``: this step's exact keys and values, used for the chunks' own
    tokens (``dense`` must be built with ``exact``). Without them everything is read from the cache.

    ``gather`` is the (blk, off) index over all prefill contexts, used only
    by the PyTorch path.
    """
    if not prefill:
        return
    if dense is not None and _use_triton(query.device):
        for one in dense:
            prefill_attention_dense(store, query, output, block_table, softmax_scale, one, key, value)
        return
    prefill_attention_torch(store, query, output, prefill, block_table, softmax_scale, gather, req_of, key, value)


def prefill_attention_torch(store, query, output, prefill, block_table, softmax_scale, gather=None, req_of=None,
                            key=None, value=None):
    """Reference: gather each context, dequantize, SDPA with a bottom-right causal mask."""
    bs = store.layout.block_size
    if gather is None:
        # Build the index here; contexts are then laid out back to back.
        blks, offs, starts, g = [], [], [], 0
        for (_, _, ctx, _), r in zip(prefill, req_of):
            pos = torch.arange(ctx, device=query.device)
            blks.append(block_table[r, pos // bs].long())
            offs.append(pos % bs)
            starts.append(g)
            g += ctx
        gather = (torch.cat(blks), torch.cat(offs))
        prefill = [(qs, qe, ctx, s) for (qs, qe, ctx, _), s in zip(prefill, starts)]
    k_all, v_all = store.gather(*gather)
    k_all, v_all = k_all.to(query.dtype), v_all.to(query.dtype)
    for qs, qe, ctx, g in prefill:
        nq = qe - qs
        if key is not None:
            k_all[g + ctx - nq : g + ctx] = key[qs:qe].to(k_all.dtype)
            v_all[g + ctx - nq : g + ctx] = value[qs:qe].to(v_all.dtype)
        out = F.scaled_dot_product_attention(
            query[qs:qe].transpose(0, 1).unsqueeze(0),
            k_all[g : g + ctx].transpose(0, 1).unsqueeze(0),
            v_all[g : g + ctx].transpose(0, 1).unsqueeze(0),
            attn_mask=causal_lower_right(nq, ctx),
            scale=softmax_scale,
            enable_gqa=True,
        )
        output[qs:qe] = out.squeeze(0).transpose(0, 1).to(output.dtype)


if HAS_TRITON:

    @triton.jit
    def _dequant_group(
        k_dst, v_dst, pages_ptr, PS, PO, blk, id0, id1, id2, h, k_scale, k_min, v_scale, v_min, valid, quantized,
        T0: tl.constexpr, BITS: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, KG: tl.constexpr,
        VG: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr,
    ):
        """Dequantize tokens ``[T0, T0 + KG)`` of a block (one K group) into ``k_dst`` / ``v_dst`` ``[KG, D]``."""
        rows = tile_rows(PS, PO, blk, id0, id1, id2, h, T0, KG, BITS, D, BS, O_DATA, CB)
        v = load_codes(pages_ptr, rows + CB // 2, D, BITS).to(tl.float32)
        v = tl.reshape(v, [KG, D // VG, VG]) * v_scale[:, :, None] + v_min[:, :, None]
        tl.store(v_dst, tl.reshape(v, [KG, D]).to(v_dst.dtype.element_ty), mask=valid[:, None])
        if quantized:
            k = load_codes(pages_ptr, rows, D, BITS).to(tl.float32) * k_scale[None, :] + k_min[None, :]
            tl.store(k_dst, k.to(k_dst.dtype.element_ty), mask=valid[:, None])

    @triton.jit(do_not_specialize=["PO"])
    def _dequant_kernel(
        k_out_ptr, v_out_ptr,
        work_ptr,
        bt_ptr, bt_s0,
        pages_ptr, PS, PO,
        res_ptr, res_s0, res_s1, res_s2,
        block_res_ptr, res_group_ptr,
        H: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, KG: tl.constexpr, VG: tl.constexpr,
        O_V: tl.constexpr, O_KS: tl.constexpr, O_KM: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr,
    ):
        """One program per (context block, KV head); output is ``[token, H, D]``, contiguous."""
        G: tl.constexpr = D // VG
        w = tl.program_id(0)
        h = tl.program_id(1)
        req = tl.load(work_ptr + w * 4 + 0).to(tl.int64)
        bi = tl.load(work_ptr + w * 4 + 1)
        row0 = tl.load(work_ptr + w * 4 + 2).to(tl.int64)
        ctx = tl.load(work_ptr + w * 4 + 3)
        blk = tl.load(bt_ptr + req * bt_s0 + bi).to(tl.int64)
        bits, id0, id1, id2 = block_header(pages_ptr, PS, blk)
        stats = pages_ptr + blk * PS
        rslot = tl.load(block_res_ptr + blk)
        rgrp = tl.load(res_group_ptr + tl.maximum(rslot, 0))
        offs_d = tl.arange(0, D)
        offs_p = tl.arange(0, KG)
        for g in tl.static_range(0, BS // KG):
            t = g * KG + offs_p
            valid = t < ctx - bi * BS
            dst = ((row0 + t) * H + h)[:, None] * D + offs_d[None, :]
            kst = (g * H + h) * D + offs_d
            k_scale = tl.load((stats + O_KS).to(tl.pointer_type(tl.float16)) + kst).to(tl.float32)
            k_min = tl.load((stats + O_KM).to(tl.pointer_type(tl.float16)) + kst).to(tl.float32)
            vst = (stats + O_V).to(tl.pointer_type(tl.float16)) + (h * BS + t)[:, None] * (2 * G)
            v_scale = tl.load(vst + tl.arange(0, G)[None, :]).to(tl.float32)
            v_min = tl.load(vst + G + tl.arange(0, G)[None, :]).to(tl.float32)
            quantized = (rslot < 0) | (rgrp != g)
            if bits == 4:
                _dequant_group(k_out_ptr + dst, v_out_ptr + dst, pages_ptr, PS, PO, blk, id0, id1, id2, h, k_scale, k_min,
                               v_scale, v_min, valid, quantized, g * KG, 4, D, BS, KG, VG, O_DATA, CB)
            elif bits == 8:
                _dequant_group(k_out_ptr + dst, v_out_ptr + dst, pages_ptr, PS, PO, blk, id0, id1, id2, h, k_scale, k_min,
                               v_scale, v_min, valid, quantized, g * KG, 8, D, BS, KG, VG, O_DATA, CB)
            else:
                _dequant_group(k_out_ptr + dst, v_out_ptr + dst, pages_ptr, PS, PO, blk, id0, id1, id2, h, k_scale, k_min,
                               v_scale, v_min, valid, quantized, g * KG, 2, D, BS, KG, VG, O_DATA, CB)
            if not quantized:  # the block's open K group is still in full precision
                k_res = tl.load(res_ptr + rslot * res_s0 + offs_p[:, None] * res_s1 + h * res_s2 + offs_d[None, :])
                tl.store(k_out_ptr + dst, k_res.to(k_out_ptr.dtype.element_ty), mask=valid[:, None])
