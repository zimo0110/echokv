"""Live scores: how much a few real queries would suffer if a cache block were quantized.

For query row ``r`` with attention weights ``a_t`` over its context and output ``o``, independent
rounding errors of a block's keys and values change the output by (docs/QUALITY_CONTRACT.md)

    E_V = sum_t a_t**2 Var(e_t)                       Var(e_t)  = sum over V groups of range**2 * VG / 12
    E_K = sum_t a_t**2 Var(q . e_t) ||v_t - o||**2    Var(q . e) = sum over channels of q**2 range**2 / 12

at 1 bit (``range`` is the group's max - min, which the stored scale gives); a tier costs ``noise(bits)``
times that. ``block_energy`` returns both, summed over the block's tokens and the KV heads, averaged over the
rows. Queries and outputs are what the attention kernels just saw; keys and values are read back from
the cache at the tier they have. A block's open K group is still exact and counts no K error.

Triton: one program per (entry, block, KV head) writes its unnormalized sums; PyTorch then normalizes them
over the context. Otherwise the PyTorch reference, one entry at a time.
"""

from __future__ import annotations

import torch

from echokv_vllm.kernels.common import HAS_TRITON, layout_consts
from echokv_vllm.kernels.decode import _use_triton

if HAS_TRITON:
    import triton
    import triton.language as tl

    from echokv_vllm.kernels.common import block_header, load_codes, tile_rows

# Blocks x rows scored in one call: at 8B, 65536 are 32 MB of partial sums per layer.
MAX_WORK = 65536
SCRATCH_BYTES = 64 * 2**20  # partial sums of several layers are normalized together, up to this much


def block_energy(stores, queries, outputs, table, lens, pos, softmax_scale: float) -> torch.Tensor:
    """fp32 ``[layers, 2 (K, V), entries, blocks]``.

    ``queries``/``outputs``: per layer ``[entries * rows, Hq, D]``. ``table [entries, blocks]``: each entry's cache
    blocks. ``lens [entries]``: tokens in its cache. ``pos [entries, rows]``: how many of them each row sees. All int64.
    """
    L = stores[0].layout
    pow2 = not (L.head_size & (L.head_size - 1) or L.block_size & (L.block_size - 1))
    if not (_use_triton(table.device) and pow2):
        return torch.stack([
            block_energy_torch(st, q, o, table, lens, pos, softmax_scale)
            for st, q, o in zip(stores, queries, outputs)
        ])
    e, b = table.shape
    nq, hq = pos.shape[1], queries[0].shape[1]
    shape = (e, b, L.num_kv_heads, nq * (hq // L.num_kv_heads), 4)
    per_layer = 4 * shape[0] * shape[1] * shape[2] * shape[3] * 4
    group = max(1, min(len(stores), SCRATCH_BYTES // per_layer))
    out = []
    for i in range(0, len(stores), group):
        part = stores[i : i + group]
        sums = torch.zeros(len(part), *shape, dtype=torch.float32, device=table.device)
        for j, st in enumerate(part):
            _launch(st, queries[i + j], outputs[i + j], sums[j], table, lens, pos, softmax_scale)
        top, mass = sums[..., 0], sums[..., 1]
        z = torch.logsumexp(top + mass.log(), 2, keepdim=True)  # blocks past the end: log 0
        a2 = torch.exp(2 * (top - z)) / nq
        out.append(torch.stack([(a2 * sums[..., s]).sum((3, 4)) for s in (2, 3)], 1))
    return torch.cat(out)


def block_energy_torch(store, query, output, table, lens, pos, softmax_scale) -> torch.Tensor:
    """Reference for one layer: ``[2, entries, blocks]``."""
    L = store.layout
    bs, g = L.block_size, L.k_group
    e, nq = pos.shape
    out = torch.zeros(2, e, table.shape[1], device=table.device)
    query, output = (x.view(e, nq, *x.shape[1:]).float() for x in (query, output))
    for i, n in enumerate(lens.tolist()):
        t = torch.arange(n, device=table.device)
        blk, off = table[i, t // bs].long(), t % bs
        k, v = store.gather(blk, off)  # [n, H, D]
        levels = 2.0 ** store.tag[blk].clamp_min(2).float() - 1
        range_v = store.v_scale[blk, off].float() * levels[:, None, None]
        range_k = store.k_scale[blk, off // g].float() * levels[:, None, None]
        slot = store.block_res[blk].long()
        range_k[(slot >= 0) & (store.res_group[slot.clamp_min(0)] == off // g)] = 0
        var_v = (range_v**2).sum(2) * L.v_group / 12
        rep = query.shape[2] // L.num_kv_heads
        q, o = query[i].transpose(0, 1), output[i].transpose(0, 1)  # [Hq, nq, D]
        k, v, range_k = (x.transpose(0, 1).repeat_interleave(rep, 0) for x in (k.float(), v.float(), range_k))
        s = q @ k.transpose(1, 2) * softmax_scale
        a2 = s.masked_fill(t[None] >= pos[i][:, None], float("-inf")).softmax(-1) ** 2 / nq
        var_logit = (q**2 @ (range_k**2).transpose(1, 2)) * softmax_scale**2 / 12
        dist = ((v[:, None] - o[:, :, None]) ** 2).sum(-1)
        ek = (a2 * var_logit * dist).sum((0, 1))
        ev = (a2 * var_v.transpose(0, 1).repeat_interleave(rep, 0)[:, None]).sum((0, 1))
        out[0, i].index_add_(0, t // bs, ek)
        out[1, i].index_add_(0, t // bs, ev)
    return out


def _launch(st, query, output, sums, table, lens, pos, softmax_scale) -> None:
    e, b, h, r, _ = sums.shape
    nq = pos.shape[1]
    res = st.res_k
    _energy_kernel[(e, b, h)](
        query, output, pos, table, lens,
        st.pages, st.pages.stride(0), st.pool_off,
        res, res.stride(0), res.stride(1), res.stride(2),
        st.block_res, st.res_group,
        sums, b, softmax_scale,
        GQA=r // nq, NQ=nq, R=max(16, triton.next_power_of_2(r)),
        num_warps=4,
        **layout_consts(st),
    )


if HAS_TRITON:

    @triton.jit
    def _block_sums(
        q, q2, o, o2, seen, in_res, k_res, pages_ptr, PS, PO, blk, id0, id1, id2, h, BITS: tl.constexpr,
        H: tl.constexpr, R: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, KG: tl.constexpr, VG: tl.constexpr,
        O_V: tl.constexpr, O_KS: tl.constexpr, O_KM: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr,
    ):
        """Per row: the block's largest logit, then relative to it the sums of exp(s), and of exp(2 s) times the K and
        the V error."""
        NG: tl.constexpr = BS // KG
        G: tl.constexpr = D // VG
        LM: tl.constexpr = (1 << BITS) - 1
        offs_t = tl.arange(0, BS)
        offs_d = tl.arange(0, D)
        stats = pages_ptr + blk * PS
        rows = tile_rows(PS, PO, blk, id0, id1, id2, h, 0, BS, BITS, D, BS, O_DATA, CB)

        kst = (tl.arange(0, NG)[:, None] * H + h) * D + offs_d[None, :]
        k_scale = tl.load((stats + O_KS).to(tl.pointer_type(tl.float16)) + kst).to(tl.float32)
        k_min = tl.load((stats + O_KM).to(tl.pointer_type(tl.float16)) + kst).to(tl.float32)
        k = tl.reshape(load_codes(pages_ptr, rows, D, BITS).to(tl.float32), [NG, KG, D])
        k = tl.reshape(k * k_scale[:, None, :] + k_min[:, None, :], [BS, D]).to(tl.float16)
        k = tl.where(in_res[:, None], k_res, k)
        s = tl.dot(q.to(tl.float16), tl.trans(k))
        s = tl.where(seen, s, float("-inf"))
        top = tl.max(s, axis=1)
        p = tl.where(seen, tl.exp(s - top[:, None]), 0.0)
        p2 = p * p

        vst = (stats + O_V).to(tl.pointer_type(tl.float16)) + (h * BS + offs_t)[:, None] * (2 * G)
        offs_g = tl.arange(0, G)
        # Tokens past the context hold whatever was there before: no read.
        any_seen = tl.max(seen.to(tl.int32), axis=0) > 0
        v_scale = tl.load(vst + offs_g[None, :], mask=any_seen[:, None], other=0.0).to(tl.float32)
        v_min = tl.load(vst + G + offs_g[None, :], mask=any_seen[:, None], other=0.0).to(tl.float32)
        v = tl.reshape(load_codes(pages_ptr, rows + CB // 2, D, BITS).to(tl.float32), [BS, G, VG])
        v = tl.reshape(v * v_scale[:, :, None] + v_min[:, :, None], [BS, D])
        var_v = tl.sum(v_scale * v_scale, axis=1) * (LM * LM * VG / 12.0)
        sum_v = tl.sum(p2 * var_v[None, :], axis=1)

        vo = tl.dot(o.to(tl.float16), tl.trans(v.to(tl.float16)))
        dist = tl.maximum(tl.sum(v * v, axis=1)[None, :] - 2.0 * vo + o2[:, None], 0.0)
        sum_k = tl.zeros([R], tl.float32)
        for g in tl.static_range(0, NG):
            ks = tl.sum(tl.where((tl.arange(0, NG) == g)[:, None], k_scale, 0.0), axis=0)
            var_logit = tl.sum(q2 * (ks * ks)[None, :], axis=1) * (LM * LM / 12.0)
            mine = (offs_t // KG == g) & (in_res == 0)
            sum_k += var_logit * tl.sum(tl.where(mine[None, :], p2 * dist, 0.0), axis=1)
        return top, tl.sum(p, axis=1), sum_k, sum_v

    # The small integer inputs sit anywhere in one upload and the pool anywhere in the cache:
    # specializing on their alignment would compile again while serving.
    @triton.jit(do_not_specialize=["pos_ptr", "bt_ptr", "lens_ptr", "PO", "NB"])
    def _energy_kernel(
        q_ptr, o_ptr, pos_ptr, bt_ptr, lens_ptr,
        pages_ptr, PS, PO,
        res_ptr, res_s0, res_s1, res_s2,
        block_res_ptr, res_group_ptr,
        out_ptr, NB, softmax_scale,
        GQA: tl.constexpr, NQ: tl.constexpr, R: tl.constexpr,
        H: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, KG: tl.constexpr, VG: tl.constexpr,
        O_V: tl.constexpr, O_KS: tl.constexpr, O_KM: tl.constexpr, O_DATA: tl.constexpr, CB: tl.constexpr,
    ):
        e = tl.program_id(0)
        b = tl.program_id(1)
        h = tl.program_id(2)
        n = tl.load(lens_ptr + e).to(tl.int32)
        if b * BS >= n:
            return
        r = tl.arange(0, R)  # rows of the entry, each with its GQA query heads
        ok = r < NQ * GQA
        row = r // GQA
        offs_d = tl.arange(0, D)
        offs_t = tl.arange(0, BS)
        at = ((e.to(tl.int64) * NQ + row) * (H * GQA) + h * GQA + r % GQA)[:, None] * D + offs_d[None, :]
        q = tl.load(q_ptr + at, mask=ok[:, None], other=0.0).to(tl.float32) * softmax_scale
        o = tl.load(o_ptr + at, mask=ok[:, None], other=0.0).to(tl.float32)
        pos = tl.load(pos_ptr + e * NQ + row, mask=ok, other=0).to(tl.int32)
        seen = (b * BS + offs_t)[None, :] < pos[:, None]

        blk = tl.load(bt_ptr + e.to(tl.int64) * NB + b).to(tl.int64)
        rslot = tl.load(block_res_ptr + blk)
        rgrp = tl.where(rslot >= 0, tl.load(res_group_ptr + tl.maximum(rslot, 0)), -1)
        in_res = offs_t // KG == rgrp
        k_res = tl.load(
            res_ptr + tl.maximum(rslot, 0) * res_s0 + (offs_t % KG)[:, None] * res_s1 + h * res_s2 + offs_d[None, :],
            mask=in_res[:, None], other=0.0,
        ).to(tl.float16)
        bits, id0, id1, id2 = block_header(pages_ptr, PS, blk)
        q2 = q * q
        o2 = tl.sum(o * o, axis=1)
        if bits == 4:
            top, mass, sum_k, sum_v = _block_sums(
                q, q2, o, o2, seen, in_res, k_res, pages_ptr, PS, PO, blk, id0, id1, id2, h, 4,
                H, R, D, BS, KG, VG, O_V, O_KS, O_KM, O_DATA, CB)
        elif bits == 8:
            top, mass, sum_k, sum_v = _block_sums(
                q, q2, o, o2, seen, in_res, k_res, pages_ptr, PS, PO, blk, id0, id1, id2, h, 8,
                H, R, D, BS, KG, VG, O_V, O_KS, O_KM, O_DATA, CB)
        else:
            top, mass, sum_k, sum_v = _block_sums(
                q, q2, o, o2, seen, in_res, k_res, pages_ptr, PS, PO, blk, id0, id1, id2, h, 2,
                H, R, D, BS, KG, VG, O_V, O_KS, O_KM, O_DATA, CB)
        ok = ok & (mass > 0)  # a row that sees nothing of the block leaves its zeros
        dst = out_ptr + (((e.to(tl.int64) * NB + b) * H + h) * (NQ * GQA) + r) * 4
        tl.store(dst, top, mask=ok)
        tl.store(dst + 1, mass, mask=ok)
        tl.store(dst + 2, sum_k, mask=ok)
        tl.store(dst + 3, sum_v, mask=ok)
