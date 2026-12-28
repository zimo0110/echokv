"""Decode attention over a TieredKVCache: Triton kernel vs PyTorch reference.

The Triton cases run on CUDA, or on CPU under ``TRITON_INTERPRET=1`` (see
docker/triton-interp). Elsewhere only the reference checks run.
"""

import os
from unittest import mock

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from echokv_vllm.capacity import set_limit
from echokv_vllm.host_slots import split_batch
from echokv_vllm.kernels import decode as dec
from echokv_vllm.tiered_cache import TieredLayout, new_stores, write_layers

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRITON_OK = dec.HAS_TRITON and (DEVICE == "cuda" or os.environ.get("TRITON_INTERPRET") == "1")


def build(h, d, bs, mem_bits, seq_lens, tier_plan, seed=0, num_blocks=None, layers=2, lend=0):
    """Fill a store with ``len(seq_lens)`` sequences; block i of each opens at tier_plan[i % n]. ``lend`` more blocks
    stay unused and lend their pages (capacity.py)."""
    g = torch.Generator().manual_seed(seed)
    blocks_per_seq = [-(-n // bs) for n in seq_lens]
    num_blocks = num_blocks or sum(blocks_per_seq) + 3
    layout = TieredLayout(num_kv_heads=h, head_size=d, block_size=bs, mem_bits=mem_bits)
    # Two layers, and only the last one is used: its pages do not start where the buffer does.
    store = new_stores(layout, num_blocks + lend, layers, residual_slots=len(seq_lens) + 2, device=DEVICE)[-1]
    if lend:
        pool = store.pool
        set_limit(pool.stores, num_blocks)
        pool._stack[: pool.free] = np.random.default_rng(seed).permutation(np.sort(pool._stack[: pool.free]))  # chunks land anywhere
    perm = torch.randperm(num_blocks, generator=g)
    table = torch.zeros(len(seq_lens), max(blocks_per_seq), dtype=torch.int32)
    nxt = 0
    for s, nb in enumerate(blocks_per_seq):
        table[s, :nb] = perm[nxt : nxt + nb].to(torch.int32)
        nxt += nb
    table = table.to(DEVICE)
    # Write block by block, interleaving sequences, so tiers and residuals mix.
    for bi in range(max(blocks_per_seq)):
        for s, n in enumerate(seq_lens):
            lo, hi = bi * bs, min((bi + 1) * bs, n)
            if lo >= hi:
                continue
            k = torch.randn(hi - lo, h, d, generator=g)
            k[..., 1] += 30.0  # outlier channel
            v = torch.randn(hi - lo, h, d, generator=g)
            slots = table[s, bi].long() * bs + torch.arange(hi - lo, device=DEVICE)
            k, v, bits = k.to(DEVICE), v.to(DEVICE), tier_plan[(bi + s) % len(tier_plan)]
            write_layers(store.pool.stores, [k] * layers, [v] * layers, slots, bits)
    return store, table, torch.tensor(seq_lens, device=DEVICE)


def naive(store, query, table, lens, scale):
    out = []
    bs = store.layout.block_size
    rep = query.shape[1] // store.layout.num_kv_heads
    for s in range(query.shape[0]):
        n = int(lens[s])
        pos = torch.arange(n, device=DEVICE)
        k, v = store.gather(table[s].long()[pos // bs], pos % bs)
        o = F.scaled_dot_product_attention(
            query[s].float().unsqueeze(1),
            k.repeat_interleave(rep, 1).transpose(0, 1),
            v.repeat_interleave(rep, 1).transpose(0, 1),
            scale=scale,
        )
        out.append(o.squeeze(1))
    return torch.stack(out)


CASES = [
    # h, d, bs, mem_bits, seq_lens, tier plan
    (2, 64, 64, 8, [1, 40, 64, 65, 200], [8, 4, 2]),
    (1, 128, 32, 4, [33, 97, 128], [8, 8, 4]),  # pool runs dry: some blocks downgrade
    (4, 64, 64, 6, [500, 3], [2, 4]),
    (8, 128, 64, 8, [200, 70], [8, 4, 2]),  # Llama-3.1-8B per-GPU shape
]


@pytest.mark.parametrize("case", CASES)
def test_batched_reference_matches_per_sequence(case):
    h, d, bs, mem, lens, plan = case
    store, table, lens_t = build(h, d, bs, mem, lens, plan)
    q = torch.randn(len(lens), 4 * h, d, device=DEVICE)
    ref = naive(store, q, table, lens_t, d**-0.5)
    got = dec.decode_attention_torch(store, q, table, lens_t, d**-0.5)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not TRITON_OK, reason="needs CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("splits", [1, 3])
def test_triton_kernel_matches_reference(case, splits):
    """``splits`` is blocks per split: 1 = many splits, 3 = few."""
    h, d, bs, mem, lens, plan = case
    store, table, lens_t = build(h, d, bs, mem, lens, plan, seed=1)
    for gqa in (1, 4):
        q = torch.randn(len(lens), gqa * h, d, device=DEVICE)
        ref = dec.decode_attention_torch(store, q, table, lens_t, d**-0.5)
        got = dec._decode_triton(store, q, table, lens_t, d**-0.5, splits)
        # The kernel's dot products take fp16 operands (fp32 accumulation).
        torch.testing.assert_close(got, ref, rtol=5e-3, atol=5e-3)
    assert store.residual_free < store.res_k.shape[0]  # residual path exercised
    assert len({int(b) for b in store.tag if b > 0}) >= 2  # tiers really are mixed


@pytest.mark.skipif(not TRITON_OK, reason="needs CUDA or TRITON_INTERPRET=1")
def test_triton_kernel_is_batch_invariant():
    h, d, bs, mem, lens, plan = CASES[0]
    store, table, lens_t = build(h, d, bs, mem, lens, plan, seed=2)
    q = torch.randn(len(lens), 2 * h, d, device=DEVICE)
    full = dec._decode_triton(store, q, table, lens_t, d**-0.5, 2)
    for i in range(len(lens)):  # each sequence alone, with a narrower block table
        nb = -(-lens[i] // bs)
        alone = dec._decode_triton(store, q[i : i + 1], table[i : i + 1, :nb], lens_t[i : i + 1], d**-0.5, 2)
        assert torch.equal(alone[0], full[i])


@pytest.mark.parametrize("use_triton", [False, True])
def test_indexed_rows_write_into_output(use_triton):
    """The backend's call: query / block-table rows by index, results written into
    a bf16 output at the query rows, split grid sized by the host's max length."""
    if use_triton and not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    h, d, bs, mem, lens, plan = CASES[0]
    store, table, lens_t = build(h, d, bs, mem, lens, plan, seed=3)
    hq = 2 * h
    # 7 token rows; decode rows 6, 1, 3 belong to block-table rows 4, 0, 2.
    q_all = torch.randn(7, hq, d, device=DEVICE)
    q_rows = torch.tensor([6, 1, 3], device=DEVICE)
    bt_rows = torch.tensor([4, 0, 2], device=DEVICE)
    sel_lens = lens_t[bt_rows]
    out = torch.full((7, hq, d), 7.0, device=DEVICE, dtype=torch.bfloat16)
    with mock.patch.object(dec, "_use_triton", lambda dev: use_triton):
        dec.decode_attention(store, q_all, table, sel_lens, d**-0.5, 2, q_rows=q_rows, bt_rows=bt_rows,
                             out=out, max_len=int(sel_lens.max()))
    ref = dec.decode_attention_torch(store, q_all[q_rows], table[bt_rows], sel_lens, d**-0.5)
    torch.testing.assert_close(out[q_rows].float(), ref, rtol=2e-2, atol=2e-2)
    untouched = [r for r in range(7) if r not in q_rows.tolist()]
    assert (out[untouched] == 7.0).all()
    if use_triton:  # a tighter grid (max_len) must not change any bit
        wide = torch.zeros_like(out)
        dec._decode_triton(store, q_all, table, sel_lens, d**-0.5, 2, q_rows, bt_rows, wide)
        assert torch.equal(wide[q_rows], out[q_rows])


@pytest.mark.parametrize("use_triton", [False, True])
def test_reads_and_writes_of_never_opened_blocks_are_safe(use_triton):
    """vLLM warmup batches point at blocks nothing has written (tag 0)."""
    if use_triton and not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    h, d, bs = 2, 64, 64
    store, table, lens_t = build(h, d, bs, 8, [70], [8])
    used = set(table[0, :2].tolist())
    unused = [x for x in range(store.num_blocks) if x not in used][:2]
    fresh = torch.tensor([unused], dtype=torch.int32, device=DEVICE)
    q = torch.randn(1, 2 * h, d, device=DEVICE)
    fn = dec._decode_triton if use_triton else (lambda *a: dec.decode_attention_torch(*a[:5]))
    out = fn(store, q, fresh, torch.tensor([100], device=DEVICE), d**-0.5, 4)
    assert torch.isfinite(out).all()
    # A mid-block write into a never-opened block opens it instead of using tier 0.
    b = unused[0]
    k = torch.randn(3, h, d, device=DEVICE)
    write_layers(store.pool.stores, [k] * 2, [k] * 2, b * bs + 5 + torch.arange(3, device=DEVICE), 4)
    assert int(store.tag[b]) == 4


@pytest.mark.parametrize("use_triton", [False, True])
def test_graph_padding_and_fixed_split_grid(use_triton):
    """As a replayed CUDA graph calls it: a fixed split grid, and length-0 padding
    entries whose output rows are left alone. Each sequence's split size follows
    from its own length, so its result does not depend on the batch."""
    if use_triton and not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    h, d, bs, mem, lens, plan = CASES[2]  # 500 tokens = 8 blocks, and 3 tokens
    store, table, lens_t = build(h, d, bs, mem, lens, plan, seed=4)
    hq = 2 * h
    q_all = torch.randn(4, hq, d, device=DEVICE)
    q_rows = torch.arange(4, device=DEVICE)
    bt_rows = torch.tensor([0, 1, 0, 0], device=DEVICE)
    sel_lens = torch.tensor([500, 3, 0, 0], device=DEVICE)
    out = torch.full((4, hq, d), 7.0, device=DEVICE, dtype=torch.bfloat16)
    with mock.patch.object(dec, "_use_triton", lambda dev: use_triton):
        dec.decode_attention(store, q_all, table, sel_lens, d**-0.5, 2, q_rows=q_rows, bt_rows=bt_rows,
                             out=out, num_splits=3)
    ref = dec.decode_attention_torch(store, q_all[:2], table, lens_t, d**-0.5)
    torch.testing.assert_close(out[:2].float(), ref, rtol=2e-2, atol=2e-2)
    assert (out[2:] == 7.0).all()
    if use_triton:
        alone = torch.zeros_like(out[:1])  # cast by the kernel, like out
        dec._decode_triton(store, q_all[:1], table[:1], lens_t[:1], d**-0.5, 2, out=alone, num_splits=3)
        assert torch.equal(alone[0], out[0])


@pytest.mark.skipif(not TRITON_OK, reason="needs CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("mem", [4, 8])
def test_int4_only_kernel_matches_reference(mem):
    """A pinned INT4 cache compiles only that tier's code; never-written blocks stay safe."""
    h, d, bs, lens = 2, 64, 64, [1, 64, 200]
    store, table, lens_t = build(h, d, bs, mem, lens, [4], seed=5)
    q = torch.randn(3, 4 * h, d, device=DEVICE)
    generic = dec._decode_triton(store, q, table, lens_t, d**-0.5, 2)
    for st in store.pool.stores:
        st.only_int4 = True
    got = dec._decode_triton(store, q, table, lens_t, d**-0.5, 2)
    ref = dec.decode_attention_torch(store, q, table, lens_t, d**-0.5)
    torch.testing.assert_close(got, ref, rtol=5e-3, atol=5e-3)
    torch.testing.assert_close(got, generic, rtol=1e-3, atol=1e-3)
    unused = next(b for b in range(store.num_blocks) if int(store.tag[b]) == 0)
    fresh = torch.tensor([[unused]], dtype=torch.int32, device=DEVICE)
    assert torch.isfinite(dec._decode_triton(store, q[:1], fresh, torch.tensor([9], device=DEVICE), d**-0.5, 2)).all()
    with pytest.raises(ValueError, match="pinned to INT4"):
        write_layers(store.pool.stores, [q[:1, :h]] * 2, [q[:1, :h]] * 2, torch.tensor([unused * bs]), 8)


@pytest.mark.parametrize("use_triton", [False, True])
def test_short_chunks_through_the_decode_path(use_triton):
    """The backend sends chunks of a few tokens to the decode kernel, one entry per
    token; the result must equal causal attention over the chunk, also when the
    chunk crosses a K group or a block."""
    if use_triton and not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    from echokv_vllm.kernels.prefill import prefill_attention_torch

    h, d, bs = 2, 64, 64
    lens = [70, 7, 129, 100, 40]
    chunks = [16, 7, 3, 1, 40]  # crosses a block, whole prompt, crosses a block, decode, a real prefill
    store, table, _ = build(h, d, bs, 4, lens, [4], seed=6)
    qsl = np.cumsum([0, *chunks])
    q = torch.randn(int(qsl[-1]), 4 * h, d, device=DEVICE)
    (rows, reqs, dl), prefill, prefill_reqs = split_batch(qsl, np.array(lens), int(qsl[-1]))
    assert sorted(rows.tolist()) == list(range(16 + 7 + 3 + 1))
    assert prefill == [(27, 67, 40, 0)] and prefill_reqs == [4]
    out = torch.zeros_like(q)
    with mock.patch.object(dec, "_use_triton", lambda dev: use_triton):
        dec.decode_attention(store, q, table, torch.as_tensor(dl, device=DEVICE), d**-0.5, 2,
                             q_rows=torch.as_tensor(rows, device=DEVICE), bt_rows=torch.as_tensor(reqs, device=DEVICE),
                             out=out, num_splits=3)
    ref = torch.zeros_like(q)
    chunk_list = [(int(qsl[r]), int(qsl[r + 1]), lens[r], 0) for r in range(4)]
    prefill_attention_torch(store, q, ref, chunk_list, table, d**-0.5, req_of=[0, 1, 2, 3])
    torch.testing.assert_close(out, ref, rtol=5e-3, atol=5e-3)


def test_split_batch_keeps_graph_padding():
    (rows, reqs, dl), prefill, _ = split_batch(np.array([0, 1, 2, 2, 2]), np.array([5, 9, 0, 0]), 2)
    assert (rows.tolist(), reqs.tolist(), dl.tolist()) == ([0, 1, 1, 1], [0, 1, 2, 3], [5, 9, 0, 0])
    assert not prefill


def test_many_short_chunks_take_the_dense_path():
    """vLLM's default dummy batch, 1024 requests of 16 tokens, must not become 16K decode entries."""
    (rows, _, _), prefill, reqs = split_batch(np.arange(1025) * 16, np.full(1024, 16), 16384)
    assert rows.size == 0 and len(prefill) == len(reqs) == 1024
    (rows, _, _), prefill, _ = split_batch(np.arange(33) * 16, np.full(32, 16), 512)
    assert rows.size == 512 and not prefill
