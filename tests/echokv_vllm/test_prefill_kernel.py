"""Prefill attention over a TieredKVCache: dequantize kernel and dense path vs PyTorch reference."""

import pytest
import torch

from echokv_vllm.kernels import prefill as pf
from test_decode_kernel import DEVICE, TRITON_OK, build

CASES = [
    # h, d, bs, mem, ctx per request, chunk length per request, tier plan
    (2, 64, 64, 8, [70, 200, 33], [70, 40, 1], [8, 4, 2]),  # full prompt, mid-context chunk, 1 token
    (8, 128, 64, 8, [300, 130], [17, 130], [4, 8]),  # Llama-3.1-8B per-GPU shape
    (1, 128, 32, 4, [97], [50], [8, 8, 4]),  # pool pressure: some blocks open lower
]


def make_batch(case, gqa, seed):
    h, d, bs, mem, ctxs, chunks, plan = case
    store, table, _ = build(h, d, bs, mem, ctxs, plan, seed=seed)
    prefill, req_of, row = [], [], 0
    for r, (ctx, nq) in enumerate(zip(ctxs, chunks)):
        prefill.append((row, row + nq, ctx, 0))
        req_of.append(r)
        row += nq
    query = torch.randn(row, gqa * h, d, device=DEVICE)
    return store, table, prefill, req_of, query


@pytest.mark.parametrize("case", CASES)
def test_dequant_dense_matches_gather(case):
    if not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    store, table, prefill, req_of, _ = make_batch(case, 1, seed=3)
    bs = store.layout.block_size
    k, v = pf.dequant_dense(store, pf.DensePrefill(prefill, req_of, bs, DEVICE), table, torch.float32)
    s = 0
    for (_, _, ctx, _), r in zip(prefill, req_of):
        pos = torch.arange(ctx, device=DEVICE)
        kr, vr = store.gather(table[r].long()[pos // bs], pos % bs)
        torch.testing.assert_close(k[s : s + ctx], kr, rtol=0, atol=0)
        torch.testing.assert_close(v[s : s + ctx], vr, rtol=0, atol=0)
        s += ctx


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("gqa", [1, 4])
@pytest.mark.parametrize("dtype,gap,passes", [(torch.float32, False, 2), (torch.bfloat16, False, 1), (torch.float32, True, 1)])
def test_dense_prefill_matches_reference(case, gqa, dtype, gap, passes, monkeypatch):
    """Dequantize + varlen attention: flash-attention for bf16 on CUDA, SDPA otherwise."""
    if not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    store, table, prefill, req_of, query = make_batch(case, gqa, seed=4)
    query = query.to(dtype)
    d = query.shape[-1]
    if gap:  # a decode row between two prefill chunks: the query rows are not one slice
        prefill = [(qs + (i > 0), qe + (i > 0), ctx, 0) for i, (qs, qe, ctx, _) in enumerate(prefill)]
        query = torch.cat([query, query[:1]])
    dense = pf.DensePrefill(prefill, req_of, store.layout.block_size, DEVICE)
    assert (dense.rows is None) == (not gap or len(prefill) == 1)
    ref = torch.zeros_like(query)
    pf.prefill_attention_torch(store, query, ref, prefill, table, d**-0.5, req_of=req_of)
    got = torch.zeros_like(query)
    monkeypatch.setattr(pf, "MAX_DENSE_TOKENS", 220 if passes > 1 else 65536)
    dense = pf.dense_passes(prefill, req_of, store.layout.block_size, DEVICE)
    assert (len(dense) > 1) == (passes > 1 and len(prefill) > 1)
    pf.prefill_attention(store, query, got, prefill, req_of, table, d**-0.5, dense=dense)
    # The same with the chunks' own tokens exact, as the backend does it.
    exact = pf.dense_passes(prefill, req_of, store.layout.block_size, DEVICE, exact=True)
    kv = [torch.randn(query.shape[0], case[0], d, device=DEVICE, dtype=dtype) for _ in range(2)]
    ref2, got2 = torch.zeros_like(query), torch.zeros_like(query)
    pf.prefill_attention_torch(store, query, ref2, prefill, table, d**-0.5, None, req_of, *kv)
    pf.prefill_attention(store, query, got2, prefill, req_of, table, d**-0.5, dense=exact, key=kv[0], value=kv[1])
    # bf16 inputs (flash-attention on CUDA); the interpreter truncates to bf16 instead of rounding.
    tol = 1e-5 if dtype == torch.float32 else (3e-2 if DEVICE == "cuda" else 5e-2)
    torch.testing.assert_close(got.float(), ref.float(), rtol=tol, atol=tol)
    torch.testing.assert_close(got2.float(), ref2.float(), rtol=tol, atol=tol)
    assert not torch.allclose(ref2, ref, atol=0.1)


def test_own_chunk_is_read_exactly():
    """The queries of a chunk see its own keys and values in full precision and earlier ones from the cache."""
    h, d, ctx, nq = 2, 64, 200, 70
    store, table, _ = build(h, d, 64, 2, [ctx], [2], seed=6)
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(nq, h, d, generator=g).to(DEVICE) for _ in range(3))
    old = torch.arange(ctx - nq, device=DEVICE)
    kc, vc = store.gather(table[0].long()[old // 64], old % 64)
    want = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1), torch.cat([kc, k]).transpose(0, 1), torch.cat([vc, v]).transpose(0, 1),
        attn_mask=torch.arange(ctx, device=DEVICE) <= torch.arange(ctx - nq, ctx, device=DEVICE)[:, None], scale=d**-0.5,
    ).transpose(0, 1)
    got = torch.zeros_like(q)
    dense = pf.dense_passes([(0, nq, ctx, 0)], [0], 64, DEVICE, exact=True) if TRITON_OK else None
    pf.prefill_attention(store, q, got, [(0, nq, ctx, 0)], [0], table, d**-0.5, dense=dense, key=k, value=v)
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    if TRITON_OK:  # a whole prompt in one chunk needs no dequantizing at all
        assert pf.DensePrefill([(0, 9, 9, 0)], [0], 64, DEVICE, exact=True).own is None
