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
    # bf16 inputs (flash-attention on CUDA); the interpreter truncates to bf16 instead of rounding.
    tol = 1e-5 if dtype == torch.float32 else (3e-2 if DEVICE == "cuda" else 5e-2)
    torch.testing.assert_close(got.float(), ref.float(), rtol=tol, atol=tol)
