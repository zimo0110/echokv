"""Shrinking stored blocks: exact contents, one launch over all layers, and the pool's bookkeeping.

Under ``TRITON_INTERPRET=1`` or on CUDA the data moves through the Triton
kernels, elsewhere through the PyTorch path; the oracle is ``quant``'s round trip.
"""

import os
import types
from unittest import mock

import numpy as np
import pytest
import torch

from echokv_vllm.kernels import shrink
from echokv_vllm.kernels.decode import HAS_TRITON
from echokv_vllm.quant import fake_quant, fake_quant_channels
from echokv_vllm.tiered_cache import NEXTRA, TieredKVCache, TieredLayout

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRITON_OK = HAS_TRITON and (DEVICE == "cuda" or os.environ.get("TRITON_INTERPRET") == "1")

SHAPES = [  # h, d, bs, k_group, v_group
    (2, 64, 64, 32, 32),
    (8, 128, 64, 32, 32),  # Llama-3.1-8B
    (1, 128, 32, 16, 64),
    (3, 32, 128, 64, 16),
]


def layers(shape, mem_bits, num_blocks, count=1, block_outer=False, pad=0):
    """``count`` stores in one allocation, laid out like vLLM's layer-outer or block-outer caches."""
    h, d, bs, kg, vg = shape
    layout = TieredLayout(num_kv_heads=h, head_size=d, block_size=bs, mem_bits=mem_bits, k_group=kg, v_group=vg)
    page = bs * TieredLayout.per_token_bytes(h, d, mem_bits, kg, vg)
    page += -page % 16 + pad
    buf = torch.full((64 + count * num_blocks * page,), 0xAB, dtype=torch.uint8, device=DEVICE)
    stores = []
    for i in range(count):
        row, start = (count * page, i * page) if block_outer else (page, i * num_blocks * page)
        pages = torch.as_strided(buf, (num_blocks, layout.page_bytes), (row, 1), 64 + start)
        stores.append(TieredKVCache(layout, pages, residual_slots=16))
    return stores, buf


def data(shape, blocks, seed):
    h, d, bs, *_ = shape
    g = torch.Generator().manual_seed(seed)
    k, v = torch.randn(blocks * bs, h, d, generator=g), torch.randn(blocks * bs, h, d, generator=g)
    k[..., 3] += 40.0  # an all-positive outlier channel, like real K
    return k.to(DEVICE), v.to(DEVICE)


def round_trips(shape, k, v, tiers):
    for bits in tiers:
        k, v = fake_quant_channels(k, bits, shape[3]), fake_quant(v, bits, shape[4])
    return k, v


def contents(store, b):
    bs = store.layout.block_size
    pos = torch.arange(bs, device=DEVICE)
    return store.gather(torch.full((bs,), b, device=DEVICE), pos)


def check(store, shape, b, k, v, tiers):
    assert int(store.tag[b]) == int(store._tag_h[b]) == tiers[-1]
    for got, want in zip(contents(store, b), round_trips(shape, k, v, tiers)):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("old,new", [(8, 4), (8, 2), (4, 2)])
@pytest.mark.parametrize("shape", SHAPES)
def test_shrink_matches_oracle_and_touches_nothing_else(shape, old, new):
    bs = shape[2]
    (st,), buf = layers(shape, 8, 6, pad=48)
    k, v = data(shape, 6, 0)
    order = torch.tensor([4, 1, 5, 0, 3, 2], device=DEVICE)  # chunks end up in other blocks' pages
    for b in order.tolist():
        st.write(k[b * bs : (b + 1) * bs], v[b * bs : (b + 1) * bs], b * bs + torch.arange(bs, device=DEVICE), old)
    before, free = buf.clone(), st.pool_free
    st.shrink_blocks([1, 4], new)
    assert st.pool_free == free + 2 * (NEXTRA[old] - NEXTRA[new])
    assert torch.equal(buf, before)  # queued only
    shrink.flush([st])
    for b in range(6):
        check(st, shape, b, k[b * bs : (b + 1) * bs], v[b * bs : (b + 1) * bs], [old, new] if b in (1, 4) else [old])
    # Only the two blocks' own pages and the one extra chunk each keeps have changed.
    changed = torch.nonzero(buf != before).squeeze(1) - 64
    L, row = st.layout, st.pages.stride(0)
    chunk = (changed % row - L.offsets["data"]).div(L.chunk_bytes, rounding_mode="floor")
    own = torch.isin(changed // row, torch.tensor([1, 4], device=DEVICE)) & (chunk < 1)
    kept = [int(st._table_h[b, 0]) for b in (1, 4)] if new == 4 else []
    ids = changed // row * L.chunks_per_page + chunk
    assert (own | ((chunk >= 1) & torch.isin(ids, torch.tensor(kept, dtype=torch.long, device=DEVICE)))).all()
    assert (changed % row < L.page_bytes).all()
    # The sealed mask and chunk table of a page header survive.
    assert torch.equal(st.header[:, 1:], before[64:].view(6, row)[:, 1:16])


@pytest.mark.parametrize("block_outer", [False, True])
@pytest.mark.parametrize("mem_bits", [4, 6, 8])
def test_all_layers_in_one_batch(mem_bits, block_outer):
    """Layers shrink different blocks to different tiers in one batch, split over several launches."""
    shape = SHAPES[0]
    bs = shape[2]
    stores, buf = layers(shape, mem_bits, 9, count=3, block_outer=block_outer)
    tiers = [[8, 4, 2][:: 1 if i % 2 else -1] for i in range(3)]
    plan = {}
    for i, st in enumerate(stores):
        for b in range(4):
            k, v = data(shape, 1, 10 * i + b)
            old = 8 if (b + i) % 3 == 0 else 4
            st.write(k, v, b * bs + torch.arange(bs, device=DEVICE), old)
            old = int(st._tag_h[b])
            new = tiers[i][b % 3]
            plan[i, b] = (k, v, [old, new] if new < old else [old])
    for (i, b), (_, _, ts) in plan.items():
        if len(ts) == 2:
            stores[i].shrink_blocks([b], ts[1])
    batches = shrink.collect(stores)
    assert len(batches) == 1 and len(batches[0].rows) == sum(len(ts) == 2 for *_, ts in plan.values()) >= 4
    entry = stores[0].layout.offsets["data"] - stores[0].layout.offsets["v_stats"] + 2 * stores[0].layout.chunk_bytes
    with mock.patch.object(shrink, "SCRATCH_BYTES", 2 * entry):
        shrink.apply(batches[0])
    for (i, b), (k, v, ts) in plan.items():
        check(stores[i], shape, b, k, v, ts)
    assert (buf[:64] == 0xAB).all()
    assert not shrink.collect(stores)


@pytest.mark.skipif(not TRITON_OK, reason="needs CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("shape", SHAPES)
def test_triton_writes_the_same_bytes_as_pytorch(shape):
    bs = shape[2]
    out = []
    for off in ("0", "1"):
        (st,), buf = layers(shape, 6, 5)
        k, v = data(shape, 3, 1)
        k[0, 0, 0], v[1, 0, 1] = 60000.0, -60000.0  # near fp16's limit
        v[2] = 1.25  # constant groups: the smallest scale
        st.write(k, v, torch.arange(3 * bs, device=DEVICE), 8)
        st.shrink_blocks([0, 2], 4)
        st.shrink_blocks([1], 2)
        with mock.patch.dict(os.environ, ECHOKV_DISABLE_TRITON=off):
            shrink.flush([st])
        out.append(buf)
    assert torch.equal(*out)


def test_warm_changes_nothing():
    if not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    (st,), buf = layers(SHAPES[0], 6, 3)
    st.write(*data(SHAPES[0], 1, 2), torch.arange(64, device=DEVICE), 8)
    before = buf.clone()
    shrink.warm(st)
    assert torch.equal(buf, before)


def test_shrinking_twice_before_the_queue_runs_requantizes_once():
    shape = SHAPES[0]
    (st,), _ = layers(shape, 8, 2)
    k, v = data(shape, 1, 3)
    st.write(k, v, torch.arange(64, device=DEVICE), 8)
    st.shrink_blocks([0], 4)
    st.shrink_blocks([0], 2)
    assert st.pool_free == st.pool_size
    shrink.flush([st])
    check(st, shape, 0, k, v, [8, 2])


def test_reopening_a_queued_block_drops_its_shrink():
    shape = SHAPES[0]
    (st,), _ = layers(shape, 8, 2)
    k, v = data(shape, 2, 4)
    st.write(k[:64], v[:64], torch.arange(64, device=DEVICE), 8)
    st.shrink_blocks([0], 4)
    st.write(k[64:], v[64:], torch.arange(64, device=DEVICE), 8)
    check(st, shape, 0, k[64:], v[64:], [8])
    assert st.pool_free == st.pool_size - 3 and not len(st.take_shrinks())


def test_shrink_rejects_blocks_it_cannot_shrink():
    (st,), _ = layers(SHAPES[0], 6, 4)
    k, v = data(SHAPES[0], 2, 5)
    st.write(k[:100], v[:100], torch.arange(100, device=DEVICE), 4)
    for blocks, bits in (([1], 2), ([0], 4), ([2], 2), ([0], 8), ([-1], 2), ([4], 2)):  # open, not above, empty, ...
        with pytest.raises(ValueError):
            st.shrink_blocks(blocks, bits)
    assert not len(st.take_shrinks())
    st.only_int4 = True
    with pytest.raises(ValueError):
        st.shrink_blocks([0], 2)


@pytest.mark.parametrize("mem_bits", [4, 6])
def test_pressure_uses_int2_only_when_int4_cannot_open(mem_bits):
    """Writing everything at INT8 fills the budget with INT8 and INT4: nothing is pushed to INT2."""
    shape = SHAPES[0]
    n = 12
    (st,), _ = layers(shape, mem_bits, n)
    k, v = data(shape, n, 6)
    for b in range(n):
        sl = slice(b * 64, (b + 1) * 64)
        st.write(k[sl], v[sl], torch.arange(b * 64, (b + 1) * 64, device=DEVICE), 8)
    tiers = st._tag_h.tolist()
    assert st.demoted_blocks == 0 and 2 not in tiers
    if mem_bits == 6:
        assert np.mean(tiers) == 6 and tiers == [4] * 6 + [8] * 6  # the oldest shrank
    assert torch.equal(st.tag.cpu(), torch.from_numpy(st._tag_h))


def test_shrink_takes_a_tier_per_block():
    shape = SHAPES[0]
    (st,), _ = layers(shape, 8, 4)
    k, v = data(shape, 4, 7)
    st.write(k, v, torch.arange(4 * 64, device=DEVICE), 8)
    for blocks, bits in (([0, 1], [4]), ([0, 0], [4, 2]), ([0, 1], [4, 8]), ([0, 9], [4, 4])):
        with pytest.raises(ValueError):
            st.shrink_blocks(blocks, bits)
    assert st._tag_h.tolist() == [8] * 4 and not len(st.take_shrinks())  # a bad list changes nothing
    st.shrink_blocks([], [])
    st.shrink_blocks([3, 0, 2], [2, 4, 2])
    shrink.flush([st])
    for b, tiers in enumerate(([8, 4], [8], [8, 2], [8, 2])):
        check(st, shape, b, k[b * 64 : (b + 1) * 64], v[b * 64 : (b + 1) * 64], tiers)


@pytest.mark.parametrize("enough", [True, False])
def test_policy_picks_what_shrinks_when_memory_runs_out(enough):
    """INT4's memory, INT8 writes: the policy keeps the first block at INT8 and pays with two INT2 blocks."""
    shape, n = SHAPES[0], 6
    (st,), _ = layers(shape, 4, n)
    k, v = data(shape, n, 8)
    asked = []

    def policy(store, chunks, candidates):
        asked.append((chunks, candidates.tolist()))
        pick, freed = [], 0
        for b in candidates[candidates != 0].tolist():  # INT8 -> INT2 frees 3 chunks, INT4 -> INT2 one
            if freed >= chunks or not enough:
                break
            freed += NEXTRA[int(store._tag_h[b])]
            pick.append(b)
        return pick, [2] * len(pick)

    st.choose_shrinks = policy
    for b in range(n):
        sl = slice(b * 64, (b + 1) * 64)
        st.write(k[sl], v[sl], torch.arange(b * 64, (b + 1) * 64, device=DEVICE), 8)
    assert asked[0] == (3, [0, 1])  # blocks 0 and 1 took all 6 chunks; block 2 is being written
    assert st.tiers_in_sync()
    if enough:
        assert st._tag_h.tolist() == [8, 2, 2, 2, 2, 8]
        for b in (0, 5):
            check(st, shape, b, k[b * 64 : (b + 1) * 64], v[b * 64 : (b + 1) * 64], [8])
    else:  # it freed nothing: oldest-first takes over, and nothing falls to INT2
        assert st._tag_h[0] == 4 and st.demoted_blocks == 0


def test_policy_cannot_shrink_a_block_being_written():
    (st,), _ = layers(SHAPES[0], 4, 4)
    k, v = data(SHAPES[0], 3, 9)
    st.write(k[:128], v[:128], torch.arange(128, device=DEVICE), 8)
    st.choose_shrinks = lambda store, chunks, candidates: ([2], [4])
    with pytest.raises(ValueError):
        st.write(k[128:], v[128:], torch.arange(128, 192, device=DEVICE), 8)


@pytest.mark.parametrize("block_outer", [False, True])
def test_backend_step_runs_the_queued_shrinks(block_outer):
    """``EchoKVMetadataBuilder._plan``, the path vLLM takes: shrinks travel with the step's
    upload (longer than its reserved tail here) and run before the new blocks' writes."""
    pytest.importorskip("vllm")
    from echokv_vllm import backend

    shape, n = SHAPES[0], 6
    bs, kg = shape[2], shape[3]
    stores, _ = layers(shape, 6, n, count=3, block_outer=block_outer)  # 12 spare chunks: 4 blocks at INT8
    shared = stores[0].shared
    for st in stores[1:]:
        st.shared, st.planner, st.res_group, st.block_res = shared, shared.planner, shared.res_group, shared.block_res
    step = types.SimpleNamespace(
        shared=shared,
        _impls=[types.SimpleNamespace(store=st, controller=types.SimpleNamespace(bits=8)) for st in stores],
        _staging=backend._Staging(2 * bs, 2, 3 + kg, 8, torch.device(DEVICE)),
    )
    none = np.zeros(0, dtype=np.int64)
    kv = [data(shape, n, seed) for seed in range(len(stores))]
    for blocks in ([0], [1], [2], [3], [4], [5]):
        slots = torch.cat([b * bs + torch.arange(bs) for b in blocks])
        write, _, _ = backend.EchoKVMetadataBuilder._plan(step, slots, np.zeros(2, dtype=np.int64), (none, none, none))
        for st, (k, v) in zip(stores, kv):
            st.apply(write, k[slots], v[slots])
    # Blocks 4 and 5 need 6 chunks and find none free: the 3 oldest give 2 each.
    for st, (k, v) in zip(stores, kv):
        assert st.tiers_in_sync() and st.squeezed_blocks == 3 and st.demoted_blocks == 0
        for b in range(n):
            pick = slice(b * bs, (b + 1) * bs)
            check(st, shape, b, k[pick], v[pick], [8, 4] if b < 3 else [8])


@pytest.mark.parametrize("mem_bits,steps", [(2, 40), (4, 120), (6, 120), (8, 60)])
def test_random_traffic_never_mixes_up_chunks(mem_bits, steps):
    """Three layers, random prefills, decodes, block reuse, tiers and explicit shrinks. After every
    step each chunk has one owner, and contents equal the round trips each block went through."""
    shape = SHAPES[0]
    h, d, bs, kg, _ = shape
    n = 10
    stores, _ = layers(shape, mem_bits, n, count=3)
    rng = np.random.default_rng(mem_bits)
    fill = np.zeros(n, dtype=int)
    keys = [torch.zeros(n, bs, h, d, device=DEVICE) for _ in stores]
    vals = [torch.zeros(n, bs, h, d, device=DEVICE) for _ in stores]
    history = [track(st) for st in stores]
    for step in range(steps):
        rows = []
        for b in rng.choice(n, size=rng.integers(1, 4), replace=False):
            fill[b] %= bs  # a full block is reused by another request
            m = min(int(rng.choice([1, 40, bs, bs] if fill[b] == 0 else [1, 5, bs])), bs - fill[b])
            rows.append(b * bs + np.arange(fill[b], fill[b] + m))
            fill[b] += m
        at = torch.from_numpy(np.concatenate(rows)).to(DEVICE)
        for i, st in enumerate(stores):
            k, v = data(shape, 3, 1000 * step + i)
            k, v = k[: at.numel()], v[: at.numel()]
            keys[i][at // bs, at % bs], vals[i][at // bs, at % bs] = k, v
            st.write(k, v, at, int(rng.choice([2, 4, 8, 8])))
            full = [b for b in st.shared.full_blocks_lru().tolist() if st._tag_h[b] > 2]
            if full and rng.random() < 0.3:
                b = int(rng.choice(full))
                st.shrink_blocks([b], 2 if st._tag_h[b] == 4 else int(rng.choice([2, 4])))
                # Now, or together with the next step's writes.
                if rng.random() < 0.5:
                    shrink.flush(stores)
            kc = st.layout.chunks_per_page
            owned = [c for b in range(n) for c in st._table_h[b, : NEXTRA[int(st._tag_h[b])]].tolist()]
            assert sorted(owned + st._free) == [c for c in range(n * kc) if c % kc]
        if step % 10 == 9:
            shrink.flush(stores)
            for i, st in enumerate(stores):
                assert torch.equal(st.tag.cpu(), torch.from_numpy(st._tag_h))
                for b in np.flatnonzero(fill == bs).tolist():
                    check(st, shape, b, keys[i][b], vals[i][b], history[i][b])
    if mem_bits in (4, 6):
        assert all(st.squeezed_blocks and st.demoted_blocks for st in stores)


def track(st) -> dict[int, list[int]]:
    """Record the tiers each block's contents go through: opened at, then every shrink the device runs."""
    tiers: dict[int, list[int]] = {}
    open_blocks, take = st.open_blocks, st.take_shrinks

    def opened(*a, **kw):
        blocks, headers = open_blocks(*a, **kw)
        tiers.update({b: [int(t)] for b, t in zip(blocks.tolist(), headers[:, 0])})
        return blocks, headers

    def taken():
        ops = take()
        for b, old, new in ops.tolist():
            assert tiers[b][-1] == old
            tiers[b].append(new)
        return ops

    st.open_blocks, st.take_shrinks = opened, taken
    return tiers
