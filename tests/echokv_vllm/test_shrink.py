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
from echokv_vllm.capacity import set_limit
from echokv_vllm.pool import NEXTRA
from echokv_vllm.tiered_cache import TieredLayout, new_stores, write_layers

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRITON_OK = HAS_TRITON and (DEVICE == "cuda" or os.environ.get("TRITON_INTERPRET") == "1")

SHAPES = [  # h, d, bs, k_group, v_group
    (2, 64, 64, 32, 32),
    (8, 128, 64, 32, 32),  # Llama-3.1-8B
    (1, 128, 32, 16, 64),
    (3, 32, 128, 64, 16),
]


def layers(shape, mem_bits, num_blocks, count=1):
    """``count`` layers sharing one buffer and one chunk pool, and the buffer."""
    h, d, bs, kg, vg = shape
    layout = TieredLayout(num_kv_heads=h, head_size=d, block_size=bs, mem_bits=mem_bits, k_group=kg, v_group=vg)
    stores = new_stores(layout, num_blocks, count, residual_slots=16, device=DEVICE)
    return stores, stores[0]._bytes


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
    assert int(store.tag[b]) == int(store.tiers[b]) == tiers[-1]
    for got, want in zip(contents(store, b), round_trips(shape, k, v, tiers)):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("old,new", [(8, 4), (8, 2), (4, 2)])
@pytest.mark.parametrize("shape", SHAPES)
def test_shrink_matches_oracle_and_touches_nothing_else(shape, old, new):
    bs = shape[2]
    (st,), buf = layers(shape, 8, 6)
    k, v = data(shape, 6, 0)
    order = torch.tensor([4, 1, 5, 0, 3, 2], device=DEVICE)  # chunks end up in other blocks' pages
    for b in order.tolist():
        st.write(k[b * bs : (b + 1) * bs], v[b * bs : (b + 1) * bs], b * bs + torch.arange(bs, device=DEVICE), old)
    before, free = buf.clone(), st.pool.free
    st.shrink_blocks([1, 4], new)
    assert st.pool.free == free + 2 * (NEXTRA[old] - NEXTRA[new])
    assert torch.equal(buf, before)  # queued only
    shrink.flush([st])
    for b in range(6):
        check(st, shape, b, k[b * bs : (b + 1) * bs], v[b * bs : (b + 1) * bs], [old, new] if b in (1, 4) else [old])
    # Only the two blocks' own pages and the one pool chunk each keeps have changed.
    L = st.layout
    allowed = torch.zeros_like(buf, dtype=torch.bool)
    start = st.pool_off * 64
    for b in (1, 4):
        allowed[b * L.page_bytes : (b + 1) * L.page_bytes] = True
        if new == 4:
            c = start + int(st.pool.table[0, b, 0]) * L.chunk_bytes
            allowed[c : c + L.chunk_bytes] = True
    assert not ((buf != before) & ~allowed).any()
    # The sealed mask and chunk table of a page header survive.
    assert torch.equal(st.header[:, 1:], before[: 6 * L.page_bytes].view(6, -1)[:, 1:16])


@pytest.mark.parametrize("mem_bits", [3.5, 4, 6, 8])
def test_all_layers_in_one_batch(mem_bits):
    """Layers shrink different blocks to different tiers in one batch, split over several launches."""
    shape = SHAPES[0]
    bs = shape[2]
    stores, _ = layers(shape, mem_bits, 9, count=3)
    pool = stores[0].pool
    tiers = [[8, 4, 2][:: 1 if i % 2 else -1] for i in range(3)]
    plan = {}
    for b in range(4):
        kv = [data(shape, 1, 10 * i + b) for i in range(3)]
        write_layers(stores, *zip(*kv), b * bs + torch.arange(bs, device=DEVICE), [8 if (b + i) % 3 == 0 else 4 for i in range(3)])
        for i, st in enumerate(stores):
            old, new = int(st.tiers[b]), tiers[i][b % 3]
            plan[i, b] = (*kv[i], [old, new] if new < old else [old])
    assert not pool.squeezed.any() and not pool.demoted.any()
    todo = [(i, b, ts[1]) for (i, b), (_, _, ts) in plan.items() if len(ts) == 2]
    pool.shrink(*zip(*todo))
    batch = shrink.collect(stores)
    assert len(batch.rows) == len(todo) >= 4
    L = stores[0].layout
    entry = L.offsets["data"] - L.offsets["v_stats"] + 2 * L.chunk_bytes
    with mock.patch.object(shrink, "SCRATCH_BYTES", 2 * entry):
        shrink.apply(batch)
    for (i, b), (k, v, ts) in plan.items():
        check(stores[i], shape, b, k, v, ts)
    assert shrink.collect(stores) is None


@pytest.mark.skipif(not TRITON_OK, reason="needs CUDA or TRITON_INTERPRET=1")
@pytest.mark.parametrize("shape", SHAPES)
def test_triton_writes_the_same_bytes_as_pytorch(shape):
    bs = shape[2]
    out = []
    for off in ("0", "1"):
        (st,), buf = layers(shape, 6, 5)
        buf[st.pages.numel() :].zero_()
        k, v = data(shape, 3, 1)
        k[0, 0, 0], v[1, 0, 1] = 60000.0, -60000.0  # near fp16's limit
        v[2] = 1.25  # constant groups: the smallest scale
        st.write(k, v, torch.arange(3 * bs, device=DEVICE), 8)
        st.shrink_blocks([0, 2], 4)
        st.shrink_blocks([1], 2)
        with mock.patch.dict(os.environ, ECHOKV_DISABLE_TRITON=off):
            shrink.flush([st])
        assert st.tiers[:3].tolist() == [4, 2, 4]
        out.append((st.header.clone(), *(contents(st, b) for b in range(3)), st.k_scale[:3], st.v_scale[:3], st._bytes[st.pool_off * 64 :]))
    for a, b in zip(*out):
        for x, y in zip(a, b) if isinstance(a, tuple) else [(a, b)]:
            assert torch.equal(x, y)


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
    assert st.pool.free == st.pool.size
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
    assert st.pool.free == st.pool.size - 3 and not len(st.pool.take_shrinks())


def test_shrink_rejects_blocks_it_cannot_shrink():
    (st,), _ = layers(SHAPES[0], 6, 4)
    k, v = data(SHAPES[0], 2, 5)
    st.write(k[:100], v[:100], torch.arange(100, device=DEVICE), 4)
    for blocks, bits in (([1], 2), ([0], 4), ([2], 2), ([0], 8), ([-1], 2), ([4], 2)):  # open, not above, empty, ...
        with pytest.raises(ValueError):
            st.shrink_blocks(blocks, bits)
    assert not len(st.pool.take_shrinks())
    for args in ((1, 0, 2), ([0, 0], [0], [2, 2, 2])):  # no such layer, lists that do not match
        with pytest.raises(ValueError):
            st.pool.shrink(*args)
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
    tiers = st.tiers.tolist()
    assert st.demoted_blocks == 0 and 2 not in tiers
    if mem_bits == 6:
        assert np.mean(tiers) == 6 and tiers == [4] * 6 + [8] * 6  # the oldest shrank
    assert torch.equal(st.tag.cpu(), torch.from_numpy(st.tiers))


def test_shrink_takes_a_tier_per_block():
    shape = SHAPES[0]
    (st,), _ = layers(shape, 8, 4)
    k, v = data(shape, 4, 7)
    st.write(k, v, torch.arange(4 * 64, device=DEVICE), 8)
    for blocks, bits in (([0, 1, 2], [4, 4]), ([0, 0], [4, 2]), ([0, 1], [4, 8]), ([0, 9], [4, 4])):
        with pytest.raises(ValueError):
            st.shrink_blocks(blocks, bits)
    assert st.tiers.tolist() == [8] * 4 and not len(st.pool.take_shrinks())  # a bad list changes nothing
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

    def policy(pool, chunks):
        candidates = pool.candidates()
        asked.append((chunks, candidates.tolist()))
        pick, freed = [], 0
        for b in candidates[candidates != 0].tolist():  # INT8 -> INT2 frees 3 chunks, INT4 -> INT2 one
            if freed >= chunks or not enough:
                break
            freed += NEXTRA[pool.tag[0, b]]
            pick.append(b)
        return 0, pick, 2

    st.pool.policy = policy
    for b in range(n):
        sl = slice(b * 64, (b + 1) * 64)
        st.write(k[sl], v[sl], torch.arange(b * 64, (b + 1) * 64, device=DEVICE), 8)
    assert asked[0] == (3, [0, 1])  # blocks 0 and 1 took all 6 chunks; block 2 is being written
    assert st.tiers_in_sync()
    if enough:
        assert st.tiers.tolist() == [8, 2, 2, 2, 2, 8]
        for b in (0, 5):
            check(st, shape, b, k[b * 64 : (b + 1) * 64], v[b * 64 : (b + 1) * 64], [8])
    else:  # it freed nothing: the built-in rule takes over, and nothing falls to INT2
        assert st.tiers[0] == 4 and st.demoted_blocks == 0


def test_policy_cannot_shrink_a_block_being_written():
    (st,), _ = layers(SHAPES[0], 4, 4)
    k, v = data(SHAPES[0], 3, 9)
    st.write(k[:128], v[:128], torch.arange(128, device=DEVICE), 8)
    st.pool.policy = lambda pool, chunks: (0, [2], [4])
    with pytest.raises(ValueError):
        st.write(k[128:], v[128:], torch.arange(128, 192, device=DEVICE), 8)


def test_backend_step_runs_the_queued_shrinks():
    """``EchoKVMetadataBuilder._plan``, the path vLLM takes: shrinks travel with the step's
    upload (longer than its reserved tail here) and run before the new blocks' writes."""
    pytest.importorskip("vllm")
    from echokv_vllm import backend

    shape, n = SHAPES[0], 6
    bs, kg = shape[2], shape[3]
    stores, _ = layers(shape, 6, n, count=3)  # 12 spare chunks per layer: 4 blocks at INT8
    step = types.SimpleNamespace(
        shared=stores[0].shared,
        _impls=[types.SimpleNamespace(store=st, controller=types.SimpleNamespace(bits=8)) for st in stores],
        _staging=backend._Staging(2 * bs, 2, 3 + kg, 8, torch.device(DEVICE)),
    )
    none = np.zeros(0, dtype=np.int64)
    kv = [data(shape, n, seed) for seed in range(len(stores))]
    for b in range(n):
        slots = b * bs + torch.arange(bs)
        write, _, _ = backend.EchoKVMetadataBuilder._plan(step, slots, np.zeros(2, dtype=np.int64), (none, none, none))
        for st, (k, v) in zip(stores, kv):
            st.apply(write, k[slots], v[slots])
    # Blocks 4 and 5 need 6 chunks in each layer and find none free: 9 of the oldest give 2 each.
    assert sum(st.squeezed_blocks for st in stores) == 9
    for st, (k, v) in zip(stores, kv):
        assert st.tiers_in_sync() and st.demoted_blocks == 0
        for b in range(n):
            pick = slice(b * bs, (b + 1) * bs)
            check(st, shape, b, k[pick], v[pick], [8, 4] if st.tiers[b] == 4 else [8])
        assert st.tiers[5] == 8


@pytest.mark.parametrize("mem_bits,priced,steps", [(2, False, 40), (3, True, 120), (3.5, False, 120), (4, True, 120), (6, False, 120), (8, False, 60),
                                                   (2, True, "lend"), (3, True, "lend"), (4, False, "lend")])
def test_random_traffic_never_mixes_up_chunks(mem_bits, priced, steps):
    """Three layers, random prefills, decodes, block reuse, tiers and explicit shrinks. After every
    step each chunk has one owner, and contents equal the round trips each block went through. "lend": the top blocks lend their pages and get them back, in between."""
    lending, steps = steps == "lend", 150 if steps == "lend" else steps
    shape = SHAPES[0]
    h, d, bs, kg, _ = shape
    n = 10
    stores, _ = layers(shape, mem_bits, n, count=3)
    pool = stores[0].pool
    pool.priced = priced
    pool.slack = 2
    rng = np.random.default_rng(int(mem_bits * 2))
    fill = np.zeros(n, dtype=int)
    keys = [torch.zeros(n, bs, h, d, device=DEVICE) for _ in stores]
    vals = [torch.zeros(n, bs, h, d, device=DEVICE) for _ in stores]
    history = track(pool)
    size, moved, refused = pool.size, 0, 0
    chunks_lent = lambda: [c for i in range(3) for c in range(-pool.before, 0)
                           if (c - (i - 3) * n * L.page_bytes / L.chunk_bytes) >= pool.limit * L.page_bytes / L.chunk_bytes
                           and c + 1 <= (i - 2) * n * L.page_bytes / L.chunk_bytes]
    L = stores[0].layout
    for step in range(steps):
        if lending and rng.random() < 0.4:
            limit = int(rng.integers(4, n + 1))
            before = pool.table.copy()
            refused += not (ok := set_limit(stores, limit))
            assert ok or (limit > pool.limit and np.array_equal(before, pool.table))
            moved += (before != pool.table).sum()
            fill[pool.limit :] = 0
            assert pool.size == size + len(chunks_lent()) and all(st.tiers_in_sync() for st in stores if ok)
            assert not pool.tag[:, pool.limit :].any() and not (pool.shared.block_res[pool.limit :] >= 0).any()
        rows = []
        for b in rng.choice(pool.limit, size=rng.integers(1, 4), replace=False):
            fill[b] %= bs  # a full block is reused by another request
            m = min(int(rng.choice([1, 40, bs, bs] if fill[b] == 0 else [1, 5, bs])), bs - fill[b])
            rows.append(b * bs + np.arange(fill[b], fill[b] + m))
            fill[b] += m
        at = torch.from_numpy(np.concatenate(rows)).to(DEVICE)
        ks, vs = [], []
        for i in range(len(stores)):
            k, v = data(shape, 3, 1000 * step + i)
            ks.append(k[: at.numel()])
            vs.append(v[: at.numel()])
            keys[i][at // bs, at % bs], vals[i][at // bs, at % bs] = ks[i], vs[i]
        count = rng.integers(1, 40, size=n)
        index = (rng.random(n) * count).astype(int)
        pool.refresh(np.arange(n), index, count)  # blocks sit anywhere
        write_layers(stores, ks, vs, at, rng.choice([2, 4, 8, 8], size=len(stores)))
        ls, bs_ = np.nonzero((pool.tag > 2) & pool.shared.full_blocks())
        if ls.size and rng.random() < 0.3:
            j = rng.integers(ls.size)
            pool.shrink(ls[j], [bs_[j]], 2 if pool.tag[ls[j], bs_[j]] == 4 else int(rng.choice([2, 4])))
            # Now, or together with the next step's writes.
            if rng.random() < 0.5:
                shrink.flush(stores)
        owned = pool.table[np.arange(3) < NEXTRA[pool.tag][:, :, None]].tolist()
        assert sorted(owned + pool._stack[: pool.free].tolist()) == chunks_lent() + list(range(size))
        if step % 10 == 9:
            shrink.flush(stores)
            for i, st in enumerate(stores):
                assert st.tiers_in_sync()
                for b in np.flatnonzero(fill == bs).tolist():
                    check(st, shape, b, keys[i][b], vals[i][b], history[i, b])
    if lending:
        assert moved > 10
    elif 2 < mem_bits < 8:
        assert pool.demoted.any() and (priced or pool.squeezed.any())  # by price, blocks open where they belong


def track(pool) -> dict[tuple[int, int], list[int]]:
    """Record the tiers each block's contents go through: opened at, then every shrink the device runs."""
    tiers: dict[tuple[int, int], list[int]] = {}
    open_, take = pool.open, pool.take_shrinks

    def opened(blocks, *a, **kw):
        headers = open_(blocks, *a, **kw)
        tiers.update({(i, b): [int(headers[i, j, 0])] for i in range(pool.layers) for j, b in enumerate(blocks.tolist())})
        return headers

    def taken():
        ops = take()
        for i, b, old, new in ops.tolist():
            assert tiers[i, b][-1] == old
            tiers[i, b].append(new)
        return ops

    pool.open, pool.take_shrinks = opened, taken
    return tiers
