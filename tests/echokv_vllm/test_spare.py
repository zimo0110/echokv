"""Spare copies on the host: blocks get back exactly what they gave up, and only when it is worth it.

The oracle for the data is ``quant``'s round trip, as in test_shrink.py; the copies move through the same torch code on
every device, the shrinks through the Triton kernels where they run."""

import numpy as np
import pytest
import torch

from echokv_vllm.capacity import set_limit
from echokv_vllm.config import load_config
from echokv_vllm.kernels import shrink
from echokv_vllm.pool import MARGIN, NEXTRA, P42, P84
from echokv_vllm.spare import requantize
from echokv_vllm.tiered_cache import TieredLayout, new_stores, write_layers

from test_shrink import DEVICE, SHAPES, check, data, round_trips


def make(shape, bits, n, layers=1, host=2**24, **kw):
    h, d, bs, kg, vg = shape
    layout = TieredLayout(num_kv_heads=h, head_size=d, block_size=bs, mem_bits=bits, k_group=kg, v_group=vg)
    return new_stores(layout, n, layers, residual_slots=16, device=DEVICE, host_bytes=host, **kw)


def write(stores, shape, b, kv, tier):
    write_layers(stores, *zip(*kv), b * shape[2] + torch.arange(shape[2], device=DEVICE), tier)


def in_use(pool, blocks, count=None):
    """Tell the pool that running requests hold ``blocks`` (one request)."""
    pool.shared.planner.step += 1
    b = np.asarray(blocks)
    pool.refresh(b, np.arange(b.size), np.full(b.size, count or b.size))


NONE = np.zeros(0, dtype=np.int64)


@pytest.mark.parametrize("path", [(4, 2), (8, 2), (8, 4, 2)])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_block_gets_back_what_it_gave_up(shape, path):
    """Bit for bit; of an INT8 block, what shrinking it to INT4 would have left. Nothing else changes."""
    stores = make(shape, 8, 6, layers=2)
    pool, kv = stores[0].pool, {}
    for b in (4, 1, 5, 0, 3, 2):  # chunks end up in other blocks' pages
        kv[b] = [data(shape, 1, 10 * i + b) for i in range(2)]
        write(stores, shape, b, kv[b], path[0])
    for tier in path[1:]:
        pool.shrink([0, 1, 1], [1, 4, 2], tier)
        shrink.flush(stores)
    before = stores[0]._bytes.clone()
    in_use(pool, range(6))
    assert pool.grow(NONE) == 3
    assert torch.equal(stores[0]._bytes, before)  # decided, not moved yet
    shrink.grow(stores)
    changed = {(0, 1), (1, 4), (1, 2)}
    for i, st in enumerate(stores):
        assert st.tiers_in_sync()
        for b in range(6):
            want = [path[0]] if (i, b) not in changed or path[0] == 4 else [8, 4]
            check(st, shape, b, *kv[b][i], want)
    assert pool.spare.restored == 3 and int(pool.grown.sum()) == 3


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("old,new", [(8, 4), (8, 2), (4, 2)])
def test_requantized_copies_equal_shrunk_blocks(shape, old, new):
    stores = make(shape, 8, 4)
    st, sp = stores[0], stores[0].pool.spare
    k, v = data(shape, 4, 3)
    k[0, 0, 0], v[1, 0, 1] = 60000.0, -60000.0
    st.write(k, v, torch.arange(4 * shape[2], device=DEVICE), old)
    pages, chunks = sp._views(st)

    def stored(bits):
        ids = torch.from_numpy(st.pool.table[0, :, : bits // 2 - 1].reshape(-1)).long().to(DEVICE) + st.pool.before
        return torch.cat([pages, chunks[ids].view(4, -1)], 1)

    want = requantize(st.layout, stored(old), old, new)
    st.shrink_blocks(range(4), new)
    shrink.flush(stores)
    assert torch.equal(stored(new), want)


@pytest.mark.parametrize("seed", range(4))
def test_random_traffic_keeps_every_block_right(seed):
    """Requests come, shrink, are reused, read again; pages are lent and returned; the ring is far too small for everything.
    Every block always holds the round trip of its data through exactly the tiers it has been through."""
    shape, n, L, rng = SHAPES[0], 24, 2, np.random.default_rng(seed)
    stores = make(shape, 2.75, n, layers=L, host=32 * 10240, priced=True)
    pool, truth, moved = stores[0].pool, {}, 0
    order = list(range(n))

    def note():
        """rec: K, V, tiers gone through since the one it stands on. After every flush, or a step in between is missed."""
        nonlocal moved
        for (l, x), (_, _, path) in truth.items():
            now = int(pool.on_device[l, x])
            if now > path[-1]:
                moved += 1
                while path and path[-1] < now:
                    path.pop()
            if not path or now < path[-1]:
                path.append(now)

    for t in range(200):
        limit = pool.limit
        if t % 15 == 14:
            set_limit(stores, int(rng.integers(n // 2, n + 1)))
            truth = {(l, b): x for (l, b), x in truth.items() if b < pool.limit}
            note()
        order = [b for b in order if b < pool.limit] + [b for b in range(limit, pool.limit)]
        b = order.pop(0)
        order.append(b)
        kv = [data(shape, 1, 1000 * t + i) for i in range(L)]
        truth = {(l, x): rec for (l, x), rec in truth.items() if x != b}
        write(stores, shape, b, kv, 8)  # priced: opens at what the market says
        note()
        for l in range(L):
            truth[l, b] = [*kv[l], [int(pool.tag[l, b])]]
        live = rng.choice(order, size=min(len(order), 6), replace=False)
        in_use(pool, live, 40)
        pool._rescore(np.arange(n))
        pool.hold(live[:2], 2)
        pool.grow(np.array([b]), among=live[:2])
        pool.grow(np.array([b]), most=6)
        shrink.flush(stores)
        shrink.grow(stores)
        assert pool.free >= 0 and pool.free + int(NEXTRA[pool.tag].sum()) == pool.size
        held = np.concatenate([pool.table[np.arange(3) < NEXTRA[pool.tag][:, :, None]], pool._stack[: pool.free]])
        assert np.unique(held).size == held.size == pool.size
        note()
        for (l, x), (k, v, path) in truth.items():
            for got, want in zip(gathered(stores[l], x, shape), round_trips(shape, k, v, path)):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        assert all(st.tiers_in_sync() for st in stores)
    assert moved > 10 and pool.spare.head > 2 * pool.spare.size  # precision came back, and the ring went round


def gathered(st, b, shape):
    pos = torch.arange(shape[2], device=DEVICE)
    return st.gather(torch.full((shape[2],), b, device=DEVICE), pos)


def fill(bits=3, n=16, **kw):
    """A full cache of one layer: every block written at INT4, then shrunk by the last ones as far as the budget needs."""
    shape = (1, 64, 64, 32, 32)
    stores = make(shape, bits, n, **kw)
    for b in range(n):
        write(stores, shape, b, [data(shape, 1, b)], 4)
    return stores, stores[0].pool


def test_growing_pays_with_cheaper_blocks_only():
    stores, pool = fill()
    in_use(pool, range(16), 16)
    low = np.flatnonzero(pool.tag[0] == 2)
    assert low.size >= 6 and pool.free <= pool.slack + 2
    pool.grow(NONE)  # (their places have changed)
    assert pool.grow(NONE) == 0  # what was given up was the cheapest
    low = np.flatnonzero(pool.tag[0] == 2)
    pool.hold(low[:3], 5)  # now a prompt reads them
    before = pool.tag[0].copy()
    assert pool.grow(NONE, among=low[:3]) == 3
    paid = np.flatnonzero(pool.tag[0] < before)
    assert set(pool.tag[0, low[:3]]) == {4} and paid.size
    level = pool._levels(np.arange(16))[0]
    assert P42[level[paid]].max() * MARGIN <= P42[pool._last_levels(pool._levels(low[:3]), low[:3])[0]].min()
    shrink.flush(stores)
    shrink.grow(stores)
    assert stores[0].tiers_in_sync()
    assert pool.grow(NONE) == 0  # and nobody trades back at once


def test_finished_requests_get_nothing_and_room_is_used():
    stores, pool = fill()
    low = np.flatnonzero(pool.tag[0] == 2)
    in_use(pool, [15])  # the rest have finished
    set_limit(stores, 12)  # room: four pages become chunks
    assert pool.grow(NONE) == 0
    in_use(pool, range(12))
    want = np.flatnonzero((pool.tag[0] == 2) & (pool.spare.available()[0] > 2))
    assert want.size >= 4
    assert pool.grow(NONE, most=2) == 2
    pool.grow(NONE)
    assert (pool.tag[0, want] >= 4).all()


def test_copies_die_with_the_block_and_the_ring_runs_over():
    stores, pool = fill(host=2**19)
    sp = pool.spare
    low = np.flatnonzero(sp.available()[0])
    assert low.size
    write(stores, (1, 64, 64, 32, 32), int(low[0]), [data((1, 64, 64, 32, 32), 1, 99)], 4)
    assert sp.available()[0, low[0]] == 0
    at = sp.at.copy()
    n = sp.size // sp.entry(8)
    sp.plan_saves(np.zeros(n, dtype=np.int64), np.arange(n) % 2, np.full(n, 8), 2)  # at most a quarter of the ring in one step
    assert sp.skipped > 0 and sp.head - at.max() < sp.size // 2


def test_a_step_never_overwrites_what_growing_may_have_promised():
    """Wherever the ring stands: one step's copies stay within a quarter of it, whole, and off each other."""
    sp, rng = make(SHAPES[0], 4, 64, host=40 * 18432)[0].pool.spare, np.random.default_rng(0)
    for _ in range(300):
        promised, bs = sp.available()[0] > 0, rng.permutation(64)[: rng.integers(1, 40)]
        at, start = sp.at[0].copy(), sp.head
        old = rng.choice([4, 8], bs.size)
        sp.tier[0, bs[::2]] = 0
        ends = [(pos % sp.size, pos % sp.size + i.size * sp.entry(4)) for _, i, pos in sp.plan_saves(np.zeros_like(bs), bs, old, 2)]
        assert sp.head - start <= sp.size // 4 + sp.entry(8) and all(b <= sp.size for _, b in ends)
        assert (at[promised] + sp.entry(8) <= sp.head).all() and (at[promised] >= sp.head - sp.size).all()
    assert sp.head > 5 * sp.size


def test_the_host_holds_no_more_than_int4():
    """A block passes 8, 4 and 2 bits and is then dropped by vLLM: one copy, at INT4. (INT8 ones pushed older documents out.)"""
    stores = make(SHAPES[0], 8, 4)
    st, pool = stores[0], stores[0].pool
    sp = pool.spare
    write(stores, SHAPES[0], 0, [data(SHAPES[0], 1, 0)], 8)
    for tier, copies in (4, 0), (2, 1):
        pool.shrink(0, [0], tier)
        shrink.flush(stores)
        assert sp.saved == copies
    sp.evict(st, np.array([0]), np.array([0]))
    sp.end_step()
    assert sp.saved == 1 and sp.bytes_out == sp.entry(4) and sp.tiers_of([0]).tolist() == [[4]]


def test_setting(monkeypatch):
    monkeypatch.setenv("ECHOKV_HOST_GIB", "2")
    with pytest.raises(ValueError):
        load_config()  # tiers not chosen by price
    monkeypatch.setenv("ECHOKV_MEM_BITS", "3.5")
    assert load_config().host_gib == 2


def advance(path, now):
    """A block's tiers so far, after it went to ``now``: back up along them, or down."""
    while path and path[-1] < now:
        path.pop()
    if not path or now < path[-1]:
        path.append(now)


@pytest.mark.parametrize("only_int4", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_random_traffic_through_the_host(seed, only_int4):
    """Blocks are taken away and their content comes back in other blocks, often in the step that evicts from the same block, at
    whatever tier there is room for. A slot that the ring still promises holds the right data; the others are never offered."""
    shape, n, L, rng = SHAPES[0], 16, 2, np.random.default_rng(seed)
    h, d, bs, kg, vg = shape
    layout = TieredLayout(num_kv_heads=h, head_size=d, block_size=bs, mem_bits=4 if only_int4 else 3, k_group=kg, v_group=vg)
    kw = dict(only_int4=True) if only_int4 else dict(priced=True)
    stores = new_stores(layout, n, L, residual_slots=16, device=DEVICE, host_bytes=40 * 18432, **kw)
    pool, spare = stores[0].pool, stores[0].pool.spare
    kept, holds, slot_of, loads, fails, tiers = {}, {}, {}, 0, 0, set()  # content -> K, V, path of each layer; block -> content; -> slot
    for t in range(120):
        base, want = spare.head, None
        order = rng.permutation(n)
        old = [c for c in slot_of if c not in holds.values()]
        ready = [c for c in old if spare.tiers_of(np.array([slot_of[c]])).all()]
        fails += len(old) - len(ready)
        back = [ready[i] for i in rng.permutation(len(ready))[: rng.integers(0, 4)]]
        new, into = int(order[0]), order[1 : 1 + len(back)]
        gone = [int(b) for b in [new, *into] if int(b) in holds]
        if gone:
            slots = []
            for b in gone:
                c = holds.pop(b)
                slot_of.setdefault(c, len(slot_of))
                slots.append(slot_of[c])
            spare.evict(stores[0], np.array(gone), np.array(slots))
        pool.shared.planner.step += 1
        if back:
            pool.place(into, np.arange(into.size), np.full(into.size, 9))
            want = (into, np.array([slot_of[c] for c in back]))
        kv = [data(shape, 1, 1000 * t + i) for i in range(L)]
        write_layers(stores, *zip(*kv), new * bs + torch.arange(bs, device=DEVICE), 4 if only_int4 else 8, load=want)
        spare.end_step()
        assert spare.head <= base + spare.size // 4
        kept[t] = [[*kv[l], []] for l in range(L)]
        holds[new] = t
        for b, c in zip(into.tolist(), back):
            holds[b] = c
            loads += 1
            for l, (_, _, path) in enumerate(kept[c]):
                advance(path, int(spare.tier[l, b]))  # straight from the copy, whatever the block was last

        def note():
            for b, c in holds.items():
                for l, (_, _, path) in enumerate(kept[c]):
                    advance(path, int(pool.on_device[l, b]))

        note()
        if not only_int4:
            in_use(pool, rng.permutation(list(holds))[:4], 40)
            pool._rescore(np.arange(n))
            pool.grow(NONE)
            shrink.flush(stores)
            shrink.grow(stores)
            assert pool.free + int(NEXTRA[pool.tag].sum()) == pool.size
        assert all(st.tiers_in_sync() for st in stores)
        note()
        for b, c in holds.items():
            for l, (k, v, path) in enumerate(kept[c]):
                tiers.add(path[-1])
                for got, exact in zip(gathered(stores[l], b, shape), round_trips(shape, k, v, path)):
                    torch.testing.assert_close(got, exact, rtol=0, atol=0)
    assert loads > 60 and fails > 60 and spare.head > 3 * spare.size  # came back, was forgotten, and the ring went round
    assert tiers == ({4} if only_int4 else {2, 4, 8})


def test_loading_a_block_that_a_finished_request_left_half_written():
    """Its open K group must not be read in place of the loaded keys."""
    shape = SHAPES[0]
    bs = shape[2]
    stores = make(shape, 8, 4)
    kv = [data(shape, 1, 1)]
    write(stores, shape, 1, kv, 8)
    stores[0].pool.spare.evict(stores[0], np.array([1]), np.array([5]))
    stores[0].pool.spare.end_step()
    k, v = data(shape, 1, 2)
    write_layers(stores, [k[:5]], [v[:5]], 2 * bs + torch.arange(5, device=DEVICE), 8)
    assert int(stores[0].block_res[2]) >= 0
    k, v = data(shape, 1, 3)
    write_layers(stores, [k], [v], 3 * bs + torch.arange(bs, device=DEVICE), 8, load=(np.array([2]), np.array([5])))
    check(stores[0], shape, 2, *kv[0], [8, 4])
    check(stores[0], shape, 3, k, v, [8])
    # A block that is not completely stored is not kept, and a slot nobody filled holds nothing.
    write_layers(stores, [k[:5]], [v[:5]], torch.arange(5, device=DEVICE), 8)
    stores[0].pool.spare.evict(stores[0], np.array([0]), np.array([6]))
    assert not stores[0].pool.spare.tiers_of(np.array([6, 7, 900])).any()
    with pytest.raises(RuntimeError):
        write_layers(stores, [k], [v], bs + torch.arange(bs, device=DEVICE), 8, load=(np.array([0]), np.array([6])))


# -- real vLLM ------------------------------------------------------------------------------


def live_table(tmp_path) -> dict:
    """The generic table's shape, with live scores on: a prompt's blocks then come back whatever the table thinks of them."""
    static = np.tile(np.r_[50.0, 2.0 ** (-0.6 * np.arange(8))], (24, 2, 1)) / 2  # Qwen2.5-0.5B has 24 layers
    np.savez(tmp_path / "table.npz", scores=static.sum(1), static=static, gain=np.full((24, 2), 1e-3), w=[-4.5, 0.2, 0.5], block_size=64)
    return {"ECHOKV_SCORES": str(tmp_path / "table.npz"), "ECHOKV_LIVE": "1"}


@pytest.mark.slow
def test_a_cached_document_is_as_good_as_new_when_it_is_read_again(tmp_path):
    """Documents stay cached while other requests need the memory, then get a second question. Without copies the answers drift
    far from stock vLLM's; with copies they are about as close as on an INT4 server, which has a third more memory per token."""
    pytest.importorskip("vllm")
    from test_self_tuning import PRICED, drive, jobs, kl_to

    docs = [p + f for p, f in jobs(8)]
    first = [[d[:320], d[320:336]] for d in docs]
    # The second question of half of them is a single token: all else is cached, and the step looks like one that generates.
    second = [[d[:321], d[321:353]] if i % 2 else [d[:320] + docs[i - 1][400:404] + d[336:380], d[380:412]] for i, d in enumerate(docs)]
    a = {"mib": 20, "first": first, "second": second, "others": 7, "other_tokens": 420}
    env = {**PRICED, **live_table(tmp_path), "ECHOKV_MEM_BITS": "3"}
    res = drive(tmp_path, "again", {
        "stock": {**a, "mib": 200, "env": {"ECHOKV_ENABLE": "0"}}, "without": {**a, "env": env}, "with": {**a, "env": {**env, "ECHOKV_HOST_GIB": "0.05"}},
        "int4": {**a, "env": {"ECHOKV_ENABLE": "1", "ECHOKV_FIXED_BITS": "4"}},
    })
    part = lambda r, i: {"top": r["second"]["top"][i::2]}
    one = {k: kl_to(part(res["stock"], 1), part(res[k], 1)) for k in ("without", "with", "int4")}
    got = {k: kl_to(res["stock"]["second"], res[k]["second"]) for k in ("without", "with", "int4")}
    print("single token:", {k: round(1e3 * v, 2) for k, v in one.items()})
    print({k: round(1e3 * v, 2) for k, v in got.items()}, {k: (r["second"]["bits"], r["second"]["grown"], sum(r["second"]["cached"]), r["second"]["spare"]) for k, r in res.items()})
    assert sum(res["with"]["second"]["cached"]) == sum(res["without"]["second"]["cached"]) > 0
    assert res["with"]["second"]["grown"] > 0
    assert got["with"] < 0.2 * got["without"] and got["with"] < 1.25 * got["int4"] and one["with"] < 0.3 * one["without"]


@pytest.mark.slow
def test_running_requests_recover_when_others_finish(tmp_path):
    """Ten requests squeeze each other to 3 bits; six soon end. With copies the other four get their precision back and end up
    closer to stock vLLM; without, the damage stays although memory is free."""
    pytest.importorskip("vllm")
    from test_self_tuning import PRICED, drive, jobs, kl_to

    docs = [p + f for p, f in jobs(10)]
    first = [[d[:250], d[250:410]] if i < 4 else [d[:400], d[400:412]] for i, d in enumerate(docs)]
    a = {"mib": 12, "seqs": 10, "cache": False, "first": first, "second": first[:1], "others": 1, "other_tokens": 64,
         "max_num_batched_tokens": 640}  # all at once into an empty cache, many blocks would never have been better than INT2
    env = {**PRICED, **live_table(tmp_path), "ECHOKV_MEM_BITS": "3"}
    res = drive(tmp_path, "again", {
        "stock": {**a, "mib": 200, "env": {"ECHOKV_ENABLE": "0"}}, "without": {**a, "env": env}, "with": {**a, "env": {**env, "ECHOKV_HOST_GIB": "0.05"}},
    })
    late = lambda r: {"top": [t[-80:] for t in r["first"]["top"][:4]]}
    got = {k: kl_to(late(res["stock"]), late(res[k])) for k in ("without", "with")}
    print({k: round(1e3 * v, 2) for k, v in got.items()}, res["with"]["first"]["grown"], {k: r["first"]["bits"] for k, r in res.items()}, res["with"]["first"]["spare"])
    assert res["with"]["first"]["grown"] > 0 and got["with"] < 0.7 * got["without"]


@pytest.mark.slow
@pytest.mark.parametrize("mp", ["0", "1"])
def test_documents_come_back_after_vllm_dropped_them(tmp_path, mp):
    """So many other requests that no document stays on the GPU. With copies vLLM still counts them as cached, and the answers are
    as close to stock vLLM's as those of a server that reads the documents anew."""
    pytest.importorskip("vllm")
    from test_self_tuning import PRICED, drive, jobs, kl_to

    docs = [p + f for p, f in jobs(8)]
    first = [[d[:320], d[320:336]] for d in docs]
    second = [[d[:321], d[321:353]] if i % 2 else [d[:320] + docs[i - 1][400:404] + d[336:380], d[380:412]] for i, d in enumerate(docs)]
    a = {"mib": 20, "first": first, "second": second, "others": 24, "other_tokens": 420}
    env = {**PRICED, **live_table(tmp_path), "ECHOKV_MEM_BITS": "3", "VLLM_ENABLE_V1_MULTIPROCESSING": mp}
    int4 = {"ECHOKV_ENABLE": "1", "ECHOKV_FIXED_BITS": "4", "VLLM_ENABLE_V1_MULTIPROCESSING": mp}
    res = drive(tmp_path, "again", {
        "stock": {**a, "mib": 200, "env": {"ECHOKV_ENABLE": "0"}}, "without": {**a, "env": env},
        "with": {**a, "env": {**env, "ECHOKV_HOST_GIB": "0.1"}}, "int4": {**a, "env": {**int4, "ECHOKV_HOST_GIB": "0.1"}},
    })
    got = {k: kl_to(res["stock"]["second"], res[k]["second"]) for k in ("without", "with", "int4")}
    print({k: round(1e3 * v, 2) for k, v in got.items()}, {k: (r["second"]["cached"], r["second"]["host"], r["second"]["spare"]) for k, r in res.items()})
    assert not any(res["without"]["second"]["cached"])
    for k in ("with", "int4"):
        assert res[k]["second"]["cached"] == [320] * 8 and res[k]["second"]["host"]["tokens_found"] >= 8 * 320
        assert not any(res[k]["after_reset"])
    assert got["with"] < 1.5 * max(got["without"], got["int4"])
