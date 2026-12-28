"""Live scores: the energy kernel, its reference, and how the pool uses what they measure."""

import numpy as np
import pytest
import torch

from echokv_vllm.kernels import score
from echokv_vllm.pool import ChunkPool
from echokv_vllm.scores import CLASSES, load_live, load_scores
from echokv_vllm.write_plan import SharedState
from test_decode_kernel import DEVICE, TRITON_OK, build

CASES = [
    # h, gqa, d, bs, mem, context lengths, tier plan, rows per entry
    (2, 1, 64, 64, 8, [70, 200, 33], [8, 4, 2], 8),
    (8, 4, 128, 64, 8, [300, 130], [4, 8, 2], 8),  # Llama-3.1-8B
    (8, 4, 128, 64, 8, [300, 128, 17], [4, 2, 8], 1),  # decode queries
    (1, 2, 128, 32, 4, [97], [8, 8, 4], 3),
]


def inputs(case, seed=1):
    h, gqa, d, bs, mem, lens, plan, nq = case
    store, table, lens = build(h, d, bs, mem, lens, plan, seed=seed)
    g = torch.Generator().manual_seed(seed)
    q, o = (torch.randn(len(lens) * nq, h * gqa, d, generator=g).to(DEVICE) for _ in range(2))
    pos = torch.stack([torch.linspace(max(1, int(n) - 60), int(n), nq).round().long() for n in lens]).to(DEVICE)
    return store, q, o, table.long(), lens, pos


@pytest.mark.parametrize("case", CASES)
def test_reference_follows_the_definition(case):
    """Against the sums written out for one head, query and token at a time (docs/QUALITY_CONTRACT.md)."""
    store, q, o, table, lens, pos = inputs(case)
    h, gqa, d, bs, *_ = case
    got = score.block_energy_torch(store, q, o, table, lens, pos, d**-0.5)
    e, nq = 0, pos.shape[1]
    n, want = int(lens[e]), torch.zeros(2, table.shape[1])
    t = torch.arange(n, device=DEVICE)
    k, v = (x.float().cpu() for x in store.gather(table[e, t // bs], t % bs))
    for r in range(nq):
        for head in range(h * gqa):
            qh, oh, see = q[r, head].cpu(), o[r, head].cpu(), int(pos[e, r])
            a = torch.softmax(k[:see, head // gqa] @ qh * d**-0.5, 0)
            for i in range(see):
                blk, off = int(table[e, i // bs]), i % bs
                levels = 2 ** int(store.tag[blk]) - 1
                rv = store.v_scale[blk, off, head // gqa].float().cpu() * levels
                rk = store.k_scale[blk, off // 32, head // gqa].float().cpu() * levels
                slot = int(store.block_res[blk])
                if slot >= 0 and int(store.res_group[slot]) == off // 32:
                    rk = rk * 0
                w = float(a[i] ** 2) / nq
                want[0, i // bs] += w * float((qh**2 * rk**2).sum()) / 12 / d * float(((v[i, head // gqa] - oh) ** 2).sum())
                want[1, i // bs] += w * float((rv**2).sum()) * 32 / 12
    torch.testing.assert_close(got[:, e].cpu(), want, rtol=2e-3, atol=1e-6)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("scratch", [1, 2**26])
def test_kernel_matches_reference(case, scratch, monkeypatch):
    if not TRITON_OK:
        pytest.skip("needs CUDA or TRITON_INTERPRET=1")
    monkeypatch.setattr(score, "SCRATCH_BYTES", scratch)  # layer by layer, or all at once
    store, q, o, *rest = inputs(case)
    stores = store.pool.stores
    got = score.block_energy(stores, [q, q], [o, o], *rest, case[2] ** -0.5)
    assert got.shape == (2, 2, len(case[5]), rest[0].shape[1])
    want = torch.stack([score.block_energy_torch(st, q, o, *rest, case[2] ** -0.5) for st in stores])
    torch.testing.assert_close(got, want, rtol=2e-2, atol=1e-4 * float(want.max()))
    assert (want[:, :, 0] > 0).any()


# -- the pool ------------------------------------------------------------------

L, N, BS = 32, 24, 64
TABLE = "llama-3.1-8b-instruct"


def make(bits, live=True, n=N):
    shared = SharedState(n, BS, 32, 16, kref_window=32, device="cpu")
    pool = ChunkPool(shared, L, int((bits / 2 - 1) * L * n), load_scores(TABLE, L, BS), True,
                     live=load_live(TABLE, L, BS) if live else None)
    pool.slack = 0
    return pool


def write(pool, blocks, count):
    blocks = np.asarray(blocks)
    pool.place(blocks, np.arange(blocks.size), np.full(blocks.size, count))
    pool.shared.planner.step += 1
    pool.open(blocks, 8, protect=blocks)
    pool.shared.fill_h[blocks] = BS


def test_live_score_is_the_calibrated_blend():
    from evaluation.quality_contract.contract import blend, map_at

    z = np.load("evaluation/quality_contract/results/llama8_budget_calibration.npz")
    factor, power = load_live(TABLE, L, BS)
    assert factor.shape == (L, 2, CLASSES)
    e = np.exp(np.random.default_rng(0).normal(-3, 2, (L, 2)))
    static = map_at(z["dmap"], 128)
    for block, cls in ((0, 0), (127, 1)):  # the first block, and the last one
        want = blend(z["w"], static[:, :, block], z["gain"] * e).sum(1)
        np.testing.assert_allclose((factor[:, :, cls] * e**power).sum(1), want, rtol=1e-6)
    with pytest.raises(ValueError, match="calibrated"):
        load_live("generic", L, BS)


def test_blocks_the_queries_read_keep_their_precision():
    """The needle: far from the end, so the table gives it up first; the queries say otherwise."""
    pool = make(3, n=2 * N)
    write(pool, np.arange(N), N)
    e = np.full((L, 2, N), 1e-4, dtype=np.float32)
    e[:, :, 5] = 10.0
    pool.measured(np.arange(N), e, np.full(N, 16), pool.shared.planner.step)
    write(pool, np.arange(N, 2 * N), N)  # memory runs out
    others = np.r_[1:5, 6:15]
    assert pool.tag[:, 5].mean() > pool.tag[:, others].mean() + 1
    fixed = make(3, live=False, n=2 * N)
    write(fixed, np.arange(N), N)
    write(fixed, np.arange(N, 2 * N), N)
    assert abs(fixed.tag[:, 5].mean() - fixed.tag[:, [4, 6]].mean()) < 0.3


def test_requests_share_fairly_however_loud_their_queries():
    """Measuring says which blocks of a request matter; it moves no memory from one request to another."""
    pool = make(3, n=3 * N)
    for i in range(2):
        write(pool, np.arange(i * N, (i + 1) * N), N)
    before = pool.level.copy()
    one = np.exp(np.random.default_rng(0).normal(-3, 2, (L, 2, N))).astype(np.float32)
    one[:, :, 7] = 0  # nobody looks at it
    e, blocks, request = np.concatenate([one, 1e4 * one], 2), np.arange(2 * N), np.repeat([5, 9], N)
    mix = np.random.default_rng(1).permutation(2 * N)  # in any order
    pool.measured(blocks[mix], pool.relative(blocks[mix], e[:, :, mix], request[mix]), np.full(2 * N, 8), pool.shared.planner.step)
    assert abs(pool.level[:, :N] - pool.level[:, N : 2 * N]).max() <= 1  # rounding
    assert abs(np.median(pool.level[:, :N] - before[:, :N])) <= 1 and (pool.level[:, :N] != before[:, :N]).mean() > 0.5
    write(pool, np.arange(2 * N, 3 * N), N)  # memory runs out
    assert abs(pool.tag[:, :N].mean() - pool.tag[:, N : 2 * N].mean()) < 0.1


def test_measurements_of_a_block_average_and_fade():
    pool = make(4)
    write(pool, np.arange(4), 4)
    now = pool.shared.planner.step
    one = lambda x: np.full((L, 2, 1), x, dtype=np.float32)  # noqa: E731
    pool.measured(np.array([1]), one(1.0), np.array([1]), now)
    pool.measured(np.array([1]), one(3.0), np.array([1]), now)
    np.testing.assert_allclose(pool.energy[:, :, 1], 2.0)
    for _ in range(200):
        pool.measured(np.array([1]), one(0.0), np.array([1]), now)
    assert pool.energy[:, :, 1].max() < 1e-3
    # Two requests read block 2 in one step: both suffer. Block 1 is not touched.
    pool.measured(np.array([2, 2]), np.concatenate([one(1.0), one(2.0)], 2), np.array([1, 1]), now)
    np.testing.assert_allclose(pool.energy[:, :, 2], 3.0)


def test_a_measurement_lowers_a_block_only_so_far():
    from echokv_vllm.pool import FLOOR, STEPS

    pool = make(4)
    write(pool, np.arange(4), 4)
    before = pool.level.copy()
    e = np.full((L, 2, 4), 1e6, dtype=np.float32)
    e[:, :, 2] = 0  # nobody read it
    pool.measured(np.arange(4), e, np.full(4, 8), pool.shared.planner.step)
    np.testing.assert_allclose(pool.level[:, 2] - before[:, 2], STEPS * np.log2(FLOOR), atol=1)
    assert (pool.level[:, [0, 1, 3]] > before[:, [0, 1, 3]]).all()


def test_a_prompt_waits_for_its_measurement_above_int2():
    """At 3 bits the table alone would write much of a prompt at INT2, and what it then asks for would be lost."""
    fact, e = 5, np.full((L, 2, N), 1e-4, dtype=np.float32)
    e[:, :, fact] = 10.0
    tiers = {}
    for hold in (False, True):
        pool = make(3, n=5 * N)
        for i in range(3):  # a full cache, measured
            write(pool, np.arange(i * N, (i + 1) * N), N)
            pool.measured(np.arange(i * N, (i + 1) * N), e, np.full(N, 8), pool.shared.planner.step)
        new = np.arange(3 * N, 4 * N)
        if hold:
            pool.place = lambda blocks, *a, place=pool.place: (place(blocks, *a), pool.hold(blocks, 4))  # as the backend does
        write(pool, new, N)
        opened = pool.tag[:, new].copy()
        assert (opened == 2).any() != hold and pool.free >= 0
        pool.shared.planner.step += 2
        pool.measured(new, e, np.full(N, 8), pool.shared.planner.step)
        pool.quote()
        write(pool, np.arange(4 * N, 5 * N), N)  # the next prompt needs memory
        tiers[hold] = pool.tag[:, new]
        if hold:
            assert (tiers[hold] == 2).any()  # once measured, what nobody reads gives way
    lost = {h: int((t[:, fact] == 2).sum()) for h, t in tiers.items()}
    assert lost[True] <= 1 and lost[False] >= 8  # layers; the last one hardly matters


def test_a_hold_ends_by_itself_and_gives_way_when_nothing_else_is_left():
    pool = make(2.25, live=True, n=N)
    pool.place = lambda *a, place=pool.place: (place(*a), pool.hold(np.arange(N), 4))
    write(pool, np.arange(N), N)  # room for a quarter of INT4 only
    assert (pool.tag == 2).sum() >= L * N * 3 // 4 and pool.free >= 0
    level = pool.level[:, :1]
    assert (pool._last_levels(level, np.array([0])) > level).all()
    pool.shared.planner.step += 4
    assert (pool._last_levels(level, np.array([0])) == level).all()


def test_a_reused_block_forgets_and_ignores_late_results():
    pool = make(4)
    write(pool, np.arange(4), 4)
    then = pool.shared.planner.step - 1  # the step the measured queries ran in
    write(pool, np.arange(2), 2)  # a new request takes blocks 0 and 1
    e = np.ones((L, 2, 4), dtype=np.float32)
    pool.measured(np.arange(4), e, np.full(4, 16), then)
    assert (pool.weight[:4] > 0).tolist() == [False, False, True, True]
    write(pool, np.arange(2, 4), 2)
    assert (pool.weight[:4] == 0).all()


def test_an_unmeasured_block_counts_what_the_table_says():
    fixed, live = make(3, live=False), make(3)
    for pool in (fixed, live):
        write(pool, np.arange(4), 4)
    assert (live.level[:, :4] == fixed.level[:, :4]).all()


# -- choosing and reading measurements -----------------------------------------


def probe_batch():
    """Slot 2 generates at length 41, slot 0 reads a 20-token prompt, slot 1 a chunk of 3; one padding row."""
    from test_host_slots import BS as bs
    from test_host_slots import FakeBlockTables, make_cm

    from echokv_vllm.host_slots import install_v2

    install_v2(FakeBlockTables)
    bt = FakeBlockTables(max_reqs=4, max_blocks=8)
    for slot, ids in ((2, [7, 3, 11]), (0, [9, 1]), (1, [5])):
        bt.append_block_ids(slot, (ids,), overwrite=True)
    req_idx = np.array([2, 0, 1])
    qsl, lens = np.array([0, 1, 21, 24, 24]), np.array([41, 20, 3, 0])
    cm = make_cm(bt.gather(torch.tensor(req_idx)), qsl.tolist(), lens.tolist(), 24, req_idx)
    cm.tables = bt  # only weakly known to host_slots
    return cm, qsl, lens, bs


def scorer(bs, interval, n=16):
    from types import SimpleNamespace

    from echokv_vllm.live import LiveScores

    pool = SimpleNamespace(shared=SimpleNamespace(planner=SimpleNamespace(step=5)), got=[], requests=[], held=[])
    pool.hold = lambda blocks, steps: pool.held.append((blocks.tolist(), steps))
    pool.measured = lambda *a: pool.got.append(a)
    pool.relative = lambda blocks, energy, request: (pool.requests.append(request.tolist()), energy)[1]
    impl = SimpleNamespace(store=SimpleNamespace(pool=pool), scale=1.0, stash=torch.zeros(256, 4, 8), stash_out=torch.zeros(256, 4, 8))
    return LiveScores([impl], bs, interval, lambda x: x), pool


def test_pick_takes_prompt_ends_and_generating_requests():
    cm, qsl, lens, bs = probe_batch()
    s, pool = scorer(bs, interval=2)
    rows = s.pick(cm, qsl, lens)  # step 1: prompts only
    assert pool.held == [([1, 5, 9], 4)]  # their blocks wait for the result; those of the generating request do not
    assert rows[:8].tolist() == list(range(13, 21)) and not rows[16:].any() and len(s.probes) == 1
    p = s.probes.pop()
    assert p.prompt and p.table.tolist() == [[9, 1], [5, 0]] and p.lens.tolist() == [20, 3]
    assert p.pos[0].tolist() == list(range(13, 21)) and sorted(set(p.pos[1].tolist())) == [1, 2, 3]  # a short chunk too
    rows = s.pick(cm, qsl, lens)  # step 2: both
    a, b = s.probes
    assert (a.start, b.start) == (0, 16) and rows[16] == 0 and not b.prompt
    assert b.table.tolist() == [[7, 3, 11]] and b.pos.tolist() == [[41]] and b.step == 5
    s.probes = []
    assert s.pick(cm, np.array([0, 1, 1, 1, 1]), np.array([41, 0, 0, 0])) is None


def test_results_arrive_two_builds_later_without_unfinished_blocks(monkeypatch):
    from echokv_vllm import live

    monkeypatch.setattr(live, "block_energy", lambda st, q, o, table, lens, pos, scale: table[None, None].float().expand(1, 2, -1, -1))
    cm, qsl, lens, bs = probe_batch()
    s, pool = scorer(bs, interval=1)
    s.pick(cm, qsl, lens)
    nothing = (cm, np.array([0, 1, 2, 3, 3]), np.array([42, 21, 4, 0]))  # all three generate now
    s.run(*nothing)
    s.run(*nothing)
    assert not pool.got
    s.run(*nothing)
    (b1, e1, w1, step), (b2, e2, w2, _) = pool.got
    assert b1.tolist() == [9] and w1.tolist() == [8] and e1[0, 0].tolist() == [9] and step == 5  # block 1 holds 4 of 16
    assert b2.tolist() == [7, 3] and w2.tolist() == [1, 1] and s.done == 3
    assert pool.requests == [[0], [0, 0]]


def test_a_prompt_counts_only_once_it_has_been_read(monkeypatch):
    """The end of its first chunk knows nothing of the question at the end of the prompt."""
    from echokv_vllm import live

    monkeypatch.setattr(live, "block_energy", lambda st, q, o, table, lens, pos, scale: table[None, None].float().expand(1, 2, -1, -1))
    cm, qsl, lens, bs = probe_batch()
    for more in (True, False):
        s, pool = scorer(bs, interval=0)
        s.pick(cm, qsl, lens)
        after = (cm, np.array([0, 1, 11 if more else 2, 12 if more else 3, 12 if more else 3]), np.array([42, 30 if more else 21, 4, 0]))
        for _ in range(3):
            s.run(*after)
            s.probes = []
        assert [b.tolist() for b, *_ in pool.got] == ([[]] if more else [[9]]), more
        assert s.done == (1 if more else 2)


def test_more_generating_requests_than_rows_take_turns(monkeypatch):
    from echokv_vllm import live

    monkeypatch.setattr(live, "block_rows", lambda cm, bs, reqs, blocks: np.repeat(reqs[:, None], blocks.max(), 1))
    s, _ = scorer(16, interval=1)
    n = 600
    seen = set()
    for _ in range(3):
        s.pick(None, np.arange(n + 1), np.full(n, 16))
        p = s.probes.pop()
        assert len(p.lens) == live.ROWS
        seen |= set(p.table[:, 0].tolist())
    assert len(seen) == n


def test_long_contexts_stay_within_the_work_bound(monkeypatch):
    from echokv_vllm import live

    monkeypatch.setattr(live, "block_rows", lambda cm, bs, reqs, blocks: np.zeros((reqs.size, blocks.max()), np.int64))
    s, _ = scorer(64, interval=1)
    lens = np.full(20, 128_000)
    s.pick(None, np.arange(21) * 100, lens)
    p = s.probes[0]
    assert 0 < p.table.size * live.PROMPT_ROWS <= live.MAX_WORK
