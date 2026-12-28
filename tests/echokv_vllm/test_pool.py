"""The chunk pool: which blocks give up precision when memory is short."""

import numpy as np
import pytest

from echokv_vllm.pool import NEXTRA, ChunkPool
from echokv_vllm.scores import CLASSES, block_class, find_table, load_scores, noise, table_names
from echokv_vllm.write_plan import SharedState

L, N, BS = 6, 40, 64


def make(bits, scores=None, priced=True, n=N, layers=L):
    shared = SharedState(n, BS, 32, 16, kref_window=32, device="cpu")
    pool = ChunkPool(shared, layers, int((bits / 2 - 1) * layers * n), scores, priced)
    pool.slack = 0
    return pool


def write(pool, blocks, index, count, want=8):
    """One request's blocks ``index`` of ``count`` open and fill up."""
    blocks, index = np.asarray(blocks), np.asarray(index)
    pool.shared.planner.step += 1
    pool.place(blocks, index, np.full(blocks.size, count))
    headers = pool.open(blocks, want, protect=blocks)
    pool.shared.fill_h[blocks] = BS
    pool.shared.last_h[blocks] = pool.shared.planner.step
    return headers


def damage(scores, tiers, cls):
    return (scores[:, cls] * noise(tiers)).sum()


def random_scores(seed, layers=L):
    return np.exp(np.random.default_rng(seed).normal(-6, 2.5, (layers, CLASSES)))


@pytest.mark.parametrize("bits", [2.5, 3, 3.5, 4, 6])
def test_choice_is_the_best_one_for_the_memory(bits):
    """Same tiers as the solver behind docs/QUALITY_CONTRACT.md's results, up to the last block."""
    from evaluation.quality_contract.contract import fit_budget

    for seed in range(5):
        scores = random_scores(seed)
        pool = make(bits, scores)
        write(pool, np.arange(N), np.arange(N), N)
        cls = block_class(np.arange(N) == 0, N - np.arange(N))
        best = fit_budget(scores[:, cls], bits)
        assert pool.free <= 1 and pool.tag.mean() <= bits
        assert damage(scores, pool.tag, cls) <= damage(scores, best, cls) * 1.01  # scores are rounded to levels
        # A cell shares one price, so its blocks may be split differently; nothing else differs.
        assert (pool.tag != best).sum() <= 2 * np.bincount(cls).max()


def test_shrinking_later_ends_where_choosing_at_once_does():
    """Written at INT8 in pieces and shrunk as memory runs out, against all blocks at once."""
    scores = load_scores("generic", L, BS) * np.exp(np.random.default_rng(7).normal(0, 1.5, (L, 1)))
    cls = block_class(np.arange(N) == 0, N - np.arange(N))
    at_once, later = make(3.5, scores), make(3.5, scores, priced=False)
    write(at_once, np.arange(N), np.arange(N), N)
    for b in range(0, N, 5):
        part = np.arange(b, b + 5)
        later.refresh(np.arange(b + 5), np.arange(b + 5), np.full(b + 5, b + 5))
        write(later, part, part, b + 5)
    # Early shrinks used the positions of a shorter request, so it is only nearly as good.
    assert damage(scores, later.tag, cls) < 1.2 * damage(scores, at_once.tag, cls)
    assert later.squeezed.sum() and later.demoted.sum()


def test_first_block_and_recent_blocks_survive():
    pool = make(3, None)  # generic scores
    write(pool, np.arange(N), np.arange(N), N)
    assert (pool.tag[:, 0] == 8).all()
    mean = pool.tag.mean(0)
    assert mean[-1] >= mean[-10] >= mean[1] == 2


def test_layers_lend_each_other_memory():
    scores = np.ones((2, CLASSES))
    scores[1] *= 1000
    pool = make(4, scores, layers=2)
    write(pool, np.arange(N), np.arange(N), N)
    assert pool.tag[0].mean() < 3 and pool.tag[1].mean() > 5 and pool.tag.mean() == 4


def test_new_blocks_open_at_the_price_paid_before():
    """In a steady state blocks are written at the tier they keep instead of INT8 first."""
    pool = make(3, None)
    write(pool, np.arange(N), np.arange(N), N)
    pool.reset_counters()
    rng = np.random.default_rng(0)
    for _ in range(30):  # requests of 10 blocks come and go
        write(pool, rng.permutation(N)[:10], np.arange(10), 10)
    assert pool.downgraded.sum() < 0.35 * pool.opened.sum()
    assert pool.tag.mean() > 2.8


def test_price_falls_when_memory_is_free():
    pool = make(4, None)
    write(pool, np.arange(N), np.arange(N), N)
    assert pool.price > 0
    before = pool.price
    pool._release(*(x.reshape(-1) for x in np.meshgrid(np.arange(L), np.arange(20), indexing="ij")), 0)
    pool.tag[:, :20] = 0
    pool.quote()
    assert pool.price == 0 < before


def test_a_burst_of_short_requests_leaves_no_high_price_behind():
    """vLLM's warmup is a cache full of one-block requests: all of them first blocks, the dearest kind."""
    pool = make(3, None)
    pool.reuse, pool.slack = False, 4
    pool.set_scores(pool.scores)
    for b in range(N):
        write(pool, [b], [0], 1)
    high = pool.price
    assert high > 0
    pool.shared.planner.step += 1
    pool.refresh(np.array([0]), np.array([0]), np.array([1]))  # all the others have finished
    pool.quote()
    assert pool.price < 1e-6 * high
    write(pool, np.arange(1, 6), np.arange(5), 5)
    assert (pool.tag[:, 1:6] == 8).all()  # the finished ones paid for it
    write(pool, np.arange(6, N), np.arange(N - 6), N - 6)
    pool.quote()
    assert pool.price > 1e-6 * high  # now blocks in use would have to


def test_blocks_of_finished_requests_go_first():
    pool = make(4, None, priced=False)
    write(pool, np.arange(20), np.arange(20), 20, want=4)  # finishes
    write(pool, np.arange(20, 40), np.arange(20), 20, want=4)
    pool.refresh(np.arange(20, 40), np.arange(20), np.full(20, 20))
    assert pool.free == 0 and pool.tag.mean() == 4
    write(pool, [0], [0], 1, want=8)
    lowered = pool.tag[:, 1:] < 4
    assert lowered.any() and not lowered[:, 19:].any()


def test_shared_block_counts_where_it_matters_most():
    pool = make(4)
    pool.refresh(np.array([3, 5, 3, 7]), np.array([0, 1, 4, 0]), np.array([9, 9, 6, 6]))
    assert pool.first[3] and pool.first[7] and not pool.first[5]
    assert pool.dist[[3, 5, 7]].tolist() == [2, 8, 6]


@pytest.mark.parametrize("slack", [10, 10_000])
def test_slack_never_starves_new_blocks(slack):
    """Asking for slack must not lower more than stored blocks can give."""
    pool = make(4, None, priced=False)
    pool.slack = slack
    write(pool, np.arange(N), np.arange(N), N, want=8)
    assert pool.tag.mean() == 4 and pool.free == 0


def test_score_tables():
    g = load_scores("generic", 4, 64)
    assert g.shape == (4, CLASSES) and (g[:, 0] > 50 * g[:, 1]).all() and (np.diff(g[0, 1:]) < 0).all()
    t = load_scores("llama-3.1-8b-instruct", 32, 64)
    assert "llama-3.1-8b-instruct" in table_names() and t.shape == (32, CLASSES) and (t > 0).all()
    small = load_scores("llama-3.1-8b-instruct", 32, 16)  # 4 blocks of 16 tokens are as far as one of 64
    np.testing.assert_allclose(small[:, 1 + 8 + 12], t[:, 1 + 12], rtol=1e-9)
    with pytest.raises(ValueError, match="32 layers"):
        load_scores("llama-3.1-8b-instruct", 16, 64)
    with pytest.raises(ValueError, match="generic"):
        load_scores("nope", 32, 64)
    assert find_table("auto", "Qwen/Qwen3-8B") == "qwen3-8b" and find_table("generic", "a/b") == "generic"
    with pytest.raises(ValueError, match="--model a/b"):
        find_table("auto", "a/b")
    assert block_class(np.array([True, False, False]), np.array([9, 1, 1 << 20])).tolist() == [0, 1, CLASSES - 1]
    assert NEXTRA[[2, 4, 8]].tolist() == [0, 1, 3]
