import numpy as np
import pytest

from evaluation.quality_contract.contract import (
    OnlinePrice, admissible, assign_tiers, conformal_index, distance_map, fit_budget, g, int4_anchor, map_at, uniform_band,
)


def test_band_matches_brute_force():
    assert uniform_band() == pytest.approx(48.17, abs=0.01)
    # two cheap units pay for one expensive one: 2,2,8 against 4,4,4
    for ratio, better in ((0.98 * uniform_band(), False), (1.02 * uniform_band(), True)):
        mixed = 2 * g(2) + ratio * g(8)
        assert (mixed < (2 + ratio) * g(4)) is better


def test_assign_tiers_is_optimal_for_its_price():
    rng = np.random.default_rng(0)
    d = np.exp(rng.normal(-6, 4, 500))
    for price in np.geomspace(1e-8, 1e-2, 9):
        cost = lambda b: d * g(b) + price * b  # noqa: E731, B023
        best = np.minimum.reduce([cost(np.full(500, b)) for b in (2, 4, 8)])
        assert np.allclose(cost(assign_tiers(d, price)), best)


def test_conformal_index_meets_alpha():
    rng, alpha, viol = np.random.default_rng(0), 0.1, []
    for _ in range(4000):
        s = rng.normal(size=(30, 1)) + np.linspace(-6, 6, 60)
        idx = [admissible(x, 0.0) for x in s]
        j = conformal_index(idx[:-1], alpha)
        viol.append(j >= 0 and s[-1, j] > 0)
    assert np.mean(viol) <= alpha + 0.015
    assert conformal_index([5] * 8, alpha) == -1  # 8 < 1/alpha - 1 requests certify nothing


def test_anchor_needs_enough_requests():
    assert int4_anchor(range(1, 20), 0.1) == 18
    with pytest.raises(ValueError):
        int4_anchor([1.0] * 5, 0.1)


@pytest.mark.parametrize("env", ["iid", "shift", "adversary"])
def test_online_bound_holds_for_any_sequence(env):
    rng, T, p = np.random.default_rng(0), 4000, OnlinePrice(0.0, 0.1, 0.3, -8.0, 20.0)
    bad = 0
    for t in range(T):
        x = {"iid": rng.random() < 1 / (1 + np.exp(-p.theta)), "shift": p.theta > (-6 if t // 500 % 2 else 3), "adversary": True}[env]
        x = x and not p.at_floor
        bad += x
        p.update(x)
    assert bad / T <= p.bound(0.0, T)


def test_distance_map_carries_over_to_other_lengths():
    # sensitivity = 100 in block 0, then 1/distance from the end
    C = lambda n: np.r_[100.0, 1 / (n - np.arange(1.0, n))]  # noqa: E731
    dmap = distance_map(np.stack([C(128)[None], C(128)[None]]))
    for n in (24, 128, 512):
        got, want = map_at(dmap, n)[0], C(n)
        near = np.r_[True, n - np.arange(1, n) < 64]  # beyond the calibrated distance the map stays flat
        assert got.shape == (n,) and got[0] == 100
        assert np.abs(np.log(got[near] / want[near])).max() < 0.45


@pytest.mark.parametrize("budget", [3.5, 4, 6])
def test_fit_budget_fills_the_pool_and_beats_the_uniform_choice(budget):
    d = np.exp(np.random.default_rng(1).normal(-8, 4, (32, 128)))
    t = fit_budget(d, budget)
    assert budget - 0.01 < t.mean() <= budget
    if budget >= 4:
        assert (d * g(t)).sum() < (d * g(4)).sum()


def test_table_recommends_a_budget_only_if_it_beats_int4_on_unseen_texts(tmp_path):
    from echokv_vllm.scores import load_live, safe_bits
    from evaluation.quality_contract.budget import fit, write_table

    rng = np.random.default_rng(0)
    C = np.exp(rng.normal(0, 3, (8, 6, 2, 64)))
    for name, E, ok in (("good", C**2 * np.exp(rng.normal(0, 0.3, C.shape)), True), ("wrong", 1 / C**2, True), ("old", None, None)):
        cal, table = tmp_path / f"{name}_cal.npz", tmp_path / f"{name}.npz"
        gain, dmap, w = fit(C, C if E is None else E)
        np.savez(cal, gain=gain, dmap=dmap, w=w, C=C, **({} if E is None else {"E": E}))
        write_table(cal, table, 64)
        assert load_live(str(table), 6, 64)[0].shape[:2] == (6, 2)
        assert safe_bits(str(table), 6) == (None if ok is None else 3.5)
    # Blocks that all matter alike: whatever goes to INT2 costs more than INT8 elsewhere saves.
    C = np.exp(rng.normal(0, 0.1, C.shape))
    gain, dmap, w = fit(C, C)
    np.savez(cal, gain=gain, dmap=dmap, w=w, C=C, E=np.exp(rng.normal(0, 1, C.shape)))
    write_table(cal, table, 64)
    assert safe_bits(str(table), 6) == 0
