import numpy as np
import pytest

from evaluation.quality_contract.contract import (
    OnlinePrice, admissible, assign_tiers, conformal_index, g, int4_anchor, uniform_band,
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
