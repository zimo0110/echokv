"""The bits follow the checks (tuner.py, ECHOKV_AUTO): the rule alone, in a simulated server, and in real vLLM."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from echokv_vllm.config import load_check, load_config
from echokv_vllm.tuner import WINDOW, Tuner

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_the_rule_rests_where_the_agreed_share_fails():
    """Whatever the workload: failures cannot exceed the share by more than the way from start to the safest setting allows."""
    for hard in (2.0, 3.3, 5.5, 7.0):  # a request fails if its bits are below a random number around this
        rng, t, bad = np.random.default_rng(0), Tuner(4, 3), 0
        for _ in range(3000):
            failed = bool(t.bits < hard + rng.normal(0, 0.3))
            bad += failed
            assert t.update(failed, t.bits, True) and 3 <= t.bits <= 8
        assert bad <= 0.1 * 3000 + (8 - 4 + t.step) / t.step
        assert t.bits == 3 if hard == 2 else abs(t.bits - hard) < 1


def test_what_a_check_proves_depends_on_the_bits_its_request_had():
    t = Tuner(4, 3)
    assert not t.update(True, 3.2, True) and t.bits == 4  # served before the last raise
    assert not t.update(False, 4, False) and t.bits == 4  # an empty cache: nothing had to shrink
    assert t.update(False, 4, True) and t.bits == pytest.approx(3.975)  # a full one
    assert t.update(True, 4, False) and t.bits == pytest.approx(4.2)  # not even an empty one was enough
    for _ in range(30):
        t.update(False, 4, False)
    assert t.bits == pytest.approx(3.975)  # only what light load had added is taken back
    assert t.update(False, 3, True) and t.bits < 3.975  # fewer bits were enough: so are more
    assert not t.update(False, 6, True)  # served at more bits than now, before someone lowered them


def test_searching_ends_when_the_setting_rests():
    t = Tuner(4, 3)
    assert t.busy
    for i in range(8 * WINDOW):
        t.update(i % 10 == 9, t.bits, True)
    assert not t.busy
    for _ in range(3):
        t.update(True, t.bits, True)
    assert t.busy
    for _ in range(300):
        t.update(False, t.bits, True)
    assert t.bits == 3 and not t.busy  # at the end of the range nothing moves
    for _ in range(300):
        t.update(True, 8, True)
    assert t.bits == 8 and t.state()["stuck"]


def test_a_simulated_server_keeps_the_limit_and_the_morning_rush_is_not_served_badly():
    """Results come late, raising takes until requests finish, and at night nothing has to shrink (evaluation/quality_contract/tuner_sim.py).
    Damage is made up here: it doubles for half a bit less."""
    from evaluation.quality_contract.tuner_sim import Naive, serve

    grid = np.linspace(8, 2.5, 551)
    rng = np.random.default_rng(0)
    base = np.r_[rng.normal(3.4, 0.25, 40), rng.normal(2.4, 0.2, 40)]  # bits at which each request drifts too far
    kl = 2.0 ** (2 * (base[None] - grid[:, None]))
    kinds = {"hard": np.arange(40), "easy": np.arange(40, 80)}
    share = lambda out, p, n=None: out[out[:, 1] == p][:n, 3].mean()  # noqa: E731
    runs = [serve(kl, kinds, [("hard", 3000, 2), ("easy", 4000, 2), ("hard", 3000, 2)], 1.0, s) for s in range(5)]
    last = [np.mean([out[out[:, 1] == p][-1000:, 3].mean() for out, _, _ in runs]) for p in range(3)]
    bits = [np.mean([track[track[:, 1] == p][-1000:, 2].mean() for _, track, _ in runs]) for p in range(3)]
    assert last[0] < 0.15 and last[1] < 0.02 and last[2] < 0.15 and bits[1] < 3.1 and bits[0] > 3.4 < bits[2], (last, bits)
    night = [("hard", 6000, 0.25), ("hard", 600, 2)]
    rush = {cls: np.mean([share(serve(kl, kinds, night, 1.0, s, cls)[0], 1, 150) for s in range(4)]) for cls in (Naive, Tuner)}
    assert rush[Tuner] < 0.05 and rush[Naive] > 3 * rush[Tuner], rush


def test_one_switch(monkeypatch):
    monkeypatch.setenv("ECHOKV_AUTO", "1")
    assert load_check() is None and load_config().auto_share is None  # not without EchoKV
    monkeypatch.setenv("ECHOKV_ENABLE", "1")
    c = load_config()
    assert (c.mem_bits, c.start_bits, c.scores, c.priced, c.live, c.auto_share) == (3, 4, "auto", True, True, 0.1)
    assert load_check().rate == 0.02
    monkeypatch.setenv("ECHOKV_MEM_BITS", "5")
    monkeypatch.setenv("ECHOKV_SCORES", "generic")
    c = load_config()
    assert (c.mem_bits, c.start_bits, c.scores, c.live) == (5, 5, "generic", False)
    monkeypatch.setenv("ECHOKV_AUTO_SHARE", "1")
    with pytest.raises(ValueError):
        load_config()
    monkeypatch.delenv("ECHOKV_AUTO_SHARE")
    monkeypatch.delenv("ECHOKV_SCORES")
    monkeypatch.setenv("ECHOKV_FIXED_BITS", "4")
    with pytest.raises(ValueError):
        load_config()


# -- real vLLM ------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_server_finds_its_own_setting(tmp_path):
    """The same traffic under a loose and a tight limit, every request checked: the first ends at the fewest bits allowed, the
    second above the start, and there the checks fail no more often than agreed. A model without a score table is served, too."""
    pytest.importorskip("vllm")
    from test_self_tuning import drive, jobs

    texts = [[x[i : i + 150], x[i + 150 : i + 174]] for p, f in jobs(50) for x in [p + f] for i in (0, 200)]
    a = {"mib": 8, "queue": 6, "jobs": texts}
    env = {"ECHOKV_ENABLE": "1", "ECHOKV_AUTO": "1", "ECHOKV_CHECK_RATE": "1", "ECHOKV_CHECK_HOST_SLOTS": "1"}
    res = drive(tmp_path, "tune", {name: {**a, "env": {**env, "ECHOKV_CHECK_LIMIT": x}} for name, x in (("loose", "5"), ("tight", "0.004"))})
    for name, r in res.items():
        steps = np.array(r["steps"], float)
        print(name, json.dumps(r["tuner"]), "check KL", r["check"]["kl"], "over", r["check"]["over"], "\n bits after each tenth request:",
              [round(float(steps[steps[:, 0] >= n][0, 1]), 2) for n in range(0, 100, 10)], "\n", r["capacity"])
        assert r["right"] == 100 and r["check"]["checks"] == 100 and r["capacity"]["preempted_by_change"] == 0
        assert (steps[:, 2] >= steps[:, 1] - 1e-6).mean() > 0.8  # vLLM's blocks follow the rule, rounded up
        # What the scheduler believes about its blocks is what the pool does with them (more is fine: small blocks of new requests).
        busy = steps[(steps[:, 5] == 0) & (steps[:, 3] < 6)]
        print(" believed / stored bits:", busy[:, 3].mean().round(2), busy[:, 4].mean().round(2), len(busy))
    assert res["loose"]["tuner"]["bits"] == 3 and res["tight"]["tuner"]["bits"] > 4.5
