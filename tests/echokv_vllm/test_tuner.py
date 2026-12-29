"""The bits follow the checks (tuner.py, ECHOKV_AUTO): the rule alone, in a simulated server, and in real vLLM."""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

from echokv_vllm.config import check_names, load_check, load_config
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
    with pytest.raises(ValueError, match="needs ECHOKV_ENABLE"):
        check_names()
    monkeypatch.setenv("ECHOKV_ENABLE", "1")
    c = load_config()
    assert (c.mem_bits, c.start_bits, c.scores, c.priced, c.live, c.auto_share) == (4, 4, "auto", True, True, 0.1)
    assert load_check().rate == 0.02
    monkeypatch.setenv("ECHOKV_AUTO_FLOOR", "3.5")  # from plugin.py
    assert (load_config().mem_bits, load_config().start_bits) == (3.5, 4)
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


def test_the_floor_is_what_the_calibration_vouches_for(monkeypatch):
    from echokv_vllm.plugin import auto_floor

    offline = "/cache/hub/models--Qwen--Qwen3-8B/snapshots/0123abc"
    assert [auto_floor(m) for m in ("unsloth/Llama-3.1-8B-Instruct", offline, "someone/unknown")] == [3.5, 3.5, 4]
    monkeypatch.setenv("ECHOKV_SCORES", "generic")
    assert auto_floor("Qwen/Qwen3-8B") == 4


def test_a_misspelled_setting_is_reported(monkeypatch, caplog):
    monkeypatch.setenv("ECHOKV_CHEK_LIMIT", "0.001")
    with caplog.at_level("WARNING", logger="vllm.echokv"):
        logging.getLogger("vllm.echokv").addHandler(caplog.handler)
        check_names()
    assert "Did you mean ECHOKV_CHECK_LIMIT?" in caplog.text
    monkeypatch.setenv("ECHOKV_ENABLE", "true")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        check_names()


def test_a_server_with_room_to_spare_stops_searching():
    t = Tuner(4, 3)
    for _ in range(WINDOW):
        assert t.busy
        t.update(False, 4, False)
    assert not t.busy and t.counted == 0
    t.update(False, 4, True)  # now it has something to learn
    assert t.busy


# -- real vLLM ------------------------------------------------------------------------------


@pytest.mark.slow
def test_the_server_finds_its_own_setting(tmp_path):
    """The same traffic under a loose and a tight limit, every request checked: the first ends at the fewest bits allowed, the
    second above the start, and there the checks fail no more often than agreed. A model without a score table is served, too."""
    pytest.importorskip("vllm")
    from test_self_tuning import drive, jobs

    texts = [[x[i : i + 150], x[i + 150 : i + 174]] for p, f in jobs(50) for x in [p + f] for i in (0, 200)]
    a = {"mib": 8, "queue": 6, "jobs": texts}
    env = {"ECHOKV_ENABLE": "1", "ECHOKV_AUTO": "1", "ECHOKV_MEM_BITS": "3", "ECHOKV_CHECK_RATE": "1", "ECHOKV_CHECK_HOST_SLOTS": "1"}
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


@pytest.mark.slow
def test_over_http(tmp_path):
    """``vllm serve`` as a user starts it: the state, the numbers for Prometheus, and pinning the bits."""
    pytest.importorskip("vllm")
    import os
    import socket
    import subprocess
    import time
    import urllib.error
    import urllib.request

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = {**os.environ, "ECHOKV_ENABLE": "1", "ECHOKV_AUTO": "1", "ECHOKV_CHECK_RATE": "1", "VLLM_PLUGINS": "echokv,echokv_http"}
    log = open(tmp_path / "server.txt", "w")
    model = "Qwen/Qwen2.5-0.5B-Instruct"
    server = subprocess.Popen([str(Path(sys.executable).with_name("vllm")), "serve", model, "--port", str(port), "--max-model-len", "512", "--block-size", "64",
                               "--kv-cache-memory-bytes", str(2**26), "--max-num-seqs", "4", "--enforce-eager",
                               *(["--gpu-memory-utilization", os.environ.get("ECHOKV_GPU_UTIL", "0.3")] if _cuda() else [])],
                              env=env, stdout=log, stderr=subprocess.STDOUT)

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"}), timeout=60) as r:
            text = r.read().decode()
        return text if path.endswith("metrics") else json.loads(text)

    said = lambda: (tmp_path / "server.txt").read_text()  # noqa: E731
    try:
        end = time.monotonic() + 300
        while True:
            assert server.poll() is None and time.monotonic() < end, said()[-3000:]
            try:
                if call("/v1/models"):
                    break
            except (urllib.error.URLError, OSError):
                time.sleep(1)
        ask = {"model": model, "prompt": "The capital of France is", "max_tokens": 12, "temperature": 0}
        answer = call("/v1/completions", ask)
        assert "Paris" in answer["choices"][0]["text"] and answer["choices"][0]["logprobs"] is None
        for _ in range(60):
            state = call("/echokv")
            if state["check"]["total"]:
                break
            time.sleep(0.5)
        assert state["check"]["total"] == 1 and state["tuner"]["lowest"] == 4 and not state["tuner"]["held"]
        assert "echokv_checks_total 1\n" in call("/echokv/metrics") and "echokv_bits 4\n" in call("/echokv/metrics")
        for _ in range(3):  # no checks of these, so the bits stay (they went to 8 before)
            text = call("/v1/completions", {**ask, "structured_outputs": {"choice": ["Paris", "Rome"]}})["choices"][0]["text"]
            assert text in ("Paris", "Rome")
        state = call("/echokv")
        assert state["check"]["skipped"] == 3 and state["check"]["total"] == 1 and state["capacity"]["bits"] == 4
        assert "echokv_checks_skipped_total 3\n" in call("/echokv/metrics")
        assert call("/echokv/bits", {"bits": 6})["bits"] == 6 and call("/echokv")["tuner"]["held"]
        assert call("/v1/completions", ask)["choices"][0]["text"] == answer["choices"][0]["text"]
        for bad in ({"bits": 20}, {"bits": "many"}, {}, []):
            with pytest.raises(urllib.error.HTTPError) as e:
                call("/echokv/bits", bad)
            assert e.value.code == 400
        assert call("/echokv/bits", {"bits": None}) and not call("/echokv")["tuner"]["held"]
        assert "EchoKV sets its own bits" in said() and "ECHOKV_HOST_GIB is not set" in said()
    finally:
        server.terminate()
        server.wait(60)


def _cuda() -> bool:
    import torch

    return torch.cuda.is_available()
