"""ECHOKV_AUTO inside vLLM's real scheduler, over random traffic: priorities, steps planned ahead, chunks, preemptions, aborts, pauses, cache resets and
changes of the bits by hand, with checks whose results are made up. As in test_host_tier.py no model runs, but the pool's bookkeeping is real."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")
import test_host_tier as base


def hasher():
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher

    return get_request_block_hasher(base.BS, sha256)


def logprobs(tokens, damage):
    ids, lps = np.zeros((len(tokens), 21), dtype=np.int64), np.zeros((len(tokens), 21), dtype=np.float32)
    top = np.linspace(-0.5, -6, 20) - np.log(3)
    top[:2] += -damage, damage / 2
    for i, t in enumerate(tokens):
        ids[i] = [t, t, *[x for x in range(2000, 2030) if x != t][:19]]
        lps[i] = [top[0], *top]
    return ids, lps


class Worker(base.Worker):
    def execute(self, out, reqs):
        m = getattr(out, "echokv", None)
        if m is None or not out.total_num_scheduled_tokens:
            return super().execute(out, reqs)
        self.pool.fix(np.array(m.done, dtype=np.int64), -1)
        res = super().execute(out, reqs)
        assert self.pool.limit == m.limit and all(max(blocks) < m.limit for _, _, _, blocks in reqs.values())
        self.pool.fix(np.array(m.keep, dtype=np.int64), 1)
        self.pool.fix(np.array(m.low, dtype=np.int64), -1)
        return res


class Server(base.Server):
    """``fail``: share of the served tokens that are far off."""

    def __init__(self, monkeypatch, fail=0.0, seed=0, **kw):
        for name, x in dict(AUTO=1, START_BITS=4, CHECK_SEED=seed).items():
            monkeypatch.setenv(f"ECHOKV_{name}", str(x))
        monkeypatch.setattr(base, "Worker", Worker)
        super().__init__(monkeypatch, seed=seed, **kw)
        self.fail, self.rng, self.s.echokv_check.hasher = fail, random.Random(seed), hasher()

    def finish(self, left=None):
        from vllm.v1.outputs import LogprobsLists, LogprobsTensors, ModelRunnerOutput

        while len(self.jobs) > (self.depth if left is None else left):
            self.work()
            out, _, res = self.jobs.pop(0)
            rows, prompt, ends = [logprobs([], 0)], {}, [0]
            for rid, tokens in res.items():
                check = rid.startswith("echokv")
                rows.append(logprobs(tokens, 1.5 if not check and self.rng.random() < self.fail else 0))
                ends.append(ends[-1] + len(tokens))
                if check and tokens:
                    prompt[rid] = LogprobsTensors(*map(torch.from_numpy, logprobs(self.w.tokens[rid][1:-1], 0)), None)
            lists = LogprobsLists(*(np.concatenate(x) for x in zip(*rows)), np.zeros(ends[-1]), ends)
            result = self.s.update_from_output(out, ModelRunnerOutput(
                req_ids=list(res), req_id_to_index={r: i for i, r in enumerate(res)}, sampled_token_ids=list(res.values()),
                logprobs=lists, prompt_logprobs_dict=prompt, pooler_output=[]))
            for outs in result.values():
                assert not any(r.startswith("echokv") for r in outs.finished_requests or ())
                for o in outs.outputs:
                    assert not o.request_id.startswith("echokv") and o.new_logprobs is None, "a client saw something of a check"

    def sound(self):
        s, cap = self.s, self.s.echokv_capacity
        used = {b for r in s.running for b in s.kv_cache_manager.get_block_ids(r.request_id)[0]}
        assert not used & cap.held and set(range(cap.limit, cap.n)) <= cap.held
        assert cap.pool.get_num_free_blocks() + len(cap.held) + len(used) == cap.n - 1


@pytest.mark.parametrize("kind", [k for k in base.KINDS if k != "INT4"])
def test_random_traffic(kind, monkeypatch):
    from vllm.v1.core.sched.interface import PauseState
    from vllm.v1.request import RequestStatus

    from echokv_vllm import engine

    for seed in range(4):
        rng = random.Random(seed)
        monkeypatch.setenv("ECHOKV_CHECK_RATE", str(rng.choice([0.1, 0.3, 1])))
        srv = Server(monkeypatch, fail=rng.choice([0, 0.1, 0.5, 1]), seed=seed, blocks=rng.choice([40, 60, 100]), **base.KINDS[kind])
        s, core = srv.s, SimpleNamespace(scheduler=srv.s, model_executor=srv, request_block_hasher=hasher())
        docs = [base.text(rng, rng.randrange(80, 240)) for _ in range(6)]
        for _ in range(400):
            if len(s.requests) < 12 and rng.random() < 0.5:
                doc = rng.choice(docs)
                srv.add(doc[: rng.randrange(1, len(doc) + 1)] + base.text(rng, rng.randrange(40)), rng.choice([1, 1, 2, 5, 40]), rng.randrange(3))
            x, mine = rng.random(), [r for r in s.requests if not r.startswith("echokv")]
            if x < 0.02 and mine:
                s.finish_requests(rng.choice(mine), RequestStatus.FINISHED_ABORTED)
            elif 0.02 < x < 0.025:
                s.reset_prefix_cache(reset_running_requests=rng.random() < 0.5)
            elif 0.025 < x < 0.028:
                s.finish_requests(None, RequestStatus.FINISHED_ABORTED)
            elif 0.028 < x < 0.035:
                engine._set_bits(core, rng.choice([3, 3.55, 4, 6, 8, None, None]))
            elif 0.035 < x < 0.08:
                s.set_pause_state(rng.choice([PauseState.UNPAUSED, *PauseState]))
            if s.has_requests():
                srv.plan()
                srv.sound()
                srv.finish()
        s.set_pause_state(PauseState.UNPAUSED)
        srv.run()
        assert not s.requests and not s.echokv_check.serving and not s.echokv_check.running


def test_old_answers_are_not_held_against_new_weights(monkeypatch):
    """pause, let the requests finish, reset the cache, change the weights, resume: checks still in line would compare the two."""
    from vllm.v1.core.sched.interface import PauseState

    monkeypatch.setenv("ECHOKV_CHECK_RATE", "1")
    srv = Server(monkeypatch, blocks=100, depth=1)
    s = srv.s
    for i in range(3):
        srv.add([i] * 50, 6)
    srv.plan()
    srv.finish()
    s.set_pause_state(PauseState.PAUSED_NEW)
    for _ in range(30):
        srv.plan()
        srv.finish()
    assert len(s.echokv_check.running) == 3
    assert s.reset_prefix_cache(reset_running_requests=True) and not s.requests
    s.set_pause_state(PauseState.UNPAUSED)
    srv.add([9] * 50, 6)
    srv.plan()
    srv.finish()
    s.reset_prefix_cache(reset_running_requests=True)  # in the middle of an answer
    srv.run()
    assert s.echokv_check.count == 0 and s.echokv_check.skipped == 4
    srv.add([8] * 50, 6)
    srv.run()
    assert s.echokv_check.count == 1


def test_bits_set_by_hand_stay(monkeypatch):
    from echokv_vllm import engine

    monkeypatch.setenv("ECHOKV_CHECK_RATE", "1")
    srv = Server(monkeypatch, blocks=100, fail=1)
    s, core = srv.s, SimpleNamespace(scheduler=srv.s, model_executor=srv, request_block_hasher=hasher())
    serve = lambda: [srv.add([i] * 50, 6) for i in range(4)] and srv.run()  # noqa: E731
    engine._set_bits(core, 3.5)
    serve()
    state = engine._engine_state(core)
    assert state["tuner"]["held"] and state["capacity"]["bits"] == 3.5 and state["check"]["over"] == 1 and state["tuner"]["counted"] == 0
    engine._set_bits(core, None)
    serve()
    state = engine._engine_state(core)
    assert not state["tuner"]["held"] and state["capacity"]["bits"] > 3.5 and state["tuner"]["counted"] > 0


@pytest.mark.parametrize("answers", [(20, 60), (64, 192), (200, 300)])
def test_a_change_completes_while_requests_keep_waiting(answers, monkeypatch):
    """Many running requests that keep growing, and always more in line: the blocks to be taken out of use must not all go to new requests."""
    from vllm import EngineArgs

    from echokv_vllm import engine

    monkeypatch.setenv("ECHOKV_CHECK_RATE", "0")
    init = EngineArgs.__init__
    monkeypatch.setattr(EngineArgs, "__init__", lambda self, **kw: init(self, **{**kw, "max_num_seqs": 64, "max_num_batched_tokens": 1024}))
    srv, rng = Server(monkeypatch, blocks=500, depth=1), random.Random(0)
    s, core, cap = srv.s, SimpleNamespace(scheduler=srv.s, model_executor=srv, request_block_hasher=None), srv.s.echokv_capacity

    def serve(steps):
        running = 0
        for i in range(steps):
            while len(s.waiting) < 8:
                srv.add(base.text(rng, rng.randrange(64, 200)), rng.randrange(*answers))
            srv.plan()
            srv.sound()
            srv.finish()
            running += len(s.running)
            if not cap.wanted and cap.limit <= cap.target and i:
                break
        return i, running / (i + 1)

    for _ in range(3):
        for bits in (4.7, 6, 3.6):
            engine._set_bits(core, 3.6)
            for _ in range(5):
                serve(30)  # full again
            before = len(s.running)
            engine._set_bits(core, bits)
            steps, running = serve(4 * answers[1])
            # Young requests may first take back what was collected, so it can take longer than one generation of them.
            assert steps < 2.5 * answers[1] and running > 0.5 * before, (bits, steps, running, before)
    assert cap.preempted_by_change == 0
