"""Blocks that vLLM drops and the host keeps: vLLM's real scheduler with ours in front, and the workers' real bookkeeping.

No model runs and the data is symbolic: every position of every block holds a number that stands for "this token after exactly
these others", carried along by copies out and back. So each read of each request is checked, over far more traffic than an engine could
serve in a test. test_spare.py checks the bytes, and the whole thing in vLLM."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")

BS = 16
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # only its config is read


class Worker:
    def __init__(self, n, bits, fixed, host, seed, layers=2):
        from echokv_vllm.spare import BEST, SpareCopies
        from echokv_vllm.tiered_cache import TieredLayout, new_stores

        layout = TieredLayout(num_kv_heads=1, head_size=32, block_size=BS, mem_bits=bits, k_group=16, v_group=32)
        self.stores = new_stores(layout, n, layers, residual_slots=64, priced=not fixed, only_int4=bool(fixed))
        self.pool, self.layers, self.fixed = self.stores[0].pool, layers, fixed
        spare = self.pool.spare = SpareCopies(layout, layers, n, host, None)
        spare.save, spare.restore, self.best = self.save, self.restore, BEST
        self.holds = np.full((layers, n, BS), -1, dtype=np.int64)  # what each position holds
        self.ring = np.full(spare.size // 8, -1, dtype=np.int64)  # which copy each word belongs to
        self.copies, self.names = [], {}
        self.tokens, self.rng = {}, random.Random(seed)
        self.loaded = 0

    def save(self, lead, ls, bs, plan):
        spare = self.pool.spare
        for bits, i, pos in plan:
            words = spare.entry(min(bits, self.best)) // 8
            for k, j in enumerate(i.tolist()):
                a = pos % spare.size // 8 + k * words
                assert a + words <= self.ring.size
                self.ring[a : a + words] = len(self.copies)
                self.copies.append((a, words, self.holds[ls[j], bs[j]].copy()))

    def restore(self, lead, ops, tables):
        spare = self.pool.spare
        for l, b, _, old, at in ops.tolist():
            a, words = at % spare.size // 8, spare.entry(old) // 8
            ids = np.unique(self.ring[a : a + words])
            assert ids.size == 1 and self.copies[ids[0]][:2] == (a, words), "a promised copy was overwritten"
            self.holds[l, b] = self.copies[ids[0]][2]

    def name(self, tokens):
        out, before = [], -1
        for t in tokens:
            before = self.names.setdefault((before, t), len(self.names))
            out.append(before)
        return np.array(out)

    def execute(self, out, reqs) -> dict:
        """As the builder does it (backend.py), and then what the forward pass reads and writes."""
        from echokv_vllm import capacity
        from echokv_vllm.kernels import shrink
        from echokv_vllm.tiered_cache import prepare

        if not out.total_num_scheduled_tokens:
            return {}
        pool, spare, shared, m, load = self.pool, self.pool.spare, self.stores[0].shared, getattr(out, "echokv", None), None
        if m is not None and m.evicted:
            spare.evict(self.stores[0], *np.array(m.evicted, dtype=np.int64).T)
        if m is not None and m.loads:
            load = tuple(np.concatenate([np.array(x[i], dtype=np.int64) for x in m.loads]) for i in (0, 1))
            self.loaded += load[0].size
        if m is not None and m.limit is not None and m.limit != pool.limit:
            capacity.set_limit(self.stores, m.limit)
        rows = [(blocks[i], i, -(-(done + n) // BS)) for _, done, n, blocks in reqs.values() for i in range(-(-(done + n) // BS))]
        live = tuple(np.array(rows).T)
        pool.refresh(*live)
        if not self.fixed:
            pool.quote()
        for _, done, n, blocks in reqs.values():
            new = np.array([p // BS for p in range(done, done + n) if p % BS == 0], dtype=np.int64)
            if new.size:
                pool.place(np.array(blocks)[new], new, np.full(new.size, -(-(done + n) // BS)))
        for blocks, _, index, count in m.loads if load else ():
            pool.place(np.array(blocks), np.array(index), np.full(len(blocks), count))
        slots = [blocks[p // BS] * BS + p % BS for _, done, n, blocks in reqs.values() for p in range(done, done + n)]
        plan = shared.planner.plan(torch.tensor(slots), load and load[0])
        assert not plan.evictions
        prepare(self.stores, plan, self.fixed or 8, lambda: live, load)
        if not self.fixed:
            pool.grow(plan.touched_np, among=np.unique(live[0]))
            pool.grow(plan.touched_np, most=50)
        shared.commit(plan, load and load[0])
        batch = shrink.collect(self.stores)
        if batch is not None:
            self.save(None, batch.layer, batch.rows[:, 1], batch.saves)
        spare.end_step()
        for ops, tables in pool.take_grown():
            self.restore(None, ops, tables)
        wants, res = {}, {}
        for rid, (tokens, done, n, blocks) in reqs.items():
            if tokens is not None:
                self.tokens[rid] = tokens
            want = wants[rid] = self.name(self.tokens[rid][: done + n])
            for p in range(done, done + n):
                self.holds[:, blocks[p // BS], p % BS] = want[p]
        for rid, (_, done, n, blocks) in reqs.items():
            got = self.holds[:, blocks[: -(-(done + n) // BS)]].reshape(self.layers, -1)[:, : done + n]
            assert (got == wants[rid]).all(), f"{rid} reads something else than its own prefix"
            res[rid] = []
            if done + n == len(self.tokens[rid]):
                res[rid] = [self.rng.randrange(3)]
                self.tokens[rid] += res[rid]
        return res


class Server:
    """An engine core without an engine. ``depth`` steps are planned ahead; the workers answer in order, as vLLM's executors do."""

    def __init__(self, monkeypatch, blocks=40, policy="fcfs", depth=0, chunk=0, budget=128, bits=3, fixed=0, host=2**17, seed=0):
        from vllm import EngineArgs
        from vllm.v1.core.sched.async_scheduler import AsyncScheduler
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
        from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
        from vllm.v1.structured_output import StructuredOutputManager

        from echokv_vllm import control
        from echokv_vllm.engine import EchoKVScheduler, _attach

        for k, v in {"ENABLE": 1, "MEM_BITS": 4 if fixed else bits, "HOST_GIB": host / 2**30, **({"FIXED_BITS": fixed} if fixed else {"SCORES": "generic"})}.items():
            monkeypatch.setenv(f"ECHOKV_{k}", str(v))
        cfg = EngineArgs(model=MODEL, max_model_len=512, max_num_seqs=6, max_num_batched_tokens=budget, block_size=BS, enable_prefix_caching=True,
                         long_prefill_token_threshold=chunk, scheduling_policy=policy, async_scheduling=depth > 0).create_engine_config()
        cfg.cache_config.num_gpu_blocks = blocks
        cfg.scheduler_config.watermark = 0.0
        register_all_kvcache_specs(cfg)
        spec = FullAttentionSpec(block_size=BS, num_kv_heads=1, head_size=32, dtype=torch.int8)
        kv = KVCacheConfig(num_blocks=blocks, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)])
        cls = type("Test", (EchoKVScheduler, AsyncScheduler if depth else Scheduler), {})
        self.s = cls(vllm_config=cfg, kv_cache_config=kv, block_size=BS, log_stats=True, structured_output_manager=StructuredOutputManager(cfg))
        self.s.use_v2_model_runner = False
        self.w, self.depth, self.jobs, self.asked, self.count = Worker(blocks, 4 if fixed else bits, fixed, host, seed), depth, [], 0, 0
        monkeypatch.setattr(control, "iter_layers", lambda w: [("", SimpleNamespace(store=st)) for st in w.stores])
        _attach(SimpleNamespace(scheduler=self.s, model_executor=self, request_block_hasher=None))
        self.host = self.s.echokv_host
        assert self.s.connector is self.host is not None

    def collective_rpc(self, method, args):
        self.asked += 1
        self.work()
        return [args[0](self.w)]

    def work(self):
        for job in self.jobs:
            if job[2] is None:
                job[2] = self.w.execute(*job[:2])

    def add(self, tokens, new, priority=0):
        from vllm import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
        from vllm.v1.request import Request

        if not self.count:
            init_none_hash(sha256)
        self.count += 1
        sp = SamplingParams(max_tokens=new, ignore_eos=True)
        sp.update_from_generation_config({}, 0)
        self.s.add_request(Request(f"r{self.count}", tokens, sp, None, arrival_time=float(self.count), priority=priority, block_hasher=get_request_block_hasher(BS, sha256)))
        return f"r{self.count}"

    def plan(self):
        out, reqs = self.s.schedule(), {}
        cached = out.scheduled_cached_reqs
        done = {r.req_id: r.num_computed_tokens for r in out.scheduled_new_reqs} | dict(zip(cached.req_ids, cached.num_computed_tokens))
        whole = {r.req_id for r in out.scheduled_new_reqs} | set(cached.resumed_req_ids)
        for rid, n in out.num_scheduled_tokens.items():
            tokens = list(self.s.requests[rid]._all_token_ids) if rid in whole else None
            reqs[rid] = tokens, done[rid], n, list(self.s.kv_cache_manager.get_block_ids(rid)[0])
        self.jobs.append([out, reqs, None])
        return out

    def finish(self, left=None):
        from vllm.v1.outputs import ModelRunnerOutput

        while len(self.jobs) > (self.depth if left is None else left):
            self.work()
            out, _, res = self.jobs.pop(0)
            self.s.update_from_output(out, ModelRunnerOutput(
                req_ids=list(res), req_id_to_index={r: i for i, r in enumerate(res)}, sampled_token_ids=list(res.values()),
                logprobs=None, prompt_logprobs_dict={}, pooler_output=[]))

    def run(self):
        while self.s.has_requests():
            self.plan()
            self.finish()
        self.finish(0)


KINDS = {
    "plain": {}, "async": dict(depth=1), "two ahead, chunks": dict(depth=2, chunk=64), "small ring": dict(depth=1, host=60000), "INT4": dict(depth=1, fixed=4),
    "priority": dict(policy="priority", chunk=64), "priority, async": dict(policy="priority", chunk=64, depth=1),
}


@pytest.mark.parametrize("kind", KINDS)
def test_every_request_reads_its_own_prefix(kind, monkeypatch):
    """Requests about the same few documents, too many for the cache; some are aborted, the cache is reset now and then, the bits change."""
    from vllm.v1.request import RequestStatus

    loaded = 0
    for seed in range(6):
        rng = random.Random(seed)
        srv = Server(monkeypatch, seed=seed, **KINDS[kind])
        s = srv.s
        docs = [[rng.randrange(1000) for _ in range(rng.randrange(80, 240))] for _ in range(6)]
        for _ in range(300):
            if len(s.requests) < 8 and rng.random() < 0.5:
                doc = rng.choice(docs)
                srv.add(doc[: rng.randrange(20, len(doc) + 1)] + [rng.randrange(1000) for _ in range(rng.randrange(1, 40))], rng.randrange(1, 40), rng.randrange(3))
            if rng.random() < 0.02 and s.requests:
                s.finish_requests(rng.choice(list(s.requests)), RequestStatus.FINISHED_ABORTED)
            if rng.random() < 0.005:
                s.reset_prefix_cache(reset_running_requests=rng.random() < 0.5)
                assert not srv.host.index
            if s.echokv_capacity is not None and rng.random() < 0.05:
                s.echokv_capacity.set(rng.choice([3, 3.5, 4, 5]))
            if s.has_requests():
                srv.plan()
            if rng.random() < 0.3:
                srv.work()
            srv.finish()
        assert len(srv.host.index) + len(srv.host.unused) == srv.host.slots
        loaded += srv.w.loaded
    assert loaded > 50


def text(rng, n):
    return [rng.randrange(1000) for _ in range(n)]


@pytest.mark.parametrize("depth", [0, 1])
def test_a_block_taken_away_in_the_step_that_gave_it(depth, monkeypatch):
    """With priorities vLLM may hand out a block, name what it will hold, preempt that request and hand the block to another, all while
    planning one step. The name must not stand for what the block held before."""
    rng, srv = random.Random(0), Server(monkeypatch, blocks=45, policy="priority", depth=depth, chunk=64, host=2**18)
    for _ in range(2):
        srv.add(text(rng, 352), 1)
        srv.run()
    srv.add(text(rng, 500), 4, priority=5)
    srv.plan()
    srv.add(text(rng, 440), 4, priority=0)
    srv.run()
    assert srv.s.echokv_capacity.preempted == 1 and srv.w.loaded > 0


def test_the_workers_are_asked_once_while_a_request_waits(monkeypatch):
    rng, srv = random.Random(0), Server(monkeypatch, blocks=81, budget=512, depth=1, host=2**20)
    doc = text(rng, 30 * BS)
    srv.add(doc + text(rng, 4), 1)
    srv.run()
    for _ in range(3):  # the document leaves the GPU
        srv.add(text(rng, 25 * BS), 1)
        srv.run()
    srv.add(doc[: 5 * BS] + text(rng, 3), 1)  # its first blocks come back
    srv.run()
    one = [srv.add(text(rng, 25 * BS + 2), 13) for _ in range(2)][0]
    while srv.s.requests[one].num_output_tokens < 1:
        srv.plan()
        srv.finish()
    before, steps = srv.asked, 0
    last = srv.add(doc + text(rng, 16), 1)
    while srv.s.requests[last].num_computed_tokens == 0:
        srv.plan()
        srv.finish()
        steps += 1
    assert steps > 5 and srv.asked == before + 1 and srv.host.hits >= 25 * BS
    srv.run()
