"""The part of EchoKV in vLLM's engine core: how many blocks vLLM may use (capacity.py) and live checks (check.py).

``install`` puts a mixin in front of whichever scheduler class vLLM picks and adds a few methods to ``EngineCore``, which
clients reach the same way in one process, with ``vllm serve`` or with several GPUs (control.py). Decisions travel to the workers
with the step they belong to, as an extra attribute of vLLM's ``SchedulerOutput``.

**More bits** (``Capacity.set``): fewer blocks. Free blocks with high ids are taken out of vLLM's hands, as far as running
requests can spare them; meanwhile the watermark keeps new requests from taking their place. Once the last blocks before
``limit`` are all collected, ``limit`` moves down and the workers turn their pages into memory for the others. Nobody is
preempted for it: when running requests need blocks before the change is complete, they get them back.

**Fewer bits**: more blocks, returned when a request needs one, since getting pages back can mean shrinking stored blocks.

With ``ECHOKV_AUTO=1`` nobody has to choose: the checks' results move the bits (tuner.py).
"""

from __future__ import annotations

import logging
import math
import os
import time
from functools import partial

from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import RequestStatus

from echokv_vllm import capacity
from echokv_vllm.check import Checker
from echokv_vllm.config import load_check, load_config
from echokv_vllm.tuner import Tuner

logger = logging.getLogger("vllm.echokv")

REMIND = 600  # seconds between warnings that the limit cannot be held
SPARE = 2  # blocks each running request may still grow by before a block is taken out of use


class Capacity:
    """How many of vLLM's blocks are in use. ``limit``: what the workers were told; ``target``: where it should be."""

    def __init__(self, sched, cfg, spec) -> None:
        from echokv_vllm.tiered_cache import TieredLayout

        self.s, self.mem_bits = sched, cfg.mem_bits
        self.kv, self.pool = sched.kv_cache_manager, sched.kv_cache_manager.block_pool
        self.n = self.pool.num_gpu_blocks
        self.bs = spec.block_size
        self._size = lambda bits: TieredLayout.per_token_bytes(spec.num_kv_heads, spec.head_size, bits, cfg.k_group, cfg.v_group)
        self.floor = min(self.n, -(-sched.max_model_len // self.bs) + 1)  # one request of any length must fit
        self.watermark = self.kv.watermark_blocks  # the user's own
        self.bits = float(cfg.mem_bits)
        self.limit = self.target = self.n
        self.held: set[int] = set()  # block ids out of vLLM's hands: all from ``limit`` on, and some of ``wanted``'s range
        self.wanted: set[int] = set()  # block ids still to be collected
        self.executor = None  # set by ``_attach``
        self.wait = 0  # steps before asking the workers again, after they had no room
        self.preempted = self.preempted_by_change = 0  # the second: while a change kept blocks from running requests
        if cfg.start_bits is not None:
            self.set(cfg.start_bits)

    def blocks_at(self, bits: float) -> int:
        """Blocks a server started at ``bits`` would have in the same memory."""
        return max(self.floor, int(self.n * self._size(self.mem_bits) / self._size(bits)))

    def set(self, bits: float) -> None:
        if not self.mem_bits <= bits <= 8:
            raise ValueError(f"bits must be from {self.mem_bits:g} (ECHOKV_MEM_BITS, which sets the number of blocks) to 8, got {bits}")
        self.bits, self.target = float(bits), self.blocks_at(bits)
        self._release([b for b in self.held if b < self.limit])
        self.wanted = set(range(self.target, self.limit))
        self.wait = 0
        self.step()

    def highest(self) -> float:
        """More bits than this change nothing: one request of any length must fit."""
        return max(self.mem_bits, next((b / 10 for b in range(80, 20, -1) if self.n * self._size(self.mem_bits) >= self.floor * self._size(b / 10)), 2.0))

    def in_force(self) -> float:
        """The setting the workers know: ``bits``, except while blocks are still being collected."""
        return self._bits_of(self.n * self._size(self.mem_bits) / self.limit)

    def _bits_of(self, size: float) -> float:
        two = self._size(2)
        return min(8.0, max(2.0, 2 + 6 * (size - two) / (self._size(8) - two)))

    def full(self) -> bool:
        """After a step was put together: is memory what keeps the next request waiting, or nearly all of it in use?"""
        s, free = self.s, self.pool.get_num_free_blocks()
        if free < 0.05 * self.limit:
            return True
        queue = s.waiting or s.kv_holding_waiting
        if not queue or len(s.running) >= s.max_num_running_reqs:
            return False
        return free < -(-queue.peek_request().num_tokens // self.bs) + self.kv.watermark_blocks + s._inflight_prefill_reserved_blocks()

    def real_bits(self) -> float:
        """What running requests' blocks have on average, if the pool gives them all that the others can spare. More than
        ``bits`` when the cache is not full: a block nobody reads keeps its page only (INT2)."""
        used = self.pool.num_gpu_blocks - 1 - self.pool.get_num_free_blocks() - len(self.held)
        if used <= 0:
            return 8.0
        return self._bits_of((self.n * self._size(self.mem_bits) - max(self.limit - used, 0) * self._size(2)) / used)

    def state(self) -> dict:
        return {
            "real_bits": self.real_bits(), "bits": self.bits, "bits_in_force": self.in_force(), "blocks": self.n, "blocks_in_use": self.limit, "blocks_target": self.target,
            "tokens": (self.limit - 1) * self.bs, "changing": bool(self.wanted), "preempted": self.preempted,
            "preempted_by_change": self.preempted_by_change,
        }

    # -- vLLM's blocks -----------------------------------------------------------

    def _take(self, ids: list[int]) -> None:
        for i in ids:
            block = self.pool.blocks[i]
            self.pool.free_block_queue.remove(block)
            self.pool._maybe_evict_cached_block(block)
            block.ref_cnt = 1
        self.held.update(ids)

    def _release(self, ids: list[int]) -> None:
        self.held.difference_update(ids)
        self.pool.free_blocks([self.pool.blocks[i] for i in sorted(ids)])

    def step(self) -> None:
        """Before vLLM puts a step together."""
        s = self.s
        need = len(s.running) + s._inflight_prefill_reserved_blocks()  # blocks running requests may ask for right now
        grow = 0
        if self.wanted:
            free = self.pool.get_num_free_blocks()
            grow = sum(min(SPARE, max(0, -(-(r.num_prompt_tokens + r.max_tokens - r.num_tokens) // self.bs))) for r in s.running)
            room = free - max(need, grow + s._inflight_prefill_reserved_blocks())
            if room > 0:
                blocks = self.pool.blocks
                ids = [i for i in sorted(self.wanted, reverse=True) if blocks[i].ref_cnt == 0][:room]
                self._take(ids)
                self.wanted.difference_update(ids)
                self.limit = 1 + max(self.wanted, default=self.target - 1)
            elif free < need:
                self._give_back(need - free, self.n)
        elif self.target > self.limit:
            queue = s.waiting or s.kv_holding_waiting
            if queue and len(s.running) < s.max_num_running_reqs:
                need += -(-queue.peek_request().num_tokens // self.bs) + self.watermark
            free = self.pool.get_num_free_blocks()
            if free < need:
                self._give_back(max(need - free, self.n // 32), self.target)
        # New requests leave alone what is being collected and what the running ones will need. Without the second part they took every
        # block that the first line above holds back, and with many long answers the change never completed (H100, 2026-12-28).
        self.kv.watermark_blocks = self.watermark + (len(self.wanted) + grow if self.wanted else 0)

    def _give_back(self, count: int, most: int) -> None:
        """Return ``count`` blocks to vLLM: first those the workers do not know of yet, then lent ones, up to ``most``."""
        loose = sorted(b for b in self.held if b < self.limit)[:count]
        self._release(loose)
        self.wanted.update(loose)
        limit = min(self.limit + count - len(loose), most)
        if limit <= self.limit:
            return
        if self.wait:
            self.wait -= 1
            return
        if not all(self.executor.collective_rpc("apply_model", args=(partial(_return_pages, limit=limit),))):
            self.wait = 16  # no room: try again when some blocks have finished. (Ranks that had it lend again.)
            return
        back = range(self.limit, limit)
        self.limit = limit
        self._release(list(back))
        self.wanted.update(b for b in back if b >= self.target)

    def all_free(self, reset):
        """Run ``reset``, which insists that vLLM holds no blocks."""
        ids = list(self.held)
        self._release(ids)
        try:
            return reset()
        finally:
            self._take(ids)


def _return_pages(model, limit: int) -> bool:
    from echokv_vllm.control import iter_layers

    stores = [impl.store for _, impl in iter_layers(model)]
    if not stores or stores[0] is None or stores[0].pool.limit >= limit:
        return True
    return capacity.set_limit(stores, limit)


class EchoKVScheduler:
    """Mixin in front of vLLM's scheduler class."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        cfg, check = load_config() if _enabled() else None, load_check()
        groups = self.kv_cache_config.kv_cache_groups
        if cfg is not None:
            _check_backend(self.vllm_config)
        self.echokv_capacity = None
        if cfg is not None and cfg.priced and cfg.controller.fixed_bits is None and len(groups) == 1:
            self.echokv_capacity = Capacity(self, cfg, groups[0].kv_cache_spec)
        elif cfg is not None and cfg.start_bits is not None:
            raise ValueError("ECHOKV_START_BITS does not work with this model or these settings")
        self.echokv_host = None
        if cfg is not None and cfg.host_gib and cfg.host_evicted and self.cache_config.enable_prefix_caching and len(groups) == 1:
            stored = self.kv_cache_config.num_blocks * groups[0].kv_cache_spec.page_size_bytes * len(groups[0].layer_names)
            from echokv_vllm.host_tier import HostTier

            # More names than the ring can hold blocks for, whatever tiers they have. The workers know which are still there.
            self.echokv_host = HostTier(self, int((1 + 3 * cfg.host_gib * 2**30 / stored) * self.kv_cache_config.num_blocks))
        self.echokv_check = None
        if check is not None:
            mode = self.vllm_config.model_config.logprobs_mode
            if mode != "raw_logprobs":
                raise ValueError(f"ECHOKV_CHECK_RATE needs logprobs_mode raw_logprobs, not {mode}")
            whole = None if self.scheduler_config.enable_chunked_prefill else self.max_num_scheduled_tokens
            self.echokv_check = Checker(check, super().add_request, whole)
            if self.echokv_capacity is not None:
                self.echokv_check.bits = lambda: self.echokv_capacity.bits
        self.echokv_tuner, self.echokv_held, self.echokv_warned = None, False, -math.inf
        if cfg is not None and cfg.auto_share is not None:
            cap = self.echokv_capacity
            if cap is None:
                raise ValueError("ECHOKV_AUTO=1 does not work with this model: it has more than one kind of KV cache")
            self.echokv_tuner = Tuner(cap.bits, cap.mem_bits, cfg.auto_share, highest=cap.highest())
            self.echokv_check.judge, self.echokv_check.submit = self._judge, self._check_next
            self._search()
            logger.info(
                "EchoKV sets its own bits: from %g, never below %g. At most %.0f%% of requests may drift more than %g nats per token from full precision; "
                "%g%% are checked, five times as many while the bits move. The cache holds %d tokens now, %d at the lowest setting.", cap.bits, cap.mem_bits,
                100 * cfg.auto_share, check.limit, 100 * check.rate, cap.state()["tokens"], (cap.n - 1) * cap.bs)
            if self.cache_config.enable_prefix_caching and not cfg.host_gib:
                logger.warning(
                    "EchoKV: prefix caching is on and ECHOKV_HOST_GIB is not set. Cached prompts that nobody reads give up precision for good, so a later "
                    "question about them can be answered worse than with INT4. Set ECHOKV_HOST_GIB (CPU memory per GPU, e.g. 16) to get it back.")

    # -- ECHOKV_AUTO: the checks' results move the bits ------------------------------

    def _judge(self, failed: bool, setting: float, full: bool) -> bool:
        if self.echokv_held:  # somebody pinned the bits
            return False
        counted = self.echokv_tuner.update(failed, setting, full)
        self._search()
        if self.echokv_tuner.state()["stuck"] and time.monotonic() - self.echokv_warned > REMIND:
            self.echokv_warned = time.monotonic()
            logger.warning("EchoKV: the quality limit cannot be held: %.0f%% of the last checks drifted too far, and %g bits is the most this cache allows. "
                           "Raise ECHOKV_CHECK_LIMIT if that is acceptable, or serve this model without EchoKV.",
                           100 * self.echokv_tuner.state()["failing"], self.echokv_tuner.highest)
        return counted

    def _search(self) -> None:
        """Check five times as many requests while the setting still moves."""
        check, tuner = self.echokv_check, self.echokv_tuner
        check.rate = min(1.0, check.cfg.rate * (5 if tuner.busy else 1))

    def _check_next(self, request) -> None:
        """Queue a check ahead of the requests that wait: what it says is about now."""
        super().add_request(request)
        queue = self.waiting
        if self.policy == SchedulingPolicy.FCFS and queue and queue[-1] is request:
            queue.pop()
            queue.prepend_request(request)

    def _tune(self) -> None:
        cap, tuner = self.echokv_capacity, self.echokv_tuner
        if self.echokv_held:
            return
        bits = min(max(math.ceil(10 * tuner.bits - 1e-6) / 10, cap.mem_bits), 8.0)  # in steps, so that blocks do not go back and forth
        if bits != cap.bits:
            t = tuner.state()
            logger.info("EchoKV: %g -> %g bits per value (%s of the last checks drifted too far, %d counted so far)", cap.bits, bits,
                        "none" if not t["failing"] else f"{t['failing']:.0%}", t["counted"])
            cap.set(bits)

    def schedule(self, *args, **kwargs):
        cap, check = self.echokv_capacity, self.echokv_check
        if self.echokv_tuner is not None:
            self._tune()
        if cap is not None:
            cap.step()
        out = super().schedule(*args, **kwargs)
        if cap is not None and check is not None and check.serving:
            check.note(out.num_scheduled_tokens, cap.in_force(), cap.full(), cap.real_bits())
        keep = low = done = evicted = loads = ()
        if check is not None and out.total_num_scheduled_tokens:  # else the workers would not see the message
            keep, low, done = check.scheduled(out.num_scheduled_tokens, lambda r: self.kv_cache_manager.get_block_ids(r)[0])
        if self.echokv_host is not None and out.total_num_scheduled_tokens:
            evicted, loads = self.echokv_host.message()
        if cap is not None or keep or low or done or evicted or loads:
            out.echokv = capacity.Message(
                cap.limit if cap is not None else None, list(keep), list(low), list(done), list(evicted), list(loads)
            )
        return out

    def _preempt_request(self, *args, **kwargs):
        cap = self.echokv_capacity
        if cap is not None:
            cap.preempted += 1
            cap.preempted_by_change += bool(cap.wanted and cap.held)
        return super()._preempt_request(*args, **kwargs)

    def add_request(self, request) -> None:
        if self.echokv_check is not None and request.request_id not in self.requests:
            self.echokv_check.arrived(request)
        super().add_request(request)

    def finish_requests(self, request_ids, finished_status):
        if request_ids is not None and not isinstance(request_ids, str):
            request_ids = list(request_ids)
        out = super().finish_requests(request_ids, finished_status)
        if self.echokv_check is not None:
            self.echokv_check.aborted(request_ids)
        return out

    def update_from_output(self, *args, **kwargs):
        out = super().update_from_output(*args, **kwargs)
        check = self.echokv_check
        if check is not None:
            old = len(check.done_blocks)
            check.absorb(out)
            self._forget(check.done_blocks[old:])
        return out

    def _forget(self, ids: list[int]) -> None:
        """A check's blocks are useless once it is done: reuse them before any that a prefix may still hit."""
        pool, host = self.kv_cache_manager.block_pool, self.echokv_host
        if host is not None:
            host.skip = True
        for i in ids:
            block = pool.blocks[i]
            pool._maybe_evict_cached_block(block)
            if block.ref_cnt == 0:
                pool.free_block_queue.remove(block)
                pool.free_block_queue.prepend_n([block])
        if host is not None:
            host.skip = False

    def reset_prefix_cache(self, *args, **kwargs) -> bool:
        reset = partial(super().reset_prefix_cache, *args, **kwargs)
        # The weights may be about to change.
        if self.echokv_host is not None:
            self.echokv_host.clear()
        if self.echokv_check is not None and (checks := self.echokv_check.drop()):
            super().finish_requests(checks, RequestStatus.FINISHED_ABORTED)
        return reset() if self.echokv_capacity is None else self.echokv_capacity.all_free(reset)


# -- EngineCore methods, for control.py ------------------------------------------------


def _attach(engine):
    """The scheduler exists before anything here can see the engine, so it learns of it at the first request or call."""
    s = engine.scheduler
    if getattr(s, "echokv_capacity", None) is not None:
        s.echokv_capacity.executor = engine.model_executor
    host = getattr(s, "echokv_host", None)
    if host is not None and host.executor is None:
        # Only now: an engine that finds a connector when it starts expects one in every worker, too.
        host.executor, s.connector = engine.model_executor, host
        if s.log_stats:
            from vllm.v1.metrics.stats import PrefixCacheStats

            s.connector_prefix_cache_stats = PrefixCacheStats()
    if getattr(s, "echokv_check", None) is not None:
        s.echokv_check.hasher = engine.request_block_hasher
    return s


def _set_bits(engine, bits: float | None) -> dict:
    s = _attach(engine)
    cap, tuner = getattr(s, "echokv_capacity", None), getattr(s, "echokv_tuner", None)
    if cap is None:
        raise ValueError("changing the bits needs ECHOKV_ENABLE=1 and tiers chosen by price (ECHOKV_SCORES), not pinned ones")
    if bits is None and tuner is None:
        raise ValueError("without ECHOKV_AUTO=1 nothing else decides about the bits: give a number")
    if bits is not None:
        cap.set(bits)
    if tuner is not None:
        s.echokv_held = bits is not None
        tuner.restart(cap.bits)
        s._search()
    return cap.state()


def _engine_state(engine) -> dict:
    s = _attach(engine)
    cap, check, host = (getattr(s, name, None) for name in ("echokv_capacity", "echokv_check", "echokv_host"))
    tuner = getattr(s, "echokv_tuner", None)
    return {"tuner": tuner and {**tuner.state(), "held": s.echokv_held}, "capacity": cap and cap.state(), "check": check and check.summary(), "host": host and host.state()}


def _check_backend(vllm_config) -> None:
    """This side takes blocks out of use and trusts the workers to do something with them, so they had better run EchoKV."""
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    backend = vllm_config.attention_config.backend
    if not current_platform.is_cpu() and backend != AttentionBackendEnum.CUSTOM:
        raise ValueError(f"ECHOKV_ENABLE=1, but vLLM uses the attention backend {backend and backend.name}: start it with --attention-backend CUSTOM")


def _enabled() -> bool:
    return os.environ.get("ECHOKV_ENABLE", "0") == "1"


def install() -> None:
    """Hook vLLM's engine core and model runners (idempotent)."""
    from vllm.config import SchedulerConfig
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore

    get = SchedulerConfig.get_scheduler_cls
    if not getattr(get, "_echokv", False):

        def get_scheduler_cls(self):
            base = get(self)
            if not issubclass(base, Scheduler) or issubclass(base, EchoKVScheduler):
                return base
            return type(f"EchoKV{base.__name__}", (EchoKVScheduler, base), {})

        get_scheduler_cls._echokv = True
        SchedulerConfig.get_scheduler_cls = get_scheduler_cls

        add = EngineCore.add_request

        def add_request(self, *args, **kwargs):
            _attach(self)
            return add(self, *args, **kwargs)

        EngineCore.add_request = add_request
        EngineCore.echokv_set_bits = _set_bits
        EngineCore.echokv_state = _engine_state
    if _enabled():
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as V2
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner as V1

        for runner in (V1, V2):
            _pass_message(runner)


def _pass_message(runner) -> None:
    run = runner.execute_model
    if getattr(run, "_echokv", False):
        return

    def execute_model(self, scheduler_output, *args, **kwargs):
        capacity.message = getattr(scheduler_output, "echokv", None)
        return run(self, scheduler_output, *args, **kwargs)

    execute_model._echokv = True
    runner.execute_model = execute_model
