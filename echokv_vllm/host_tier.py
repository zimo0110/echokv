"""Prefixes that vLLM no longer holds on the GPU, but the host does: the scheduler's side (spare.py has the data).

vLLM keeps the blocks of finished requests until it needs them for something else, and then their content is lost. With
``ECHOKV_HOST_GIB`` it goes to the host first: ``_evicted`` notes the block's hash (which stands for its tokens and all before them)
and names a slot for it, and the workers copy it there in the step that reuses the block. When a new request's prefix goes on in
such slots, vLLM is told that these tokens are computed already, and the workers fill the request's new blocks before the step
runs. The same for a preempted request that comes back.

To vLLM this is a KV connector, its interface for prefixes that live elsewhere, but only the scheduler sees one: decisions reach
the workers with the step (capacity.Message). The workers alone know which copies the ring still has, so they are asked before
a prefix is promised. The question runs after every step already sent and before the one being planned, so the answer is exact.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import partial

import numpy as np
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.metrics.cache_hit_source import CacheHitSource

LEAST = 4  # blocks: a shorter prefix is recomputed, rather than asking the workers


class HostTier(KVConnectorBase_V1):
    _cache_hit_source = CacheHitSource.HOST  # in vLLM's statistics

    def __init__(self, sched, slots: int) -> None:  # not the base class's: it wants vLLM's own connector settings
        self.s, self.kv, self.pool = sched, sched.kv_cache_manager, sched.kv_cache_manager.block_pool
        self.bs = sched.block_size
        self.slots = slots
        self.index: OrderedDict = OrderedDict()  # block hash -> slot, the least recently used first
        self.unused = list(range(slots))[::-1]
        # Not sent yet. Slot -> (block, whether the slot may still hold the same content from before).
        self.out: dict[int, tuple[int, bool]] = {}
        self.loads: list = []
        self.fresh: set[int] = set()  # blocks handed out since the last step was sent: nothing has been computed in them
        self.found: tuple | None = None  # (request id, first block, slots) of the last answer to vLLM
        self.executor = None  # set by engine._attach
        self.skip = False  # blocks evicted now are not worth keeping
        self.hits = self.evictions = self.gone = 0  # tokens found here; blocks sent here; blocks looked for that the ring had lost
        evict, get = self.pool._maybe_evict_cached_block, self.pool.get_new_blocks

        def _maybe_evict_cached_block(block):
            key = block.block_hash
            gone = evict(block)
            # Another block may hold the same: then nothing is lost yet.
            if gone and key is not None and not self.skip and self.pool.cached_block_hash_to_block.get_one_block(key) is None:
                self._evicted(key, block.block_id)
            return gone

        def get_new_blocks(*args, **kwargs):
            blocks = get(*args, **kwargs)
            ids = {b.block_id for b in blocks}
            if self.loads and not self.fresh.isdisjoint(ids):  # their first owner was preempted before the step was even sent
                self.loads = [([*zip(*(x for x in zip(*load[:3]) if x[0] not in ids))] or [(), (), ()]) + [load[3]] for load in self.loads]
            self.fresh |= ids
            return blocks

        self.pool._maybe_evict_cached_block = _maybe_evict_cached_block
        self.pool.get_new_blocks = get_new_blocks

    def _evicted(self, key, block: int) -> None:
        # vLLM names a block's content when it plans the step that computes it. With priorities it may take the block away again in
        # the same plan, and then that content never comes to be: the block still holds what was there before.
        if block in self.fresh:
            return
        slot = self.index.pop(key, None)
        again = slot is not None
        if not again:
            slot = self.unused.pop() if self.unused else self.index.popitem(last=False)[1]
        self.index[key] = slot
        self.out[slot] = block, again
        self.evictions += 1

    def message(self) -> tuple[list, list]:
        """What the workers must do in the step just planned."""
        out, loads = [(block, slot, again) for slot, (block, again) in self.out.items()], [x for x in self.loads if x[0]]
        self.out, self.loads = {}, []
        self.fresh.clear()
        return out, loads

    def clear(self) -> None:
        self.unused = list(range(self.slots))[::-1]
        self.index.clear()
        self.out.clear()

    def state(self) -> dict:
        return {"slots": self.slots, "used": len(self.index), "evictions": self.evictions, "tokens_found": self.hits, "blocks_gone": self.gone}

    # -- vLLM asks -----------------------------------------------------------

    def get_num_new_matched_tokens(self, request, num_computed_tokens: int) -> tuple[int, bool]:
        self.found = None
        if request.skip_reading_prefix_cache or self.executor is None:
            return 0, False
        first, hashes = num_computed_tokens // self.bs, request.block_hashes
        keys, slots = [], []
        for i in range(first, min(len(hashes), (request.num_tokens - 1) // self.bs)):
            key = make_block_hash_with_group_id(hashes[i], 0)
            slot = self.index.get(key)
            if slot is None or slot in self.out:
                break
            keys.append(key)
            slots.append(slot)
        if len(slots) < LEAST or not self._fits(request, hashes[:first]):
            return 0, False
        have = min(self.executor.collective_rpc("apply_model", args=(partial(_still_there, slots=slots),)))
        if have < len(keys):  # the ring has moved on
            self.unused.append(self.index.pop(keys[have]))
            self.gone += 1
        if have < LEAST:
            return 0, False
        for key in keys[:have]:
            self.index.move_to_end(key)
        self.found = request.request_id, first, slots[:have]
        return have * self.bs, False

    def _fits(self, request, local) -> bool:
        """Can the request start at all? vLLM asks again in every step until it can, and the workers should not be.
        ``local``: hashes of the blocks it finds on the GPU. Those that nobody uses count as free until it takes them."""
        need = -(-request.num_tokens // self.bs) + (self.kv.watermark_blocks if self.s.running else 0)
        for h in local:
            block = self.pool.cached_block_hash_to_block.get_one_block(make_block_hash_with_group_id(h, 0))
            need -= block is not None and block.ref_cnt > 0
        return self.pool.get_num_free_blocks() >= need

    def update_state_after_alloc(self, request, blocks, num_external_tokens: int) -> None:
        if not num_external_tokens:
            return
        rid, first, slots = self.found
        assert rid == request.request_id and num_external_tokens == len(slots) * self.bs
        ids = blocks.get_block_ids()[0][first : first + len(slots)]
        self.loads.append([ids, slots, range(first, first + len(slots)), -(-request.num_tokens // self.bs)])
        self.hits += num_external_tokens

    def build_connector_meta(self, scheduler_output):
        return None

    def request_finished(self, request, block_ids) -> tuple[bool, None]:
        return False, None

    def reset_cache(self) -> bool:
        self.clear()
        return True

    # -- a worker's part: not used, the backend moves the data -------------------

    def start_load_kv(self, forward_context, **kwargs) -> None: ...

    def wait_for_layer_load(self, layer_name: str) -> None: ...

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs) -> None: ...

    def wait_for_save(self) -> None: ...


def _still_there(model, slots: list[int]) -> int:
    """How many of ``slots``, from the first on, can be loaded in every layer."""
    from echokv_vllm.control import iter_layers

    store = next((impl.store for _, impl in iter_layers(model)), None)
    if store is None or store.pool.spare is None:
        return 0
    ok = store.pool.spare.tiers_of(np.array(slots)).all(0)
    return int(ok.size if ok.all() else ok.argmin())
