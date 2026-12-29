"""vLLM attention backend for EchoKV's closed-loop mixed-precision KV cache.

No vLLM fork: the backend changes only what vLLM asks every backend for.

* ``customize_spec`` declares the page as one opaque byte state per token
  (``num_head_slots=1``, ``state_content_bytes`` sized for ``mem_bits``),
  so vLLM's cache manager, memory profiler and block tables budget exactly
  the bytes ``TieredKVCache`` uses. vLLM allocates all layers as one buffer;
  the builder divides it into pages and one chunk pool for all layers.
* The metadata builder does every host-side step once per step, for all
  layers: it plans the step's writes (write_plan.py), opens blocks and picks
  their tiers (pool.py), uploads all metadata in one copy, and runs the
  canary for every layer at once on the step after a fire (δ̂ for every
  tier, averaged across TP ranks so all ranks reach the same decision,
  then each layer's controller ticks).
* ``do_kv_cache_update`` and ``forward`` only launch kernels on device
  metadata: quantize incoming K/V into the tiered store, read each block at
  the precision it was stored at, and stash the canary's query rows. So
  decode-only batches run as full CUDA graphs, like stock attention.

Without Triton (CPU, or head sizes that are not powers of 2) the kernels
fall back to the pure-PyTorch reference path (gather, dequantize, SDPA per
request), which is also the oracle the Triton kernels are tested against.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import torch
from torch.profiler import record_function

from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.forward_context import get_forward_context
from vllm.v1.attention.backends.utils import get_num_attention_heads_from_layers
from vllm.v1.kv_cache_interface import AttentionSpec

from echokv_vllm._util import to_device
from echokv_vllm.canary import canary_kl, ring_view
from echokv_vllm.config import EchoKVConfig, load_config
from echokv_vllm.controller import LayerController
from echokv_vllm import capacity
from echokv_vllm import live as live_scores
from echokv_vllm.host_slots import block_rows, host_lens_and_slots, is_dummy_step, live_blocks, opened_blocks, split_batch
from echokv_vllm.kernels import shrink
from echokv_vllm.kernels.decode import BLOCKS_PER_SPLIT, _use_triton, decode_attention
from echokv_vllm.kernels.prefill import DensePrefill, dense_passes, prefill_attention
from echokv_vllm.kernels.tune import tune_decode, warm_prefill
from echokv_vllm.quant import SUPPORTED_BITS
from echokv_vllm.scores import find_table, load_live, load_scores, safe_bits
from echokv_vllm.tiered_cache import NEXTRA, TieredKVCache, TieredLayout, header_rows, make_stores, prepare
from echokv_vllm.write_plan import SharedState, WriteMeta

logger = logging.getLogger("vllm.echokv")

# Upper bound on decode splits per sequence: the split grid is fixed so a
# CUDA graph can replay it, and longer sequences use longer splits.
MAX_DECODE_SPLITS = 32

# Steps between looks at which blocks are in use and how far they are from their request's end.
REFRESH_STEPS = 16
GROW_BYTES = 64 * 2**20  # at those steps, blocks may take back so many bytes of codes. No limit for a prompt about to be read


class EchoKVAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update: bool = False

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["auto", "float16", "bfloat16"]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        cfg = load_config()
        if spec.head_size_v != spec.head_size:
            raise NotImplementedError("EchoKV requires head_size_v == head_size")
        per_token = TieredLayout.per_token_bytes(
            spec.num_kv_heads, spec.head_size, cfg.mem_bits, cfg.k_group, cfg.v_group
        )
        return replace(spec, num_head_slots=1, state_content_bytes=per_token)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(_block_multiple())]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        return block_size is None or block_size % _block_multiple() == 0

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size % load_config().v_group == 0 and head_size % 4 == 0

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @staticmethod
    def get_name() -> str:
        return "CUSTOM"

    @staticmethod
    def get_impl_cls() -> type["EchoKVAttentionImpl"]:
        return EchoKVAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["EchoKVMetadataBuilder"]:
        return EchoKVMetadataBuilder


@dataclass
class EchoKVMetadata:
    num_actual_tokens: int
    num_reqs: int
    query_start_loc_cpu: torch.Tensor
    seq_lens_cpu: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    write: WriteMeta | None  # None: no KV cache bound yet (memory profiling); attention is skipped
    canary_rows: torch.Tensor | None  # query rows to stash for the canary, or for live scores
    fire: bool  # this step's query rows are used (at the next build)
    decode_rows: torch.Tensor | None  # [nd] query rows for the decode kernel (single tokens, short chunks)
    decode_reqs: torch.Tensor | None  # [nd] their request indices
    decode_lens: torch.Tensor | None  # [nd] cache lengths they see (0 = CUDA-graph padding)
    num_splits: int  # decode split grid (fixed, so CUDA graphs can replay it)
    prefill: list[tuple[int, int, int, int]]  # (q_start, q_end, ctx, gather_start)
    prefill_reqs: list[int]  # request index (block-table row) of each prefill entry
    prefill_dense: list[DensePrefill] | None  # dequantize + flash-attention inputs
    prefill_blk: torch.Tensor | None  # PyTorch path: gather index over all prefill contexts
    prefill_off: torch.Tensor | None


class _Staging:
    """One step's int64 metadata in one device buffer, filled by one host-to-device copy.

    Layout: ``[n_fin, 0 | canary rows | decode (3 x cd) | tokens (4 x ct) |
    completed groups (cf x w) | tail]``, regions 16-byte aligned (even
    element offsets) so every step specializes the kernels alike. Steps that fit ``cap`` use a
    persistent buffer whose graph-visible parts (everything before the
    tail) sit at fixed offsets, so a captured CUDA graph reads the current
    step's values; the tail (residual map, page headers) is consumed by
    the builder's own ops. Larger steps (big prefills, never graph-replayed)
    use a fresh buffer of exactly their size. A tail larger than ``tail``
    (many evictions or opened blocks in one step) gets its own upload, so a
    graph-sized step never leaves the persistent buffer a graph reads.
    """

    RING = 4  # pinned host buffers in flight

    def __init__(self, cap: int, nq: int, w: int, tail: int, device) -> None:
        cap += cap % 2
        self.cap, self.nq, self.w, self.tail = cap, nq, w, tail
        self.o_d = 2 + nq + nq % 2
        self.device = torch.device(device)
        size = self.o_d + 7 * cap + cap * w + tail
        self.dev = torch.zeros(size, dtype=torch.long, device=self.device)
        cuda = self.device.type == "cuda"
        self.host = [torch.zeros(size, dtype=torch.long, pin_memory=cuda) for _ in range(self.RING if cuda else 1)]
        self.events: list = [None] * len(self.host)
        self.i = 0

    def stage(self, n_fin, canary, decode, tok, fin, tail):
        """Upload; returns device views ``(fin_count, canary, decode, tok, fin, tail)``."""
        nq, w = self.nq, self.w
        s, t = decode[0].size, tok[0].size
        sizes = [a.size for a in tail]
        persistent = max(s, t, n_fin) <= self.cap
        split_tail = persistent and sum(sizes) > self.tail
        cd = ct = self.cap if persistent else None
        if persistent:
            cf = self.cap
            buf = self.host[self.i]
            if self.events[self.i] is not None:
                self.events[self.i].synchronize()  # its previous copy has long finished
            h = buf.numpy()
        else:
            cd, ct, cf = s + s % 2, t + t % 2, n_fin
            h = np.zeros(self.o_d + 3 * cd + 4 * ct + cf * w + sum(sizes), dtype=np.int64)
        o_d = self.o_d
        o_t = o_d + 3 * cd
        o_f = o_t + 4 * ct
        o_tail = o_f + n_fin * w
        h[0] = n_fin
        h[2 : 2 + nq] = canary
        for k, a in enumerate(decode):
            h[o_d + k * cd : o_d + k * cd + s] = a
        for k, a in enumerate(tok):
            h[o_t + k * ct : o_t + k * ct + t] = a
        h[o_f:o_tail] = fin.reshape(-1)
        o = o_tail
        if split_tail:
            tail_dev = to_device(torch.from_numpy(np.concatenate([a.reshape(-1) for a in tail])), self.device)
        else:
            for a in tail:
                h[o : o + a.size] = a.reshape(-1)
                o += a.size
        if persistent:
            dev = self.dev
            dev[:o].copy_(buf[:o], non_blocking=True)
            if self.device.type == "cuda":
                ev = self.events[self.i] or torch.cuda.Event()
                ev.record()
                self.events[self.i] = ev
            self.i = (self.i + 1) % len(self.host)
        else:
            dev = to_device(torch.from_numpy(h), self.device)
        views, src, o = [], (tail_dev if split_tail else dev), (0 if split_tail else o_tail)
        for n in sizes:
            views.append(src[o : o + n])
            o += n
        return (
            dev[0:1],
            dev[2 : 2 + nq],
            [dev[o_d + k * cd : o_d + k * cd + s] for k in range(3)],
            dev[o_t : o_t + 4 * ct].view(4, ct)[:, :t],
            dev[o_f : o_f + cf * w].view(cf, w),
            views,
        )


class EchoKVMetadataBuilder(AttentionMetadataBuilder[EchoKVMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec) -> AttentionCGSupport:
        # Decode-only batches can replay a full CUDA graph: build() makes every
        # host-side decision and forward() only launches Triton kernels.
        # ECHOKV_CUDAGRAPH=0 turns that off (attention then runs eagerly).
        d, bs = kv_cache_spec.head_size, kv_cache_spec.block_size
        if (
            os.environ.get("ECHOKV_CUDAGRAPH", "1") != "1"
            or not _use_triton(torch.device("cuda"))
            or d & (d - 1)
            or bs & (bs - 1)
        ):
            return AttentionCGSupport.NEVER
        return cls._cudagraph_support

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        _check_supported(vllm_config)
        self.cfg = cfg = _config(vllm_config)
        num_heads = get_num_attention_heads_from_layers(vllm_config, layer_names) or (
            vllm_config.model_config.get_num_attention_heads(vllm_config.parallel_config)
        )
        self.num_heads = num_heads
        d, bs = kv_cache_spec.head_size, kv_cache_spec.block_size
        self.use_triton = _use_triton(torch.device(device)) and not (d & (d - 1) or bs & (bs - 1))
        self.check_host_slots = os.environ.get("ECHOKV_CHECK_HOST_SLOTS", "0") == "1"
        self.prefix_caching = bool(vllm_config.cache_config.enable_prefix_caching)
        self.idle_steps = vllm_config.parallel_config.pipeline_parallel_size - 1
        self.host_slot_steps = 0  # steps planned from the host mapping (tests read this)
        max_blocks = -(-vllm_config.model_config.max_model_len // bs)
        self.num_splits = max(1, min(-(-max_blocks // BLOCKS_PER_SPLIT), MAX_DECODE_SPLITS))
        self.residual_slots = _residual_slots(cfg, vllm_config)
        self.cap = getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", None) or 512
        # Bound on attach: the layers, their impls and the state they share.
        self._layers: list | None = None
        self._impls: list[EchoKVAttentionImpl] = []
        self._cache_ptr: int | None = None
        self.shared: SharedState | None = None
        self._staging: _Staging | None = None
        # Canary schedule (one for all layers).
        self._step = 0
        self._fire_pending = False
        self._measure: tuple[int, float] | None = None  # (rows, mean ctx) stashed last step
        self._live: live_scores.LiveScores | None = None
        self._pending: tuple[torch.Tensor, float] | None = None  # last δ̂ [layers, tiers], not yet consumed

    # -- binding ----------------------------------------------------------

    def _attach(self) -> bool:
        """Bind every layer of this group to its KV cache and the shared state."""
        from vllm.config import get_layers_from_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

        if self._layers is None:
            self._layers = list(
                get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase, self.layer_names).values()
            )
        first = getattr(self._layers[0], "kv_cache", None) if self._layers else None
        if first is not None and self._cache_ptr is not None and first.data_ptr() == self._cache_ptr:
            return True  # every step after the first
        caches = [getattr(layer, "kv_cache", None) for layer in self._layers]
        if not caches or any(c is None or c.numel() == 0 for c in caches):
            return False  # memory profiling: no KV cache yet
        num_blocks = caches[0].shape[0]
        cfg = self.cfg
        self.shared = SharedState(
            num_blocks, self.kv_cache_spec.block_size, cfg.k_group, self.residual_slots,
            cfg.kref_window, self.device,
        )
        self._impls = [layer.impl for layer in self._layers]
        every = get_layers_from_vllm_config(self.vllm_config, AttentionLayerBase).values()
        if sum(isinstance(getattr(x, "impl", None), EchoKVAttentionImpl) for x in every) != len(self._impls):
            # Cache groups share vLLM's blocks, but each layer keeps its own chunk pool in them.
            raise NotImplementedError("EchoKV does not support models with several KV cache groups")
        self._bind(caches)
        tail = self.cap * (4 + 3 * len(self._impls)) + 64
        self._staging = _Staging(self.cap, _stash_rows(cfg), 3 + cfg.k_group, tail, self.device)
        self._cache_ptr = caches[0].data_ptr()
        self._measure = self._pending = None
        if self.use_triton and self.device.type == "cuda":
            impl = self._impls[0]
            tune_decode(
                impl.store.layout, self.num_heads, max(4, impl.controller.bits), impl.store.only_int4, self.num_splits,
                impl.stash.dtype, self.device,
            )
            warm_prefill(impl.store, self.num_heads, impl.scale, impl.stash.dtype)
            pool = impl.store.pool
            if not impl.store.only_int4 and 0 < pool.size < NEXTRA[8] * pool.layers * num_blocks:
                shrink.warm(impl.store)  # INT8 in every block would not fit, whatever the controller starts at
            if self._live is not None:
                live_scores.warm(impl)
        return True

    def _bind(self, caches: list[torch.Tensor]) -> None:
        """Divide vLLM's buffer between the layers' stores and their shared chunk pool."""
        raw = caches[0].view(torch.uint8)  # [B, 1, bs, C] bytes
        n, slots, bs, row = raw.shape
        storage = raw.untyped_storage()
        # The layers' views must tile the whole buffer: then it is ours to divide differently. (vLLM's
        # own reads and writes of KV blocks are for connectors and zeroing, which it does not do here.)
        starts = {c.view(torch.uint8).storage_offset() for c in caches}
        if (
            slots != 1
            or len(starts) != len(caches)
            or any(c.untyped_storage().data_ptr() != storage.data_ptr() or c.shape != caches[0].shape for c in caches)
            or not 0 <= storage.nbytes() - len(caches) * n * bs * row < 4096
        ):
            raise RuntimeError(f"unexpected KV cache: {len(caches)} views of {tuple(raw.shape)} in {storage.nbytes()} bytes")
        cfg = self.cfg
        safe = safe_bits(cfg.scores, len(caches)) if cfg.priced else None
        start = cfg.start_bits or cfg.mem_bits
        if safe is not None and not 0 < safe <= start:
            logger.warning(
                "EchoKV: calibration of %s %s, but the server starts at %g", cfg.scores,
                f"vouches for {safe:g} bits or more" if safe else "found no budget that beats INT4", start,
            )
        layout = TieredLayout(
            num_kv_heads=self._impls[0].num_kv_heads, head_size=self._impls[0].head_size, block_size=bs,
            mem_bits=cfg.mem_bits, k_group=cfg.k_group, v_group=cfg.v_group,
        )
        buf = torch.as_strided(raw, (len(caches) * n * bs * row,), (1,), 0)
        for impl in self._impls:
            impl.to(buf.device)
        stores = make_stores(
            layout, buf, n, [impl.residual for impl in self._impls], self.shared,
            only_int4=cfg.controller.fixed_bits == 4 and cfg.mem_bits >= 4,
            scores=load_scores(cfg.scores, len(caches), bs), priced=cfg.priced, reuse=self.prefix_caching,
            live=load_live(cfg.scores, len(caches), bs) if cfg.live else None, host_bytes=int(cfg.host_gib * 2**30),
        )
        for impl, store in zip(self._impls, stores):
            impl.store = store
        stores[0].pool.policy = self._impls[0].shrink_policy
        stores[0].pool.idle_steps = self.idle_steps
        self._live = live_scores.LiveScores(self._impls, bs, cfg.live_interval, _tp_sum, self.check_host_slots) if cfg.live else None
        for impl in self._impls:
            impl.live = self._live

    # -- canary -----------------------------------------------------------

    def _run_canary(self) -> None:
        """δ̂ for every layer from the query rows stashed on the fire step."""
        nq, ctx_mean = self._measure
        self._measure = None
        # The controllers consume the previous measurement (``canary_interval``
        # steps old, long finished on the GPU), so reading it does not stall the
        # stream the way reading this one immediately would.
        if self._pending is not None:
            deltas, prev_ctx = self._pending
            self._pending = None
            for impl, d in zip(self._impls, deltas.tolist()):
                impl.controller.observe(dict(zip(SUPPORTED_BITS, d)), prev_ctx)
        pl = self.shared.planner
        if pl.kref_fill < self.cfg.k_group:
            return
        with record_function("echokv.canary"):
            kref = ring_view(torch.stack([i.kref_buf for i in self._impls]), pl.kref_pos, pl.kref_fill, dim=1)
            q = torch.stack([i.stash[:nq] for i in self._impls])
            deltas = _tp_mean(canary_kl(q, kref, SUPPORTED_BITS, self.cfg.k_group, self._impls[0].scale))
        self._pending = (deltas, ctx_mean)

    # -- build ------------------------------------------------------------

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> EchoKVMetadata:
        with record_function("echokv.build"):
            return self._build(common_attn_metadata)

    def _build(self, common_attn_metadata: CommonAttentionMetadata) -> EchoKVMetadata:
        cm = common_attn_metadata
        if cm.causal is not True:
            raise NotImplementedError("EchoKV supports causal decoder attention only")
        n = cm.num_reqs
        t = cm.num_actual_tokens
        bs = self.kv_cache_spec.block_size
        dummy = is_dummy_step(cm)
        host = host_lens_and_slots(cm, bs)
        if host is not None:
            seq_lens_cpu, slots_cpu = host
            self.host_slot_steps += 1
        if host is None and self.check_host_slots and not dummy:
            raise AssertionError("ECHOKV_CHECK_HOST_SLOTS=1 but the host slot mapping is unavailable")
        if host is None or self.check_host_slots:
            # Device-to-host copies: each waits for the GPU to drain. Normal
            # steps avoid them; dummy steps (all-PAD slots) always take them.
            dev_lens, dev_slots = cm.seq_lens[:n].cpu(), cm.slot_mapping[:t].cpu()
            if host is not None and not (torch.equal(seq_lens_cpu, dev_lens.long()) and torch.equal(slots_cpu, dev_slots.long())):
                raise AssertionError("EchoKV host slot mapping differs from vLLM's")
            seq_lens_cpu, slots_cpu = dev_lens, dev_slots

        # Batch layout, vectorized over requests.
        qsl = cm.query_start_loc_cpu[: n + 1].numpy().astype(np.int64)
        lens = seq_lens_cpu.numpy().astype(np.int64)
        live = (np.diff(qsl) > 0) & (lens > 0)
        last_rows = (qsl[1:] - 1)[live]
        last_ctx = lens[live]
        (d_rows, d_idx, d_lens), prefill, prefill_reqs = split_batch(qsl, lens, t)

        attached = self._attach()
        write = canary_rows = None
        fire = False
        decode_rows = decode_reqs = decode_lens = None
        if attached:
            if self._measure is not None:
                self._run_canary()  # before this step's plan moves the K_ref ring
            if self._live is not None:
                self._live.run(cm, qsl, lens)  # before this step moves or overwrites any block
            if not dummy:
                self._step += 1
                if self._step % self.cfg.canary_interval == 0 and not self.cfg.priced:
                    self._fire_pending = True
            nq = _stash_rows(self.cfg)
            canary = np.zeros(nq, dtype=np.int64)
            if self._fire_pending and last_rows.size:
                self._fire_pending = False
                fire = True
                k = min(nq, last_rows.size)
                canary[:k] = last_rows[:k]
                self._measure = (k, float(last_ctx[:k].mean()))
            pool = self._impls[0].store.pool
            live, grow, load = None, [], None
            message = None if dummy else capacity.message
            if message is not None and message.evicted:  # first of all: the blocks have new owners in this step
                pool.spare.evict(self._impls[0].store, *np.array(message.evicted, dtype=np.int64).T)
            if message is not None and message.loads:
                load = tuple(np.concatenate([np.array(x[i], dtype=np.int64) for x in message.loads]) for i in (0, 1))
            loads = message.loads if message is not None else []
            if message is not None:
                message.evicted, message.loads = [], []  # done with: only once
            if message is not None and not self._impls[0].store.only_int4:
                if message.limit is not None and message.limit != pool.limit:
                    capacity.set_limit([impl.store for impl in self._impls], message.limit)
                pool.fix(np.array(message.done, dtype=np.int64), -1)  # before ``place``: they may be opened again now
            if not dummy and not self._impls[0].store.only_int4:
                live = live_blocks_of(cm, bs, lens)
                if self._step % REFRESH_STEPS == 0:
                    pool.refresh(*live())
                    if pool.priced:
                        pool.quote()
                if pool.spare is not None:
                    grow = self._growers(cm, qsl, lens, pool, live)
                pool.place(*opened_blocks(slots_cpu.numpy().astype(np.int64), qsl, lens, bs))
                for blocks, _, index, count in loads:
                    pool.place(np.array(blocks), np.array(index), np.full(len(blocks), count))
                if message is not None:
                    pool.fix(np.array(message.keep, dtype=np.int64), 1)
                    pool.fix(np.array(message.low, dtype=np.int64), -1)
                if self._live is not None:
                    rows = self._live.pick(cm, qsl, lens)
                    if rows is not None:
                        canary, fire = rows, True
            write, canary_rows, decode = self._plan(slots_cpu, canary, (d_rows, d_idx, d_lens), live, grow, load)
            if d_idx.size:
                decode_rows, decode_reqs, decode_lens = decode

        dev = self.device
        prefill_dense = prefill_blk = prefill_off = None
        if prefill and self.use_triton:
            prefill_dense = dense_passes(prefill, prefill_reqs, bs, dev, exact=True)
        elif prefill:
            blks, offs = [], []
            for r, (_, _, ctx, _) in zip(prefill_reqs, prefill):
                pos = torch.arange(ctx, device=dev)
                blks.append(cm.block_table_tensor[r, pos // bs].long())
                offs.append(pos % bs)
            prefill_blk, prefill_off = torch.cat(blks), torch.cat(offs)
        return EchoKVMetadata(
            num_actual_tokens=t,
            num_reqs=n,
            query_start_loc_cpu=cm.query_start_loc_cpu[: n + 1].cpu(),
            seq_lens_cpu=seq_lens_cpu,
            block_table=cm.block_table_tensor,
            slot_mapping=cm.slot_mapping,
            write=write,
            canary_rows=canary_rows,
            fire=fire,
            decode_rows=decode_rows,
            decode_reqs=decode_reqs,
            decode_lens=decode_lens,
            num_splits=self.num_splits,
            prefill=prefill,
            prefill_reqs=prefill_reqs,
            prefill_dense=prefill_dense,
            prefill_blk=prefill_blk,
            prefill_off=prefill_off,
        )

    def _growers(self, cm, qsl, lens, pool, live) -> list[dict]:
        """Which blocks may take precision back in this step (``ChunkPool.grow``'s arguments): those a prompt chunk is about
        to read, a cached prefix above all, and now and then everyone's."""
        grow = []
        if self._step % REFRESH_STEPS == 0:
            grow.append(dict(most=GROW_BYTES // self._impls[0].store.layout.chunk_bytes))
        bs, qlen, shared = self.kv_cache_spec.block_size, np.diff(qsl), pool.shared
        chunks = np.flatnonzero((lens > qlen) & ((qlen > 1) | ((qlen == 1) & (lens % bs == 1))))
        table = block_rows(cm, bs, chunks, -(-lens[chunks] // bs)) if chunks.size else None
        if table is None:
            return grow
        # One token that starts a block: a generated one, unless the block before it was not written just now. Then it is a
        # prompt's last, the only one that was not cached.
        before = table[np.arange(chunks.size), np.maximum((lens[chunks] - 1) // bs - 1, 0)]
        table = table[(qlen[chunks] > 1) | (shared.last_h[before] < shared.planner.step - self.idle_steps)]
        among = np.unique(table)
        if not (pool.spare.available()[:, among] > pool.tag[:, among]).any():
            return grow
        pool.refresh(*live())  # they were a finished request's until now
        if self._live is not None:
            pool.hold(among, live_scores.DELAY + 2)
        return [dict(among=among)] + grow

    def _plan(self, slots_cpu: torch.Tensor, canary: np.ndarray, decode: tuple, live=None, grow=(), load=None):
        """Host side of the step's writes for every layer, then one upload."""
        shared = self.shared
        stores = [impl.store for impl in self._impls]
        loaded = None if load is None else load[0]
        plan = shared.planner.plan(slots_cpu, loaded)
        opened = prepare(stores, plan, np.array([impl.controller.bits for impl in self._impls]), live, load)
        for args in grow:
            stores[0].pool.grow(plan.touched_np, **args)
        shared.commit(plan, loaded)
        tail = [plan.res_map_block, plan.res_map_value, plan.res_group_slot, plan.res_group_value]
        if opened is not None:
            tail += header_rows(stores, opened)
        shrinks = shrink.collect(stores)
        if shrinks is not None:
            tail.append(shrinks.rows)
        if stores[0].pool.spare is not None:
            stores[0].pool.spare.end_step()
        fin_count, canary_rows, dec, tok, fin, views = self._staging.stage(
            plan.n_fin, canary, decode,
            (plan.tok_slot, plan.tok_res, plan.tok_sealed, plan.tok_kref), plan.fin, tail,
        )
        shared.apply_res_map(*views[:4])
        # Before the headers and the step's writes: opened blocks may own chunks these free.
        if shrinks is not None:
            shrink.apply(shrinks, views[-1].view(-1, 4))
        if opened is not None:
            stores[0].write_headers(views[4], views[5].view(-1, 2))
        if grow or load is not None:
            shrink.grow(stores)
        write = WriteMeta(tok=tok, fin=fin, fin_count=fin_count, n_rows=plan.n_rows, n_fin=plan.n_fin)
        return write, canary_rows, dec


def live_blocks_of(cm, block_size: int, lens: np.ndarray):
    """``live_blocks`` when it is asked for (nothing if the host cannot know)."""
    none = np.zeros(0, dtype=np.int64)
    return lambda: live_blocks(cm, block_size, lens) or (none, none, none)


class EchoKVAttentionImpl(AttentionImpl[EchoKVMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        unsupported = {
            "alibi": alibi_slopes is not None,
            "sliding window": sliding_window is not None,
            "logits soft cap": bool(logits_soft_cap),
            "attention sinks": sinks is not None,
            "KV sharing": kv_sharing_target_layer_name is not None,
            f"attn_type={attn_type}": attn_type != AttentionType.DECODER,
        }
        bad = [k for k, v in unsupported.items() if v]
        if bad:
            raise NotImplementedError(f"EchoKV does not support: {', '.join(bad)}")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.cfg = cfg = _config()
        self.controller = LayerController(cfg.controller)
        # Allocated here, during model construction, so vLLM's memory profiler
        # counts them: full-precision K for each block's open group (+1 spare
        # row), the K_ref ring, and the canary's stashed query rows.
        self.residual = torch.zeros(
            _residual_slots(cfg) + 1, cfg.k_group, self.num_kv_heads, head_size, dtype=_model_dtype()
        )
        # Explicit dtype: vLLM builds layers under the model's default dtype.
        self.kref_buf = torch.zeros(cfg.kref_window, self.num_kv_heads, head_size, dtype=torch.float32)
        self.stash = torch.zeros(_stash_rows(cfg), num_heads, head_size, dtype=_model_dtype())
        self.stash_out = torch.zeros_like(self.stash) if cfg.live else None  # and what they got (live scores)
        self.live: live_scores.LiveScores | None = None
        self.store: TieredKVCache | None = None
        self.shrink_policy = None  # see control.set_shrink_policy; outlives the store, which vLLM may replace
        self.forward_calls = 0  # eager forwards; CUDA-graph replays do not enter Python

    def to(self, device) -> None:
        self.residual = self.residual.to(device)
        self.kref_buf = self.kref_buf.to(device)
        self.stash = self.stash.to(device)
        self.stash_out = None if self.stash_out is None else self.stash_out.to(device)

    # vLLM resets this attribute on every impl when it frees a KV cache (the
    # small one it profiles memory with). The store must go too: it views the
    # freed cache and would keep its memory allocated.
    @property
    def _k_scale_cache(self) -> None:
        return None

    @_k_scale_cache.setter
    def _k_scale_cache(self, _) -> None:
        self.store = None

    # -- write path -------------------------------------------------------

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        md = get_forward_context().attn_metadata
        if isinstance(md, list):  # speculative decoding: [0] is the base model
            md = md[0]
        if isinstance(md, dict):
            md = md[layer.layer_name]
        if md is None or md.write is None:
            return
        with record_function("echokv.write"):
            self.store.apply(md.write, key, value, self.kref_buf, capturing=_capturing(key))

    # -- read path --------------------------------------------------------

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: EchoKVMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("fused output quantization is not supported by EchoKV")
        md = attn_metadata
        if md is None or md.write is None:  # profiling / warmup run
            return output
        self.forward_calls += 1
        store = self.store
        if md.prefill:
            with record_function("echokv.prefill_attn"):
                gather = None if md.prefill_blk is None else (md.prefill_blk, md.prefill_off)
                prefill_attention(
                    store, query, output, md.prefill, md.prefill_reqs, md.block_table,
                    self.scale, gather=gather, dense=md.prefill_dense, key=key, value=value,
                )
        if md.decode_rows is not None:
            with record_function("echokv.decode_attn"):
                # Reads its query / block-table rows by index and writes its
                # output rows directly: no gathers, casts or scatters around it.
                decode_attention(
                    store,
                    query,
                    md.block_table,
                    md.decode_lens,
                    self.scale,
                    q_rows=md.decode_rows,
                    bt_rows=md.decode_reqs,
                    out=output.view(output.shape[0], -1, query.shape[-1]),
                    num_splits=md.num_splits,
                )
        # The canary's (or live scores') query rows; the builder measures at the next step. A
        # graph captures the copy unconditionally (its rows are valid either way).
        if md.fire or (_capturing(query) and not (self.cfg.live and self.cfg.live_interval == 0)):
            torch.index_select(query, 0, md.canary_rows, out=self.stash)
            if self.stash_out is not None:
                torch.index_select(output.view(output.shape[0], *query.shape[1:]), 0, md.canary_rows, out=self.stash_out)
        return output


def _check_supported(vllm_config) -> None:
    """Refuse the features that would silently corrupt the cache."""
    if vllm_config.speculative_config is not None:
        # Rejected draft tokens rewrite positions, but a K group is quantized once.
        raise NotImplementedError("EchoKV does not support speculative decoding")
    if getattr(vllm_config, "kv_transfer_config", None) is not None:
        # Connectors copy pages one by one; a page's codes can live in other pages.
        raise NotImplementedError("EchoKV does not support KV transfer or offloading")
    if getattr(vllm_config.model_config, "enable_sleep_mode", False):
        # Sleeping discards the cache, but the host would go on believing the blocks' chunk numbers.
        raise NotImplementedError("EchoKV does not support sleep mode")


def _capturing(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.is_current_stream_capturing()


_warned: set[str] = set()


def _config(vllm_config=None) -> EchoKVConfig:
    """The settings, with the model's own score table for "auto"."""
    from vllm.config import get_current_vllm_config_or_none

    cfg, vc = load_config(), vllm_config or get_current_vllm_config_or_none()
    if vc is None:
        return cfg
    model = vc.model_config.model
    try:
        return replace(cfg, scores=find_table(cfg.scores, model))
    except ValueError as e:
        if cfg.auto_share is None:
            raise
        # Worse guesses cost memory here, not quality: the server settles at more bits.
        if model not in _warned:  # every layer asks
            _warned.add(model)
            logger.warning("EchoKV: %s is served with the generic score table, so it will need more bits than it has to. %s", model, e)
        return replace(cfg, scores="generic", live=False)


def _stash_rows(cfg) -> int:
    return live_scores.ROWS if cfg.live else cfg.canary_max_q


def _block_multiple() -> int:
    return max(16, load_config().k_group)


def _residual_slots(cfg, vllm_config=None) -> int:
    if cfg.residual_slots is not None:
        return cfg.residual_slots
    if vllm_config is None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
    max_seqs = vllm_config.scheduler_config.max_num_seqs if vllm_config is not None else 256
    return max_seqs + 16


def _model_dtype() -> torch.dtype:
    from vllm.config import get_current_vllm_config_or_none

    vc = get_current_vllm_config_or_none()
    return vc.model_config.dtype if vc is not None else torch.float32


def _tp_sum(x: torch.Tensor) -> torch.Tensor:
    from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_reduce

    return x if get_tensor_model_parallel_world_size() == 1 else tensor_model_parallel_all_reduce(x)


def _tp_mean(x: torch.Tensor) -> torch.Tensor:
    """Average across TP ranks; each rank's canary sees only its own KV heads."""
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_reduce,
    )

    world = get_tensor_model_parallel_world_size()
    if world == 1:
        return x
    return tensor_model_parallel_all_reduce(x) / world
