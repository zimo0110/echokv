"""Live scores: which queries are measured, when, and how the result reaches the chunk pool.

A step's attention keeps a copy (``stash``) of a few query rows and their outputs:

* the last ``PROMPT_ROWS`` rows of every prompt: they read it the way its answer will. (On the 1B model
  these did better than the last query alone and than 128 trailing ones.) A prompt read in several chunks
  counts at its last one only: before that, its question may not have been seen, and blocks that nothing
  has asked for yet would look useless. Whether a chunk was the last shows in the next batch.
* every ``interval`` steps (0: never), the current query of every generating request.

The next build launches kernels/score.py on them, before anything else touches the cache. The builds after
that run on without waiting; two builds later the result is on the host and enters ``ChunkPool.measured``.
Until then the prompt's blocks are held at INT4 or better (``ChunkPool.hold``), or the measurement would come too late.
Everything depends on the batches alone, so tensor-parallel ranks, whose results are added up, stay alike.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch.profiler import record_function

from echokv_vllm._util import to_device
from echokv_vllm.host_slots import block_rows
from echokv_vllm.kernels.decode import decode_attention_torch
from echokv_vllm.kernels.score import MAX_WORK, block_energy

ROWS = 256  # query rows kept per step
PROMPT_ROWS = 8
DELAY = 2  # builds between launching a measurement and reading it: by then the GPU is past it


@dataclass
class Probe:
    """Requests measured together."""

    start: int  # their first row in the stash; each has ``pos.shape[1]``
    table: np.ndarray  # [entries, blocks] block ids
    lens: np.ndarray  # [entries] tokens in the cache
    pos: np.ndarray  # [entries, rows] tokens each row sees
    step: int
    prompt: bool


class LiveScores:
    def __init__(self, impls, block_size: int, interval: int, reduce, check: bool = False) -> None:
        self.impls, self.bs, self.interval, self.reduce = impls, block_size, interval, reduce
        self.probes: list[Probe] = []  # stashed by the last step
        self.pending: deque = deque()  # (build, event, energies on their way to the host, probe)
        self.build = 0
        self.steps = 0
        self.check = check  # that stashed outputs are what the stashed queries get from the blocks listed
        self.done = 0  # entries measured (tests, control.get_state)

    @property
    def pool(self):
        return self.impls[0].store.pool  # not kept: vLLM frees the cache it profiles memory with

    def pick(self, cm, qsl, lens) -> np.ndarray | None:
        """Choose this step's rows ``[ROWS]``, or None. Call after the pool knows the step's new blocks."""
        self.steps += 1
        rows, used = np.zeros(ROWS, dtype=np.int64), 0
        qlen, groups = np.diff(qsl), []
        chunks = np.flatnonzero((qlen > 1) & (lens > 0))
        if chunks.size:
            table = block_rows(cm, self.bs, chunks, -(-lens[chunks] // self.bs))
            if table is not None:  # this step's chunk is measured at the next build and read ``DELAY`` later
                self.pool.hold(np.unique(table[np.arange(table.shape[1]) * self.bs < lens[chunks][:, None]]), DELAY + 2)
            end = qsl[chunks + 1]
            groups.append((chunks, np.linspace(np.maximum(qsl[chunks], end - PROMPT_ROWS), end - 1, PROMPT_ROWS, axis=1)))
        if self.interval and self.steps % self.interval == 0:
            one = np.flatnonzero((qlen == 1) & (lens > 0))
            one = np.roll(one, -(self.steps // self.interval) * ROWS)  # more requests than rows: take turns
            groups.append((one, qsl[one][:, None]))
        for reqs, at in groups:
            nq = at.shape[1]
            at = np.rint(at).astype(np.int64)
            blocks = -(-lens[reqs] // self.bs)
            n = min(reqs.size, (ROWS - used) // nq)
            while n and n * int(blocks[:n].max()) * nq > MAX_WORK:
                n -= 1
            table = block_rows(cm, self.bs, reqs[:n], blocks[:n]) if n else None
            if table is None:
                continue
            rows[used : used + n * nq] = at[:n].reshape(-1)
            pos = lens[reqs[:n]][:, None] - (qsl[reqs[:n] + 1][:, None] - at[:n]) + 1
            self.probes.append(Probe(used, table, lens[reqs[:n]], pos, self.pool.shared.planner.step, nq > 1))
            used += n * nq
        return rows if used else None

    def _finished(self, p: Probe, cm, qsl, lens) -> np.ndarray:
        """Entries of ``p`` that are not still reading their prompt in the batch being built."""
        more = np.flatnonzero((np.diff(qsl) > 1) & (lens > 0))
        held = block_rows(cm, self.bs, more, -(-lens[more] // self.bs)) if p.prompt and more.size else None
        last = p.table[np.arange(len(p.lens)), (p.lens - 1) // self.bs]  # never shared: just written
        return np.ones(len(last), dtype=bool) if held is None else ~np.isin(last, held)

    def run(self, cm, qsl, lens) -> None:
        """At the start of a build: measure what the last step stashed, take in what has arrived."""
        self.build += 1
        probes, self.probes = self.probes, []
        for p in probes:
            done = self._finished(p, cm, qsl, lens)
            if not done.any():
                continue
            with record_function("echokv.live_scores"):
                e, nq = p.pos.shape
                dev = self.impls[0].stash.device
                flat = to_device(torch.from_numpy(np.concatenate([x.reshape(-1) for x in (p.table, p.lens, p.pos)])), dev)
                table, n_dev, pos = flat.split([p.table.size, e, p.pos.size])
                part = slice(p.start, p.start + e * nq)
                if self.check and nq == 1:
                    self._check(part, table.view(e, -1), n_dev)
                energy = self.reduce(block_energy(
                    [i.store for i in self.impls], [i.stash[part] for i in self.impls], [i.stash_out[part] for i in self.impls],
                    table.view(e, -1), n_dev, pos.view(e, nq), self.impls[0].scale,
                ))
                host, event = energy.to("cpu", non_blocking=True), None  # to pinned memory
                if energy.is_cuda:
                    event = torch.cuda.Event()
                    event.record()
            self.pending.append((self.build, event, host, p, done))
        while self.pending and self.pending[0][0] + DELAY <= self.build:
            _, event, host, p, done = self.pending.popleft()
            if event is not None:
                event.synchronize()
            full = np.arange(p.table.shape[1]) < (p.lens // self.bs * done)[:, None]  # a block still being written changes
            blocks = p.table[full]
            energy = self.pool.relative(blocks, host.numpy()[:, :, full], np.nonzero(full)[0])
            self.pool.measured(blocks, energy, np.repeat(p.pos.shape[1], blocks.size), p.step)
            self.done += int(done.sum())

    def _check(self, part, table, lens) -> None:
        for i in (self.impls[0], self.impls[-1]):
            q, got = i.stash[part], i.stash_out[part].float()
            want = decode_attention_torch(i.store, q, table, lens, i.scale)
            if not torch.allclose(got, want, rtol=0.05, atol=0.05 * float(want.abs().max())):
                raise AssertionError("EchoKV live scores: stashed queries do not belong to their blocks")


def warm(impl) -> None:
    """Compile the kernel for both kinds of probes, so no request waits for it."""
    dev, st = impl.stash.device, impl.store
    for nq in (PROMPT_ROWS, 1):
        table = torch.zeros(1, 1, dtype=torch.long, device=dev)
        lens = torch.ones(1, dtype=torch.long, device=dev)
        block_energy([st], [impl.stash[:nq]], [impl.stash_out[:nq]], table, lens, lens.expand(1, nq).contiguous(), impl.scale)
