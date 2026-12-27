"""The chunk pool all layers share, and the rule that divides it between blocks (host side only).

Every block owns the first chunk of its codes (INT2's size); INT4 needs 1 more chunk and INT8 3
more. Those come from one pool, so a layer that matters little lends memory to one that matters
a lot, and the budget can be any average number of bits.

**What gives way when the pool is short.** Lowering a block's tier frees chunks and costs an
estimated damage ``score * (noise(new) - noise(old))``. Each move therefore has a price, damage per
chunk, and the cheapest moves are taken until enough is free. Blocks being opened take part in
the same sale: if their own precision is the cheapest thing to give up, they simply open lower.
With ``priced=True`` the current price also sets the tier new blocks open at, so in a steady state
blocks are written at the tier they will keep. The current price is that of the last sale, renewed every
few steps (``quote``): a price that outlived the blocks it came from would keep precision out of an empty cache.

Scores come from ``scores.py``: per layer, the first block of a request and then by distance from
the request's end. The backend tells the pool where blocks sit (``place``, ``refresh``).

Everything here is a function of the batches seen, so tensor-parallel ranks decide alike.
"""

from __future__ import annotations

import numpy as np

from echokv_vllm.quant import SUPPORTED_BITS
from echokv_vllm.scores import block_class, load_scores, noise
from echokv_vllm.write_plan import SharedState

# Pool chunks a block of each tier needs beyond its own first one, indexed by bits (0: never opened).
NEXTRA = np.array([0, 0, 0, 0, 1, 0, 0, 0, 3])

IDLE_SCORE = 0.1  # value of a finished request's block: only a prefix-cache hit would read it
DEAD_SCORE = 1e-9  # without prefix caching nothing will


class ChunkPool:
    def __init__(self, shared: SharedState, layers: int, size: int, scores: np.ndarray | None = None,
                 priced: bool = False, reuse: bool = True) -> None:
        n = shared.num_blocks
        self.shared, self.layers, self.size, self.priced = shared, layers, size, priced
        self._stack = np.arange(size, dtype=np.int32)[::-1].copy()  # free chunk ids are _stack[:free]
        self.free = size
        self.tag = np.zeros((layers, n), dtype=np.uint8)  # each block's tier (0: never opened)
        self.on_device = np.zeros((layers, n), dtype=np.uint8)  # its tier on the device; differs: a shrink is queued
        self.table = np.zeros((layers, n, 3), dtype=np.int32)  # ids of its pool chunks
        self._queued = False
        self.stores: list = []  # the layers' TieredKVCache, set by make_stores
        # Where blocks sit: first of their request, blocks from its end, step last seen in a batch.
        self.first = np.zeros(n, dtype=bool)
        self.dist = np.ones(n, dtype=np.int64)
        self.seen = np.zeros(n, dtype=np.int64)
        self._refreshed = 0  # step of the last look at all blocks in use
        # vLLM puts every running request in every step, so a block missing from the batch belongs to a
        # finished one. With pipeline parallelism the running requests take turns: allow for as many steps.
        self.idle_steps = 0
        self.reuse = reuse  # can a finished request's blocks be read again (prefix caching)?
        self.set_scores(load_scores("generic", layers, shared.block_size) if scores is None else scores)
        self.price = 0.0  # damage per chunk of the last move made
        # Free a little more than asked for, so that shrinks run in batches every few steps.
        self.slack = size // 64
        self.policy = None  # see control.set_shrink_policy
        # Tokens written per tier, settled whenever a block's tier changes.
        self._mark = np.zeros((layers, n), dtype=np.int64)
        self._tok_tier = np.zeros((layers, 9), dtype=np.int64)
        self.reset_counters()

    def set_scores(self, scores: np.ndarray) -> None:
        if scores.shape[0] != self.layers:
            raise ValueError(f"scores for {scores.shape[0]} layers, the cache has {self.layers}")
        self.scores = scores
        s = np.concatenate([scores, scores * (IDLE_SCORE if self.reuse else DEAD_SCORE)], 1)
        self._p84 = s * (noise(4) - noise(8)) / 2  # damage per chunk of INT8 -> INT4 (frees 2)
        self._p42 = s * (noise(2) - noise(4))  # and of INT4 -> INT2 (frees 1): always 48x more

    # -- counters ----------------------------------------------------------

    def reset_counters(self) -> None:
        self._tok_tier[:] = 0
        self._mark[:] = self.shared.cum_h
        self.opened = np.zeros((self.layers, 9), dtype=np.int64)  # blocks opened at each tier
        self.downgraded = np.zeros(self.layers, dtype=np.int64)  # ... below the tier asked for
        self.squeezed = np.zeros(self.layers, dtype=np.int64)  # stored blocks lowered to INT4
        self.demoted = np.zeros(self.layers, dtype=np.int64)  # ... and to INT2

    def tokens_written(self, layer: int) -> dict[int, int]:
        pending = np.bincount(self.tag[layer], weights=self.shared.cum_h - self._mark[layer], minlength=9)
        return {b: int(self._tok_tier[layer, b] + pending[b]) for b in SUPPORTED_BITS}

    def _settle(self, ls: np.ndarray, bs: np.ndarray) -> None:
        cum = self.shared.cum_h[bs]
        np.add.at(self._tok_tier, (ls, self.tag[ls, bs]), cum - self._mark[ls, bs])
        self._mark[ls, bs] = cum

    # -- positions ---------------------------------------------------------

    def place(self, blocks: np.ndarray, index: np.ndarray, count: np.ndarray) -> None:
        """Blocks opened now: number ``index`` of the ``count`` blocks of their request."""
        self.first[blocks], self.dist[blocks] = index == 0, count - index
        self.seen[blocks] = self.shared.planner.step

    def refresh(self, blocks: np.ndarray, index: np.ndarray, count: np.ndarray) -> None:
        """The same for every block of the current batch; a shared block counts where it matters most."""
        if not blocks.size:
            return  # the host could not tell
        self._refreshed = self.shared.planner.step
        self.first[blocks] = False
        self.first[blocks[index == 0]] = True
        self.dist[blocks] = np.iinfo(np.int64).max
        np.minimum.at(self.dist, blocks, count - index)
        self.seen[blocks] = self.shared.planner.step

    def _classes(self, blocks: np.ndarray) -> np.ndarray:
        """Column of each block in the price tables."""
        idle = self._refreshed - self.seen[blocks] > self.idle_steps
        return block_class(self.first[blocks], self.dist[blocks]) + self.scores.shape[1] * idle

    # -- chunks ------------------------------------------------------------

    def _release(self, ls: np.ndarray, bs: np.ndarray, new: np.ndarray | int) -> None:
        """Return the chunks that blocks do not keep at tier ``new``."""
        j = np.arange(3)
        give = (j >= np.reshape(NEXTRA[new], (-1, 1))) & (j < NEXTRA[self.tag[ls, bs]][:, None])
        ids = self.table[ls, bs][give]
        self._stack[self.free : self.free + ids.size] = ids
        self.free += ids.size

    def open(self, blocks: np.ndarray, want: np.ndarray | int, protect: np.ndarray | None = None,
             live=None) -> np.ndarray:
        """(Re)open ``blocks`` (unique ids) in every layer; returns their page headers ``[layers, n, 16]``.

        ``want``: tier per layer (or one for all); ignored when ``priced``. Stored blocks shrink, or
        the new ones open lower, if the pool is short. ``protect`` blocks and those opened here never
        shrink. ``live`` returns the arguments of ``refresh``; it is called only when needed.
        The shrinks queued here must run on the device before the headers are written: the
        new blocks may own the chunks they free.
        """
        blocks = np.asarray(blocks, dtype=np.int64)
        L, n = self.layers, blocks.size
        ls, bs = np.repeat(np.arange(L), n), np.tile(blocks, L)
        self._settle(ls, bs)
        self._release(ls, bs, 0)
        self.tag[:, blocks] = 0
        cls = self._classes(blocks)
        if self.priced:
            want = np.where(self._p84[:, cls] >= self.price, 8, np.where(self._p42[:, cls] >= self.price, 4, 2))
        else:
            want = np.broadcast_to(np.reshape(want, (-1, 1)), (L, n))
        tiers = want.astype(np.uint8)
        short = int(NEXTRA[tiers].sum()) - self.free
        if short > 0:
            if live is not None:
                self.refresh(*live())
                cls = self._classes(blocks)
            keep = blocks if protect is None else np.union1d(blocks, protect)
            if self.policy is not None:
                self._keep = keep
                self.shrink(*self.policy(self, short), keep=keep)
                short = int(NEXTRA[tiers].sum()) - self.free
            if short > 0:
                tiers = self._sell(short, keep, blocks, cls, tiers)
        mask = np.arange(3) < NEXTRA[tiers][:, :, None]
        take = int(mask.sum())
        table = np.zeros((L, n, 3), dtype=np.int32)
        table[mask] = self._stack[self.free - take : self.free][::-1]
        self.free -= take
        self.table[:, blocks] = table
        self.tag[:, blocks] = self.on_device[:, blocks] = tiers
        np.add.at(self.opened, (ls, tiers.reshape(-1)), 1)
        self.downgraded += (tiers < want).sum(1)
        headers = np.zeros((L, n, 16), dtype=np.uint8)
        headers[:, :, 0] = tiers
        headers[:, :, 4:] = table.view(np.uint8).reshape(L, n, 12)
        return headers

    def candidates(self, keep: np.ndarray | None = None) -> np.ndarray:
        """Blocks that may shrink: completely written, not in ``keep``, above INT2 in some layer."""
        ok = self.shared.full_blocks()
        ok[self._keep if keep is None else keep] = False
        return np.flatnonzero(ok & (self.tag > 2).any(0))

    _keep = np.zeros(0, dtype=np.int64)

    def _market(self, blocks: np.ndarray, cls: np.ndarray, now: np.ndarray):
        """What lowering ``blocks`` (tiers ``now`` ``[layers, m]``) offers. Moves are priced per cell (layer,
        class, tier now), not per block: there are few cells. Returns the cell of each block, the price of
        every move, the moves on offer from cheap to dear, and the chunks freed up to each of them."""
        L, K = self._p84.shape
        cell = (np.arange(L)[:, None] * K + cls) * 2 + (now == 4)
        count = np.bincount(cell[now > 2], minlength=L * K * 2).reshape(-1, 2)
        price = np.concatenate([self._p84.ravel(), self._p42.ravel(), self._p42.ravel()])
        freed = np.concatenate([2 * count[:, 0], count[:, 0], count[:, 1]])  # 8 -> 4, then 4 -> 2, 4 -> 2
        moves = np.flatnonzero(freed)
        moves = moves[np.argsort(price[moves], kind="stable")]
        return cell, price, moves, np.cumsum(freed[moves])

    def quote(self) -> None:
        """Renew the price from the blocks stored now: what the next chunks would cost if they were needed."""
        need = max(2 * self.slack, 1) - self.free
        self.price = 0.0
        if need > 0:
            old = self.candidates()
            _, price, moves, total = self._market(old, self._classes(old), self.tag[:, old])
            if moves.size:
                self.price = float(price[moves[min(np.searchsorted(total, need), moves.size - 1)]])

    def _sell(self, short: int, keep: np.ndarray, new: np.ndarray, new_cls: np.ndarray, want: np.ndarray) -> np.ndarray:
        """Take the cheapest moves that free ``short`` chunks (and some slack, if stored blocks can give
        it). Shrinks stored blocks; returns the tiers left for the ``new`` ones."""
        old = self.candidates(keep)
        L, K = self._p84.shape
        blocks = np.r_[old, new]
        cls = np.r_[self._classes(old), new_cls]
        now = np.concatenate([self.tag[:, old], want], 1)  # [L, m]
        movable = now > 2
        cell, price, moves, total = self._market(blocks, cls, now)
        spare = int(np.where(self.tag[:, old] > 2, NEXTRA[self.tag[:, old]], 0).sum()) - short  # beyond need, from stored blocks
        goal = short + min(self.slack, max(spare, 0))
        dearest = price[moves[np.searchsorted(total, goal)]]
        self.price = float(dearest)
        # Moves cheaper than the last apply to their whole cell. The last ones (cells can tie) only as far
        # as needed: farthest from the end first, then least recently written.
        after = np.tile(np.array([8, 4], dtype=np.uint8), (L * K, 1))
        done = int(np.searchsorted(price[moves], dearest))
        for part in (moves[:done], moves[done : np.searchsorted(price[moves], dearest, side="right")]):
            before = after.copy()
            kind, at = np.divmod(part, L * K)
            after[at[kind == 0], 0] = 4
            after[at[kind == 1], 0] = 2  # dearer than the same cell's first move, so that one is done too
            after[at[kind == 2], 1] = 2
        tiers = np.where(movable, before.reshape(-1)[cell], now)
        lower = np.where(movable, after.reshape(-1)[cell], now)
        ls, i = np.nonzero(lower < tiers)
        age = np.r_[self.shared.last_h[old], np.full(new.size, self.shared.planner.step)]
        order = np.lexsort((age[i], -self.dist[blocks[i]]))
        ls, i = ls[order], i[order]
        gain = np.cumsum(NEXTRA[tiers[ls, i]] - NEXTRA[lower[ls, i]])
        n = int(np.searchsorted(gain, goal - (int(total[done - 1]) if done else 0))) + 1
        tiers[ls[:n], i[:n]] = lower[ls[:n], i[:n]]
        ls, i = np.nonzero(tiers[:, : old.size] < now[:, : old.size])
        self._lower(ls, old[i], tiers[ls, i])
        return tiers[:, old.size :]

    def _lower(self, ls: np.ndarray, bs: np.ndarray, new: np.ndarray) -> None:
        """Host side of shrinking: free the chunks now, queue the data movement."""
        if not ls.size:
            return
        self._settle(ls, bs)
        self._release(ls, bs, new)
        self.tag[ls, bs] = new
        self._queued = True
        self.squeezed += np.bincount(ls[new == 4], minlength=self.layers)
        self.demoted += np.bincount(ls[new == 2], minlength=self.layers)

    def shrink(self, layers, blocks, bits, keep=None) -> None:
        """Lower stored blocks: ``blocks[i]`` of ``layers[i]`` to ``bits[i]`` (each may be one number for all).

        For policies that choose themselves. All of it is checked before any of it takes effect. The data
        moves with the next step's writes (or ``kernels.shrink.flush``).
        """
        bs = np.asarray(blocks, dtype=np.int64).reshape(-1)
        size = max(np.size(layers), bs.size, np.size(bits)) if bs.size else 0
        cols = []
        for x in (layers, bs, bits):
            x = np.asarray(x, dtype=np.int64).reshape(-1)
            if x.size not in (1, size):
                raise ValueError(f"got lists of {np.size(layers)} layers, {bs.size} blocks and {np.size(bits)} tiers")
            cols.append(np.broadcast_to(x, size) if size else np.zeros(0, dtype=np.int64))
        ls, bs, new = cols
        if not np.isin(new, (2, 4)).all():
            raise ValueError(f"blocks shrink to 4 or 2 bits, got {sorted(set(new.tolist()))}")
        if ((ls < 0) | (ls >= self.layers) | (bs < 0) | (bs >= self.shared.num_blocks)).any():
            raise ValueError("no such layer or block")
        if np.unique(ls * self.shared.num_blocks + bs).size != size:
            raise ValueError("a block is listed twice")
        ok = self.shared.full_blocks()
        if keep is not None:
            ok[keep] = False
        ok = ok[bs] & (self.tag[ls, bs] > new)
        if not ok.all():
            raise ValueError(f"only full, unprotected blocks above their new tier can shrink, not {sorted(set(bs[~ok].tolist()))}")
        self._lower(ls, bs, new)

    def take_shrinks(self) -> np.ndarray:
        """The queued shrinks ``[n, 4]``: layer, block, tier on the device, new tier. Empties the queue."""
        if not self._queued:
            return np.zeros((0, 4), dtype=np.int64)
        self._queued = False
        ls, bs = np.nonzero(self.on_device != self.tag)
        ops = np.stack([ls, bs, self.on_device[ls, bs], self.tag[ls, bs]], 1).astype(np.int64)
        self.on_device[ls, bs] = self.tag[ls, bs]
        return ops
