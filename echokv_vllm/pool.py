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
the request's end. The backend tells the pool where blocks sit (``place``, ``refresh``). With ``live``
it also reports what the requests' own queries say about each block (``measured``), which then replaces
its score. That says which blocks of a request matter, not which request does: ``relative`` first scales every
request so that its typical block scores what the table says. Otherwise a block would change value just by being
measured, and requests with loud queries would take the memory of quiet ones. A measurement can raise a block
without limit, but lower it only to ``FLOOR``: what the prompt's last queries did not read, the answer may still need.
Precision given up is gone (unless there are spare copies, below), so a prompt's blocks wait for their
measurement at INT4 or better (``hold``): the table alone would write many of them at INT2, a fact the prompt then asks for among them.

Scores are kept as levels, ``STEPS`` per factor of 2: moves are priced per level, and there are few levels.

**Fewer tokens at more bits, while running.** Every block owns a page, used or not, so holding blocks back does not by itself
give the others more memory. ``lend`` turns the pages of the top block ids into chunks, ``take_back`` returns them
(capacity.py). Chunk ids count from the pool's start, so the lent ones, which lie before it, are negative.

**Getting precision back.** With spare copies on the host (spare.py), the market runs both ways: ``grow`` returns blocks to
the tier they gave up when that is worth ``MARGIN`` times what the memory costs, i.e. what the cheapest other blocks lose by
paying for it. So a cached prompt recovers when a request reads it again, and running requests do when room appears.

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
FLOOR = 0.5  # live scores: a measured block is worth at least this much of the table's score

STEPS = 16  # score levels per factor of 2
LEVELS = 128 * STEPS
_ONE = 96 * STEPS  # level of score 1
_SCORE = 2.0 ** ((np.arange(LEVELS) - _ONE) / STEPS)
P84 = _SCORE * (noise(4) - noise(8)) / 2  # damage per chunk of INT8 -> INT4 (frees 2), by level
P42 = _SCORE * (noise(2) - noise(4))  # and of INT4 -> INT2 (frees 1): always 48x more
_PRICES = np.concatenate([P84, P42])

HOLD = 10 * STEPS  # levels a held block's move to INT2 costs more: not forbidden, but the last thing to go

MARGIN = 2.0  # a block grows back only for this many times the price, or blocks would trade places forever

HORIZON = 8  # queries a block's measurement averages over; older ones fade


class ChunkPool:
    def __init__(self, shared: SharedState, layers: int, size: int, scores: np.ndarray | None = None,
                 priced: bool = False, reuse: bool = True, live: tuple[np.ndarray, float] | None = None) -> None:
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
        self.cls = np.ones(n, dtype=np.int64)  # column of the score table that follows from these
        self.seen = np.zeros(n, dtype=np.int64)
        self._refreshed = 0  # step of the last look at all blocks in use
        # vLLM puts every running request in every step, so a block missing from the batch belongs to a
        # finished one. With pipeline parallelism the running requests take turns: allow for as many steps.
        self.idle_steps = 0
        self.reuse = reuse  # can a finished request's blocks be read again (prefix caching)?
        # Live scores: how a measurement enters the score (scores.load_live), and each block's.
        self.live = live
        self.born = np.zeros(n, dtype=np.int64)  # step the block was opened in
        self.weight = np.zeros(n)  # queries behind its measurement (0: none yet)
        self.energy = np.zeros((layers, 2, n if live else 0), dtype=np.float32)  # their average, for K and V
        self.power = np.zeros_like(self.energy)  # ... to the power of ``live``
        self.level = np.zeros((layers, n), dtype=np.int64)
        self.fixed = np.zeros(n, dtype=np.int8)  # see ``fix``
        self.held = np.zeros(n, dtype=np.int64)  # last step a block waits for its measurement in
        self.set_scores(load_scores("generic", layers, shared.block_size) if scores is None else scores)
        self.price = 0.0  # damage per chunk of the last move made
        # Free a little more than asked for, so that shrinks run in batches every few steps.
        self.slack = size // 64
        self.policy = None  # see control.set_shrink_policy
        self.spare = None  # spare.SpareCopies, set by make_stores
        self._grown: list = []  # what ``grow`` decided, for ``take_grown``
        self.limit = n  # blocks from here on have lent their pages to the pool
        # Tokens written per tier, settled whenever a block's tier changes.
        self._mark = np.zeros((layers, n), dtype=np.int64)
        self._tok_tier = np.zeros((layers, 9), dtype=np.int64)
        self.reset_counters()

    def set_scores(self, scores: np.ndarray) -> None:
        if scores.shape[0] != self.layers:
            raise ValueError(f"scores for {scores.shape[0]} layers, the cache has {self.layers}")
        self.scores = scores
        self._rescore(np.arange(self.shared.num_blocks))

    def _rescore(self, blocks: np.ndarray) -> None:
        """Renew the score levels of ``blocks``: they moved to another class, or were measured."""
        if not blocks.size:
            return
        cls = self.cls[blocks]
        score = self.scores[:, cls]
        if self.live is not None:
            known = self.weight[blocks] > 0
            score = np.where(known, np.maximum((self.live[0][:, :, cls] * self.power[:, :, blocks]).sum(1), FLOOR * score), score)
        at = np.rint(STEPS * np.log2(np.maximum(score, 1e-300))) + _ONE
        self.level[:, blocks] = np.clip(at, 0, LEVELS - 1)
        fixed = self.fixed[blocks]
        if fixed.any():
            self.level[:, blocks[fixed > 0]] = LEVELS - 1
            self.level[:, blocks[fixed < 0]] = 0

    def fix(self, blocks: np.ndarray, how: int) -> None:
        """Overrule the scores of ``blocks`` until they are opened again: they give way last (``how`` 1) or first (-1)."""
        self.fixed[blocks] = how
        self._rescore(blocks)

    def relative(self, blocks: np.ndarray, energy: np.ndarray, request: np.ndarray) -> np.ndarray:
        """``energy`` (see ``measured``) scaled per request, so that the median ratio of live to table scores of
        its blocks is 1. ``request[i]``: which one ``blocks[i]`` was measured for."""
        factor, power = self.live
        cls = self.cls[blocks]
        live = (factor[:, :, cls] * np.exp(power * np.log(np.maximum(energy, 1e-30)))).sum(1)
        ratio = np.log2(self.scores[:, cls]) - np.log2(live)
        shift = np.zeros(blocks.size)
        for r in np.unique(request):
            of = request == r
            shift[of] = np.median(ratio[:, of])
        return energy * np.exp2(shift / power).astype(np.float32)

    def measured(self, blocks: np.ndarray, energy: np.ndarray, queries: np.ndarray, step: int) -> None:
        """Output error ``[layers, 2 (K, V), m]`` that quantizing ``blocks`` at 1 bit would cause per query, averaged
        over ``queries[i]`` queries during ``step``. A block that several requests read appears once for each."""
        ok = self.born[blocks] <= step  # else it has a new owner by now
        blocks, energy, queries = blocks[ok], energy[:, :, ok], queries[ok]
        self.held[blocks] = 0
        ids, at = np.unique(blocks, return_inverse=True)
        if ids.size < blocks.size:  # every reader suffers
            total = np.zeros((self.layers, 2, ids.size), dtype=np.float32)
            np.add.at(total, (slice(None), slice(None), at), energy)
            most = np.zeros(ids.size, dtype=queries.dtype)
            np.maximum.at(most, at, queries)
            blocks, energy, queries = ids, total, most
        if not blocks.size:
            return
        old = np.minimum(self.weight[blocks], HORIZON)
        new = (self.energy[:, :, blocks] * old + energy * queries) / (old + queries)
        self.energy[:, :, blocks], self.weight[blocks] = new, old + queries
        self.power[:, :, blocks] = np.exp(self.live[1] * np.log(np.maximum(new, 1e-30)))
        self._rescore(blocks)

    # -- counters ----------------------------------------------------------

    def reset_counters(self) -> None:
        self._tok_tier[:] = 0
        self._mark[:] = self.shared.cum_h
        self.opened = np.zeros((self.layers, 9), dtype=np.int64)  # blocks opened at each tier
        self.downgraded = np.zeros(self.layers, dtype=np.int64)  # ... below the tier asked for
        self.squeezed = np.zeros(self.layers, dtype=np.int64)  # stored blocks lowered to INT4
        self.demoted = np.zeros(self.layers, dtype=np.int64)  # ... and to INT2
        self.grown = np.zeros(self.layers, dtype=np.int64)  # ... and raised again
        self.loaded = 0  # blocks (of all layers) whose content came back from the host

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
        self.seen[blocks] = self.born[blocks] = self.shared.planner.step
        self.weight[blocks] = self.held[blocks] = self.fixed[blocks] = 0
        self.cls[blocks] = block_class(self.first[blocks], self.dist[blocks])
        self._rescore(blocks)

    def hold(self, blocks: np.ndarray, steps: int) -> None:
        """Blocks that will be measured within ``steps`` steps from now: until then they go to INT2 last."""
        self.held[blocks] = self.shared.planner.step + steps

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
        cls = block_class(self.first, self.dist)
        moved = np.flatnonzero(cls != self.cls)
        self.cls = cls
        self._rescore(moved)

    def idle(self, blocks: np.ndarray) -> np.ndarray:
        """Did the requests of these blocks finish? (As of the last ``refresh``.)"""
        return self._refreshed - self.seen[blocks] > self.idle_steps

    def _levels(self, blocks: np.ndarray) -> np.ndarray:
        """Score level ``[layers, m]`` of blocks, finished requests' lowered."""
        idle = self.idle(blocks)
        down = int(round(-STEPS * np.log2(IDLE_SCORE if self.reuse else DEAD_SCORE)))
        return np.maximum(self.level[:, blocks] - down * idle, 0)

    def _last_levels(self, level: np.ndarray, blocks: np.ndarray) -> np.ndarray:
        """... and the levels that price their move to INT2."""
        held = self.held[blocks] > self.shared.planner.step
        return np.minimum(level + HOLD * held, LEVELS - 1) if held.any() else level

    # -- lending pages -----------------------------------------------------

    def set_pages(self, page_bytes: int, chunk_bytes: int) -> None:
        """The pages, ``[layers, blocks]`` of them, end where the pool starts."""
        n = self.shared.num_blocks
        self._pages, self._cb = page_bytes, chunk_bytes
        self.before = self.layers * n * page_bytes // chunk_bytes  # the lowest chunk id is -before
        self._stack = np.concatenate([self._stack, np.zeros(self.before, dtype=np.int32)])

    def _first_lent(self, limit: int) -> np.ndarray:
        """Per layer, the first of the chunk ids that lie inside its pages from block ``limit`` on."""
        n = self.shared.num_blocks
        after = (self.layers - np.arange(self.layers)) * n  # pages from the layer's first one to the pool
        start = (limit - after) * self._pages  # in bytes from the pool's start
        end = (n - after) * self._pages
        return np.minimum(-(-start // self._cb), end // self._cb)

    def _resize(self, size: int) -> None:
        self.size, self.slack = size, size // 64
        if self.priced:
            self.quote()

    def lend(self, limit: int) -> np.ndarray:
        """Use the pages of blocks ``limit`` and up, which nobody uses any more, as chunks. Returns the blocks."""
        blocks = np.arange(limit, self.limit)
        ls, bs = np.repeat(np.arange(self.layers), blocks.size), np.tile(blocks, self.layers)
        self._settle(ls, bs)
        self._release(ls, bs, 0)
        self.tag[:, blocks] = self.on_device[:, blocks] = 0
        self.weight[blocks] = self.held[blocks] = self.shared.fill_h[blocks] = 0
        self.born[blocks] = np.iinfo(np.int64).max  # no measurement on its way applies
        self.shared.planner.forget(blocks.tolist())
        if self.spare is not None:
            self.spare.forget(blocks)
        ids = np.concatenate([np.arange(a, b) for a, b in zip(self._first_lent(limit), self._first_lent(self.limit))])
        self._stack[self.free : self.free + ids.size] = ids
        self.free += ids.size
        self.limit = limit
        self._resize(self.size + ids.size)
        return blocks

    def take_back(self, limit: int):
        """Give blocks below ``limit`` their pages back. Returns the chunks in use that must move, ``(layers, blocks,
        which of the block's chunks, from, to)``; None, and nothing changes, if the stored blocks cannot make room.
        The shrinks queued here must run on the device before the chunks move."""
        going = np.zeros(self.before + 1, dtype=bool)  # by id + before; any id of the pool itself maps to the last
        for a, b in zip(self._first_lent(self.limit), self._first_lent(limit)):
            going[a + self.before : b + self.before] = True
        gone = int(going.sum())
        leaves = lambda ids: going[np.minimum(ids, 0) + self.before]
        short = gone - self.free
        if short > 0:
            none = np.zeros(0, dtype=np.int64)
            tags = self.tag[:, self.candidates(none)]
            if NEXTRA[tags].sum() < short:
                return None
            empty = np.zeros((self.layers, 0), dtype=np.int64)
            self._sell(short, none, none, empty, empty)
        ls, bs, js = np.nonzero((np.arange(3) < NEXTRA[self.tag][:, :, None]) & leaves(self.table))
        src = self.table[ls, bs, js]
        stay = self._stack[: self.free]
        stay = stay[~leaves(stay)]
        self.free = stay.size - src.size
        dst = stay[self.free :].copy()
        self._stack[: self.free] = stay[: self.free]
        self.table[ls, bs, js] = dst
        self.limit = limit
        self._resize(self.size - gone)
        return ls, bs, js, src, dst

    # -- chunks ------------------------------------------------------------

    def _release(self, ls: np.ndarray, bs: np.ndarray, new: np.ndarray | int) -> None:
        """Return the chunks that blocks do not keep at tier ``new``."""
        j = np.arange(3)
        give = (j >= np.reshape(NEXTRA[new], (-1, 1))) & (j < NEXTRA[self.tag[ls, bs]][:, None])
        ids = self.table[ls, bs][give]
        self._stack[self.free : self.free + ids.size] = ids
        self.free += ids.size

    def open(self, blocks: np.ndarray, want: np.ndarray | int, protect: np.ndarray | None = None,
             live=None, load: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
        """(Re)open ``blocks`` (unique ids) in every layer; returns their page headers ``[layers, n, 16]``.

        ``want``: tier per layer (or one for all); ignored when ``priced``. Stored blocks shrink, or
        the new ones open lower, if the pool is short. ``protect`` blocks and those opened here never
        shrink. ``live`` returns the arguments of ``refresh``; it is called only when needed.
        The shrinks queued here must run on the device before the headers are written: the
        new blocks may own the chunks they free.

        ``load``: (some of the blocks, spare.py's slots) whose content comes from the host. They open at most at the tier it has
        there. The data follows with ``take_grown``.
        """
        blocks = np.asarray(blocks, dtype=np.int64)
        L, n = self.layers, blocks.size
        ls, bs = np.repeat(np.arange(L), n), np.tile(blocks, L)
        self._settle(ls, bs)
        self._release(ls, bs, 0)
        self.tag[:, blocks] = 0
        if self.spare is not None:
            self.spare.forget(blocks)
        level = self._levels(blocks)
        if self.priced:
            want = np.where(P84[level] >= self.price, 8, np.where(P42[self._last_levels(level, blocks)] >= self.price, 4, 2))
        else:
            want = np.broadcast_to(np.reshape(want, (-1, 1)), (L, n))
        if load is not None:
            most = np.full((L, n), 8)
            most[:, np.searchsorted(blocks, load[0])] = there = self.spare.tiers_of(load[1])
            if not there.all():
                raise RuntimeError("EchoKV: blocks promised to a request are no longer in the host's memory")
            want = np.minimum(want, most)
        tiers = want.astype(np.uint8)
        short = int(NEXTRA[tiers].sum()) - self.free
        if short > 0:
            if live is not None:
                self.refresh(*live())
                level = self._levels(blocks)
            keep = blocks if protect is None else np.union1d(blocks, protect)
            if self.policy is not None:
                self._keep = keep
                self.shrink(*self.policy(self, short), keep=keep)
                short = int(NEXTRA[tiers].sum()) - self.free
            if short > 0:
                tiers = self._sell(short, keep, blocks, level, tiers)
        mask = np.arange(3) < NEXTRA[tiers][:, :, None]
        take = int(mask.sum())
        table = np.zeros((L, n, 3), dtype=np.int32)
        table[mask] = self._stack[self.free - take : self.free][::-1]
        self.free -= take
        self.table[:, blocks] = table
        self.tag[:, blocks] = self.on_device[:, blocks] = tiers
        np.add.at(self.opened, (ls, tiers.reshape(-1)), 1)
        self.downgraded += (tiers < want).sum(1)
        if load is not None:
            self.spare.adopt(*load)
            ls, bs = np.repeat(np.arange(L), load[0].size), np.tile(load[0], L)
            ops = [ls, bs, self.tag[ls, bs], self.spare.tier[ls, bs], self.spare.at[ls, bs]]
            self._grown.append((np.stack(ops, 1).astype(np.int64), self.table[ls, bs]))
            self.loaded += load[0].size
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

    @staticmethod
    def _market(level: np.ndarray, last: np.ndarray, now: np.ndarray):
        """What lowering blocks (tiers now, ``[layers, m]``) offers. ``level`` prices INT8 -> INT4 and ``last``, never
        lower, INT4 -> INT2. Returns the prices on offer from cheap to dear, and the chunks freed up to each of them."""
        freed = np.concatenate([2 * np.bincount(level[now == 8], minlength=LEVELS), np.bincount(last[now > 2], minlength=LEVELS)])
        moves = np.flatnonzero(freed)
        price = _PRICES[moves]
        order = np.argsort(price, kind="stable")
        return price[order], np.cumsum(freed[moves[order]])

    def quote(self) -> None:
        """Renew the price from the blocks stored now: what the next chunks would cost if they were needed."""
        need = max(2 * self.slack, 1) - self.free
        self.price = 0.0
        if need > 0:
            old = self.candidates()
            level = self._levels(old)
            price, total = self._market(level, self._last_levels(level, old), self.tag[:, old])
            if price.size:
                self.price = float(price[min(np.searchsorted(total, need), price.size - 1)])

    def _sell(self, short: int, keep: np.ndarray, new: np.ndarray, new_level: np.ndarray, want: np.ndarray) -> np.ndarray:
        """Take the cheapest moves that free ``short`` chunks (and some slack, if stored blocks can give
        it). Shrinks stored blocks; returns the tiers left for the ``new`` ones."""
        old = self.candidates(keep)
        blocks = np.r_[old, new]
        level = np.concatenate([self._levels(old), new_level], 1)
        now = np.concatenate([self.tag[:, old], want], 1)  # [L, m]
        last = self._last_levels(level, blocks)
        price, total = self._market(level, last, now)
        spare = int(np.where(self.tag[:, old] > 2, NEXTRA[self.tag[:, old]], 0).sum()) - short  # beyond need, from stored blocks
        goal = short + min(self.slack, max(spare, 0))
        self.price = dearest = float(price[np.searchsorted(total, goal)])
        # Moves cheaper than the last apply to every block. The last ones (prices can tie) only as far
        # as needed: farthest from the end first, then least recently written.
        p84, p42 = P84[level], P42[last]
        tiers = np.where((now > 2) & (p42 < dearest), 2, np.where((now == 8) & (p84 < dearest), 4, now)).astype(np.uint8)
        lower = np.where((now > 2) & (p42 <= dearest), 2, np.where((now == 8) & (p84 <= dearest), 4, now)).astype(np.uint8)
        done = int(np.searchsorted(price, dearest))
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

    def grow(self, protect: np.ndarray, among: np.ndarray | None = None, most: int | None = None) -> int:
        """Give running requests' blocks precision back from their spare copies: the most valuable upgrades first, as far
        as free chunks and cheaper blocks can pay for them. ``among``: only these blocks; ``most``: so many chunks at the
        most. ``protect`` blocks, written in this step, neither grow nor pay. Call after ``open``; the data moves with
        the step's shrinks. Returns the number of blocks (each of one layer) that grow."""
        for ops, _ in self._grown:  # raised earlier in this step: their data is not there yet, so they cannot shrink
            protect = np.union1d(protect, ops[:, 1])
        ok = self.shared.full_blocks() & (self._refreshed - self.seen <= self.idle_steps)
        ok[protect] = False
        if among is not None:
            mine = np.zeros_like(ok)
            mine[among] = True
            ok &= mine
        top = self.spare.available()
        blocks = np.flatnonzero(ok & (top > self.tag).any(0))
        if not blocks.size:
            return 0
        top, now, level = top[:, blocks], self.tag[:, blocks], self._levels(blocks)
        l4, i4 = np.nonzero((now == 2) & (top >= 4))
        l8, i8 = np.nonzero((now > 0) & (now < 8) & (top == 8))
        value = np.r_[P42[self._last_levels(level, blocks)[l4, i4]], P84[level[l8, i8]]]
        size = np.r_[np.ones(l4.size, dtype=np.int64), np.full(l8.size, 2)]
        ls, i, to = np.r_[l4, l8], np.r_[i4, i8], np.r_[np.full(l4.size, 4), np.full(l8.size, 8)]
        order = np.lexsort((self.dist[blocks[i]], -value))
        need = np.cumsum(size[order])
        # Chunks to be had for less than 1 / MARGIN of each upgrade's value, the slack that ``_sell`` adds paid for as well.
        # Falls along the list, and the need rises.
        old = self.candidates(protect)
        lv = self._levels(old)
        price, total = self._market(lv, self._last_levels(lv, old), self.tag[:, old])
        have = self.free - self.slack + np.r_[0, total][np.searchsorted(price, value[order] / MARGIN)]
        n = int((need <= have).sum())
        if most is not None:
            n = min(n, int(np.searchsorted(need, most, side="right")))
        if not n:
            return 0
        if need[n - 1] > self.free:
            none = np.zeros(0, dtype=np.int64)
            self._sell(int(need[n - 1]) - self.free, protect, none, np.zeros((self.layers, 0), dtype=np.int64), np.zeros((self.layers, 0), dtype=np.uint8))
        want = self.tag[:, blocks]
        np.maximum.at(want, (ls[order[:n]], i[order[:n]]), to[order[:n]].astype(np.uint8))
        ls, i = np.nonzero(want > self.tag[:, blocks])
        bs, new = blocks[i], want[ls, i]
        self._settle(ls, bs)
        j = np.arange(3)
        add = (j >= NEXTRA[self.tag[ls, bs]][:, None]) & (j < NEXTRA[new][:, None])
        take = int(add.sum())
        table = self.table[ls, bs]
        table[add] = self._stack[self.free - take : self.free][::-1]
        self.free -= take
        self.table[ls, bs] = table
        self.tag[ls, bs] = self.on_device[ls, bs] = new
        self.grown += np.bincount(ls, minlength=self.layers)
        self._grown.append((np.stack([ls, bs, new, self.spare.tier[ls, bs], self.spare.at[ls, bs]], 1).astype(np.int64), table))
        return ls.size

    def take_grown(self) -> list:
        out, self._grown = self._grown, []
        return out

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
