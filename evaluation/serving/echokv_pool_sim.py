"""What the chunk pool does under a benchmark's traffic: host side only, no model, no GPU, a few seconds.

Replays continuous batching (vLLM's rules: first come first served, a request waits until its prompt fits,
the newest is preempted when blocks run out) on ``echokv_vllm.pool.ChunkPool`` and prints, per part of the
run, the tiers of the blocks in use, how much is shrunk, and what choosing costs in CPU time.
"damage" is the pool's own estimate, relative to every block in use at INT4.

    python evaluation/serving/echokv_pool_sim.py --mem-bits 3 --blocks 3800 --input-len 1024 --output-len 1024
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from echokv_vllm.pool import NEXTRA, ChunkPool
from echokv_vllm.scores import block_class, load_live, load_scores, noise
from echokv_vllm.write_plan import SharedState


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mem-bits", type=float, default=3)
    p.add_argument("--blocks", type=int, default=3800)
    p.add_argument("--layers", type=int, default=32)
    p.add_argument("--scores", default="llama-3.1-8b-instruct")
    p.add_argument("--prompts", type=int, default=256)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=1024)
    p.add_argument("--batch-tokens", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=256)
    p.add_argument("--no-warmup", action="store_true", help="leave out the burst of one-block requests vLLM starts with")
    p.add_argument("--live", action="store_true", help="live scores, from made-up measurements: what the bookkeeping costs")
    a = p.parse_args()
    bs, L = 64, a.layers
    shared = SharedState(a.blocks, bs, 32, a.max_num_seqs + 16, kref_window=32, device="cpu")
    pool = ChunkPool(shared, L, int((a.mem_bits / 2 - 1) * L * a.blocks), load_scores(a.scores, L, bs), True, reuse=False,
                     live=load_live(a.scores, L, bs) if a.live else None)
    rng = np.random.default_rng(0)
    free, spent, step = list(range(a.blocks))[::-1], 0.0, 0

    def write(opened, index, count, live):
        nonlocal spent
        shared.planner.step += 1
        t = time.perf_counter()
        if step % 16 == 0:
            pool.refresh(*live())
            pool.quote()
        o = np.array(opened, dtype=np.int64)
        pool.place(o, np.array(index), np.array(count))
        if o.size:
            pool.open(o, 8, protect=o, live=live)
        n = pool.take_shrinks().shape[0]
        spent += time.perf_counter() - t
        shared.fill_h[o] = bs
        shared.last_h[o] = shared.planner.step
        return n

    def measure(groups, queries):
        nonlocal spent
        b = np.concatenate([np.array(r[1][: (a.input_len + r[0]) // bs], dtype=np.int64) for r in groups])
        e = np.exp(rng.normal(-3, 3, (L, 2, b.size))).astype(np.float32)
        t = time.perf_counter()
        which = np.repeat(np.arange(len(groups)), [(a.input_len + r[0]) // bs for r in groups])
        pool.measured(b, pool.relative(b, e, which), np.full(b.size, queries), shared.planner.step)
        spent += time.perf_counter() - t

    none = (np.zeros(0, dtype=np.int64),) * 3
    if not a.no_warmup:
        for i in range(0, a.blocks, a.max_num_seqs):
            b = np.arange(i, min(i + a.max_num_seqs, a.blocks))
            write(b, np.zeros_like(b), np.ones_like(b), lambda: none)
    waiting = [[0, []] for _ in range(a.prompts)]  # tokens generated, blocks
    running: list = []
    rows, shrinks, same = [], 0, []
    weight = np.concatenate([pool.scores], 1)
    nz = np.array([0.0] * 9)
    for b in (2, 4, 8):
        nz[b] = noise(b)

    def live():
        parts = [(np.array(r[1]), np.arange(len(r[1])), np.full(len(r[1]), len(r[1]))) for r in running if r[1]]
        return tuple(np.concatenate(x) for x in zip(*parts)) if parts else none

    while waiting or running:
        budget, op, idx, cnt = a.batch_tokens, [], [], []
        for r in list(running):
            if r not in running:
                continue
            r[0] += 1
            need = -(-(a.input_len + r[0]) // bs)
            while need > len(r[1]) and not free:
                v = running.pop()  # preempt the newest: it starts over
                free += v[1]
                v[0], v[1] = max(v[0] - 1, 0), []
                waiting.insert(0, v)
                if v is r:
                    break
            if r in running and need > len(r[1]):
                r[1].append(free.pop())
                op.append((r, len(r[1]) - 1))
            budget -= 1
        while waiting and len(running) < a.max_num_seqs:
            r = waiting[0]
            need = -(-(a.input_len + r[0]) // bs)
            if budget < a.input_len + r[0] or need > len(free):
                break
            waiting.pop(0)
            budget -= a.input_len + r[0]
            r[1] = [free.pop() for _ in range(need)]
            op += [(r, i) for i in range(need)]
            running.append(r)
        op = [(r, i) for r, i in op if r[1]]
        blocks = [r[1][i] for r, i in op]
        idx, cnt = [i for _, i in op], [len(r[1]) for r, _ in op]
        shrinks += write(blocks, idx, cnt, live)
        if a.live and step % 64 == 0 and running:
            measure(running, 1)
        if a.live and (new := list({id(r): r for r, i in op if i == 0}.values())):
            measure(new, 8)
        if step % 8 == 0 and running:
            b, i, c = live()
            tags = pool.tag[:, b]
            w = weight[:, block_class(i == 0, c - i)]
            same.append((tags[:, 1:] == tags[:, :-1])[:, np.diff(i) == 1].mean())
            rows.append((step, len(running), b.size / a.blocks, *[(tags == x).mean() for x in (8, 4, 2)],
                         (w * nz[tags]).sum() / (w * nz[4]).sum(), NEXTRA[pool.tag].sum() / pool.size, pool.price, shrinks))
            shrinks = 0
        for r in list(running):
            if r[0] >= a.output_len:
                running.remove(r)
                free[:0] = r[1]  # vLLM reuses the longest-free block first
        step += 1
    print(f"{step} steps, host {spent / step * 1e3:.2f} ms per step; opened below the tier asked for: "
          f"{pool.downgraded.sum() / pool.opened.sum():.0%}; neighbours at the same tier: {np.mean(same):.0%}")
    print(f"{'step':>11} {'running':>8} {'in use':>7} {'INT8':>6} {'INT4':>6} {'INT2':>6} {'damage':>7} {'pool used':>10} {'price':>9} {'shrinks/step':>13}")
    for part in np.array_split(np.array(rows), 12):
        m = part.mean(0)
        print(f"{int(part[0, 0]):>5}-{int(part[-1, 0]):<5} {m[1]:>8.0f} {m[2]:>7.0%} {m[3]:>6.0%} {m[4]:>6.0%} {m[5]:>6.0%} {m[6]:>7.2f} "
              f"{m[7]:>10.0%} {m[8]:>9.2g} {m[9] / 8:>13.0f}")


if __name__ == "__main__":
    main()
