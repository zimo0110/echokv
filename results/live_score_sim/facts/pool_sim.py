"""The served quality test in the real ChunkPool, with the live measurements of stream.py. Which tiers do the answer's blocks get?"""
import sys, numpy as np
ROOT = __file__.rsplit("/results/", 1)[0]
import echokv_vllm.pool as P
from echokv_vllm.scores import load_scores, load_live
from echokv_vllm.write_plan import SharedState
B = 128
def run(table, bits, N, E, jobs, fillers, seed=0, live=True, hook=None, wait=3, hold=True):
    """E: {request: [L, 2, 128] measured}. Returns [(request, tiers when opened, after its measurement, at the middle of its answer)]."""
    L = len(next(iter(E.values()))); rng = np.random.default_rng(seed); fl = load_live(table, L, 64)
    shared = SharedState(N, 64, 32, 64, kref_window=32, device="cpu")
    pool = P.ChunkPool(shared, L, int((bits / 2 - 1) * L * N), load_scores(table, L, 64), True, reuse=False, live=fl if live else None)
    q = [(None, fillers[rng.integers(len(fillers))], int(rng.integers(64, 512))) for _ in range(64)]
    rest = q[32:] + [(j, j, 28) for j in jobs]; rng.shuffle(rest); queue = q[:32] + [(a, b, int(c)) for a, b, c in rest]
    free, live_r, out, t = list(range(N)), [], [], 0
    while queue or live_r:
        t += 1; shared.planner.step += 1
        for r in live_r:
            if r["at"] == t and live:
                b = np.array(r["b"][:B]); e = pool.relative(b, E[r["i"]], np.zeros(B, int)); pool.measured(b, e, np.full(B, 8), t - 2)
                if hook: hook(pool, b)
        if t % 16 == 0 and live_r:
            k = [(np.array(r["b"]), np.arange(len(r["b"])), np.full(len(r["b"]), len(r["b"]))) for r in live_r]; pool.refresh(*(np.concatenate(x) for x in zip(*k))); pool.quote()
        for r in list(live_r):
            r["left"] -= 1; done = r["n"] - r["left"]
            if done % 64 == 1:
                b = free.pop(0); r["b"].append(b); c = len(r["b"]); pool.place(np.array([b]), np.array([c - 1]), np.array([c])); pool.open(np.array([b]), 8); shared.fill_h[b] = 0; pool.take_shrinks()
            shared.fill_h[r["b"][-1]] = 64 if done % 64 == 0 else 1
            if done == 4: r["tags"].append(pool.tag[:, r["b"][:B]].copy())
            if done == min(r["n"], 14): r["tags"].append(pool.tag[:, r["b"][:B]].copy())
            if r["left"] == 0:
                if r["job"]: out.append((r["job"], *r["tags"]))
                free += r["b"]; live_r.remove(r)
        if queue and len(free) > B + 4 * len(live_r) + 8:
            job, i, n = queue.pop(0); b = np.array(free[:B]); del free[:B]
            pool.place(b, np.arange(B), np.full(B, B)); hold and live and pool.hold(b, wait); pool.open(b, 8, protect=b); shared.fill_h[b] = 64; pool.take_shrinks()
            live_r.append(dict(job=job, i=i, n=n, left=n, b=list(b), at=t + wait, tags=[pool.tag[:, b].copy()]))
    return out, pool
