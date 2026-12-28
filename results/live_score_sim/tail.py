"""Where do the bad cases come from: too few bits, or blocks lowered before they were measured?"""
import sys, numpy as np
S = __file__.rsplit("/", 1)[0]
exec(open(S + "/fair.py").read().split("def job(a)")[0].replace('__file__', repr(S + "/fair.py")))
from evaluation.quality_contract.contract import fit_budget
def runt(bits, fresh, seed, delay=3, floor=False, R=24, steps=3000, stay=600):
    P.FRESH = fresh; N = R * B
    shared = SharedState(N, 64, 32, 64, kref_window=32, device="cpu")
    pool = P.ChunkPool(shared, L, int((bits / 2 - 1) * L * N), scores, True, reuse=False, live=(factor, float(w[2])))
    if floor:  # blocks not measured yet never go below INT4 (unless nothing else is left)
        base = pool._rescore
        def rescore(b):
            base(b); new = b[pool.weight[b] == 0]
            pool.level[:, new] = P.LEVELS - 1 - 6 * P.STEPS if False else np.maximum(pool.level[:, new], int(np.ceil(P._ONE + P.STEPS * np.log2(max(pool.price, 1e-30) / (P.noise(2) - P.noise(4))))) + 1)
        pool._rescore = rescore
    rng = np.random.default_rng(seed); slots = [None] * R; todo = []; out = []; snap = {}
    for t in range(steps):
        shared.planner.step += 1
        if t % 16 == 0:
            on = [s for s in range(R) if slots[s] is not None]
            if on: pool.refresh(*(np.concatenate(x) for x in zip(*[(np.arange(s * B, s * B + B), np.arange(B), np.full(B, B)) for s in on]))); pool.quote()
        for at, s, i in [x for x in todo if x[0] <= t]:
            b = np.arange(s * B, s * B + B); snap[s] = pool.tag[:, b].copy()
            pool.measured(b, E[i].astype(np.float32), np.full(B, 8), at - delay + 1)
        todo = [x for x in todo if x[0] > t]
        if t % (stay // R) == 0:
            s, i = (t // (stay // R)) % R, rng.integers(n)
            if slots[s] is not None and t > stay * 1.2:
                tg = pool.tag[:, s * B : s * B + B]; c = C[slots[s]].sum(1); r4 = (c * nz[4]).sum()
                sc = (factor[:, :, P.block_class(np.arange(B) == 0, B - np.arange(B))] * E[slots[s]] ** w[2]).sum(1)
                own = fit_budget(sc, tg.mean())  # best choice by the same scores with the same memory
                out.append((slots[s], (c * nz[tg]).sum() / r4, tg.mean(), (c * nz[snap[s]]).sum() / r4, snap[s].mean(), (c * nz[own]).sum() / r4))
            slots[s] = i; b = np.arange(s * B, s * B + B)
            pool.place(b, np.arange(B), np.full(B, B)); pool.open(b, 8, protect=b); shared.fill_h[b] = 64; pool.take_shrinks(); todo.append((t + delay, s, i))
    return np.array(out)
def job(a): return runt(*a)
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    V = [("x2 (now)", 2, False), ("x8", 8, False), ("x64", 64, False), ("floor INT4", 2, True)]
    with ProcessPoolExecutor(8) as ex:
        for bits in (3, 3.5):
            r = list(ex.map(job, [(bits, f, s, 3, fl) for _, f, fl in V for s in range(8)]))
            print(f"\n{bits} bits: mean, 95%, worst, worse than INT4 | already done before measuring (mean, worst; bits) | same memory, scores known from the start (mean, worst)")
            for j, v in enumerate(V):
                x = np.concatenate(r[8 * j : 8 * j + 8])
                print(f"  {v[0]:11s} {x[:,1].mean():.2f} {np.percentile(x[:,1],95):.2f} {x[:,1].max():.2f} {(x[:,1]>1).mean():4.0%} | {x[:,3].mean():.2f} {x[:,3].max():.2f}; {x[:,4].mean():.2f} | {x[:,5].mean():.2f} {x[:,5].max():.2f}")
                if j == 0:
                    for q in x[np.argsort(-x[:, 1])][:6]: print(f"      bad: request {int(q[0])} ({kinds[int(q[0])]}) damage {q[1]:.2f}, {q[2]:.2f} bits; before measuring {q[3]:.2f}; if known {q[5]:.2f}")
