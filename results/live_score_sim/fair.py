"""Shared pool, fair or not: each request's score is divided by (its own estimated total)**beta."""
import sys, numpy as np
S = __file__.rsplit("/", 1)[0]
src = open(S + "/dyn2.py").read().split("from concurrent.futures")[0]
exec(src.replace('z = np.load(sys.argv[1]); C, E, kinds = z["C"], z["E"][:, list(z["names"]).index("last8")], z["kinds"]',
 '''zs = [np.load(a) for a in sys.argv[1:]]
C = np.concatenate([z["C"] for z in zs]); E = np.concatenate([z["E"][:, list(z["names"]).index("last8")] for z in zs]); kinds = np.concatenate([z["kinds"] for z in zs])'''))
def est(e, skip):  # predicted total of a request
    cls = P.block_class(np.arange(B) == 0, B - np.arange(B))
    return (factor[:, :, cls] * e ** w[2]).sum(1)[:, skip:].sum()
def runf(bits, beta, skip, R=24, steps=3000, stay=600, seed=0, fresh=2):
    P.FRESH = fresh; N = R * B
    med = np.median([est(E[i], skip) for i in plain])
    shared = SharedState(N, 64, 32, 64, kref_window=32, device="cpu")
    pool = P.ChunkPool(shared, L, int((bits / 2 - 1) * L * N), scores, True, reuse=False, live=(factor, float(w[2])))
    mult = np.zeros(N); base = pool._rescore
    def rescore(blocks):
        base(blocks); 
        if blocks.size: pool.level[:, blocks] = np.clip(pool.level[:, blocks] + mult[blocks].astype(int), 0, P.LEVELS - 1)
    pool._rescore = rescore
    rng = np.random.default_rng(seed); slots = [None] * R; todo = []; out = []
    for t in range(steps):
        shared.planner.step += 1
        if t % 16 == 0:
            on = [s for s in range(R) if slots[s] is not None]
            if on: pool.refresh(*(np.concatenate(x) for x in zip(*[(np.arange(s * B, s * B + B), np.arange(B), np.full(B, B)) for s in on]))); pool.quote()
        for at, s, i in [x for x in todo if x[0] <= t]:
            b = np.arange(s * B, s * B + B)
            mult[b] = np.rint(-P.STEPS * beta * np.log2(est(E[i], skip) / med))
            pool.measured(b, E[i].astype(np.float32), np.full(B, 8), at - 2)
        todo = [x for x in todo if x[0] > t]
        if t % (stay // R) == 0:
            s, i = (t // (stay // R)) % R, rng.integers(n)
            if slots[s] is not None and t > stay * 1.2:
                tg = pool.tag[:, s * B : s * B + B]; c = C[slots[s]].sum(1)
                out.append(((c * nz[tg]).sum() / (c * nz[4]).sum(), tg.mean(), (c * nz[tg]).sum() * 1e3, (c * nz[4]).sum() * 1e3))
            slots[s] = i; b = np.arange(s * B, s * B + B); mult[b] = 0
            pool.place(b, np.arange(B), np.full(B, B)); pool.open(b, 8, protect=b); shared.fill_h[b] = 64; pool.take_shrinks(); todo.append((t + 3, s, i))
    return np.array(out)
def job(a): return runf(*a[:3], seed=a[3])
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    V = [(0, 0), (0.25, 0), (0.5, 0), (0.75, 0), (1, 0), (0.5, 1), (0.75, 1), (1, 1)]
    with ProcessPoolExecutor(8) as ex:
        for bits in (3, 3.5):
            r = list(ex.map(job, [(bits, *v, s) for v in V for s in range(8)]))
            print(f"\n{bits} bits | damage/INT4: mean, 95th pct, worst, worse than INT4 | absolute KL (INT4's) | bits per request min..max")
            for j, v in enumerate(V):
                x = np.concatenate(r[8 * j : 8 * j + 8])
                print(f"  beta {v[0]:.2f}{' w/o first' if v[1] else '          '}: {x[:,0].mean():.2f} {np.percentile(x[:,0], 95):.2f} {x[:,0].max():6.2f} {(x[:,0] > 1).mean():4.0%} | {x[:,2].mean():.2f} ({x[:,3].mean():.2f}) | {x[:,1].min():.2f}..{x[:,1].max():.2f}")
