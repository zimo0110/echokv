"""Real ChunkPool, real per-request C and E (1B model): requests come and go in a full cache."""
import sys, numpy as np
sys.path.insert(0, ".")
import echokv_vllm.pool as P
from echokv_vllm.scores import _by_class, noise
from echokv_vllm.write_plan import SharedState
from evaluation.quality_contract.contract import fit_blend, distance_map, map_at, fit_budget
z = np.load(sys.argv[1]); C, E, kinds = z["C"], z["E"][:, list(z["names"]).index("last8")], z["kinds"]
n, L, _, B = C.shape
plain = np.flatnonzero(np.isin(kinds, ["wiki", "math"]))
gain = np.exp(np.log(C[plain].sum(3) / E[plain].sum(3)).mean(0))
held = np.stack([map_at(distance_map(C[[a for a in plain if a != k]]), B) for k in plain])
w = fit_blend(C[plain], gain[..., None] * E[plain], held)
dm = distance_map(C[plain]); scores = _by_class(dm.sum(1), 64, 64)
factor = np.exp(w[0]) * np.stack([_by_class(dm[:, s], 64, 64) for s in (0, 1)], 1) ** w[1] * gain[:, :, None] ** w[2]
nz = np.zeros(9); nz[[2, 4, 8]] = noise([2, 4, 8])
def run(bits, live, fresh, R=12, steps=1500, stay=600, order_seed=0, ideal=False):
    P.FRESH = fresh
    N = R * B
    shared = SharedState(N, 64, 32, 64, kref_window=32, device="cpu")
    pool = P.ChunkPool(shared, L, int((bits / 2 - 1) * L * N), scores, True, reuse=False, live=(factor, float(w[2])) if live else None)
    rng = np.random.default_rng(order_seed); slots = [None] * R; todo = []; acc = np.zeros(2); bad = []; per = []
    for t in range(steps):
        shared.planner.step += 1
        if t % 16 == 0:
            on = [s for s in range(R) if slots[s] is not None]
            if on: pool.refresh(*(np.concatenate(x) for x in zip(*[(np.arange(s * B, s * B + B), np.arange(B), np.full(B, B)) for s in on]))); pool.quote()
        for at, s, i in [x for x in todo if x[0] <= t]:
            pool.measured(np.arange(s * B, s * B + B), E[i].astype(np.float32), np.full(B, 8), at - 2)
        todo = [x for x in todo if x[0] > t]
        if t % (stay // R) == 0:
            s, i = (t // (stay // R)) % R, rng.integers(n)
            if slots[s] is not None:
                x = slots[s]; tg = pool.tag[:, s * B : s * B + B]; c = C[x].sum(1)
                if t > stay * 1.2: per.append((c * nz[tg]).sum() / (c * nz[4]).sum())
            slots[s] = i; b = np.arange(s * B, s * B + B)
            pool.place(b, np.arange(B), np.full(B, B))
            if ideal: shared.planner.step += 1; pool.measured(b, E[i].astype(np.float32), np.full(B, 8), shared.planner.step)
            pool.open(b, 8, protect=b); shared.fill_h[b] = 64; pool.take_shrinks()
            if live: todo.append((t + 3, s, i))
        if t > stay * 1.2 and t % 10 == 0:
            for s in range(R):
                c = C[slots[s]].sum(1); acc += (c * nz[pool.tag[:, s * B : s * B + B]]).sum() / (c * nz[4]).sum(), 1
    return acc[0] / acc[1], np.mean(np.array(per) > 1)

from concurrent.futures import ProcessPoolExecutor
def job(a): return run(a[0], a[1], a[2], R=a[4], order_seed=a[3], ideal=a[5], steps=3000)
if __name__ == "__main__":
    seeds = range(10)
    with ProcessPoolExecutor(8) as ex:
        for R in (6, 24):
          for bits in (2.5, 3, 3.5):
            V = [("table", False, 1, False)] + [(f"x{f:g}", True, f, False) for f in (0.5, 1, 2, 4, 8)] + [("known at once", True, 1, True)]
            r = list(ex.map(job, [(bits, l, f, s, R, k) for _, l, f, k in V for s in seeds]))
            r = np.array(r).reshape(len(V), len(seeds), 2)
            print(R, "requests,", bits, "bits:", "  ".join(f"{v[0]} {m[0]:.2f}±{e:.2f} ({m[1]:.0%})" for v, m, e in zip(V, r.mean(1), r[:, :, 0].std(1) / 3)), flush=True)
