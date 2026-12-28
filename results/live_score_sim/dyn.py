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
            pool.place(b, np.arange(B), np.full(B, B)); 
            pool.open(b, 8, protect=b); shared.fill_h[b] = 64; pool.take_shrinks()
            if live: todo.append((t + 3, s, i))
        if t > stay * 1.2 and t % 10 == 0:
            for s in range(R):
                c = C[slots[s]].sum(1); acc += (c * nz[pool.tag[:, s * B : s * B + B]]).sum() / (c * nz[4]).sum(), 1
    return acc[0] / acc[1], np.mean(np.array(per) > 1)
for bits in (2.5, 3, 3.5):
    print(bits, "table %.2f (%.0f%% worse)" % (lambda r: (r[0], 100 * r[1]))(np.mean([run(bits, False, 1, order_seed=s) for s in range(3)], 0)),
          *["| x%g: %.2f (%.0f%%)" % (f, *(lambda r: (r[0], 100 * r[1]))(np.mean([run(bits, True, f, order_seed=s) for s in range(3)], 0))) for f in (1, 4, 16, 64, 1000)], flush=True)
