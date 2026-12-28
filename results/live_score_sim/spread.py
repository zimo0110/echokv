"""Does sharing a block's measured energy with its successor (alpha) help? Static choice and live pool."""
import sys, numpy as np
sys.argv = [sys.argv[0], sys.argv[1], *sys.argv[2:]]
src = open(__file__.replace("spread.py", "dyn2.py")).read().split("from concurrent.futures")[0]
exec(src.replace('z = np.load(sys.argv[1]); C, E, kinds = z["C"], z["E"][:, list(z["names"]).index("last8")], z["kinds"]',
 '''zs = [np.load(a) for a in sys.argv[1:3]]
C = np.concatenate([z["C"] for z in zs]); E = np.concatenate([z["E"][:, list(z["names"]).index("last8")] for z in zs]); kinds = np.concatenate([z["kinds"] for z in zs])'''))
RAW = E.copy()
def spread(E, a, back=0.0):
    out = E.copy()
    out[..., 1:] = np.maximum(out[..., 1:], a * E[..., :-1]); 
    if back: out[..., :-1] = np.maximum(out[..., :-1], back * E[..., 1:])
    return out
from evaluation.quality_contract.contract import blend, g
def job(a):
    global E
    alpha, back, bits, seed = a
    E = spread(RAW, alpha, back)
    r = run(bits, True, 2, R=24, order_seed=seed, steps=3000)
    return r
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    st = map_at(dm, B)
    V = [(0, 0), (0.03, 0), (0.1, 0), (0.3, 0), (1, 0), (0.1, 0.1), (0.3, 0.3)]
    with ProcessPoolExecutor(8) as ex:
        for bits in (2.5, 3, 3.5):
            print(f"\n{bits} bits  alpha/back: static mean [plain needle lookup] max, worse than INT4 | live pool")
            dyn = np.array(list(ex.map(job, [(a, b, bits, s) for a, b in V for s in range(8)]))).reshape(len(V), 8, 2)
            for (a, b), d in zip(V, dyn):
                on = gain[..., None] * spread(RAW, a, b)
                v = np.array([(C[i].sum(1) * g(fit_budget(blend(w, st, on[i]).sum(1), bits))).sum() / (C[i].sum(1) * g(4)).sum() for i in range(n)])
                parts = " ".join(f"{v[np.isin(kinds, k)].mean():.2f}" for k in (["wiki", "math"], ["needle"], ["lookup"]))
                print(f"  {a}/{b}: {v.mean():.2f} [{parts}] {v.max():.2f}, {(v > 1).sum()}/{n} | {d[:, 0].mean():.2f}±{d[:, 0].std() / 8**.5:.2f} ({d[:, 1].mean():.0%})")
