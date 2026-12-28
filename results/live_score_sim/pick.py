"""Calibration picks the budget itself: the lowest one where its own held-out texts are safe. Does that hold on new prompts?"""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0]); sys.path.insert(0, ".")
from general import *
BITS = (2.5, 2.75, 3, 3.25, 3.5, 3.75, 4)
def loo(C, E, mode="tl"):
    n = len(C); s = np.stack([score(calib(np.delete(C, i, 0), np.delete(E, i, 0), mode), E[i : i + 1], mode)[0] for i in range(n)])
    return {b: dmg(C, s, b)[0] for b in BITS}
def pick(r, rule):
    ok = {"worst<1": lambda x: x.max() < 1, "worst<.5": lambda x: x.max() < .5, "worst<.33": lambda x: x.max() < .33}[rule]
    for b in BITS:
        if all(ok(r[c]) for c in BITS if c >= b): return b
    return 0
for m, (C, E, k) in D.items():
    for mix in (False, True):
        for rule in ("worst<1", "worst<.5", "worst<.33"):
            got, bad, worst = [], [], []
            for sd in range(20):
                rng = np.random.default_rng(sd); p = np.isin(k, ["wiki", "math"]); pl = rng.permutation(np.flatnonzero(p)); rt = rng.permutation(np.flatnonzero(~p))
                cal = np.r_[pl[:4], rt[:4]] if mix else pl[:8]
                te = np.setdiff1d(np.arange(len(C)), cal); b = pick(loo(C[cal], E[cal]), rule); got.append(b)
                if b: r = dmg(C[te], score(calib(C[cal], E[cal], "tl"), E[te], "tl"), b)[0]; bad.append((r > 1).mean()); worst.append(r.max())
            v, c = np.unique(got, return_counts=True)
            print(f"{m:10s} {'4 texts + 4 retrieval' if mix else '8 texts':22s} {rule:9s} picked {dict(zip(v.tolist(), c.tolist()))} | new prompts worse than INT4: {np.mean(bad):.1%}, worst {np.max(worst):.2f}")
for n in ("llama-3.1-8b-instruct", "qwen3-8b"):
    z = np.load(f"echokv_vllm/score_tables/{n}.npz"); G = z["gain"]
    print(n, "gain K,V: median", np.median(G, 0), "spread over layers (p90/p10)", np.percentile(G, 90, 0) / np.percentile(G, 10, 0), "max/min", G.max(0) / G.min(0))
for m, (C, E, k) in D.items():
    G = calib(C[:8], E[:8], "tl")[0]; print(m, "gain p90/p10", np.percentile(G, 90, 0) / np.percentile(G, 10, 0), "max/min", G.max(0) / G.min(0), "K/V median", np.median(G[:, 0] / G[:, 1]))
