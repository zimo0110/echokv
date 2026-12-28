"""Text, more passages, 3 cache states each. MODEL DIR TABLE BLOCKS"""
import sys, glob, os, numpy as np, pool_sim as Q, stream as S
name, d, table, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
z = {f.split("/")[-1][:-4]: np.load(f) for f in glob.glob(d + "/*.npz")}
E = {r: x["E"][:, :, :8].mean(2) for r, x in z.items()}; jobs = sorted(r for r in E if r[0] == "w"); fil = [r for r in E if r[0] == "f"]
runs = {}
for b in (3.5, 3.0):
    for nm, kw in (("table", dict(live=False)), ("before", dict(hold=False)), ("hold", dict())):
        out = []
        for seed in range(3): out += Q.run(table, b, {3.5: N, 3.0: int(N * 1.1246)}[b], E, (jobs * 48)[:32], fil, seed=seed, **kw)[0]
        runs[f"{nm}@{b:g}"] = out
names = ["INT4"] + list(runs); tot = {}
for r in jobs:
    if not os.path.exists(f"{d}/{r}.kv"): continue
    L = len(E[r]); var = {"INT4": np.full((L, 128), 4)}
    for v, out in runs.items():
        o = [x for x in out if x[0] == r]; o = o[:: max(1, len(o) // 3)][:3]
        for i, x in enumerate(o): var[f"{v}#{i}"] = x[3]
    k = {n: x[0].mean() * 1e3 for n, x in S.score(name, d, r, var).items()}
    tot[r] = [np.mean([y for n, y in k.items() if n.split("#")[0] == v]) for v in names]; print(r, *(f"{x:7.3f}" for x in tot[r]), flush=True)
A = np.array(list(tot.values())); print("     ", *(f"{n:>10s}" for n in names)); print("mean ", *(f"{x:10.3f}" for x in A.mean(0))); print("worst", *(f"{x:10.3f}" for x in A.max(0)))
g = np.random.default_rng(0).integers(0, len(A), (4000, len(A)))
for a, b in (("INT4", "hold@3.5"), ("before@3.5", "hold@3.5"), ("table@3.5", "hold@3.5"), ("INT4", "hold@3"), ("before@3", "hold@3")):
    x, y = A[:, names.index(a)], A[:, names.index(b)]; q = np.percentile(x[g].mean(1) / y[g].mean(1), [5, 95]); print(f"{a} / {b}: {x.mean()/y.mean():.2f} [{q[0]:.2f}, {q[1]:.2f}]")
