"""Real output KL with the tiers the pool gives each request (mid answer). MODEL DIR TABLE BLOCKS BITS"""
import sys, glob, time, numpy as np, pool_sim as Q, stream as S
name, d, table, N, bits = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), [float(b) for b in sys.argv[5].split(",")]
z = {f.split("/")[-1][:-4]: np.load(f) for f in glob.glob(d + "/*.npz")}
E = {r: x["E"][:, :, :8].mean(2) for r, x in z.items()}; jobs = sorted((r for r in E if r.isdigit()), key=int); fil = [r for r in E if r[0] == "f"]
V = {"INT4": None}
for b in bits:
    n = {3.5: N, 3.0: int(N * 1.1246)}[b]
    for nm, kw in (("table", dict(live=False)), ("live before", dict(hold=False)), ("live + hold", dict())):
        out, pool = Q.run(table, b, n, E, (jobs * 48)[:96], fil, **kw); V[f"{nm} @{b:g}"] = out
        print(nm, b, "average bits %.3f" % (2 + 2 * (pool.size - pool.free) / pool.layers / n))
print(f"{'KL x 1000':8s}", *(f"{v:>18s}" for v in V)); tot = []
for r in jobs:
    L = len(E[r]); var = {}
    for v, out in V.items():
        if out is None: var[v] = np.full((L, 128), 4)
        else: var[v] = [o for o in out if o[0] == r][len([o for o in out if o[0] == r]) // 2][3]
    res = S.score(name, d, r, var); tot.append([res[v][0].mean() * 1e3 for v in V])
    print(f"{'lookup' if int(r) % 2 else 'needle'} {r:>3s}", *(f"{res[v][0].mean()*1e3:11.3f} {'right' if res[v][1] else 'WRONG':>6s}" for v in V), flush=True)
print("mean     ", *(f"{x:11.3f}       " for x in np.mean(tot, 0)))
