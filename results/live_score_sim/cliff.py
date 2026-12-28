import sys, numpy as np
S = __file__.rsplit("/", 1)[0]
exec(open(S + "/fair.py").read().split("def job(a)")[0].replace('__file__', repr(S + "/fair.py")))
from evaluation.quality_contract.contract import fit_budget, assign_tiers, g
cl = P.block_class(np.arange(B) == 0, B - np.arange(B))
SC = np.stack([(factor[:, :, cl] * E[i] ** w[2]).sum(1) for i in range(n)]); T = C.sum(2); ref = (T * g(4)).sum((1, 2))
dmg = lambda t: (T * g(t)).sum((1, 2)) / ref
print("every request with its own budget: mean, 95%, worst, worse than INT4 | request 21")
for b in (2.6, 2.75, 2.85, 2.95, 3, 3.1, 3.25, 3.5):
    d = dmg(np.stack([fit_budget(s, b) for s in SC])); print(f"  {b}: {d.mean():.2f} {np.percentile(d,95):.2f} {d.max():.2f} {(d>1).mean():.0%} | {d[21] if n>21 else 0:.2f}")
print("one price for all requests, same average:")
for b in (3, 3.5):
    t = fit_budget(SC, b); d = dmg(t); print(f"  {b}: {d.mean():.2f} {np.percentile(d,95):.2f} {d.max():.2f} {(d>1).mean():.0%} | bits {t.mean((1,2)).min():.2f}..{t.mean((1,2)).max():.2f}")
print("only INT8/INT4, INT2 allowed for at most the share the budget needs beyond; blocks with top x% live energy kept >= INT4:")
for b in (3, 3.5):
    for keep in (0, .02, .05, .1, .2):
        ts = []
        for i in range(n):
            s = SC[i].copy(); live = (gain[..., None] * E[i]).sum(1); live = live.copy(); live[:, 0] = np.inf
            lo = np.quantile(live, 1 - keep) if keep else np.inf
            top = live >= lo
            floor = np.sort(s.ravel())[int(0.6 * s.size)]
            s = np.where(top, np.maximum(s, floor), s); ts.append(fit_budget(s, b))
        d = dmg(np.stack(ts)); print(f"  {b} keep {keep:.0%}: {d.mean():.2f} {np.percentile(d,95):.2f} {d.max():.2f} {(d>1).mean():.0%}")
t = fit_budget(SC[21], 2.75); x = T[21] * g(t); i = np.argsort(-x.ravel())[:4]
for k in i:
    l, bl = divmod(int(k), B); print(f"  request 21 at 2.75 bits: layer {l} block {bl} is INT{t[l,bl]}, {x[l,bl]/x.sum():.0%} of its damage; true rank {(T[21]>T[21][l,bl]).sum()} of {T[21].size}, our rank {(SC[21]>SC[21][l,bl]).sum()}, table rank {(st_:=scores[:,cl]>scores[:,cl][l,bl]).sum()}, live rank {((gain[...,None]*E[21]).sum(1)>(gain[...,None]*E[21]).sum(1)[l,bl]).sum()}")
