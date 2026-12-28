import sys, numpy as np
sys.path.insert(0, ".")
from evaluation.quality_contract.contract import blend, fit_blend, distance_map, map_at, fit_budget, g
z = np.load(sys.argv[1]); C, E, kinds, names = z["C"], z["E"], z["kinds"], list(z["names"])
B = C.shape[-1]; plain = np.isin(kinds, ["wiki", "math"])
def smap(idx): return map_at(distance_map(C[idx]), B)
names = names + ["mix1+16of128", "geo:1/i", "1+8+128", "last1 with w,gain of 128", "last4 with w,gain of 128", "1+8+128 with w,gain of 128"]
g_ = lambda n: E[:, names.index(n)]
E = np.concatenate([E, np.stack([(g_("last1") + g_("16of128")) / 2, (g_("last1") + g_("last2") + g_("last4") + g_("last8") + g_("last16") + g_("last32")) / 6,
    (g_("last1") + g_("last8") + g_("128")) / 3, g_("last1"), g_("last4"), (g_("last1") + g_("last8") + g_("128")) / 3], 1)], 1)
tot = {}
for j, n in enumerate(names):
    cal = 0 if "with w" in n else j
    for i in range(len(C)):
        tr = [k for k in np.flatnonzero(plain) if k != i]
        gain = np.exp(np.log(C[tr].sum(3) / E[tr, cal].sum(3)).mean(0))
        held = np.stack([smap([a for a in tr if a != k]) for k in tr])
        w = fit_blend(C[tr], gain[..., None] * E[tr, cal], held)
        st, on = smap(tr), gain[..., None] * E[i, j]
        true = C[i].sum(0 + 1 - 1 + 0) if False else C[i].sum(1)
        ref = (true * g(4)).sum()
        s = {"table": st.sum(1), f"live {n}": blend(w, st, on).sum(1)}
        s["oracle"] = true
        for nm, x in s.items():
            for b in (2.5, 3, 3.5): tot.setdefault((nm, b), {})[i] = (true * g(fit_budget(x, b))).sum() / ref
for b in (2.5, 3, 3.5):
    print(f"\n@{b} bits: damage / INT4   all  | plain | needle | lookup | worse than INT4")
    for (nm, bb), d in tot.items():
        if bb != b: continue
        v = np.array([d[i] for i in range(len(C))])
        print(f"  {nm:16s} {v.mean():6.2f} | " + " | ".join(f"{v[np.isin(kinds, k)].mean():6.2f}" for k in (["wiki", "math"], ["needle"], ["lookup"])) + f" | {(v > 1).sum()}/{len(v)}")
