"""Does one offline calibration generalise? Real C (truth) and E (live) of two models; one price for all test requests."""
import sys, numpy as np
sys.path.insert(0, ".")
from evaluation.quality_contract.contract import distance_map, map_at, fit_budget, g
S = __file__.rsplit("/", 1)[0]; T = 1e-14; lg = lambda x: np.log(x + T)
def load(fs):
    zs = [np.load(f"{S}/{f}.npz") for f in fs]
    return np.concatenate([z["C"] for z in zs]), np.concatenate([z["E"][:, list(z["names"]).index("last8")] for z in zs]), np.concatenate([z["kinds"] for z in zs])
D = {"Llama-1B": load(["data1b_2", "data1b_3"]), "Qwen-0.5B": load(["dataq"])}
def across(on):  # importance of the same block in the other layers; on: [n, L, 2, B]
    s = on.sum(2); return np.log(s + T).mean(1)[:, None, None], lg(s.mean(1))[:, None, None]
def feats(C, E, gain, stat, mode):
    on = gain[..., None] * E; one = np.ones(E.shape)
    f = [one] + ([lg(stat)] if "t" in mode else []) + ([lg(on)] if "l" in mode else [])
    a, b = across(on)
    if "g" in mode: f.append(a * one)
    if "m" in mode: f.append(b * one)
    return np.stack(f, -1)
def calib(C, E, mode, geo=True):
    r = C.sum(3) / E.sum(3); gain = np.exp(np.log(r).mean(0)) if geo else r.mean(0)
    B = C.shape[-1]; n = len(C)
    stat = np.stack([map_at(distance_map(np.delete(C, i, 0)), B) for i in range(n)]) if n > 1 else np.broadcast_to(map_at(distance_map(C), B), C.shape)
    X = feats(C, E, gain, stat, mode); w = np.linalg.lstsq(X.reshape(-1, X.shape[-1]), lg(C).ravel(), rcond=None)[0]
    return gain, distance_map(C), w
def score(cal, E, mode):
    gain, dm, w = cal; X = feats(None, E, gain, np.broadcast_to(map_at(dm, E.shape[-1]), E.shape), mode)
    return np.exp(X @ w).sum(2)
def dmg(C, s, b):
    t = fit_budget(s, b); c = C.sum(2); return (c * g(t)).sum((1, 2)) / (c * g(4)).sum((1, 2)), (c * g(t)).sum() / (c * g(4)).sum()
def show(name, res):
    out = []
    for b in (3, 3.25, 3.5):
        r = np.concatenate([x[0] for x in res[b]]); k = np.mean([x[1] for x in res[b]])
        out.append(f"{np.exp(np.log(r).mean()):.2f} {np.percentile(r,95):5.2f} {r.max():6.2f} {(r>1).mean():4.0%} {k:5.2f}")
    print(f"  {name:44s}" + " | ".join(out))
def trial(name, C, E, kinds, mode, ncal, mix, tr=None, splits=12, geo=True):
    res = {b: [] for b in (3, 3.25, 3.5)}
    for sd in range(splits):
        rng = np.random.default_rng(sd); pl = rng.permutation(np.flatnonzero(np.isin(kinds, ["wiki", "math"]))); rt = rng.permutation(np.flatnonzero(~np.isin(kinds, ["wiki", "math"])))
        cal = np.r_[pl[: ncal - ncal // 2], rt[: ncal // 2]] if mix else pl[:ncal]
        te = np.setdiff1d(np.arange(len(C)), np.r_[pl[:8], rt[:4]])
        c = calib(C[cal], E[cal], mode, geo); 
        if tr: c = tr(c, C, E)
        s = score(c, E[te], mode)
        for b in res: res[b].append(dmg(C[te], s, b))
    show(name, res)
if __name__ == "__main__":
    print("damage relative to INT4 at 3 | 3.25 | 3.5 bits: typical, 95th pct, worst, share worse than INT4, total KL")
    for m, (C, E, k) in D.items():
        print(m, C.shape)
        res = {b: [dmg(C, C.sum(2), b)] for b in (3, 3.25, 3.5)}; show("perfect knowledge", res)
        for mode, nm in (("t", "table only"), ("l", "live only"), ("tl", "table + live (today)"), ("tlg", "+ other layers (geo mean)"), ("tlm", "+ other layers (mean)"), ("lm", "live + other layers"), ("tlgm", "+ both")):
            trial(nm + ", 8 texts", C, E, k, mode, 8, False)
        for mode in ("tl", "tlm", "tlg"):
            trial(f"{mode}: 4 texts + 4 retrieval", C, E, k, mode, 8, True)
            for nc in (1, 2, 4): trial(f"{mode}: {nc} texts", C, E, k, mode, nc, False)
        # no calibration of its own
        other = [x for x in D if x != m][0]; Co, Eo, ko = D[other]; p = np.flatnonzero(np.isin(ko, ["wiki", "math"]))[:8]
        for mode in ("l", "lm", "lg"):
            go, _, wo = calib(Co[p], Eo[p], mode)
            L, Lo = C.shape[1], Co.shape[1]; gi = np.exp(np.stack([np.interp(np.linspace(0, 1, L), np.linspace(0, 1, Lo), np.log(go[:, s])) for s in (0, 1)], 1))
            trial(f"{mode}: weights of {other}, own gain", C, E, k, mode, 8, False, tr=lambda c, *_: (c[0], c[1], wo), splits=4)
            trial(f"{mode}: all borrowed from {other}", C, E, k, mode, 8, False, tr=lambda c, *_: (gi, c[1], wo), splits=4)
            trial(f"{mode}: no calibration (gain 1)", C, E, k, mode, 8, False, tr=lambda c, *_: (np.ones_like(c[0]), c[1], wo), splits=4)
