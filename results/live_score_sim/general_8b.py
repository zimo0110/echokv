"""The two 8B models: held-out damage with their own calibration, live only, borrowed, and none."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0]); sys.path.insert(0, ".")
import general as G
from general import *
R = "evaluation/quality_contract/results/"
D = {m: np.load(R + f + "_budget_calibration.npz") for m, f in (("Llama-3.1-8B", "llama8_table"), ("Qwen3-8B", "qwen3_8b_table"))}
D = {m: (z["C"], z["E"]) for m, z in D.items()}
print("held-out texts, one shared cache, damage relative to INT4 at 3 | 3.25 | 3.5 bits: typical, 95th pct, worst, share worse, total KL")
for m, (C, E) in D.items():
    n = len(C); print(m, C.shape); o = [x for x in D if x != m][0]; Co, Eo = D[o]
    L, Lo = C.shape[1], Co.shape[1]
    def lev(s, c):  # as ChunkPool.relative
        t = map_at(distance_map(c), s.shape[-1]).sum(1); return s * np.exp(np.median(np.log(t) - np.log(s[0])))
    def ev(name, f): s = np.concatenate([lev(f(np.delete(C, i, 0), np.delete(E, i, 0), E[i : i + 1]), np.delete(C, i, 0)) for i in range(n)]); show(name, {b: [dmg(C, s, b)] for b in (3, 3.25, 3.5)})
    show("perfect knowledge", {b: [dmg(C, C.sum(2), b)] for b in (3, 3.25, 3.5)})
    for mode, nm in (("t", "own table only"), ("l", "own calibration, live only"), ("tl", "own table + live (today)"), ("tlm", "+ other layers")):
        ev(nm, lambda c, e, x: score(calib(c, e, mode), x, mode))
    go, dm, wo = calib(Co, Eo, "l"); gi = np.exp(np.stack([np.interp(np.linspace(0, 1, L), np.linspace(0, 1, Lo), np.log(go[:, s])) for s in (0, 1)], 1))
    ev("live, calibration borrowed from the other", lambda c, e, x: score((gi, distance_map(c), wo), x, "l"))
    ev("live, no calibration", lambda c, e, x: score((np.ones_like(gi), distance_map(c), wo), x, "l"))
    for k in (1, 2, 4): ev(f"own table + live, {k} texts", lambda c, e, x: score(calib(c[::7 // k][:k], e[::7 // k][:k], "tl"), x, "tl"))
