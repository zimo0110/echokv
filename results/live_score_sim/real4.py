"""Real output KL (not predicted) of ways to combine table and live score. MODEL OUT [prefill]"""
import sys, time, json, numpy as np, torch
sys.path.insert(0, ".")
from evaluation.quality_contract import model as M
from evaluation.quality_contract.contract import *
from evaluation.quality_contract.budget import fit
name, out, P = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4096
NT, NK, NC = [int(x) for x in (sys.argv[4].split(",") if len(sys.argv) > 4 else (5, 6, 2))]
model, tok = M.load(name); QS = (128, 8); B = P // 64
class R(M.Request):
    def _score(self, layer, module, q, k, v):
        for n in QS:
            M.QUERIES = n; super()._score(layer, module, q, k, v); self.E[n][layer] = self.local[layer]
        return k, v
def req(ids, keep):
    R.E = {n: np.zeros((model.config.num_hidden_layers, 2, B)) for n in QS}
    r = R(model, ids, P, 64, keep_tiers=keep); return r, {n: e.copy() for n, e in R.E.items()}
C, E = [], {n: [] for n in QS}; t0 = time.time()
for w in M.WORKLOADS:
    for x in M.passages(tok, w, NC, P + 256, seed=11, calibration=True, disjoint=True):
        r, e = req(x[None], False); C.append(r.fisher()); [E[n].append(e[n]) for n in QS]; del r; M.free()
C = np.stack(C); E = {n: np.stack(e) for n, e in E.items()}; F = {n: fit(C, E[n]) for n in QS}
print(name, "weights const, table, live: 128 queries", F[128][2].round(2), "| 8 queries", F[8][2].round(2), "%.0fs" % (time.time() - t0), flush=True)
np.savez(out + "_cal.npz", C=C, E128=E[128], E8=E[8])
import evaluation.quality_contract.budget as bud
NEW = bud.fit(C, E[8]); T_ = bud.TRUST; bud.TRUST = 1.0; F = {n: bud.fit(C, E[n]) for n in QS}; bud.TRUST = T_; print("new weights", NEW[2].round(2))
def level(s, t): return s * np.exp(np.median(np.log(t) - np.log(s)))
def tiers(s, budget, p):
    """fit_budget with INT2 p times noisier than nominal."""
    from evaluation.quality_contract.contract import g
    n2, n4, n8 = p * g(2), g(4), g(8); lo, hi = -60.0, 10.0
    def at(x):
        t = np.full(s.shape, 8); t[s * (n4 - n8) / 4 < x] = 4; t[s * (n2 - n4) / 2 < x] = 2; return t
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (lo, mid) if at(np.exp(mid)).mean() <= budget else (mid, hi)
    return at(np.exp(hi))
def variants(e, true):
    g8, dm, w8 = F[8]; g128, _, w128 = F[128]; t = map_at(dm, B); T = t.sum(1); V = {"table": T, "oracle": true.sum(1)}
    b = lambda w, g: level(blend(w, t, g[..., None] * e[8]).sum(1), T)
    V["previous"] = b(w128, g128); V["w8"] = N = b(w8, g8)
    V["new (leans on table)"] = W = b(NEW[2], NEW[0]); O = V["previous"]
    for f in (1, 2, 4): V[f"previous, at least table/{f}"] = np.maximum(O, T / f)
    V["w8, at least table/2"] = np.maximum(N, T / 2)
    V["max of previous and new"] = np.maximum(O, W)
    return V
tests = [(w, x[None]) for w in M.WORKLOADS for x in M.passages(tok, w, NT, P + 128, seed=91, disjoint=True, partial=True)] + [(k, getattr(M, k)(tok, 400 + i, P)) for i in range(NK) for k in ("needle", "lookup")]
rows = []
for kind, ids in tests:
    if kind == "needle": ids = ids[:, :-1]
    r, e = req(ids, False); true = r.fisher(); r.tiers = None
    with torch.no_grad(): r.tiers = [r._quantized(l) for l in range(r.layers)]
    row = {"w": kind, "INT4": r.damage(np.full((r.layers, B), 4))}
    for nm, s in variants(e, true).items():
        for b, p in ((3.5, 1),): row[f"{nm} | INT2 x{p} @{b:g}"] = r.damage(tiers(s, b, p))
    rows.append(row); del r; M.free(); json.dump(rows, open(out + ".json", "w"))
print("%.0fs" % (time.time() - t0)); import subprocess; print(subprocess.run([sys.executable, __file__.replace("real.py", "real_report.py"), out + ".json"], capture_output=True, text=True).stdout)
