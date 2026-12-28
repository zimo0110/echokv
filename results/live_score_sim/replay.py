"""Replay of the H100 quality test (22 requests at a time, queue of jobs and random-token fillers) in the real ChunkPool,
with the 8B models' own C (truth) and E (what live measures)."""
import sys, numpy as np
sys.path.insert(0, ".")
import echokv_vllm.pool as P
from echokv_vllm.scores import load_scores, load_live, block_class, noise
from echokv_vllm.write_plan import SharedState
from evaluation.quality_contract.budget import fit
from evaluation.quality_contract.contract import blend, map_at
B = 128; nz = np.zeros(9); nz[[2, 4, 8]] = noise([2, 4, 8]); cl = block_class(np.arange(B) == 0, B - np.arange(B))
MODELS = {"Llama-8B": ("llama-3.1-8b-instruct", "llama8_table", 3050), "Qwen3-8B": ("qwen3-8b", "qwen3_8b_table", 2983)}
def data(m):
    t, f, N = MODELS[m]; z = np.load(f"evaluation/quality_contract/results/{f}_budget_calibration.npz"); return t, z["C"], z["E"].astype(np.float32), N
def replay(m, bits, live, level=1.0, fair=0.0, fresh=2.0, LEVEL=1.0, noisy=6.0, seed=0, limit=None):
    t, C, E, N = data(m); L = C.shape[1]; n = len(C); rng = np.random.default_rng(seed); pass
    if m == "Qwen3-8B" and bits == 3: N = 3354
    if m == "Llama-8B" and bits == 3: N = 3430
    fac, w2 = load_live(t, L, 64); tab = load_scores(t, L, 64)
    if live and level == "smear":
        s = np.stack([(fac[:, :, cl] * e**w2).sum(1) for e in E]); level = float((C.sum(2) / s).mean())
    fac = fac * (level if live else 1)
    shared = SharedState(N, 64, 32, 64, kref_window=32, device="cpu")
    pool = P.ChunkPool(shared, L, int((bits / 2 - 1) * L * N), tab, True, reuse=False, live=(fac, w2) if live else None)
    G = np.zeros(N); base = pool._rescore
    if False:
        def rescore(b):
            base(b)
            if b.size: pool.level[:, b] = np.clip(pool.level[:, b] + (G[b] * (pool.weight[b] > 0)).astype(int), 0, P.LEVELS - 1)
        pool._rescore = rescore
    glog = lambda s: np.log2(s).mean()
    jobs = [(0, int(rng.integers(n)), int(rng.integers(64, 512))) for _ in range(32)] + [(1, i % n, 128) for i in range(32)]
    rest = [(0, int(rng.integers(n)), int(rng.integers(64, 512))) for _ in range(32)]
    tail = jobs[32:] + rest; rng.shuffle(tail); queue = jobs[:32] + [tuple(int(v) for v in x) for x in tail]
    freeb = list(range(N)); run = []; out = []; t = 0
    while queue or run:
        t += 1; shared.planner.step += 1
        for r in [r for r in run if r["at"] == t]:
            e = E[r["i"]] * (1 if r["job"] else noisy)
            if live and fair: e = pool.relative(np.array(r["b"][:B]), e, np.zeros(B, int))
            if live: pool.measured(np.array(r["b"][:B]), e, np.full(B, 8), t - 2)
        if t % 16 == 0 and run:
            k = [(np.array(r["b"]), np.arange(len(r["b"])), np.full(len(r["b"]), len(r["b"]))) for r in run]; pool.refresh(*(np.concatenate(x) for x in zip(*k))); pool.quote()
        for r in list(run):
            r["left"] -= 1
            if (r["n"] - r["left"]) % 64 == 1:
                b = freeb.pop(0); r["b"].append(b); pool.place(np.array([b]), np.array([len(r["b"]) - 1]), np.array([len(r["b"])])); pool.open(np.array([b]), 8); shared.fill_h[b] = 0; pool.take_shrinks(); r["last"] = b
            shared.fill_h[r["b"][-1]] = 64 if (r["n"] - r["left"]) % 64 == 0 else 1
            tg = pool.tag[:, r["b"][:B]]; c = C[r["i"]].sum(1); r["d"] += (c * nz[tg]).sum(); r["bits"] += tg.mean()
            if r["left"] == 0:
                out.append((r["job"], r["d"] / r["n"] / (c * nz[4]).sum(), r["bits"] / r["n"], r["i"], r["d"] / r["n"], (c * nz[4]).sum())); freeb += r["b"]; run.remove(r)
        for _ in range(2):
            if queue and len(freeb) > B + 4 * len(run) + 8 and len(run) < 256:
                job, i, k = queue.pop(0); b = np.array(freeb[:B]); del freeb[:B]
                pool.place(b, np.arange(B), np.full(B, B)); pool.open(b, 8, protect=b); shared.fill_h[b] = 64; pool.take_shrinks()
                run.append(dict(job=job, i=i, n=k, left=k, b=list(b), at=t + 3, d=0.0, bits=0.0))
    return np.array(out), int(pool.squeezed.sum()), len(run)
REF = {}
for m in MODELS:  # typical level of the calibrated live score after the unit fix
    t, C, E, N = data(m); fac, w2 = load_live(t, C.shape[1], 64); s = np.stack([(fac[:, :, cl] * e**w2).sum(1) for e in E]); SM = float((C.sum(2) / s).mean()); REF[m] = np.log2(s * SM).mean()
    if __name__ == "__main__": print(m, "smear %.1f" % SM, "median true/live %.1f" % np.median(C.sum(2) / s))
def job(a): return replay(*a[0], **a[1])
def line(name, r):
    x = np.concatenate([q[0] for q in r]); j = x[x[:, 0] == 1]; f = x[x[:, 0] == 0]
    print(f"  {name:36s} passages: {j[:,1].mean():5.2f} {np.percentile(j[:,1],95):6.2f} {j[:,1].max():6.2f} worse {(j[:,1]>1).mean():4.0%} total {j[:,4].sum()/j[:,5].sum():5.2f} | bits {j[:,2].mean():.2f} ({j[:,2].min():.2f}..) fillers {f[:,2].mean():.2f}, {f[:,1].mean():.2f} | squeezes {np.mean([q[1] for q in r])/1e3:.0f}K")
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    V = {"table": dict(live=False), "live, as it was (without fresh x2)": dict(live=True), "live, per request (plugin code)": dict(live=True, fair=1.0)}
    todo = [((m, b), dict(v, noisy=z, seed=s)) for m in MODELS for b in (3.5, 3) for z in (1.0, 6.0, 50.0) for v in V.values() for s in range(6)]
    with ProcessPoolExecutor(8) as ex: res = iter(list(ex.map(job, todo)))
    for m in MODELS:
        for b in (3.5, 3):
            for z in (1.0, 6.0, 50.0):
                print(m, b, "bits, fillers", "like real text" if z == 1 else "measure %gx higher" % z)
                for k in V: line(k, [next(res) for _ in range(6)])
