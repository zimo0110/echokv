"""A second question about a document that is still cached: what is left of the document, and what does the answer cost?

Each document is served once with its first question (stream.py's request N), stays cached while other requests need the memory,
and is then asked for another fact (qN). MODEL DIR TABLE BLOCKS BITS
Columns: the tiers when the first question was answered; those the second question finds 8 other requests later, 8 running at a time;
and with spare copies on the host (ECHOKV_HOST_GIB), half way through its answer."""
import sys, glob, numpy as np, stream as S
import echokv_vllm.pool as P
from echokv_vllm.scores import load_scores, load_live
from echokv_vllm.spare import SpareCopies
from echokv_vllm.tiered_cache import TieredLayout
from echokv_vllm.write_plan import SharedState
B, NONE = 128, np.zeros(0, dtype=np.int64)

def serve(table, bits, N, E, job, fillers, wait, most=99, seed=0, host=0, heads=(8, 128)):
    """Tiers [L, 128] of ``job``'s blocks when it is done and ``wait`` finished fillers later, in a cache full of fillers,
    ``most`` requests running at a time. With ``host`` GiB for spare copies also when the second question is read, and half way
    through its answer."""
    L = len(E[job]); rng = np.random.default_rng(seed); shared = SharedState(N, 64, 32, 64, kref_window=32, device="cpu")
    pool = P.ChunkPool(shared, L, int((bits / 2 - 1) * L * N), load_scores(table, L, 64), True, reuse=True, live=load_live(table, L, 64))
    if host: pool.spare = SpareCopies(TieredLayout(*heads, 64, bits), L, N, int(host * 2**30))
    def moved():
        ops = pool.take_shrinks()
        if host and len(ops): pool.spare.plan_saves(*ops[:, :3].T)
        return pool.take_grown()
    free, run, t, ended, out, mine, back = list(range(N)), [], 0, 0, [], None, None
    while len(out) < (4 if host else 2):
        t += 1; shared.planner.step += 1
        for r in run:
            if r["at"] == t:
                b = np.array(r["b"][:B]); pool.measured(b, pool.relative(b, E[r["i"]], np.zeros(B, int)), np.full(B, 8), t - 2)
        if t % 16 == 0:
            k = [(np.array(r["b"]), np.arange(len(r["b"])), np.full(len(r["b"]), len(r["b"]))) for r in run]
            pool.refresh(*(np.concatenate(x) for x in zip(*k))); pool.quote()
            if host: pool.grow(NONE, most=64 * 2**20 // pool.spare.layout.chunk_bytes); moved()
        for r in list(run):
            r["left"] -= 1; done = r["n"] - r["left"]
            if done % 64 == 1:
                b = free.pop(0); r["b"].append(b); c = len(r["b"]); pool.place(np.array([b]), np.array([c - 1]), np.array([c])); pool.open(np.array([b]), 8); shared.fill_h[b] = 0; moved()
            shared.fill_h[r["b"][-1]] = 64 if done % 64 == 0 else 1
            if r["left"] == 0:
                run.remove(r); free += r["b"][::-1]; ended += 1  # reused in this order, a request's last block first, as in vLLM
                if r["i"] == job: mine, since = np.array(r["b"][:B]), ended; out.append(pool.tag[:, mine].copy())
        if back is not None:
            if t == back + 14: out.append(pool.tag[:, mine].copy())
            if t < back + 28: continue
            break
        if mine is not None and ended >= since + wait:
            out.append(pool.tag[:, mine].copy())
            if not host: break
            for b in mine: free.remove(b)  # vLLM hands the cached blocks to the new request, and it reads them in this step
            back = t; run.append(dict(i="q" + job, n=28, left=28, b=list(mine), at=t + 3)); pool.hold(mine, 4)
            k = [(np.array(r["b"]), np.arange(len(r["b"])), np.full(len(r["b"]), len(r["b"]))) for r in run]
            pool.refresh(*(np.concatenate(x) for x in zip(*k))); pool.grow(NONE, among=mine); moved(); out.append(pool.tag[:, mine].copy()); continue
        if len(run) < most and len(free) > B + 4 * len(run) + 8:
            i = job if mine is None and ended >= 40 and not any(r["i"] == job for r in run) else fillers[rng.integers(len(fillers))]
            n = 28 if i == job else int(rng.integers(64, 512))
            b = np.array(free[:B]); del free[:B]
            if mine is not None and len(out) < 2 and np.isin(b, mine).any(): out.append(None); break  # no longer cached
            pool.place(b, np.arange(B), np.full(B, B)); pool.hold(b, 3); pool.open(b, 8, protect=b); shared.fill_h[b] = 64; moved()
            run.append(dict(i=i, n=n, left=n, b=list(b), at=t + 3))
    return out

if __name__ == "__main__":
    name, d, table, N, bits = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])
    E = {f.split("/")[-1][:-4]: np.load(f)["E"][:, :, :8].mean(2) for f in glob.glob(d + "/*.npz")}
    fil = [r for r in E if r[0] == "f"]; jobs = sorted((r[1:] for r in E if r[0] == "q"), key=int)
    V = ["INT4", "when finished", "second", "with copies"]
    print(f"{'KL x 1000':8s}", *(f"{v:>18s}" for v in V)); tot, share = [], []
    for r in jobs:
        L = len(E[r]); var = {"INT4": np.full((L, B), 4)}
        var["when finished"], var["second"] = serve(table, bits, N, E, r, fil, 8, 8, int(r))
        var["with copies"] = serve(table, bits, N, E, r, fil, 8, 8, int(r), host=12)[3]
        share.append([(var[v] == 2).mean() if v in var else np.nan for v in V]); res = S.score(name, d, "q" + r, var)
        tot.append([res[v][0].mean() * 1e3 if v in res else np.nan for v in V])
        print(f"{'lookup' if int(r) % 2 else 'needle'} {r:>3s}", *(f"{res[v][0].mean()*1e3:11.3f} {'right' if res[v][1] else 'WRONG':>6s}" if v in res else " " * 11 + "evicted" for v in V), flush=True)
    print("mean     ", *(f"{x:11.3f}       " for x in np.nanmean(tot, 0)), "\nat INT2  ", *(f"{x:11.0%}       " for x in np.nanmean(share, 0)))
