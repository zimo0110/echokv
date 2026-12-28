"""Damage at a fixed memory budget: our block choice against plain INT4 and oldest-first shrinking.

    python -m evaluation.quality_contract.budget --model unsloth/Llama-3.1-8B-Instruct --prefill 8192 32768 --out results/llama8
    python -m evaluation.quality_contract.budget --out results/llama8        # report only
    python -m evaluation.quality_contract.budget --model Qwen/Qwen3-8B --out results/qwen3 --table   # new model for the plugin

Calibrates once, at --calibrate-at tokens, and uses that calibration at every test length.
Writes OUT_budget_calibration.npz (reused if present) and OUT_budget_long.json (appended to, so it resumes).
--table only calibrates, checks the calibration on each text with that text left out, and writes the
plugin's score table echokv_vllm/score_tables/MODEL.npz (or the given path), which ECHOKV_SCORES=auto finds.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .contract import blend, distance_map, fit_blend, fit_budget, g, map_at

TASKS = ("needle", "lookup")
SAFE_BITS = (3.5, 3.75, 4.0)  # budgets a calibration may recommend: 8 texts are too few to vouch for less
QUERIES = 8  # last queries of a prompt that measure its blocks, as in the plugin (live.PROMPT_ROWS)
TRUST = 0.75  # in the live score; the rest leans on the table. Blocks that nothing has read yet may be read later
TABLES = Path(__file__).resolve().parents[2] / "echokv_vllm" / "score_tables"


def fit(C, E):
    """(gain, distance map, blend weights) from true and measured block scores [text, layer, K/V, block]."""
    gain = np.exp(np.log(C.sum(3) / E.sum(3)).mean(0))
    held_out = np.stack([map_at(distance_map(np.delete(C, i, 0)), C.shape[-1]) for i in range(len(C))])
    w = fit_blend(C, gain[..., None] * E, held_out)
    return gain, distance_map(C), TRUST * w + (1 - TRUST) * np.array([0.0, 1.0, 0.0])


def held_out_damage(C, E, budgets):
    """Predicted damage relative to INT4, [budget, text]: each text is scored by a calibration that never saw
    it, and all of them share one cache, each at the level of the table as in the plugin (ChunkPool.relative)."""
    scores = []
    for i in range(len(C)):
        gain, dmap, w = fit(np.delete(C, i, 0), np.delete(E, i, 0))
        static = map_at(dmap, C.shape[-1])
        live = blend(w, static, gain[..., None] * E[i]).sum(1)
        scores.append(live * np.exp(np.median(np.log(static.sum(1)) - np.log(live))))
    c = C.sum(2)
    return np.stack([(c * g(fit_budget(np.stack(scores), b))).sum((1, 2)) for b in budgets]) / (c * g(4)).sum((1, 2))


def write_table(calibration, path, block):
    """The plugin's score table. ``safe_bits``: the lowest budget of SAFE_BITS from which on no held-out text
    did worse than INT4; 0 if there is none (use plain INT4), absent if the calibration cannot tell."""
    z = np.load(calibration)
    out = dict(scores=z["dmap"].sum(1), block_size=block, static=z["dmap"], gain=z["gain"], w=z["w"])
    if "E" in z.files:
        budgets = (3.0, *SAFE_BITS)
        damage = held_out_damage(z["C"], z["E"], budgets)
        for b, d in zip(budgets, damage):
            print(f"  {b:.2f} bits: predicted damage / INT4's on held-out texts: typical {np.exp(np.log(d).mean()):.2f}, worst {d.max():.2f}")
        good = (damage[1:] < 1).all(1)
        out["safe_bits"] = next((b for i, b in enumerate(SAFE_BITS) if good[i:].all()), 0.0)
        print(f"  use ECHOKV_MEM_BITS={out['safe_bits']:g}" if out["safe_bits"] else "  not better than INT4 on this model: use ECHOKV_MEM_BITS=4 without scores")
    np.savez(path, **out)
    print("wrote", path)


def calibrate(M, model, tok, a, path):
    if path.exists():
        z = np.load(path)
        return z["gain"], z["dmap"], z["w"]
    C, E = [], []
    for w in M.WORKLOADS:
        for x in M.passages(tok, w, a.calibration, a.calibrate_at + a.decode, seed=11, calibration=True, disjoint=True):
            r = M.Request(model, x[None], a.calibrate_at, a.block, keep_tiers=False)
            C.append(r.fisher())
            E.append(r.local)
            del r
            M.free()
            print("calibrated", w, "predicted INT4 damage %.4f" % (C[-1].sum() / 225), flush=True)
    C, E = np.stack(C), np.stack(E)
    gain, dmap, w = fit(C, E)
    np.savez(path, gain=gain, dmap=dmap, w=w, C=C, E=E)
    return gain, dmap, w


def oldest_first(tiers, keep_first):
    """The same number of blocks at each tier, but the oldest blocks get the lowest one."""
    L, B = tiers.shape
    out, rest = np.empty((L, B), int), np.sort(tiers.ravel())
    start = 0
    if keep_first:  # the first block of every layer gets the best tiers in the mix
        out[:, 0], rest, start = rest[len(rest) - L :], rest[: len(rest) - L], 1
    out[:, start:] = rest.reshape(B - start, L).T
    return out


def policies(scores, budgets, L, B, rng):
    out = {f"INT{b}": np.full((L, B), b) for b in (8, 4, 2)}
    for b in budgets:
        for name, s in scores.items():
            out[f"{name} @{b:g}"] = fit_budget(s, b)
        ours = out[f"shared @{b:g}"]
        out[f"per layer @{b:g}"] = np.stack([fit_budget(row, b) for row in scores["shared"]])
        out[f"static only, per layer @{b:g}"] = np.stack([fit_budget(row, b) for row in scores["static only"]])
        out[f"oldest first @{b:g}"] = oldest_first(ours, False)
        out[f"oldest first, first block kept @{b:g}"] = oldest_first(ours, True)
        out[f"random @{b:g}"] = rng.permutation(ours.ravel()).reshape(L, B)
    return out


def measure(a):
    from . import model as M

    M.QUERIES = QUERIES
    model, tok = M.load(a.model)
    calibration = Path(f"{a.out}_budget_calibration.npz")
    gain, dmap, w = calibrate(M, model, tok, a, calibration)
    if a.table is not None:
        return write_table(calibration, a.table or TABLES / f"{a.model.rstrip('/').split('/')[-1].lower()}.npz", a.block)
    path = Path(f"{a.out}_budget_long.json")
    rows = json.loads(path.read_text()) if path.exists() else []
    done = {(r["prefill"], r["w"], r["i"]) for r in rows}
    for P in a.prefill:
        tests = [(t, i, getattr(M, t)(tok, 200 + i, P)) for i in range(a.tasks) for t in TASKS]
        tests = [(t, i, x[:, :-1] if t == "needle" else x) for t, i, x in tests]  # score the digits, not the full stop
        if a.generic:
            tests += [(t, i, x[None]) for t in M.WORKLOADS for i, x in enumerate(M.passages(tok, t, a.generic, P + a.decode, seed=43, disjoint=True, partial=True))]
        B, L = P // a.block, model.config.num_hidden_layers
        static = map_at(dmap, B)
        for kind, i, ids in tests:
            if (P, kind, i) in done:
                continue
            t0 = time.time()
            r = M.Request(model, ids, P, a.block, keep_tiers=False)
            online = gain[..., None] * r.local
            true = r.fisher()
            M.free()
            scores = {"shared": blend(w, static, online).sum(1), "static only": static.sum(1), "online only": online.sum(1), "oracle": true.sum(1)}
            row = {"prefill": P, "w": kind, "i": i, "exact_fp": r.exact(r.reference), "tokens": ids.shape[1] - P}
            c = scores["oracle"]
            row["spread"], row["first block share"] = float(c.max() / c.min()), float(c[:, 0].sum() / c.sum())
            row["r2"] = {n: float(np.corrcoef(np.log(s + 1e-14).ravel(), np.log(c + 1e-14).ravel())[0, 1] ** 2) for n, s in scores.items()}
            row["runs"] = {}
            for n, t in policies(scores, a.budgets, L, B, np.random.default_rng(i)).items():
                kl, ok = r.damage(t, exact=True)
                row["runs"][n] = {"bits": float(t.mean()), "kl": kl, "exact": ok, "mix": [float((t == b).mean()) for b in (8, 4, 2)],
                                  "neighbours": float((t[:, 1:] == t[:, :-1]).mean()), "max layer bits": float(t.mean(1).max())}
            row["seconds"], row["peak GB"] = time.time() - t0, M.peak_gb()
            rows.append(row)
            path.write_text(json.dumps(rows))
            print(P, kind, i, "%.0f s | KL INT4 %.5f, shared %.5f" % (time.time() - t0, row["runs"]["INT4"]["kl"], row["runs"][f"shared @{a.budgets[0]:g}"]["kl"]), flush=True)
            del r
            M.free()


def report(path):
    rows = json.loads(Path(path).read_text())
    rng = np.random.default_rng(0)
    for P in sorted({r["prefill"] for r in rows}):
        for kind, members in (("needle", ("needle",)), ("lookup", ("lookup",)), ("ordinary text", None)):
            s = [r for r in rows if r["prefill"] == P and (r["w"] in members if members else r["w"] not in TASKS)]
            if not s:
                continue
            med = lambda f: np.median([f(r) for r in s])  # noqa: E731, B023
            print(f"\n{P} tokens, {kind}, {len(s)} requests | block spread {med(lambda r: r['spread']):.1e}, first block {med(lambda r: r['first block share']):.0%} of sensitivity, "
                  f"R2 with truth: " + ", ".join(f"{n} {med(lambda r, n=n: r['r2'][n]):.2f}" for n in s[0]["r2"] if n != "oracle"))
            print(f"  {'':42s} bits  mean KL   INT4/this [90% interval]  worse  exact  same tier next door  INT8/INT4/INT2")
            base = np.array([r["runs"]["INT4"]["kl"] for r in s])
            pick = rng.integers(0, len(s), (2000, len(s)))
            for n in s[0]["runs"]:
                x = [r["runs"][n] for r in s]
                kl = np.array([v["kl"] for v in x])
                ratio = base[pick].mean(1) / kl[pick].mean(1)
                exact = f"{np.mean([v['exact'] for v in x]):.2f}" if members else "  - "
                print(f"  {n:42s} {np.mean([v['bits'] for v in x]):.2f}  {kl.mean():.5f}  {base.mean() / kl.mean():6.2f} [{np.percentile(ratio, 5):.2f}, {np.percentile(ratio, 95):.2f}]"
                      f"  {(kl > base).sum():2d}/{len(s)}  {exact}   {np.mean([v['neighbours'] for v in x]):.2f}   " + "/".join(f"{m:.2f}" for m in np.mean([v["mix"] for v in x], 0)))
            if members:
                print(f"  full precision exact: {np.mean([r['exact_fp'] for r in s]):.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--out", required=True)
    p.add_argument("--prefill", type=int, nargs="+", default=[8192, 32768])
    p.add_argument("--calibrate-at", type=int, default=8192)
    p.add_argument("--calibration", type=int, default=2, help="calibration requests per workload")
    p.add_argument("--decode", type=int, default=256, help="continuation length for ordinary text")
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--budgets", type=float, nargs="+", default=[4, 3.5, 6])
    p.add_argument("--tasks", type=int, default=12, help="requests each of needle and lookup, per length")
    p.add_argument("--generic", type=int, default=3, help="ordinary-text requests per workload, per length")
    p.add_argument("--table", nargs="?", const="", help="only calibrate, and write the plugin's score table (here)")
    a = p.parse_args()
    if a.table is not None and not a.model:
        if not a.table:
            p.error("--table needs --model, or a path to write an existing calibration to")
        write_table(f"{a.out}_budget_calibration.npz", a.table, a.block)
    if a.model:
        measure(a)
    if a.table is None:
        report(f"{a.out}_budget_long.json")
