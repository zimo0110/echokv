"""python -m evaluation.quality_contract.analyze results/qwen05_contract.json [alpha]

Knobs are interpolated so that every policy can spend the full alpha; without
this, coarse grids make policies look more conservative than they are.
"""

import json
import sys

import numpy as np

from .contract import admissible, conformal_index, int4_anchor

GRID = 600


def curves(rows):
    m = rows.shape[1]
    grid, knots = np.linspace(0, m - 1, GRID), np.arange(m)
    bits = np.array([np.interp(grid, knots, r[:, 0]) for r in rows])
    logkl = np.array([np.interp(grid, knots, np.log(np.maximum(r[:, 1], 1e-7))) for r in rows])
    return bits, np.exp(logkl)


def deploy(bits, kl, cal, test, eps, alpha):
    """(mean bits, violated flags) on `test` for the knob calibrated on `cal`."""
    j = conformal_index([admissible(kl[i], eps) for i in cal], alpha)
    if j < 0:
        return 8.0, np.zeros(len(test), bool)
    return bits[test, j].mean(), kl[test, j] > eps


def shift(bits, kl, first, second, eps, alpha, rng, n=400, reps=100, step=12):
    """Calibrate on half of `first`; serve the other half, then `second`."""
    out = {}
    for online in (False, True):
        viol = np.zeros((reps, 2 * n), bool)
        for r in range(reps):
            q = rng.permutation(first)
            cal, serve = q[: len(q) // 2], q[len(q) // 2 :]
            theta = float(max(conformal_index([admissible(kl[i], eps) for i in cal], alpha), 0))
            for t, i in enumerate(np.r_[rng.choice(serve, n), rng.choice(second, n)]):
                viol[r, t] = theta >= 0 and kl[i, min(int(round(theta)), GRID - 1)] > eps
                if online:
                    theta = min(theta + step * (alpha - viol[r, t]), GRID - 1)
        out["online" if online else "fixed"] = viol[:, :n].mean(), viol[:, n:].mean()
    return out


def main():
    rows = json.load(open(sys.argv[1]))
    alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
    n, rng = len(rows), np.random.default_rng(0)
    needle = np.array([r["w"] == "needle" for r in rows])
    policies = [p for p in rows[0] if p not in ("w", "pred")]
    data = {p: curves(np.array([r[p] for r in rows])) for p in policies}
    int4 = np.array([r["uniform"][1][1] for r in rows])
    splits = [rng.permutation(n) for _ in range(500)]
    print(f"{n} requests ({needle.sum()} needle), alpha={alpha}")

    for eps in (0.005, 0.01, 0.02, 0.05, None):
        print("\neps =", eps if eps else "INT4's own (1-alpha) quantile", "| bits, violation rate")
        for p in policies:
            b, v = [], []
            for q in splits:
                cal, test = q[: n // 2], q[n // 2 :]
                e = eps or int4_anchor(int4[cal], alpha)
                x = deploy(*data[p], cal, test, e, alpha)
                b.append(x[0])
                v.append(x[1].mean())
            print(f"  {p:26s} {np.mean(b):.2f}  {np.mean(v):.3f}")

    groups = [np.flatnonzero(needle), np.flatnonzero(~needle)]
    print("\nbits saved against uniform and the old canary (bootstrap over requests, 90% interval)")
    for eps in (0.005, 0.01, 0.02):
        boot = [np.concatenate([rng.choice(x, len(x)) for x in groups]) for _ in range(500)]
        need = {p: np.array([deploy(*data[p], i, i, eps, alpha)[0] for i in boot]) for p in policies}
        for p in policies:
            cells = [need[ref] - need[p] for ref in ("uniform", "old canary tau")]
            print(f"  eps={eps} {p:26s}", "   ".join(f"{d.mean():+.2f} [{np.percentile(d, 5):+.2f}, {np.percentile(d, 95):+.2f}]" for d in cells))

    for name, a, b in (("generic -> needle", *groups[::-1]), ("needle -> generic", *groups)):
        print(f"\ntraffic shift {name}, eps=0.01 | violation rate before / after the shift")
        for p in policies:
            r = shift(*data[p], a, b, 0.01, alpha, rng)
            print(f"  {p:26s} fixed {r['fixed'][0]:.2f} / {r['fixed'][1]:.2f}   online {r['online'][0]:.2f} / {r['online'][1]:.2f}")


if __name__ == "__main__":
    main()
