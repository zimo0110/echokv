"""Calibrate gains, then measure every policy's bits/KL curve on held-out requests.

    python -m evaluation.quality_contract.run --model Qwen/Qwen2.5-0.5B-Instruct --out results/qwen05

Writes OUT_calibration.npz (reused if present) and OUT_contract.json (read by analyze.py).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from . import model as M
from .contract import assign_tiers, blend, fit_blend

PRICES = np.geomspace(1e-9, 3e-3, 18)
TAUS = np.geomspace(3e-5, 1.0, 18)


def calibrate(model, tok, a, path):
    if path.exists():
        z = np.load(path)
        return z["gain"], z["Cb"], z["w"]
    C, E = [], []
    for w in M.WORKLOADS:
        for x in M.passages(tok, w, a.calibration, a.prefill + a.decode, seed=11, calibration=True):
            r = M.Request(model, x[None], a.prefill, a.block)
            C.append(r.fisher())
            E.append(r.local)
            M.free()
    gain = np.exp(np.mean([np.log(c.sum(2) / e.sum(2)) for c, e in zip(C, E)], 0))  # [layer, side]
    C = np.stack(C)
    w = fit_blend(C, gain[..., None] * np.stack(E))
    np.savez(path, gain=gain, Cb=C.mean(0), w=w)
    return gain, C.mean(0), w


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefill", type=int, default=1536)
    p.add_argument("--decode", type=int, default=512)
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--calibration", type=int, default=2, help="requests per workload for the gains")
    p.add_argument("--needles", type=int, default=24)
    p.add_argument("--generic", type=int, default=6, help="requests per workload")
    a = p.parse_args()
    model, tok = M.load(a.model)
    gain, static, weights = calibrate(model, tok, a, Path(f"{a.out}_calibration.npz"))
    tests = [("needle", M.needle(tok, 200 + i, a.prefill)) for i in range(a.needles)]
    tests += [(w, x[None]) for w in M.WORKLOADS for x in M.passages(tok, w, a.generic, a.prefill + a.decode, seed=43)]
    L, B, rows = model.config.num_hidden_layers, a.prefill // a.block, []
    tile = lambda per_layer: np.tile(np.asarray(per_layer)[:, None], (1, B))  # noqa: E731
    for i in np.random.default_rng(0).permutation(len(tests)):
        w, ids = tests[i]
        r = M.Request(model, ids, a.prefill, a.block)
        online = gain[..., None] * r.local
        damage = {
            "blend": blend(weights, static, online).sum(1),
            "max(static,online)": np.maximum(static, online).sum(1),
            "priced": online.sum(1),
            "static layer x position": static.sum(1),
            "oracle fisher": r.fisher().sum(1),
        }
        tiers = {n: [assign_tiers(d, lam) for lam in PRICES] for n, d in damage.items()}
        tiers["old canary tau"] = [tile(np.where(r.canary[:, 0] < t, 2, np.where(r.canary[:, 1] < t, 4, 8))) for t in TAUS]
        tiers["uniform"] = [np.full((L, B), b) for b in (8, 4, 2)]
        lru = [np.full((L, B), 8)]
        for f in np.linspace(0, 1, 11):  # oldest blocks first, keeping block 0 (attention sink)
            b = np.full(L * (B - 1), 4)
            b[: round(f * b.size)] = 2
            lru.append(np.concatenate([np.full((L, 1), 4), b.reshape(B - 1, L).T], 1))
        tiers["LRU+sink"] = lru
        rows.append({"w": w, **{n: [(float(b.mean()), r.damage(b)) for b in t] for n, t in tiers.items()}})
        Path(f"{a.out}_contract.json").write_text(json.dumps(rows))
        print(len(rows), w, "INT4 KL %.4f" % rows[-1]["uniform"][1][1], flush=True)
        del r
        M.free()


if __name__ == "__main__":
    main()
