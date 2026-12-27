"""Damage of quantising one layer's K or V alone, against uniform tiers and the old canary.

    python -m evaluation.quality_contract.sensitivity --model Qwen/Qwen2.5-0.5B-Instruct --out results/qwen05_sensitivity.npz
    python -m evaluation.quality_contract.sensitivity --out results/qwen05_sensitivity.npz     # report only
"""

import argparse

import numpy as np


def measure(name, path, passages=8, length=512):
    from echokv_vllm.canary import canary_kl

    from . import model as M

    model, tok = M.load(name)
    layers, out = model.config.num_hidden_layers, {}
    for w in M.WORKLOADS:
        ids = M.passages(tok, w, passages, length, seed=0)
        ref, can = M.hidden(model, ids), np.zeros((passages, layers, 3))
        ends = range(64, length + 1, 64)

        def hook(layer, module, q, k, v):
            for e in ends:
                x = canary_kl(q[:, :, e - 8 : e].transpose(1, 2), k[:, :, e - 64 : e].transpose(1, 2), (2, 4, 8), M.GROUP, module.scaling)
                can[:, layer] += x.cpu().numpy() / len(ends)
            return k, v

        M.hidden(model, ids, hook=hook)
        kl = lambda bits: M.output_kl(model, ref, M.hidden(model, ids, bits))  # noqa: E731, B023
        out[w + "_can"] = can
        out[w + "_solo"] = np.stack([np.stack([np.stack([kl({(l, s): b}) for b in (2, 4)], -1) for s in "kv"], 1) for l in range(layers)], 1)
        for b in (2, 4, 8):
            out[f"{w}_uni{b}"] = kl({(l, s): b for l in range(layers) for s in "kv"})
        np.savez(path, **out)
        print("measured", w, flush=True)


def report(path):
    z = np.load(path)
    rank = lambda x: np.argsort(np.argsort(x))  # noqa: E731
    print("workload | INT4 KL measured, sum of solo | INT2/INT4 INT4/INT8 | canary-damage rank corr | spread per layer, per layer x K/V | K share")
    for w in [k[:-5] for k in z if k.endswith("_solo")]:
        solo, u = z[w + "_solo"].mean(0)[..., 1], {b: z[f"{w}_uni{b}"].mean() for b in (2, 4, 8)}
        layer = solo.sum(1)
        rho = np.corrcoef(rank(z[w + "_can"].mean(0)[:, 1]), rank(layer))[0, 1]
        print(f"{w:5s} | {u[4]:.4f} {solo.sum():.4f} | {u[2] / u[4]:.0f} {u[4] / u[8]:.0f} | {rho:+.2f} | "
              f"{layer.max() / layer.min():.1f} {solo.max() / solo.min():.1f} | {solo[:, 0].sum() / solo.sum():.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.model:
        measure(a.model, a.out)
    report(a.out)
