"""How fast does one checked-request loop find the memory setting on Llama-3.1-8B, and recover when traffic switches?

    python -m evaluation.quality_contract.switch

No model is run: it replays the damage already measured per request (simulated quantization, blocks chosen by "shared")
at 8, 4, 3.5, 3 and 2.5 bits, results/llama8_budget_long.json and llama8_low_budget_long.json. The knob is the average
bits, interpolated between those five; the plugin's knob would be a price. The loop is contract.OnlinePrice's update:
knob += step * (alpha - failed), a check fails when the request's KL is above eps.
"""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "results"
BITS = np.array([8, 4, 3.5, 3, 2.5])
TASKS = {"needle": "facts", "lookup": "facts"}
ALPHA, REPS = 0.1, 4000


def load():
    key = lambda r: (r["prefill"], r["w"], r["i"])  # noqa: E731
    low = {key(r): r["runs"] for r in json.loads((HERE / "llama8_low_budget_long.json").read_text())}
    rows, kl = [], []
    for r in json.loads((HERE / "llama8_budget_long.json").read_text()):
        a, b = r["runs"], low[key(r)]
        rows.append((r["prefill"], TASKS.get(r["w"], "text")))
        kl.append([a["INT8"]["kl"], a["shared @4"]["kl"], a["shared @3.5"]["kl"], b["shared @3"]["kl"], b["shared @2.5"]["kl"]])
    return rows, np.array(kl)


def curves(kl, n=551):
    """KL of every request on a fine grid of bits, from 8 down to 2.5 (log-linear between the measured settings)."""
    grid = np.linspace(8, 2.5, n)
    return grid, np.exp(np.array([np.interp(-grid, -BITS, np.log(np.maximum(r, 1e-9))) for r in kl]))


def serve(grid, c, phases, eps, step, delay, rng, start=4.0):
    """phases: [(kinds, checks)]; a check draws a request from one of the kinds, in turn. A result reaches the knob ``delay``
    checks later. Returns failures and bits, [checks, repetitions]."""
    x, queue, fail, bits = np.full(REPS, start), [], [], []
    for pools, n in phases:
        for t in range(n):
            j = np.clip(np.rint((8 - x) / (grid[0] - grid[1])).astype(int), 0, len(grid) - 1)
            queue.append(c[rng.choice(pools[t % len(pools)], REPS), j] > eps)
            fail.append(queue[-1])
            bits.append(grid[j])
            if len(queue) > delay:  # a pass takes alpha * step bits away, a failure gives (1 - alpha) * step back
                x = np.clip(x + step * (queue.pop(0) - ALPHA), 2.5, 8)
    return np.array(fail, float), np.array(bits)


def main():
    rows, kl = load()
    kind = np.array([k for _, k in rows])
    text, facts = np.flatnonzero(kind == "text"), np.flatnonzero(kind == "facts")
    grid, c = curves(kl)
    int4 = np.array([r["runs"]["INT4"]["kl"] for r in json.loads((HERE / "llama8_budget_long.json").read_text())])
    print(f"{len(rows)} requests: {len(text)} text, {len(facts)} facts. INT4's own 90% quantile on text: {np.quantile(int4[text], .9) * 1e3:.1f} (KL x 1000)")
    for eps in (0.001, 0.002, 0.003):
        need = lambda *s: grid[np.mean([(c[k] > eps).mean(0) for k in s], 0) <= ALPHA].min()  # noqa: E731, B023
        print(f"\nlimit {eps * 1000:g} | fewest bits with at most 10% over it: text {need(text):.2f}, facts {need(facts):.2f}, half and half {need(text, facts):.2f}")
        for step, delay in ((0.25, 0), (0.25, 10), (1.0, 0), (1.0, 10)):
            rng = np.random.default_rng(0)
            _, b = serve(grid, c, [([text], 500)], eps, step, delay, rng)
            late = b[300:].mean()
            print(f"  step {step}, delay {delay}: from 4 bits on text to {late:.2f}, within 0.1 after {np.flatnonzero(b.mean(1) <= late + .1)[0]} checks (spread between runs {b[300:].std():.2f})")
            f, b = serve(grid, c, [([facts], 400), ([text], 300)], eps, step, delay, rng)
            v = f[400:].mean(1)
            ok = np.flatnonzero(np.convolve(v, np.ones(10) / 10, "valid") <= .12)
            print(f"    facts -> text: failing {v[:10].mean():.2f} in checks 1-10, {v[10:30].mean():.2f} in 11-30, {v[30:100].mean():.2f} in 31-100; "
                  f"under 12% again after {ok[0] + 1 if ok.size else 'over 290'}; bits {b[380:400].mean():.2f} -> {b[600:].mean():.2f}")
            f, _ = serve(grid, c, [([text, facts], 700)], eps, step, delay, rng)
            print(f"    half and half: failing text {f[300::2].mean():.2f}, facts {f[301::2].mean():.2f}")


if __name__ == "__main__":
    main()
