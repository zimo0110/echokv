"""Does the live tuner (echokv_vllm/tuner.py) find the setting, when results come late and the load changes?

    python -m evaluation.quality_contract.tuner_sim

A small model of a busy server around the real ``Tuner``: requests arrive at random, wait while the cache is full (at most 30 do), run for a while,
and are checked after they finish. Raising the bits only takes effect as requests finish. A request's damage is that of a real one at
the average bits it had (Llama-3.1-8B, 87 requests, simulated quantization: see switch.py). No model runs here.
"naive" counts every check as if it had been served at today's setting. "in line": the checks wait like any request, instead of going first.
"""

from __future__ import annotations

import numpy as np

from echokv_vllm.tuner import Tuner
from evaluation.quality_contract.switch import curves, load


class Naive(Tuner):
    def update(self, failed, setting, full):
        return super().update(failed, self.bits, True)


def serve(kl, kinds, phases, limit, seed=0, cls=Tuner, room4=26, rate=(0.02, 0.1), start=4.0, lowest=3.0, fixed=None, life=(20, 60), delay=3):
    """``phases``: (kind of request, seconds, arrivals per second); ``room4``: requests that fit at 4 bits. Returns, per checked or
    unchecked request that finished: time, phase, bits it had, failed; and the setting over time."""
    rng, t = np.random.default_rng(seed), cls(start, lowest)
    grid = lambda b: int(np.clip(round((8 - b) / 0.01), 0, kl.shape[0] - 1))  # noqa: E731
    size = lambda b: 0.33 + b / 6  # memory per request, about TieredLayout.per_token_bytes; 1 at 4 bits  # noqa: E731
    fits = lambda b: room4 * size(4) / size(b)  # noqa: E731
    now, room, waiting, running, late, out, track = 0, fits(fixed or start), [], [], [], [], []
    for phase, (kind, seconds, load) in enumerate(phases):
        for _ in range(seconds):
            now += 1
            waiting += [(int(rng.choice(kinds[kind])), rng.random() < (rate[1] if t.busy else rate[0])) for _ in range(min(rng.poisson(load), 30 - len(waiting)))]
            want = fits(fixed or np.ceil(t.bits * 10 - 1e-6) / 10)
            room = max(want, min(room, len(running) + 0.0)) if want < room else want  # blocks are collected as they get free
            while waiting and len(running) + 1 <= min(room, want):
                req, check = waiting.pop(0)
                running.append([now + int(rng.integers(*life)), req, check, [], phase])
            bits_of = lambda n: min(8.0, 6 * (room4 * size(4) / n - 0.33))  # noqa: E731
            for r in running:
                r[3].append((bits_of(len(running)), bits_of(room), bool(waiting)))
            for r in [r for r in running if r[0] <= now]:
                running.remove(r)
                b, setting, full = np.mean(r[3], 0)
                bad = bool(kl[grid(b), r[1]] > limit)
                out.append((now, r[4], b, bad))
                if r[2]:
                    late.append((now + delay, bad, setting, full >= 0.5))  # one prefill, at the front of the queue
            while late and late[0][0] <= now:
                t.update(*late.pop(0)[1:])
            track.append((now, phase, t.bits, len(waiting), len(running)))
    return np.array(out, float), np.array(track, float), t


def main() -> None:
    rows, kl = load()
    kind = np.array([k for _, k in rows])
    kinds = {k: np.flatnonzero(kind == k) for k in ("text", "facts")}
    _, c = curves(kl)
    c = c.T  # [bits from 8 down, requests]
    full, light = 2.0, 0.25  # arrivals per second: far more than fit, and about a third of what fits
    cases = {
        "text, full": [("text", 6000, full)],
        "text, facts, text": [("text", 3000, full), ("facts", 4000, full), ("text", 4000, full)],
        "a quiet night, then full": [("text", 8000, light), ("text", 3000, full)],
    }
    for limit in (0.001, 0.003):
        g = np.linspace(8, 2.5, c.shape[0])
        need = {k: g[(c[:, i] > limit).mean(1) <= 0.1].min() for k, i in kinds.items()}
        print(f"\nlimit {limit * 1000:g} (KL x 1000): fewest bits with at most 10% over it, text {need['text']:.2f}, facts {need['facts']:.2f}")
        for name, phases in cases.items():
            for label, cls, delay in (("naive", Naive, 3), ("in line", Tuner, 45), ("tuner", Tuner, 3)):
                runs = [serve(c, kinds, phases, limit, s, cls, delay=delay) for s in range(8)]
                cells = []
                for p, (k, n, _) in enumerate(phases):
                    early = np.mean([o[(o[:, 1] == p)][:300, 3].mean() for o, _, _ in runs])
                    tail = np.mean([o[(o[:, 1] == p)][-1500:, 3].mean() for o, _, _ in runs])
                    bits = [tr[tr[:, 1] == p][-1500:, 2] for _, tr, _ in runs]
                    top = np.mean([tr[tr[:, 1] == p][:, 2].max() for _, tr, _ in runs])
                    cells.append(f"{k}: over the limit {early:.0%} at first, {tail:.0%} later; bits {np.mean(bits):.2f} (highest {top:.2f})")
                print(f"  {name:26s} {label:7s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
