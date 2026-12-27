"""Quality contract that replaces the canary threshold tau. Pure numpy, no model.

The user states (eps, alpha): at most a fraction alpha of requests may have an
output KL above eps nats/token. The knob is a price in nats per bit.
"""

import numpy as np

TIERS = (2, 4, 8)
TINY = 1e-14


def g(bits):
    """Relative noise power of a b-bit min/max quantizer (1 at b=1)."""
    return 1.0 / (2.0**bits - 1.0) ** 2


def assign_tiers(damage, price):
    """Bits per block minimising sum damage*g(b) + price*b over the tiers.

    damage: KL (nats/token) a block would cost at g=1. price: nats per bit.
    """
    bits = np.full(np.shape(damage), 8)
    bits[damage * (g(4) - g(8)) / 4 < price] = 4
    bits[damage * (g(2) - g(4)) / 2 < price] = 2
    return bits


def fit_blend(C, online, static=None):
    """log damage ~ w0 + w1 log(static) + w2 log(online), on calibration requests.

    C, online: [request, ...]. The static map is leave-one-out, as at test time.
    """
    if static is None:
        static = (C.sum(0, keepdims=True) - C) / (len(C) - 1)
    X = np.stack([np.ones(C.size), np.log(static + TINY).ravel(), np.log(online + TINY).ravel()], 1)
    return np.linalg.lstsq(X, np.log(C + TINY).ravel(), rcond=None)[0]


def blend(w, static, online):
    return np.exp(w[0] + w[1] * np.log(static + TINY) + w[2] * np.log(online + TINY))


def distance_map(C):
    """Static map that carries over to other prompt lengths. C: [request, ..., block].

    Block 0 (the attention sink) is kept apart; the others are averaged by distance
    from the end of the prompt, in bins of doubling width (1, 2-3, 4-7, ...).
    """
    C = np.asarray(C)
    bins = np.log2(C.shape[-1] - np.arange(1, C.shape[-1])).astype(int)
    return np.stack([C[..., 0].mean(0)] + [C[..., 1:][..., bins == b].mean((0, -1)) for b in range(bins.max() + 1)], -1)


def map_at(dmap, blocks):
    """[..., blocks] static scores for a prompt of that many blocks; far blocks reuse the farthest bin."""
    x = np.log2(blocks - np.arange(1, blocks) + 0.0)
    centre = np.log2([1.5 * 2**b - 0.5 for b in range(dmap.shape[-1] - 1)])
    lg = np.log(dmap + TINY).reshape(-1, dmap.shape[-1])
    rest = np.exp([np.interp(x, centre, row[1:]) for row in lg]).reshape(*dmap.shape[:-1], blocks - 1)
    return np.concatenate([dmap[..., :1], rest], -1)


def fit_budget(damage, budget):
    """Tiers for the lowest price whose average is within `budget` bits per value (one shared pool)."""
    lo, hi = np.log(TINY) - 10, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if assign_tiers(damage, np.exp(mid)).mean() <= budget else (mid, hi)
    return assign_tiers(damage, np.exp(hi))


def uniform_band(low=TIERS[0], mid=TIERS[1], high=TIERS[2]):
    """max/min sensitivity ratio below which uniform `mid` is optimal at `mid` bits."""
    return ((high - mid) / (mid - low)) * (g(low) - g(mid)) / (g(mid) - g(high))


def admissible(kl_curve, eps):
    """Last knob index such that it and every safer index keep KL <= eps (-1: none)."""
    return int((np.maximum.accumulate(kl_curve) <= eps).sum()) - 1


def conformal_index(indices, alpha):
    """Split-conformal knob index: P(new request violates) <= alpha if exchangeable.

    indices: admissible() of each calibration request. Returns -1 (use the
    safe floor) when none is certified, including when n < 1/alpha - 1.
    """
    k = int(np.floor(alpha * (len(indices) + 1)))
    return int(np.sort(indices)[k - 1]) if k >= 1 else -1


def int4_anchor(int4_kl, alpha):
    """eps such that uniform INT4 itself meets (eps, alpha): 'no worse than INT4'."""
    k = int(np.ceil((1 - alpha) * (len(int4_kl) + 1)))
    if k > len(int4_kl):
        raise ValueError(f"need at least {int(np.ceil(1 / alpha - 1))} calibration requests")
    return float(np.sort(int4_kl)[k - 1])


class OnlinePrice:
    """Adaptive conformal update of log(price) from measured requests.

    If the floor setting never violates, then for ANY request sequence
        violations / T <= alpha + (theta_0 - floor + step) / (step * T).
    """

    def __init__(self, theta, alpha, step, floor, ceil):
        self.theta, self.alpha, self.step, self.floor, self.ceil = theta, alpha, step, floor, ceil

    @property
    def at_floor(self):
        """True when the all-safe setting must be used."""
        return self.theta <= self.floor

    def update(self, violated):
        self.theta = min(self.theta + self.step * (self.alpha - bool(violated)), self.ceil)
        return self.theta

    def bound(self, theta_0, t):
        return self.alpha + (theta_0 - self.floor + self.step) / (self.step * t)
