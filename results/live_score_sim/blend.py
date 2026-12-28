import sys, numpy as np
src = open(__file__.replace("blend.py", "spread.py")).read().split("RAW = E.copy()")[0]
exec(src.replace("__file__", "__file__.replace(\"blend.py\", \"spread.py\")"))
W0 = w.copy(); print("fitted w", w.round(2), "(8B's: -4.49 0.19 0.51)")
def job(a):
    global factor, w
    w1, w2, bits, seed = a
    w = np.array([W0[0], w1, w2])
    # keep the scale of a typical measured block equal, so that new blocks compare alike
    med = np.median(np.log(gain[..., None] * E)), np.median(np.log(dm))
    w[0] = W0[0] + W0[1] * med[1] + W0[2] * med[0] - w1 * med[1] - w2 * med[0]
    factor = np.exp(w[0]) * np.stack([_by_class(dm[:, s], 64, 64) for s in (0, 1)], 1) ** w1 * gain[:, :, None] ** w2
    return run(bits, True, 2, R=24, order_seed=seed, steps=3000)
if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    V = [(W0[1], W0[2])] + [(a, b) for b in (0.35, 0.5, 0.65, 0.8, 1.0) for a in (0.0, 0.2, 0.4)]
    with ProcessPoolExecutor(8) as ex:
        res = {}
        for bits in (3, 3.5):
            res[bits] = np.array(list(ex.map(job, [(a, b, bits, s) for a, b in V for s in range(8)]))).reshape(len(V), 8, 2)
        for i, (a, b) in enumerate(V):
            print(f"static^{a:.2f} live^{b:.2f}: " + " | ".join(f"@{k}: {d[i, :, 0].mean():.2f}±{d[i, :, 0].std() / 8**.5:.2f} ({d[i, :, 1].mean():.0%} worse)" for k, d in res.items()))
