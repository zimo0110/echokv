"""How do random-token prompts (the benchmark's fillers) measure against real text? 0.5B model."""
import sys, re, numpy as np, torch
S = __file__.rsplit("/", 1)[0]
exec(open(S + "/collect_q.py").read().split("tests = [")[0])
P, DEC = 4096, 32; rng = np.random.default_rng(0)
tests = [("wiki", x) for x in M.passages(tok, "wiki", 4, P + DEC, seed=9)] + [("math", x) for x in M.passages(tok, "math", 2, P + DEC, seed=9)] + [("random", torch.as_tensor(rng.integers(100, 30000, P + DEC))) for _ in range(5)]
Cs, Es, ks = [], [], []
for w, x in tests:
    R.E = {n: np.zeros((model.config.num_hidden_layers, 2, P // 64)) for n in VAR}
    x = torch.as_tensor(x); r = R(model, x[None], P, 64, keep_tiers=False); C = r.fisher(); E = R.E["last8"]; Cs.append(C); Es.append(E); ks.append(w)
    print(w, "true %.2e  live E %.2e  geo E %.2e  geo C %.2e" % (C.sum() / 225, E.sum(), np.exp(np.log(E + 1e-14).mean()), np.exp(np.log(C + 1e-14).mean())), flush=True); del r; M.free()
np.savez(S + "/rand.npz", C=np.stack(Cs), E=np.stack(Es), kinds=ks)
