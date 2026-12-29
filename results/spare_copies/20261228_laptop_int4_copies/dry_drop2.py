import sys, tempfile
sys.path[:0] = ["./evaluation/serving"]
import numpy as np, echokv_again as A
t = tempfile.mkdtemp(); st = np.tile(np.r_[50.0, 2.0 ** (-0.6 * np.arange(8))], (24, 2, 1)) / 2
np.savez(t + "/table.npz", scores=st.sum(1), static=st, gain=np.full((24, 2), 1e-3), w=[-4.5, .2, .5], block_size=64)
for k, c in A.CONFIGS.items():
    c = dict(c)
    if "auto" in k: c["ECHOKV_SCORES"] = t + "/table.npz"
    if "ECHOKV_HOST_GIB" in c: c["ECHOKV_HOST_GIB"] = __import__("os").environ["HG"]
    if "BENCH_OFFLOAD_GIB" in c: c["BENCH_OFFLOAD_GIB"] = __import__("os").environ["HG"]
    A.CONFIGS[k] = c
A.main()
