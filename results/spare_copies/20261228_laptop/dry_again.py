import sys, os, tempfile
sys.path[:0]=["./evaluation/serving"]
import numpy as np, echokv_again as A
t=tempfile.mkdtemp(); st=np.tile(np.r_[50.0, 2.0**(-0.6*np.arange(8))],(24,2,1))/2
np.savez(t+"/table.npz",scores=st.sum(1),static=st,gain=np.full((24,2),1e-3),w=[-4.5,.2,.5],block_size=64)
for k in A.CONFIGS:
    if "auto" in k: A.CONFIGS[k]={**A.CONFIGS[k],"ECHOKV_SCORES":t+"/table.npz","ECHOKV_HOST_GIB":"0.1" if "spare" in k else "0"}
A.main()
