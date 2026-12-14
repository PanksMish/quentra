import sys; sys.path.insert(0,'.')
from quentra.runner import *
from quentra.core import MRS_EXT
import quentra.solvers as sv, pandas as pd
E=tuple(MRS_EXT); grid=[(3,2),(5,2),(2,3),(3,3),(3,4)]; out=[]
for nz in (0.0,1e-3,5e-3):
    sv.NOISE=nz; sv._CACHE.clear()
    cfgs=[Cfg(solver=s,p=3,S=1024,n_tau=1,mrs=E,restarts=1,tag=f"{s}|noise{nz}") for s in ("QAOA-XY","QAOA-P")]
    d=run_grid(["S1","S2","S3"],grid,1,1200000,cfgs,tag=f"noise{nz}"); d["noise"]=nz; out.append(d)
    pd.concat(out).to_csv("results/final_noise.csv",index=False)
print("DONE")
