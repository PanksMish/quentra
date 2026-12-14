"""Tuning on unmutated encoders (false alarms) with tuning seeds only."""
import sys; sys.path.insert(0,'.')
import pandas as pd
from quentra.runner import *
from quentra.core import MRS_EXT
grid=[(3,2),(5,2),(2,3),(3,3),(4,3),(3,4),(2,4),(6,2)]
cfgs=[]
for solver in ["SA","QAOA-P","QAOA-XY"]:
    for S in [256,1024,4096]:
        cfgs.append(Cfg(solver=solver,p=3,S=S,n_tau=1,mrs=tuple(MRS_EXT),tag=f"{solver}|fixed|{S}",sweeps=100))
    if solver!="SA": cfgs.append(Cfg(solver=solver,p=3,S=256,n_tau=1,mrs=tuple(MRS_EXT),adaptive=True,tag=f"{solver}|lemma6"))
df=run_grid(["S1","S2","S3"],grid,3,200000,cfgs,ops=set(),tag="far-tune")
df.to_csv("results/tune_far.csv",index=False)
g=df.groupby("cfg")[["QUENTRA","QUENTRA_noref","MR_any","PSC","ECO","OOV","REFBF","DIFFQ","RANDT"]].mean().mul(100).round(1)
print(g.to_string())
