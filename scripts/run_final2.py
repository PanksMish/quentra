"""Held-out stochastic experiments (seeds 600000+/700000+, disjoint from tuning seeds). Budget-reduced: 1 seed per cell, p in {1,3,5}."""
import sys; sys.path.insert(0,'.')
import pandas as pd
from quentra.runner import *
from quentra.core import MRS_EXT
E = tuple(MRS_EXT)
grid = [(3,2),(5,2),(2,3),(3,3),(4,3),(3,4)]
def C(solver, p, S, **kw): return Cfg(solver=solver, p=p, S=S, n_tau=1, mrs=E, restarts=1, tag=f"{solver}|p{p}|S{S}", **kw)
S3_ = ["S1","S2","S3"]
cfgs = [C("QAOA-XY",3,S) for S in (256,1024,4096)] + [C("QAOA-XY",1,1024), C("QAOA-XY",5,1024)]
run_grid(S3_, grid, 1, 600000, cfgs, tag="E2-QAOA-XY").to_csv("results/final_QAOA-XY.csv", index=False)
cfgs = [C("SA",0,S) for S in (64,256,1024)]
run_grid(S3_, grid, 1, 600000, cfgs, tag="E2-SA").to_csv("results/final_SA.csv", index=False)
grid2 = [(m,k) for k in (2,3) for m in (2,3,4,5,6) if m*k <= 12] + [(2,4),(3,4)]
cfgs = [C("SA",0,256), C("QAOA-XY",3,1024), C("QAOA-P",3,1024), C("QAOA-P",3,256),
        Cfg(solver="QAOA-P",p=3,S=256,n_tau=1,mrs=E,restarts=1,adaptive=True,tag="QAOA-P|p3|lemma6"),
        Cfg(solver="QAOA-XY",p=3,S=256,n_tau=1,mrs=E,restarts=1,adaptive=True,tag="QAOA-XY|p3|lemma6")]
run_grid(S3_, grid2, 3, 700000, cfgs, ops=set(), tag="E3-FAR").to_csv("results/final_far.csv", index=False)
cfgs = [C("QAOA-P",3,S) for S in (256,1024,4096)] + [C("QAOA-P",1,1024), C("QAOA-P",5,1024)]
run_grid(S3_, grid, 1, 600000, cfgs, tag="E2-QAOA-P").to_csv("results/final_QAOA-P.csv", index=False)
print("DONE")
