"""Held-out evaluation (seeds disjoint from tuning seeds 100000-299999)."""
import sys; sys.path.insert(0,'.')
import pandas as pd
from quentra.runner import *
from quentra.core import MRS_EXT
E = tuple(MRS_EXT)
# ---- E1: exact solver, n <= 16
cfg = Cfg(solver="EXACT", n_tau=6, mrs=E, tag="EXACT")
df = run_grid(["S1","S2","S3"], cells(16), 3, 500000, cfg, tag="E1-exact")
df.to_csv("results/final_exact.csv", index=False)
# ---- E2: stochastic solvers, n <= 12
grid = [(3,2),(5,2),(2,3),(3,3),(4,3),(3,4)]
def C(solver, p, S, **kw): return Cfg(solver=solver, p=p, S=S, n_tau=1, mrs=E, tag=f"{solver}|p{p}|S{S}", **kw)
for solver in ["QAOA-XY", "QAOA-P"]:
    cfgs = [C(solver,3,S) for S in (256,1024,4096)] + [C(solver,1,1024), C(solver,2,1024), C(solver,4,1024), C(solver,5,1024)]
    df = run_grid(["S1","S2","S3"], grid, 2, 600000, cfgs, tag=f"E2-{solver}")
    df.to_csv(f"results/final_{solver}.csv", index=False)
cfgs = [C("SA",0,S) for S in (64,256,1024)]
df = run_grid(["S1","S2","S3"], grid, 2, 600000, cfgs, tag="E2-SA")
df.to_csv("results/final_SA.csv", index=False)
# ---- E3: false alarms on unmutated encoders, many instances (no mutants)
grid2 = [(m,k) for k in (2,3) for m in (2,3,4,5,6) if m*k <= 12] + [(2,4),(3,4)]
cfgs = [C("SA",0,256), C("QAOA-XY",3,1024), C("QAOA-P",3,1024), C("QAOA-P",3,256),
        Cfg(solver="QAOA-P",p=3,S=256,n_tau=1,mrs=E,adaptive=True,tag="QAOA-P|p3|lemma6"),
        Cfg(solver="QAOA-XY",p=3,S=256,n_tau=1,mrs=E,adaptive=True,tag="QAOA-XY|p3|lemma6")]
df = run_grid(["S1","S2","S3"], grid2, 6, 700000, cfgs, ops=set(), tag="E3-FAR")
df.to_csv("results/final_far.csv", index=False)
print("DONE")
