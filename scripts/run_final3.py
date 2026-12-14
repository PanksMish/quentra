"""Held-out evaluation of the encoding-level oracles: (a) seeds disjoint from tuning, (b) operators not used in design, (c) larger scale."""
import sys; sys.path.insert(0,'.')
from quentra.runner import *
from quentra.core import MRS_EXT
S3_=["S1","S2","S3"]
cfg=Cfg(solver="EXACT",n_tau=6,mrs=tuple(MRS_EXT),tag="EXACT")
run_grid(S3_,cells(16),3,500000,cfg,tag="F1-exact").to_csv("results/final_exact.csv",index=False)
run_grid(S3_,cells(16),3,800000,cfg,tag="F2-heldout-ops",heldout=True).to_csv("results/final_heldout_ops.csv",index=False)
# scale: n up to 32, certified mutants only (uncertified need 2^n enumeration), no solver-based MRs
cfg2=Cfg(solver="EXACT",n_tau=1,mrs=(),tag="EXACT-scale")
run_grid(S3_,[(6,4),(8,4)],2,900000,cfg2,ops={"SGN","DIR","AGG","NRM","WGT","IDX","OFF"},tag="F3-scale").to_csv("results/final_scale.csv",index=False)
