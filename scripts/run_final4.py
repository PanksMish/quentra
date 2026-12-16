import sys; sys.path.insert(0,'.')
from quentra.runner import *
from quentra.core import MRS_EXT
S3_=["S1","S2","S3"]
cfg=Cfg(solver="EXACT",n_tau=6,mrs=tuple(MRS_EXT),tag="EXACT")
run_grid(S3_,cells(16),3,500000,cfg,tag="G1-design-ops").to_csv("results/final_exact.csv",index=False)
run_grid(S3_,cells(16),3,800000,cfg,tag="G2-heldout1(now used in design)",heldout=1).to_csv("results/final_heldout_ops.csv",index=False)
run_grid(S3_,cells(16),3,1000000,cfg,tag="G3-heldout2-unseen",heldout=2).to_csv("results/final_heldout2_ops.csv",index=False)
cfg2=Cfg(solver="EXACT",n_tau=1,mrs=(),tag="EXACT-scale")
run_grid(S3_,[(6,4),(8,4)],2,900000,cfg2,ops={"SGN","DIR","AGG","NRM","WGT","IDX","OFF"},tag="G4-scale").to_csv("results/final_scale.csv",index=False)
