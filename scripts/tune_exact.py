import sys; sys.path.insert(0,'.')
import pandas as pd
from quentra.runner import *
from quentra.core import MRS, MRS_EXT
rows=[]
for mrs,name in [(tuple(MRS),"5MR"),(tuple(MRS_EXT),"5MR+MR6")]:
    for nt in [1,3,6]:
        cfg=Cfg(solver="EXACT",n_tau=nt,mrs=mrs)
        df=run_grid(["S1","S2","S3"],cells(16),2,100000,cfg,tag=f"{name} ntau={nt}")
        ms,N=mutation_scores(df)
        far=df[df.op=="NONE"][["QUENTRA","QUENTRA_noref"]].mean().to_dict()
        rows.append(dict(mrs=name,n_tau=nt,N=N,**{k:round(v,1) for k,v in ms.items()},FAR_noref=far["QUENTRA_noref"]))
        df.to_csv(f"results/tune_exact_{name}_{nt}.csv",index=False)
t=pd.DataFrame(rows); print(t.to_string()); t.to_csv("results/tuning_exact_summary.csv",index=False)
