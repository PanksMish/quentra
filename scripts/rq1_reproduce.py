import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from multiprocessing import Pool
from quentra.core import *
from quentra.thirdparty import DimodEncoder, FAULTS, FAULTS_C, ORIGIN, CATEGORY
from quentra.evaluate import Cfg, Ctx, evaluate
cfg=Cfg(solver="EXACT",n_tau=6,mrs=tuple(MRS_EXT),tag="RQ1")
def job(a):
    subj,m,k,seed=a; I=make_instance(subj,m,k,seed); ctx=Ctx(I,seed); mod0=DimodEncoder()(I); rows=[]
    r=evaluate(I,DimodEncoder(),ctx,cfg,seed*13+1); rows.append(dict(subject=subj,m=m,k=k,n=I.n,seed=seed,fault="NONE",equivalent=False,**r))
    for j,f in enumerate(FAULTS_C if len(sys.argv)>1 else FAULTS):
        mm=DimodEncoder(f)(I); eq=equivalent(mod0,mm,I); rec=dict(subject=subj,m=m,k=k,n=I.n,seed=seed,fault=f,equivalent=eq)
        if not eq: rec.update(evaluate(I,DimodEncoder(f),ctx,cfg,seed*13+100+j))
        rows.append(rec)
    return rows
if __name__=="__main__":
    jobs=[(s,m,k,1100000+1000*(m*10+k)+i) for s in ["S1","S2","S3"] for k in (2,3,4) for m in (2,3,4,5,6) if m*k<=16 for i in range(3)]
    with Pool(2) as p: res=p.map(job,jobs,chunksize=1)
    df=pd.DataFrame([r for rr in res for r in rr]); df["origin"]=df.fault.map(ORIGIN); OUT="rq1_unanticipated" if len(sys.argv)>1 else "rq1_reproduced"; df.to_csv(f"results/{OUT}.csv",index=False)
    M=["QUENTRA_E","SPECTRAL","REFBFP","REFBF","OOV","MORPHQ","DIFFQ","RANDT"]
    d=df[(df.fault!="NONE")&(~df.equivalent)]
    t=d.groupby("fault")[M].apply(lambda x:(x.astype(float).mean()*100).round(1))
    t.insert(0,"N",d.groupby("fault").size())
    t.insert(1,"cat",[CATEGORY.get(i,"---") for i in t.index])
    t.insert(2,"origin",[ORIGIN.get(i,"this work") for i in t.index])
    t=t.sort_values(["cat"])
    t.loc["ALL"]=[len(d),"","" ]+[round(d[m].astype(float).mean()*100,1) for m in M]
    print(t.to_string()); t.to_csv(f"tables/{OUT}_detection.csv")
    n=df[df.fault=="NONE"]; print("false alarm (correct dimod encoder):",{m:round(float(n[m].astype(float).mean()*100),1) for m in ["QUENTRA_E","QUENTRA_noref","PSC","WF","EMR_any","ECO"]}, len(n))
    print("equivalent:",df[df.fault!="NONE"].groupby("fault").equivalent.mean().round(2).to_dict())
