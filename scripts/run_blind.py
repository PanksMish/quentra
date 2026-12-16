"""Evaluate externally authored faults. usage: python scripts/run_blind.py /path/to/handoff_dir/faults.py"""
import sys, importlib.util, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from multiprocessing import Pool
from quentra.core import make_instance, Model, equivalent, MRS_EXT
from quentra.evaluate import Cfg, Ctx, evaluate
path = os.path.abspath(sys.argv[1]); sys.path.insert(0, os.path.dirname(path))
spec = importlib.util.spec_from_file_location("faults_ext", path); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
import encoder_clean as ec
cfg = Cfg(solver="EXACT", n_tau=6, mrs=tuple(MRS_EXT), tag="BLIND")
class Wrap:
    def __init__(self, fn, cfg=None): self.fn = fn; self.cfg = cfg or {}
    FALLBACKS = 0
    def __call__(self, I):
        try: m = self.fn(I)
        except Exception: Wrap.FALLBACKS += 1; m = ec.encode(I)   # fault not triggerable on this input -> behaves as clean (conservative)
        return Model(np.asarray(m.h, float), np.asarray(m.J, float), float(m.e0), 0.0, float(m.lam), list(m.sizes))
def job(a):
    subj, m, k, seed = a; I = make_instance(subj, m, k, seed); ctx = Ctx(I, seed); mod0 = Wrap(ec.encode)(I); rows = []
    r = evaluate(I, Wrap(ec.encode), ctx, cfg, seed * 13 + 1); rows.append(dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault="NONE", kind="clean", equivalent=False, **r))
    for j, f in enumerate(F.FAULTS):
        try:
            enc = Wrap(f["fn"]); mm = f["fn"](I); mm = Model(np.asarray(mm.h, float), np.asarray(mm.J, float), float(mm.e0), 0.0, float(mm.lam), list(mm.sizes))
        except Exception as e:
            rows.append(dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault=f["id"], kind=f.get("kind", ""), equivalent=True, error=str(e))); continue
        eq = equivalent(mod0, mm, I); rec = dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault=f["id"], kind=f.get("kind", ""), equivalent=eq)
        if not eq: rec.update(evaluate(I, enc, ctx, cfg, seed * 13 + 100 + j))
        rows.append(rec)
    rows.append(dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault="_fallbacks", kind="meta", equivalent=True, n_fallbacks=Wrap.FALLBACKS)); Wrap.FALLBACKS = 0
    return rows
if __name__ == "__main__":
    jobs = [(s, m, k, 1300000 + 1000 * (m * 10 + k) + i) for s in ["S1", "S2", "S3"] for k in (2, 3, 4) for m in (2, 3, 4, 5, 6) if m * k <= 16 for i in range(3)]
    with Pool(2) as p: res = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame([x for rr in res for x in rr]); df.to_csv("results/blind_faults.csv", index=False)
    M = ["QUENTRA_E", "QUENTRA_noref", "QUENTRA", "REFBFP", "REFBF", "OOV", "RANDT"]
    print("follow-up fallbacks (fault crashed, clean used):", int(df.get("n_fallbacks", pd.Series([0])).fillna(0).sum())); df = df[df.fault != "_fallbacks"]; d = df[(df.fault != "NONE") & (~df.equivalent)]
    t = d.groupby("fault")[M].apply(lambda x: (x.astype(float).mean() * 100).round(1)); t.insert(0, "N", d.groupby("fault").size()); t.loc["ALL"] = [len(d)] + [round(d[m].astype(float).mean() * 100, 1) for m in M]
    t.to_csv("tables/blind_fault_detection.csv"); print(t.to_string())
    print("by kind:\n", d.groupby("kind")[M].apply(lambda x: (x.astype(float).mean() * 100).round(1)).to_string())
    n = df[df.fault == "NONE"]; print("false alarm %:", {m: round(float(n[m].astype(float).mean() * 100), 1) for m in M})
