"""QUENTRA-SPEC (declared scoring = min-max/log) on all earlier suites; solver-free oracles only."""
import sys, importlib.util; sys.path.insert(0, '.'); sys.path.insert(0, 'scripts'); sys.path.insert(1, 'faults/blind')
import numpy as np, pandas as pd
from quentra.runner import *
from quentra.core import MRS_EXT, minmax_log_scores
S3_ = ["S1", "S2", "S3"]; cfg = Cfg(solver="EXACT", n_tau=1, mrs=(), tag="SPEC", only_spec=True, spec=minmax_log_scores)
res = {}
res["Design (11 ops)"] = run_grid(S3_, cells(16), 3, 500000, cfg, tag="d")
res["Held-out A"] = run_grid(S3_, cells(16), 3, 800000, cfg, tag="A", heldout=1)
res["Unseen B"] = run_grid(S3_, cells(16), 3, 1000000, cfg, tag="B", heldout=2)
res["Scale n=24-32"] = run_grid(S3_, [(6, 4), (8, 4)], 2, 900000, cfg, ops={"SGN", "DIR", "AGG", "NRM", "WGT", "IDX", "OFF"}, tag="s")
import rq1_reproduce as R
from multiprocessing import Pool
R.cfg = cfg
for name, argv in [("dimod mined", ["x"]), ("dimod new", ["x", "C"])]:
    sys.argv = argv; jobs = [(s, m, k, 1100000 + 1000 * (m * 10 + k) + i) for s in S3_ for k in (2, 3, 4) for m in (2, 3, 4, 5, 6) if m * k <= 16 for i in range(3)]
    with Pool(2) as p: rr = p.map(R.job, jobs, chunksize=1)
    d = pd.DataFrame([x for r in rr for x in r]); d["op"] = d.fault; res[name] = d
sys.argv = ["x", "faults/blind/faults.py"]
import run_blind as B
B.cfg = cfg; sys.argv = ["x", "faults/blind/faults.py"]
jobs = [(s, m, k, 1300000 + 1000 * (m * 10 + k) + i) for s in S3_ for k in (2, 3, 4) for m in (2, 3, 4, 5, 6) if m * k <= 16 for i in range(3)]
with Pool(2) as p: rr = p.map(B.job, jobs, chunksize=1)
d = pd.DataFrame([x for r in rr for x in r]); d = d[d.fault != "_fallbacks"]; d["op"] = d.fault; res["Blind faults (46)"] = d
rows = []
for name, d in res.items():
    d["equivalent"] = d.equivalent.astype(bool); neg = d[d.op == "NONE"]; pos = d[(d.op != "NONE") & (~d.equivalent)]
    rows.append(dict(suite=name, N=len(pos), QUENTRA_SPEC=round(100 * pos.QUENTRA_SPEC.astype(float).mean(), 1), FAR=round(100 * neg.QUENTRA_SPEC.astype(float).mean(), 1),
                     SPEC_NODE_only=round(100 * pos.SPEC_NODE.astype(float).mean(), 1)))
t = pd.DataFrame(rows); print(t.to_string()); t.to_csv("tables/spec_all_suites.csv", index=False)
