"""Third-party encoder (different scoring + penalty + construction). Reference-based methods use the third-party utility."""
import sys, os; sys.path.insert(0, '.'); sys.path.insert(0, 'encoders/TP')
import numpy as np, pandas as pd
from multiprocessing import Pool
import quentra.core as C, quentra.evaluate as EV
from quentra.core import make_instance, Model, equivalent, MRS_EXT
import encoder as TE, encoder_faults as TF
def _w(I): return TE.linear_weights(I)
def _U(I, X): return TE.utility(I, np.atleast_2d(X))
C.ref_weights = _w; C.ref_U = _U; EV.ref_U = _U            # reference = third-party intended utility
def tp_spec(I):
    """Declared scoring spec, written from design_notes.md lines 1-2 only (independent of encoder.py)."""
    from instances import COST
    s = np.zeros(I.n)
    for q in range(I.Q):
        col = I.v[:, q].astype(float)
        if np.all(col > 0): col = np.log(col)
        sd = col.std(); z = (col - col.mean()) / sd if sd > 0 else np.zeros_like(col)
        if I.types[q] == COST: z = -z
        s += (I.omega[q] / I.omega.sum()) / (1.0 + np.exp(-z))
    return s
cfg = EV.Cfg(solver="EXACT", n_tau=6, mrs=tuple(MRS_EXT), tag="TP", spec=tp_spec)
def M(m): return Model(np.asarray(m.h, float), np.asarray(m.J, float), float(m.e0), 0.0, float(m.lam), list(m.sizes))
class Wrap:
    FB = 0
    def __init__(self, fn): self.fn, self.cfg = fn, {}
    def __call__(self, I):
        try: return M(self.fn(I))
        except Exception: Wrap.FB += 1; return M(TE.encode(I))
def job(a):
    subj, m, k, seed = a; I = make_instance(subj, m, k, seed); ctx = EV.Ctx(I, seed); mod0 = M(TE.encode(I)); rows = []
    r = EV.evaluate(I, Wrap(TE.encode), ctx, cfg, seed * 13 + 1); rows.append(dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault="NONE", kind="clean", equivalent=False, **r))
    for j, f in enumerate(TF.FAULTS):
        mm = M(f["fn"](I)); eq = equivalent(mod0, mm, I); rec = dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault=f["id"], kind=f["kind"], equivalent=eq)
        if not eq: rec.update(EV.evaluate(I, Wrap(f["fn"]), ctx, cfg, seed * 13 + 100 + j))
        rows.append(rec)
    return rows
if __name__ == "__main__":
    jobs = [(s, m, k, 1500000 + 1000 * (m * 10 + k) + i) for s in ["S1", "S2", "S3"] for k in (2, 3, 4) for m in (2, 3, 4, 5, 6) if m * k <= 16 for i in range(3)]
    with Pool(2) as p: res = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame([x for rr in res for x in rr]); df.to_csv("results/thirdparty.csv", index=False)
    Ms = ["QUENTRA_SPEC", "QUENTRA_SPEC_MR", "QUENTRA_E", "PSC", "WF", "EMR_any", "MR_any", "ECO", "QUENTRA_noref", "QUENTRA", "REFBFP", "REFBF", "OOV", "RANDT"]
    n = df[df.fault == "NONE"]; print(f"FALSE ALARM pct on correct third-party encoder (N={len(n)}):"); print({m: round(float(n[m].astype(float).mean() * 100), 1) for m in Ms})
    print("EMR sub-checks:", {c: round(float(n[c].astype(float).mean() * 100), 1) for c in n.columns if c.startswith("EMR_") or c.startswith("MR") and len(c) == 3})
    print("false alarm by subject (QUENTRA_E, MR_any, QUENTRA_noref):\n", n.groupby("subject")[["QUENTRA_E", "MR_any", "QUENTRA_noref"]].mean().mul(100).round(1).to_string())
    d = df[(df.fault != "NONE") & (~df.equivalent)]
    t = d.groupby("fault")[Ms].apply(lambda x: (x.astype(float).mean() * 100).round(1)); t.insert(0, "N", d.groupby("fault").size()); t.loc["ALL"] = [len(d)] + [round(d[m].astype(float).mean() * 100, 1) for m in Ms]
    print(t.to_string()); t.to_csv("tables/thirdparty_detection.csv"); print("equivalent share:", {k: round(v, 2) for k, v in df[df.fault != "NONE"].groupby("fault").equivalent.mean().items() if v > 0})
