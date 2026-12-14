"""RQ5 — device-precision faults: encodings that are mathematically correct but fail at hardware coefficient precision.

    python3 scripts/run_precision.py
Writes results/precision.csv, tables/precision_breaks.csv, tables/precision_oracle.csv.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from quentra.core import (make_instance, Encoder, Model, _obj_part, XF, prec_checks, device_grid,
                          psc_exhaustive_kill, wf_audit_pass, emr_checks)

BITS = (4, 6, 8, 12, 16)          # 4-5 bits ~ analog annealer; 8-16 ~ digital/simulated backends
MULTS = (1, 10, 100, 1000)        # penalty weight inflation; the encoding stays correct in exact arithmetic


def scaled(I, mult):
    """Correct encoder with the one-hot penalty weight multiplied by `mult`. PSC/WF/EMR/ECO all pass."""
    m = Encoder()(I); lam2 = m.lam * mult
    fh, fJ, _ = _obj_part(m); h = fh - lam2; J = fJ.copy()
    for b in I.blocks(): J[np.ix_(b, b)] += 2.0 * lam2
    np.fill_diagonal(J, 0.0)
    return Model(h, J, lam2 * I.m, 0.0, lam2, list(I.sizes))


if __name__ == "__main__":
    rows = []
    for subj in ("S1", "S2", "S3"):
        for (m, k) in [(3, 3), (4, 3), (2, 4), (3, 4), (4, 4), (5, 3)]:
            for s in range(3):
                I = make_instance(subj, m, k, 2300000 + (m * 10 + k) * 7 + s); X = XF(I)
                true_opt = int(np.argmin(Encoder()(I).E(X)))
                for mult in MULTS:
                    mod = scaled(I, mult)
                    cls = dict(PSC=psc_exhaustive_kill(mod, I), WF=not wf_audit_pass(mod, I),
                               EMR=any(emr_checks(lambda J_: scaled(J_, mult), I, mod, np.random.default_rng(7)).values()))
                    for bits in BITS:
                        mq, _ = device_grid(mod, bits)
                        broken = int(np.argmin(mq.E(X))) != true_opt
                        p = prec_checks(mod, I, bits)
                        rows.append(dict(subject=subj, m=m, k=k, seed=s, mult=mult, bits=bits,
                                         broken=broken, **{k2: v for k2, v in p.items()}, **cls))
    d = pd.DataFrame(rows); os.makedirs("results", exist_ok=True); os.makedirs("tables", exist_ok=True)
    d.to_csv("results/precision.csv", index=False)

    t = d.groupby(["bits", "mult"]).broken.mean().mul(100).round(1).unstack("mult")
    t.to_csv("tables/precision_breaks.csv")
    print("% of CORRECT encodings whose feasible optimum is lost at `bits` coefficient precision")
    print("(columns: penalty weight inflated by this factor; the encoding stays valid in exact arithmetic)\n")
    print(t.to_string(), "\n")

    out = []
    for name in ("PREC_DET", "PREC_SOUND", "PSC", "WF", "EMR"):
        tp = int((d[name] & d.broken).sum()); fp = int((d[name] & ~d.broken).sum())
        fn = int((~d[name] & d.broken).sum()); tn = int((~d[name] & ~d.broken).sum())
        out.append(dict(oracle=name, detection=round(100 * tp / max(tp + fn, 1), 1),
                        false_alarm=round(100 * fp / max(fp + tn, 1), 1), TP=tp, FP=fp, FN=fn, TN=tn))
    T = pd.DataFrame(out); T.to_csv("tables/precision_oracle.csv", index=False)
    print("detecting those breaks (ground truth = feasible optimum changes under quantisation)\n")
    print(T.to_string(index=False))
    print(f"\nmedian dynamic range required: {d.groupby('mult').PRECISION_RATIO.median().round(0).to_dict()}")
