"""Classification metrics, ablation and statistical comparison on the measured-QoS data.

    python3 scripts/analyse_real_metrics.py
Writes tables/real_metrics.csv, real_ablation.csv, real_stats.csv, real_per_operator.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

SRC = "results/real_wsdream_mr.csv"
METH = {"QUENTRA": "QUENTRA (full, uses reference)", "QUENTRA_noref": "QUENTRA (reference-free)",
        "QUENTRA_E": "QUENTRA-E (no reference, no solver)", "REFBFP": "REFBF+", "REFBF": "REFBF",
        "OOV": "OOV", "RANDT": "RANDT", "DIFFQ": "DIFFQ", "MORPHQ": "MORPHQ"}
ABL = {"PSC": "PSC", "WF": "WF", "EMR_any": "EMR", "MR_any": "MR", "ECO": "ECO",
       "QUENTRA_E": r"QUENTRA-E (PSC$\cup$WF$\cup$EMR)", "QUENTRA_noref": r"QUENTRA-NR (E$\cup$MR)",
       "QUENTRA": r"QUENTRA (NR$\cup$ECO)"}
B = lambda d, c: d[c].astype(str).str.upper().isin(["TRUE", "1"]).values.astype(float)


import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from run_real import boot_ratio  # one estimator for the detection intervals


def boot(pos, neg, col, B_=2000, seed=7):   # must match run_real.boot_ratio, or the two
                                            # tables report different CIs for one quantity
    """recall, precision, F1, MCC, Youden J, FAR with 95% CI, resampling instances."""
    rng = np.random.default_rng(seed)
    gp = pos.groupby("seed"); gn = neg.groupby("seed")
    tp_i = gp[col].apply(lambda s: B_(None) if False else s.astype(str).str.upper().isin(["TRUE","1"]).sum()).values.astype(float)
    np_i = gp.size().values.astype(float)
    fp_i = gn[col].apply(lambda s: s.astype(str).str.upper().isin(["TRUE","1"]).sum()).values.astype(float)
    nn_i = gn.size().values.astype(float)

    def metrics(tp, fn, fp, tn):
        rec = tp / max(tp + fn, 1e-9); prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
        spec = tn / max(tn + fp, 1e-9)
        return np.array([rec, prec, f1, mcc, rec + spec - 1, fp / max(fp + tn, 1e-9)]) * 100

    TP, NP, FP, NN = tp_i.sum(), np_i.sum(), fp_i.sum(), nn_i.sum()
    point = metrics(TP, NP - TP, FP, NN - FP)
    idx = rng.integers(0, len(tp_i), (B_, len(tp_i))); jdx = rng.integers(0, len(fp_i), (B_, len(fp_i)))
    bs = np.array([metrics(tp_i[i].sum(), np_i[i].sum() - tp_i[i].sum(), fp_i[j].sum(), nn_i[j].sum() - fp_i[j].sum())
                   for i, j in zip(idx, jdx)])
    lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
    return point, lo, hi


def a12(x, y):
    n = 0.0
    for a in x: n += (a > y).sum() + 0.5 * (a == y).sum()
    return n / (len(x) * len(y))


if __name__ == "__main__":
    d = pd.read_csv(SRC); d["isequiv"] = d.equivalent.astype(str).str.upper().isin(["TRUE", "1"])
    os.makedirs("tables", exist_ok=True)
    names = ["Recall", "Precision", "F1", "MCC", "Youden J", "False-alarm rate"]

    # ---- metrics, unseen B
    rows = []
    s = d[d.suite == "Unseen B"]; pos = s[(s.op != "NONE") & (~s.isequiv)]; neg = s[s.op == "NONE"]
    for c, lab in METH.items():
        p, lo, hi = boot(pos, neg, c)
        rows.append(dict(method=lab, **{n: f"{p[i]:.1f} [{lo[i]:.1f}, {hi[i]:.1f}]" for i, n in enumerate(names)}))
    T = pd.DataFrame(rows); T.to_csv("tables/real_metrics.csv", index=False)
    print("CLASSIFICATION METRICS — measured QoS, unseen B (N=%d faults, %d clean)\n" % (len(pos), len(neg)))
    print(T.to_string(index=False))

    # ---- ablation across suites
    arows = []
    for c, lab in ABL.items():
        r = {"component": lab}
        for su in ("Design operators", "Held-out A", "Unseen B"):
            x = d[d.suite == su]; px = x[(x.op != "NONE") & (~x.isequiv)]; nx = x[x.op == "NONE"]
            # The detection interval must come from the same estimator as Table 6, or the two
            # tables print different intervals for the same quantity. boot_ratio is that estimator.
            pxb = px.copy(); pxb[c] = pxb[c].astype(str).str.upper().isin(["TRUE", "1"])
            est, lo_, hi_ = boot_ratio(pxb, [c])[c]
            p, _, _ = boot(px, nx, c, B_=1000)
            r[su] = f"{est:.1f} [{lo_:.1f}, {hi_:.1f}]"
            r[su + " FAR"] = f"{p[5]:.1f}"
        arows.append(r)
    A = pd.DataFrame(arows); A.to_csv("tables/real_ablation.csv", index=False)
    print("\nABLATION — detection %% [95%% CI] by oracle component\n")
    print(A[["component", "Design operators", "Held-out A", "Unseen B", "Unseen B FAR"]].to_string(index=False))

    # ---- statistics: QUENTRA-NR vs each baseline, per-instance detection rates, unseen B
    srows = []
    base = pos.groupby("seed").apply(lambda g: B(g, "QUENTRA_noref").mean(), include_groups=False).values
    for c, lab in METH.items():
        if c == "QUENTRA_noref": continue
        other = pos.groupby("seed").apply(lambda g: B(g, c).mean(), include_groups=False).values
        diff = base - other
        pv = wilcoxon(base, other).pvalue if np.any(diff != 0) else 1.0
        srows.append(dict(baseline=lab, n_instances=len(base), mean_diff_pp=round(100 * diff.mean(), 1),
                          A12=round(a12(base, other), 3), p=pv))
    S = pd.DataFrame(srows).sort_values("p")
    m = len(S); S["p_BH"] = np.minimum.accumulate((S.p.values * m / np.arange(1, m + 1))[::-1])[::-1]
    S.to_csv("tables/real_stats.csv", index=False)
    print("\nQUENTRA (reference-free) vs baselines — Wilcoxon, Vargha-Delaney A12, BH-corrected\n")
    print(S.to_string(index=False))

    # ---- per operator, unseen B
    P = pos.groupby("op").apply(lambda g: pd.Series({lab: round(100 * B(g, c).mean(), 1) for c, lab in METH.items()}),
                                include_groups=False)
    P.insert(0, "N", pos.groupby("op").size())
    P.to_csv("tables/real_per_operator.csv")
    print("\nPER OPERATOR — unseen B\n"); print(P.to_string())
