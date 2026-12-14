"""Robustness analyses added in the November 2026 review round.

Writes tables/relation_ablation.csv   per-relation firing and unique catches, by suite
       tables/dynamic_range.csv       break rate by dynamic-range quintile, and the rho>2^b rule
       tables/prec_tightness.csv      how much PREC-SOUND over-warns, by bit depth
       tables/operator_bootstrap.csv  cluster bootstrap over operators rather than instances

Run from the repository root:  python3 scripts/analyse_robustness.py
"""
import numpy as np, pandas as pd

SUITES = {"design":   ["PEN","CDR","CRH","SGN","DIR","AGG","NRM","WGT","IDX","OFF","ISG"],
          "heldoutA": ["ZSC","DPR","CLP","SWP","DBL"],
          "unseenB":  ["SQR","OMN","RLS","BIA","CPW","TRP"]}


def relation_ablation(d):
    rel = [c for c in d.columns if c.startswith("EMR_") and c not in ("EMR_any", "EMR_any1")]
    out = []
    for nm, ops in SUITES.items():
        u = d[d.op.isin(ops) & ~d.equivalent.astype(bool)]
        for r in rel:
            fires = u[r].astype(bool).values
            others = np.zeros(len(u), bool)
            for q in rel:
                if q != r:
                    others |= u[q].astype(bool).values
            out.append({"suite": nm, "relation": r.replace("EMR_", ""), "n": len(u),
                        "fires_pct": round(100 * fires.mean(), 1),
                        "unique": int((fires & ~others).sum())})
    return pd.DataFrame(out)


def dynamic_range(p):
    p = p.copy(); p["broken"] = p.broken.astype(bool)
    q = p[p.bits == 8].copy()
    q["bin"] = pd.qcut(np.log10(q.PRECISION_RATIO), 5, duplicates="drop")
    t = (q.groupby("bin", observed=True)
           .agg(n=("broken", "size"), rho_median=("PRECISION_RATIO", "median"),
                broken_pct=("broken", lambda s: 100 * s.mean())).reset_index(drop=True))
    t["quintile"] = range(1, len(t) + 1)
    rule = [{"bits": int(b),
             "broken_pct": round(100 * g.broken.mean(), 1),
             "rule_agreement_pct": round(100 * ((g.PRECISION_RATIO > 2 ** b) == g.broken).mean(), 1)}
            for b, g in p.groupby("bits")]
    return t.round(1), pd.DataFrame(rule)


def prec_tightness(p):
    p = p.copy(); p["broken"] = p.broken.astype(bool)
    g = p.groupby("bits").agg(n=("broken", "size"),
                              broken_pct=("broken", lambda s: 100 * s.mean()),
                              warned_pct=("PREC_SOUND", lambda s: 100 * s.astype(bool).mean()))
    g["over_warn_pp"] = (g.warned_pct - g.broken_pct)
    return g.round(1).reset_index()


def operator_bootstrap(d, cols=("QUENTRA_noref", "QUENTRA_E", "REFBFP"), R=4000, seed=0):
    u = d[d.op.isin(SUITES["unseenB"]) & ~d.equivalent.astype(bool)].copy()
    for c in cols:
        u[c] = u[c].astype(bool)
    ops = sorted(u.op.unique())
    by_op = {o: u[u.op == o] for o in ops}
    rng = np.random.default_rng(seed)
    rows = []
    for c in cols:
        draws = [100 * pd.concat([by_op[o] for o in rng.choice(ops, len(ops), True)])[c].mean()
                 for _ in range(R)]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append({"technique": c, "point": round(100 * u[c].mean(), 1),
                     "op_ci_lo": round(lo, 1), "op_ci_hi": round(hi, 1), "n_operators": len(ops)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv("results/real_wsdream_mr.csv")
    p = pd.read_csv("results/precision.csv")

    ra = relation_ablation(d);        ra.to_csv("tables/relation_ablation.csv", index=False)
    dr, rule = dynamic_range(p)
    dr.to_csv("tables/dynamic_range.csv", index=False)
    rule.to_csv("tables/dynamic_range_rule.csv", index=False)
    pt = prec_tightness(p);           pt.to_csv("tables/prec_tightness.csv", index=False)
    ob = operator_bootstrap(d);       ob.to_csv("tables/operator_bootstrap.csv", index=False)

    for nm, t in (("relation ablation", ra), ("dynamic range", dr), ("rho>2^b rule", rule),
                  ("prec-sound tightness", pt), ("operator bootstrap", ob)):
        print(f"\n=== {nm} ===\n{t.to_string(index=False)}")
