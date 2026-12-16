"""Re-aggregate tables/real_detection_mr.csv and real_by_operator_mr.csv from an existing raw run.

run_real.py writes both tables as it goes, from the METHODS list in force at the time. When a baseline is
added afterwards, the raw per-mutant file already carries its column but the aggregated tables do not. This
script re-derives them from results/real_wsdream_mr.csv, using the same bootstrap over instances that
run_real.py uses, so no experiment has to be repeated.

Run from the repository root:  python3 scripts/rebuild_detection_table.py
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_real import METHODS, LAB, boot_ratio  # noqa: E402

SRC = "results/real_wsdream_mr.csv"

if __name__ == "__main__":
    d = pd.read_csv(SRC)
    d["equivalent"] = d.equivalent.astype(bool)
    have = [m for m in METHODS if m in d]
    missing = [m for m in METHODS if m not in d]
    if missing:
        print("not present in the raw file, skipped:", ", ".join(missing))

    out = []
    for name in d.suite.unique():
        s = d[d.suite == name]
        pos = s[(s.op != "NONE") & (~s.equivalent)].copy()
        neg = s[s.op == "NONE"].copy()
        for c in have:
            pos[c] = pos[c].astype(bool)
            neg[c] = neg[c].astype(bool)
        P, N = boot_ratio(pos, have), boot_ratio(neg, have)
        for m in have:
            out.append(dict(suite=name, method=LAB.get(m, m), N=len(pos),
                            detection=round(P[m][0], 1), det_lo=round(P[m][1], 1), det_hi=round(P[m][2], 1),
                            false_alarm=round(N[m][0], 1), fa_lo=round(N[m][1], 1), fa_hi=round(N[m][2], 1)))
    T = pd.DataFrame(out)
    T.to_csv("tables/real_detection_mr.csv", index=False)

    pos_all = d[(d.op != "NONE") & (~d.equivalent)]
    O = pos_all.groupby(["suite", "op"])[have].agg(lambda s: 100.0 * s.astype(float).mean()).round(1)
    O.insert(0, "N", pos_all.groupby(["suite", "op"]).size())
    O.rename(columns=LAB).to_csv("tables/real_by_operator_mr.csv")

    print(T[T.suite.str.contains("Unseen")].to_string(index=False))
