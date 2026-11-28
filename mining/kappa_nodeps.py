"""Cohen's kappa between two coders. No sklearn needed.

usage:  python3 kappa.py coder1.csv coder2.csv
Both files need columns: id, is_fault, category.
"""
import sys, numpy as np, pandas as pd


def kappa(a, b):
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    cats = sorted(set(a) | set(b))
    if len(cats) < 2: return float("nan")
    idx = {c: i for i, c in enumerate(cats)}
    M = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b): M[idx[x], idx[y]] += 1
    N = M.sum(); po = np.trace(M) / N
    pe = float((M.sum(1) / N) @ (M.sum(0) / N))
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def agree(a, b): return 100.0 * np.mean(np.asarray(a, dtype=object) == np.asarray(b, dtype=object))


if __name__ == "__main__":
    f1, f2 = sys.argv[1], sys.argv[2]
    A, B = [pd.read_csv(f).set_index("id").fillna("") for f in (f1, f2)]
    for name, d in (("coder 1", A), ("coder 2", B)):
        miss = (d.is_fault.astype(str).str.strip() == "").sum()
        if miss: print(f"WARNING: {name} left {miss} rows of is_fault empty")
    j = A.join(B, lsuffix="_1", rsuffix="_2", how="inner")
    j["is_fault_1"] = j.is_fault_1.astype(str).str.strip().str.upper()
    j["is_fault_2"] = j.is_fault_2.astype(str).str.strip().str.upper()
    print(f"rows coded by both: {len(j)}\n")
    print(f"STEP 1  is_fault (Y/N)")
    print(f"  Cohen's kappa   {kappa(j.is_fault_1, j.is_fault_2):.3f}")
    print(f"  raw agreement   {agree(j.is_fault_1, j.is_fault_2):.1f}%")
    print(f"  coder 1 said Y  {(j.is_fault_1=='Y').sum()}     coder 2 said Y  {(j.is_fault_2=='Y').sum()}")
    y = j[(j.is_fault_1 == "Y") & (j.is_fault_2 == "Y")]
    print(f"\nSTEP 2  category (rows both coded Y, n={len(y)})")
    if len(y) >= 2:
        y1 = y.category_1.astype(str).str.strip().str.upper(); y2 = y.category_2.astype(str).str.strip().str.upper()
        print(f"  Cohen's kappa   {kappa(y1, y2):.3f}")
        print(f"  raw agreement   {agree(y1, y2):.1f}%")
    else:
        print("  too few rows for kappa")
    dis = j[j.is_fault_1 != j.is_fault_2]
    if len(dis):
        print(f"\nDISAGREEMENTS on is_fault ({len(dis)}) — resolve by discussion, but report the kappa above (pre-resolution)")
        for i, r in dis.iterrows():
            print(f"  id {i}  coder1={r.is_fault_1} coder2={r.is_fault_2}  {str(r.get('note_1',''))[:40]} | {str(r.get('note_2',''))[:40]}")
    dc = y[y.category_1.astype(str).str.strip().str.upper() != y.category_2.astype(str).str.strip().str.upper()] if len(y) else []
    if len(dc):
        print(f"\nDISAGREEMENTS on category ({len(dc)})")
        for i, r in dc.iterrows(): print(f"  id {i}  coder1={r.category_1} coder2={r.category_2}")
