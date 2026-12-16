"""Run this the moment Afraz's sheet arrives.

    python3 scripts/analyse_coding.py coding/rater2_afraz.csv coding/rater1_shravani.csv

Outputs:
  tables/kappa_report.txt          kappa on is_fault and category, agreement matrix
  tables/resolution_worksheet.csv  every disagreement, both labels, both notes, subject, url
  tables/resolved_fault_set.csv    rows both coders called Y (the agreed fault set, pre-resolution)
  tables/taxonomy_coverage.txt     which categories the new set needs that RQ1 does not yet reproduce
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd

CAT = {"F0": "other encoding fault", "F1": "penalty magnitude/weight", "F2": "constraint wrong",
       "F3": "sign/direction", "F4": "normalisation/scaling", "F5": "variable mapping/order",
       "F6": "constant offset", "F7": "form conversion"}


def kappa(a, b):
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    cats = sorted(set(a) | set(b))
    if len(cats) < 2: return float("nan"), None
    ix = {c: i for i, c in enumerate(cats)}
    M = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b): M[ix[x], ix[y]] += 1
    N = M.sum(); po = np.trace(M) / N; pe = float((M.sum(1) / N) @ (M.sum(0) / N))
    k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return k, pd.DataFrame(M.astype(int), index=cats, columns=cats)


def interp(k):
    return ("poor" if k < 0.40 else "moderate" if k < 0.60 else "substantial" if k < 0.80 else "strong")


if __name__ == "__main__":
    DEF = ["coding/rater2_afraz.csv", "coding/rater1_shravani.csv"]
    f1, f2 = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else DEF
    n1 = os.path.basename(f1).split("_")[0]; n2 = os.path.basename(f2).split("_")[0]
    A = pd.read_csv(f1).set_index("id"); B = pd.read_csv(f2).set_index("id")
    os.makedirs("tables", exist_ok=True)
    norm = lambda s: s.astype(str).str.strip().str.upper().replace({"NAN": "", "NONE": ""})
    j = A.join(B, lsuffix="_1", rsuffix="_2", how="inner")
    for c in ("is_fault_1", "is_fault_2", "category_1", "category_2"): j[c] = norm(j[c])

    blank = (j.is_fault_1 == "") | (j.is_fault_2 == "")
    if blank.any():
        print(f"WARNING: {int(blank.sum())} rows unlabelled by one coder; excluded. ids {list(j[blank].index)}")
        j = j[~blank]

    k1, M1 = kappa(j.is_fault_1, j.is_fault_2)
    agree = 100 * float((j.is_fault_1 == j.is_fault_2).mean())
    both = j[(j.is_fault_1 == "Y") & (j.is_fault_2 == "Y")]
    k2, M2 = kappa(both.category_1, both.category_2) if len(both) >= 2 else (float("nan"), None)

    L = []
    L.append(f"coders: 1 = {n1} ({f1}),  2 = {n2} ({f2})")
    L.append(f"rows coded by both: {len(j)}\n")
    L.append("STEP 1 — is_fault (Y/N)")
    L.append(f"  Cohen's kappa  {k1:.3f}   ({interp(k1)})")
    L.append(f"  raw agreement  {agree:.1f}%")
    L.append(f"  coder 1 Y: {int((j.is_fault_1=='Y').sum())}    coder 2 Y: {int((j.is_fault_2=='Y').sum())}")
    L.append(f"  both Y: {len(both)}    both N: {int(((j.is_fault_1=='N')&(j.is_fault_2=='N')).sum())}")
    L.append("\n  agreement matrix (rows coder 1, cols coder 2)")
    L.append(M1.to_string(line_width=200) if M1 is not None else "  n/a")
    L.append(f"\nSTEP 2 — category, on the {len(both)} rows both called Y")
    if M2 is not None:
        L.append(f"  Cohen's kappa  {k2:.3f}   ({interp(k2)})")
        L.append(f"  raw agreement  {100*float((both.category_1==both.category_2).mean()):.1f}%")
        L.append("\n  agreement matrix"); L.append(M2.to_string(line_width=200))
    else:
        L.append("  too few rows")
    dis = j[j.is_fault_1 != j.is_fault_2]
    L.append(f"\nDISAGREEMENTS on is_fault: {len(dis)}")
    d1 = int(((dis.is_fault_1=='Y')).sum())
    L.append(f"  coder 1 Y / coder 2 N: {d1}      coder 1 N / coder 2 Y: {len(dis)-d1}")
    L.append("  (a lopsided split means a systematic calibration difference, not noise — say so in the paper)")
    unsure1 = int(j.note_1.astype(str).str.strip().str.startswith('?').sum())
    unsure2 = int(j.note_2.astype(str).str.strip().str.startswith('?').sum())
    L.append(f"\nrows flagged '?': coder 1 {unsure1}, coder 2 {unsure2}")
    ovl = int((j.note_1.astype(str).str.strip().str.startswith('?') & (j.is_fault_1 != j.is_fault_2)).sum())
    L.append(f"disagreements that coder 1 had flagged '?': {ovl} of {len(dis)}")
    rule_r = int(j.note_1.astype(str).str.strip().str.upper().str.startswith('R').sum())
    L.append(f"rows coder 1 attributed to Rule R: {rule_r}")
    open("tables/kappa_report.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    cols = [c for c in ("repo_1", "sha_1", "subject_1", "url_1") if c in j]
    W = dis[cols + ["is_fault_1", "category_1", "note_1", "is_fault_2", "category_2", "note_2"]].copy()
    W.columns = [c.replace("_1", "").replace("_2", "_other") if c in cols else c for c in W.columns]
    W["resolved_is_fault"] = ""; W["resolved_category"] = ""; W["resolution_note"] = ""
    W.to_csv("tables/resolution_worksheet.csv")
    agreed = both[cols + ["category_1", "category_2", "note_1", "note_2"]].copy()
    agreed.to_csv("tables/resolved_fault_set.csv")

    # does the agreed fault set need taxonomy coverage RQ1 does not yet reproduce?
    from quentra.thirdparty import FAULTS, ORIGIN
    old = pd.read_csv("mining/labelled_faults.csv")
    have = set(old.category.unique())
    new = set(both.category_1.unique()) | set(both.category_2.unique()); new.discard("")
    T = [f"reproduced fault variants in quentra/thirdparty.py: {len(FAULTS)}  -> {FAULTS}",
         f"categories in the ORIGINAL 13-fault set: {sorted(have)}",
         f"categories in the newly agreed set:      {sorted(new)}",
         f"\nNEW categories not present in the original set: {sorted(new - have) or 'none'}"]
    if new - have:
        T.append("\nACTION: RQ1 claims the technique reproduces real mined faults. Each new category needs either")
        T.append("a reproduced variant in quentra/thirdparty.py (then re-run scripts/rq1_reproduce.py), or an")
        T.append("explicit sentence saying it was found in the wild but not reproduced, and why.")
        for c in sorted(new - have): T.append(f"  {c}: {CAT.get(c,'?')}")
    else:
        T.append("\nNo new categories. The existing reproduced variants still cover the agreed set; RQ1 needs")
        T.append("only its counts updated, not a re-run.")
    open("tables/taxonomy_coverage.txt", "w").write("\n".join(T) + "\n")
    print("\n" + "\n".join(T))
    print("\nwrote tables/kappa_report.txt, resolution_worksheet.csv, resolved_fault_set.csv, taxonomy_coverage.txt")
