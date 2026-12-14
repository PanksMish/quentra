"""Validate the WS-DREAM files before running the experiment:  python3 scripts/check_real_data.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from quentra.realqos import DATA
EXP = {"rtMatrix.txt": (339, 5825), "tpMatrix.txt": (339, 5825)}
ok = True
print(f"data directory: {os.path.abspath(DATA)}")
for f in ("rtMatrix.txt", "tpMatrix.txt", "wslist.txt", "userlist.txt"):
    p = os.path.join(DATA, f)
    if not os.path.exists(p): print(f"  MISSING  {f}"); ok = False; continue
    print(f"  found    {f}  ({os.path.getsize(p)/1e6:.1f} MB)")
if not ok:
    print("\nDownload dataset1 from https://github.com/wsdream/wsdream-dataset and put the four .txt files there.")
    sys.exit(1)
for f, shape in EXP.items():
    M = np.loadtxt(os.path.join(DATA, f))
    frac = float((M > 0).mean())
    print(f"\n{f}: shape {M.shape} (expected {shape})   successful invocations {100*frac:.1f}%   "
          f"range [{M[M>0].min():.3f}, {M.max():.3f}]")
    if M.shape != shape: print(f"  WARNING: unexpected shape — check you have dataset1, not dataset2"); ok = False
    if frac < 0.5: print("  WARNING: fewer than half the entries are valid; -1 marks failed invocations")
from quentra.realqos import make_real_instance
I = make_real_instance("REAL", 4, 3, 1500000)
print(f"\nsample instance: m={I.m} blocks x k={I.sizes[0]}  n={I.n} variables  Q={I.Q} attributes  "
      f"dependency edges {len(I.D)}  compatibility nonzeros {int((I.c != 0).sum())}")
print(f"QoS column ranges: RT [{I.v[:,0].min():.3f}, {I.v[:,0].max():.3f}]  TP [{I.v[:,1].min():.3f}, {I.v[:,1].max():.3f}]")
print("\nOK — run:  python3 scripts/run_real.py" if ok else "\nFix the warnings above first.")
