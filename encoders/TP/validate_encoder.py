"""Sanity check: your encoder (encoder.py: encode, utility) is a valid QUBO of your own utility.
For small instances: (1) the global minimiser of E over ALL binary vectors is one-hot feasible; (2) it equals the argmax of utility over one-hot selections."""
import numpy as np, itertools
from instances import make_instance
from encoder import encode, utility
bad = 0
for s in ("S1", "S2", "S3"):
    for (m, k) in [(2, 2), (3, 2), (3, 3), (4, 3), (2, 4)]:
        I = make_instance(s, m, k, 11); mod = encode(I); n = I.n
        X = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1).astype(float); E = mod.E(X); a = X[np.argmin(E)]
        feas = all(a[b].sum() == 1 for b in I.blocks())
        F = np.array([x for x in X if all(x[b].sum() == 1 for b in I.blocks())]); u = np.asarray(utility(I, F), float)
        same = np.allclose(F[np.argmax(u)], a) or abs(u.max() - float(np.asarray(utility(I, a[None, :]))[0])) < 1e-9
        ok = feas and same and mod.h.shape == (n,) and mod.J.shape == (n, n) and np.allclose(mod.J, mod.J.T) and np.allclose(np.diag(mod.J), 0)
        bad += not ok; print(s, m, k, "ok" if ok else f"FAIL feasible={feas} argmax_match={same}")
print("ALL OK" if not bad else f"{bad} FAILURES")
