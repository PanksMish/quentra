"""Sanity check only (run before handing back): every fault runs, returns a Model of correct shape, and is not trivially identical to the clean encoder."""
import sys, importlib, numpy as np
from encoder_clean import encode, make_instance
mod = importlib.import_module(sys.argv[1] if len(sys.argv) > 1 else "faults")
Is = [make_instance(s, m, k, 7) for s in ("S1", "S2", "S3") for (m, k) in [(3, 2), (3, 3), (4, 3), (5, 3)]]
ids = [f["id"] for f in mod.FAULTS]; assert len(ids) == len(set(ids)), "duplicate ids"
for f in mod.FAULTS:
    ok = True; diff = 0
    for I in Is:
        try:
            a, b = encode(I), f["fn"](I); n = I.n
            assert b.h.shape == (n,) and b.J.shape == (n, n) and np.allclose(b.J, b.J.T) and np.allclose(np.diag(b.J), 0), "bad shape/symmetry"
            X = (np.random.default_rng(0).random((200, n)) < .3).astype(float)
            diff += int(np.max(np.abs(a.E(X) - b.E(X))) > 1e-9)
        except Exception as e: ok = False; print(f["id"], "ERROR", type(e).__name__, e); break
    print(f["id"], "ok" if ok else "FAIL", f"differs from clean on {diff}/{len(Is)} instances")
