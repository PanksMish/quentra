"""Self-check for scoring_spec.py — run this before you submit:  python3 validate_spec.py

It checks YOUR declaration against YOUR OWN utility function, nothing of ours. Specifically, for one-hot
selections it checks

    utility(I, X)  ==  alpha * (r . x)  +  beta * (score(I) . x)  +  gamma * sum_{pairs} c_ab x_a x_b

which is the objective given in the specification. If this fails, your score() is not the per-candidate score
your encoder actually uses — the usual causes are compatibility or the penalty leaking into score(), a
normalisation applied in one place and not the other, or a per-block rather than per-instance normalisation.

A pass here does not mean your encoder is correct; validate_encoder.py is what checks that.
"""
import numpy as np, itertools, sys
from instances import make_instance
try:
    from encoder import utility
    from scoring_spec import score
except ModuleNotFoundError as e:
    print(f"missing file: {e.name}.py"); sys.exit(1)

bad = 0
for s in ("S1", "S2", "S3"):
    for (m, k) in [(2, 2), (3, 2), (3, 3), (4, 3), (2, 4)]:
        I = make_instance(s, m, k, 11); n = I.n; blocks = I.blocks()
        X = np.array([[1.0 if a in sel else 0.0 for a in range(n)]
                      for sel in itertools.product(*[list(b) for b in blocks])])
        sc = np.asarray(score(I), dtype=float)
        if sc.shape != (n,):
            print(f"{s} {m}x{k}  FAIL  score(I) has shape {sc.shape}, expected ({n},)"); bad += 1; continue
        want = I.alpha * (X @ I.r) + I.beta * (X @ sc) + I.gamma * 0.5 * np.einsum("ij,ij->i", X @ I.c, X)
        got = np.asarray(utility(I, X), dtype=float).ravel()
        err = float(np.abs(got - want).max())
        # a constant difference across all selections is harmless (an offset in your utility, not in score)
        err_c = float(np.abs((got - want) - (got - want).mean()).max())
        ok = err_c < 1e-8
        if ok and err > 1e-8:
            print(f"{s} {m}x{k}  ok (constant offset {np.mean(got-want):+.4g} between utility and score; harmless)")
        else:
            print(f"{s} {m}x{k}  {'ok' if ok else f'FAIL  max deviation {err_c:.3g} over {len(X)} selections'}")
        bad += not ok
print("\nSPEC OK" if not bad else f"\n{bad} FAILURES — score() does not match the utility your encoder maximises")
