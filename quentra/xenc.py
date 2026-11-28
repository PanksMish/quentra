"""XENC — cross-encoding differential oracle (penalty QUBO vs XY-subspace encoding).

The ring XY mixer preserves the one-hot subspace, so feasibility is enforced by the evolution operator
rather than by a penalty term. The same composition problem therefore admits two structurally different
encodings of the same objective, and they can be compared against each other with no reference implementation.

For a feasible assignment the penalty contributes a constant, so the XY branch's ranking of feasible
solutions is independent of the penalty structure entirely. A fault confined to the penalty — a weight too
small, a malformed expansion, a wrong within-block coupling, a dropped linear penalty term — therefore moves
the penalty branch's answer and leaves the XY branch's answer untouched. A fault in the objective coefficients
moves both branches identically and produces no disagreement.

XENC is consequently a *diagnostic* rather than a detector: a disagreement localises the fault to the penalty
structure. There is no classical analogue, because no classical solver enforces a constraint through the
dynamics instead of the objective.
"""
import numpy as np
from .core import Model, Inst, XF, Xall, exact_min


def xenc_exact(mod: Model, I: Inst) -> dict:
    """Exact form: compare the unconstrained minimiser against the feasible-subspace minimiser."""
    XA = Xall(I.n); EA = mod.E(XA)
    xp = XA[int(np.argmin(EA))]                      # penalty branch: minimise over all binaries
    XFe = XF(I); EF = mod.E(XFe)
    xq = XFe[int(np.argmin(EF))]                     # XY branch: minimise over the one-hot subspace
    feasible = all(abs(xp[list(b)].sum() - 1.0) < 1e-9 for b in I.blocks())
    return {"XENC": bool(not np.allclose(xp, xq)),
            "XENC_INFEASIBLE": bool(not feasible),
            "XENC_GAP": float(abs(mod.E(xp[None, :])[0] - mod.E(xq[None, :])[0]))}


def xenc_sampled(mod: Model, I: Inst, rng, p: int = 3, R: int = 8, S: int = 512) -> dict:
    """Sampled form: QAOA-P on the penalty QUBO against QAOA-XY on the one-hot subspace."""
    from .solvers import qaoa_runs
    xp = qaoa_runs(mod, "QAOA-P", p, R, S, rng)
    xq = qaoa_runs(mod, "QAOA-XY", p, R, S, rng)
    bp = xp[int(np.argmin(mod.E(xp)))]; bq = xq[int(np.argmin(mod.E(xq)))]
    feasible = all(abs(bp[list(b)].sum() - 1.0) < 1e-9 for b in I.blocks())
    return {"XENC_S": bool(not np.allclose(bp, bq)), "XENC_S_INFEASIBLE": bool(not feasible)}
