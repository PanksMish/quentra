"""15 faulty variants of the rank-based encoder."""
import numpy as np
from instances import COST
from model import Model
import encoder as E


def _scores(I, invert=True, per_block=False, denom_shift=0, weights=None, only_invert_first=False):
    n = I.n
    s = np.zeros(n)
    om = I.omega if weights is None else weights
    for q in range(I.Q):
        col = I.v[:, q]
        if per_block:
            pct = np.zeros(n)
            for b in I.blocks():
                c = col[b]; pct[b] = (c[None, :] < c[:, None]).sum(axis=1) / max(len(b) - 1, 1)
        else:
            pct = (col[None, :] < col[:, None]).sum(axis=1) / max(n - 1 + denom_shift, 1)
        do_inv = invert and (I.types[q] == COST) and (not only_invert_first or q == 0)
        if do_inv: pct = 1.0 - pct
        s += om[q] * pct
    return s


def _build(I, score=None, alpha=None, lam_mul=1.0, within=2.0, lin_pen=1.0, e0=True,
           gamma_sign=1.0, upper_only=False):
    sc = E._rank_scores(I) if score is None else score
    a = I.alpha if alpha is None else alpha
    w = a * I.r + I.beta * sc
    lam = E._penalty_weight(I, a * I.r + I.beta * E._rank_scores(I)) * lam_mul
    h = -w - lin_pen * lam
    J = -gamma_sign * I.gamma * I.c
    if upper_only: J = np.triu(J)
    for b in I.blocks():
        J[np.ix_(b, b)] += within * lam
    np.fill_diagonal(J, 0.0)
    return Model(h=h, J=J, e0=(lam * I.m if e0 else 0.0), kappa=0.0, lam=lam, sizes=list(I.sizes))


def fault_01(I): return _build(I, score=_scores(I, invert=False))
def fault_02(I): return _build(I, score=_scores(I, weights=np.ones(I.Q) / I.Q))
def fault_03(I): return _build(I, score=_scores(I, denom_shift=-(I.n - 1) + max(I.sizes)))
def fault_04(I): return _build(I, score=_scores(I, per_block=True))
def fault_05(I): return _build(I, lam_mul=0.2)
def fault_06(I): return _build(I, within=1.0)
def fault_07(I):
    m = _build(I); b = I.blocks()[-1]; m.h[b] = np.roll(m.h[b], 1); return m
def fault_08(I): return _build(I, upper_only=True)
def fault_09(I): return _build(I, score=_scores(I, weights=I.omega[::-1].copy()))
def fault_10(I): return _build(I, gamma_sign=-1.0)
def fault_11(I): return _build(I, lin_pen=2.0)
def fault_12(I): return _build(I, score=np.round(E._rank_scores(I), 1))
def fault_13(I): return _build(I, alpha=0.0, upper_only=True)
def fault_14(I): return _build(I, score=_scores(I, only_invert_first=True), within=1.0)
def fault_15(I):
    m = _build(I, e0=False)
    i, j = I.D[0]; bi, bj = I.blocks()[i], I.blocks()[j]
    m.J[np.ix_(bi, bj)] *= 2.0; m.J[np.ix_(bj, bi)] *= 2.0
    return m


FAULTS = [
    dict(id="F01", fn=fault_01, kind="single", description="cost attributes not inverted (lower cost scores lower)"),
    dict(id="F02", fn=fault_02, kind="single", description="attribute weights omega ignored; plain mean of ranks"),
    dict(id="F03", fn=fault_03, kind="single", description="rank percentile divided by block size k instead of n-1 (scores inflated ~n/k, unbalances against compat/relevance)"),
    dict(id="F04", fn=fault_04, kind="single", description="ranks computed within each block instead of across the instance"),
    dict(id="F05", fn=fault_05, kind="single", description="penalty weight lam scaled by 0.2 (too small to enforce one-hot)"),
    dict(id="F06", fn=fault_06, kind="single", description="intra-block coupling lam instead of 2*lam (factor 2 dropped)"),
    dict(id="F07", fn=fault_07, kind="single", description="off-by-one: last block's linear terms rolled by one candidate"),
    dict(id="F08", fn=fault_08, kind="single", description="compatibility coupling kept in upper triangle only (J not symmetric)"),
    dict(id="F09", fn=fault_09, kind="single", description="attribute weight vector reversed (omega indexed from the wrong end)"),
    dict(id="F10", fn=fault_10, kind="single", description="sign of compatibility term flipped"),
    dict(id="F11", fn=fault_11, kind="single", description="penalty linear term -2*lam instead of -lam (square expansion error)"),
    dict(id="F12", fn=fault_12, kind="single", description="scores rounded to 1 decimal (numerical truncation)"),
    dict(id="F13", fn=fault_13, kind="compound", description="relevance (alpha) dropped AND compat upper triangle only"),
    dict(id="F14", fn=fault_14, kind="compound", description="only first cost attribute inverted AND intra-block coupling lam not 2*lam"),
    dict(id="F15", fn=fault_15, kind="compound", description="first dependency edge coupling doubled AND e0 dropped"),
]
