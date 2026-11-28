"""15 faulty variants of encoder.py. Each fault_XX(I) -> Model; registry in FAULTS."""
import numpy as np
from instances import COST, MULT
from model import Model
import encoder as E


# ---------------------------------------------------------------- shared (faulty) pipeline
def _scores(I, log_mult=True, invert_cost=True, ddof=0, omega_mode="sum"):
    s = np.zeros(I.n)
    for q in range(I.Q):
        col = I.v[:, q].astype(float)
        if np.all(col > 0) and (log_mult or I.types[q] != MULT):
            col = np.log(col)
        sd = col.std(ddof=ddof)
        z = (col - col.mean()) / sd if sd > 0 else np.zeros_like(col)
        if I.types[q] == COST and invert_cost:
            z = -z
        om = {"sum": I.omega[q] / I.omega.sum(), "max": I.omega[q] / I.omega.max(),
              "uniform": 1.0 / I.Q}[omega_mode]
        s += om * (1.0 / (1.0 + np.exp(-z)))
    return s


def _ising(I, w, lam, *, edges="D", pen_pairs="all", skip_last_block=False, pen_const=True,
           compat_scale=1.0, keep_off=True):
    n = I.n
    hs = np.zeros(n); Js = np.zeros((n, n)); off = 0.0
    hs -= w / 2; off -= w.sum() / 2
    C = I.c.copy()
    if edges == "chain":                      # assumes dependency graph is a chain
        k = I.sizes[0]; Cc = np.zeros_like(C)
        for i in range(I.m - 1):
            sl, sn = slice(i * k, (i + 1) * k), slice((i + 1) * k, (i + 2) * k)
            Cc[sl, sn] = C[sl, sn]; Cc[sn, sl] = C[sn, sl]
        C = Cc
    g = I.gamma * compat_scale
    hs -= g / 4 * C.sum(1); Js -= g / 4 * C
    if keep_off:
        off -= g / 4 * (C.sum() / 2)
    blocks = I.blocks()[:-1] if skip_last_block else I.blocks()
    for b in blocks:
        k = len(b)
        if pen_const:
            off += lam / 4 * ((k - 2) ** 2 + k)
        hs[b] += lam * (k - 2) / 2
        if pen_pairs == "all":
            Js[np.ix_(b, b)] += lam / 2
        else:                                 # adjacent pairs only
            for a in range(len(b) - 1):
                Js[b[a], b[a + 1]] += lam / 2; Js[b[a + 1], b[a]] += lam / 2
    np.fill_diagonal(Js, 0.0)
    return hs, Js, off


def _make(I, *, score_kw=None, w_fn=None, lam_fn=None, ising_kw=None, conv=E.to_qubo, post=None):
    s = _scores(I, **(score_kw or {}))
    w = w_fn(I, s) if w_fn else I.alpha * I.r + I.beta * s
    lam = lam_fn(I, w) if lam_fn else E.penalty_weight(I, w)
    h, J, e0 = conv(*_ising(I, w, lam, **(ising_kw or {})))
    if post: h, J, e0 = post(I, h, J, e0)
    return Model(h, J, float(e0), 0.0, float(lam), list(I.sizes))


# ---------------------------------------------------------------- the 15 faults
def fault_01(I):   # cost attributes not inverted (treated as benefit)
    return _make(I, score_kw=dict(invert_cost=False))

def fault_02(I):   # multiplicative attributes z-scored on raw values, not log values
    return _make(I, score_kw=dict(log_mult=False))

def fault_03(I):   # sample std (ddof=1) instead of population std
    return _make(I, score_kw=dict(ddof=1))

def fault_04(I):   # attribute weights normalised by max(omega) instead of sum(omega)
    return _make(I, score_kw=dict(omega_mode="max"))

def fault_05(I):   # relevance term alpha*r dropped from the linear weights
    return _make(I, w_fn=lambda I, s: I.beta * s)

def fault_06(I):   # penalty weight = max|w|: no strict margin, compatibility row-sums ignored (too small)
    return _make(I, lam_fn=lambda I, w: float(np.max(np.abs(w))))

def fault_07(I):   # constant lam*(k-2)^2/4-type offset of the one-hot penalty omitted
    return _make(I, ising_kw=dict(pen_const=False))

def fault_08(I):   # one-hot cross terms only between neighbouring candidates (a, a+1)
    return _make(I, ising_kw=dict(pen_pairs="adjacent"))

def fault_09(I):   # loop over blocks stops early: last block has no one-hot penalty
    return _make(I, ising_kw=dict(skip_last_block=True))

def fault_10(I):   # QoS/relevance weights reversed inside each block, compatibility indexing not
    def w_fn(I, s):
        w = I.alpha * I.r + I.beta * s
        out = w.copy()
        for b in I.blocks(): out[b] = w[b][::-1]
        return out
    return _make(I, w_fn=w_fn)

def fault_11(I):   # only upper triangle of J filled (not symmetrised); E uses 0.5 x^T J x
    def post(I, h, J, e0): return h, np.triu(J), e0
    return _make(I, post=post)

def fault_12(I):   # "safe" huge penalty weight -> catastrophic cancellation in h, e0 on feasible points
    return _make(I, lam_fn=lambda I, w: 1e10 * E.penalty_weight(I, w))

def fault_13(I):   # compound: Ising->QUBO uses factor 2 instead of 4 on J, and sign error on constant from Js
    def conv(hs, Js, off):
        h = 2 * hs - 2 * Js.sum(1)
        return h, 2 * Js, off - hs.sum() - 0.5 * Js.sum()
    return _make(I, conv=conv)

def fault_14(I):   # compound: omega ignored (uniform attribute weights) + compatibility counted over ordered pairs
    return _make(I, score_kw=dict(omega_mode="uniform"), ising_kw=dict(compat_scale=2.0))

def fault_15(I):   # compound: dependency graph assumed to be a chain + constant of compat term dropped
    return _make(I, ising_kw=dict(edges="chain", keep_off=False))


FAULTS = [
    dict(id="F01", fn=fault_01, kind="single", description="cost attributes not inverted"),
    dict(id="F02", fn=fault_02, kind="single", description="MULT attributes not log-transformed"),
    dict(id="F03", fn=fault_03, kind="single", description="std with ddof=1 instead of 0"),
    dict(id="F04", fn=fault_04, kind="single", description="omega normalised by max, not sum"),
    dict(id="F05", fn=fault_05, kind="single", description="relevance term alpha*r omitted"),
    dict(id="F06", fn=fault_06, kind="single", description="penalty weight = max|w|, no margin, compatibility ignored"),
    dict(id="F07", fn=fault_07, kind="single", description="one-hot penalty constant offset omitted"),
    dict(id="F08", fn=fault_08, kind="single", description="one-hot pair terms only for adjacent candidates"),
    dict(id="F09", fn=fault_09, kind="single", description="last block one-hot penalty omitted"),
    dict(id="F10", fn=fault_10, kind="single", description="weights reversed within blocks vs compatibility indexing"),
    dict(id="F11", fn=fault_11, kind="single", description="J upper-triangular only, not symmetrised"),
    dict(id="F12", fn=fault_12, kind="single", description="penalty weight 1e10 x bound: float cancellation"),
    dict(id="F13", fn=fault_13, kind="compound", description="Ising->QUBO J factor 2 and constant sign error"),
    dict(id="F14", fn=fault_14, kind="compound", description="omega ignored + compatibility doubled"),
    dict(id="F15", fn=fault_15, kind="compound", description="chain-dependency assumption + compat constant dropped"),
]
