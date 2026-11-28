"""Faulty variants of encoder.encode. Each one repeats the clean pipeline with the stated mistake(s)."""
import numpy as np

from encoder import (ABS_MARGIN, REL_MARGIN, block_labels, column_desirability, linear_gain, penalty_weight,
                     scores, to_model, upper_qubo)
from instances import COST, MULT
from model import Model


def _finish(I, w, c=None, gamma=None, labels=None, lam=None):
    """Penalty + assembly + conversion, with any stage input replaceable."""
    c = I.c if c is None else c
    gamma = I.gamma if gamma is None else gamma
    labels = block_labels(I.sizes) if labels is None else labels
    lam = penalty_weight(w, c, gamma, labels) if lam is None else lam
    Qu, e0 = upper_qubo(w, c, gamma, labels, lam)
    return to_model(Qu, e0, lam, I.sizes)


def _clean_parts(I):
    labels = block_labels(I.sizes)
    w = linear_gain(I, scores(I))
    lam = penalty_weight(w, I.c, I.gamma, labels)
    Qu, e0 = upper_qubo(w, I.c, I.gamma, labels, lam)
    return labels, w, lam, Qu, e0


def _weighted(I, column_fn, omega=None):
    omega = I.omega if omega is None else omega
    return sum(omega[q] * column_fn(I.v[:, q], I.types[q]) for q in range(I.Q))


# ----------------------------------------------------------------------------- scoring
def fault_01(I) -> Model:
    def column(col, kind):
        t = np.log(col) if kind == MULT else np.asarray(col, dtype=float)
        centre = np.median(t)
        spread = np.median(np.abs(t - centre))          # median instead of mean deviation
        if spread <= 0:
            return np.full(t.shape, 0.5)
        z = (t - centre) / spread
        if kind == COST:
            z = -z
        return 0.5 * (1.0 + z / (1.0 + np.abs(z)))
    return _finish(I, linear_gain(I, _weighted(I, column)))


def fault_02(I) -> Model:
    def column(col, kind):
        # multiplicative attributes fall through to the plain (benefit) path: no logarithm
        return column_desirability(col, "benefit" if kind == MULT else kind)
    return _finish(I, linear_gain(I, _weighted(I, column)))


def fault_03(I) -> Model:
    s = np.zeros(I.n)
    for idx in I.blocks():                              # statistics taken per block
        for q in range(I.Q):
            s[idx] += I.omega[q] * column_desirability(I.v[idx, q], I.types[q])
    return _finish(I, linear_gain(I, s))


# ----------------------------------------------------------------------------- penalty
def fault_04(I) -> Model:
    w = linear_gain(I, scores(I))
    lam = float((1.0 + REL_MARGIN) * np.max(np.abs(w)) + ABS_MARGIN)    # compatibility left out of the bound
    return _finish(I, w, lam=lam)


def fault_05(I) -> Model:
    labels, _, lam, Qu, e0 = _clean_parts(I)
    same = np.triu(labels[:, None] == labels[None, :], k=1)
    Qu[same] = lam                                      # cross term of the square written without the 2
    return to_model(Qu, e0, lam, I.sizes)


def fault_06(I) -> Model:
    _, w, lam, Qu, e0 = _clean_parts(I)
    np.fill_diagonal(Qu, -w + lam)                      # sign slip in the linear penalty term
    return to_model(Qu, e0, lam, I.sizes)


# ----------------------------------------------------------------------------- indexing
def fault_07(I) -> Model:
    _, _, lam, Qu, e0 = _clean_parts(I)
    last = I.blocks()[-1]
    Qu[last[:-1], last[-1]] = 0.0                       # pair loop in the final block stops one short
    return to_model(Qu, e0, lam, I.sizes)


def fault_08(I) -> Model:
    labels = np.arange(I.n) % I.m                       # interleaved layout assumed instead of contiguous
    return _finish(I, linear_gain(I, scores(I)), labels=labels)


# ----------------------------------------------------------------------------- symmetry and conversion
def fault_09(I) -> Model:
    labels, _, lam, Qu, e0 = _clean_parts(I)
    cross = np.triu(labels[:, None] != labels[None, :], k=1)
    Qu[cross] *= 0.5                                    # the 1/2 of the ordered-pair sum applied to a triangle
    return to_model(Qu, e0, lam, I.sizes)


def fault_10(I) -> Model:
    _, _, lam, Qu, e0 = _clean_parts(I)
    h = np.diag(Qu).copy()
    J = 0.5 * (Qu + Qu.T)                               # symmetrised as an average
    np.fill_diagonal(J, 0.0)
    return Model(h=h, J=J, e0=e0, kappa=0.0, lam=lam, sizes=list(I.sizes))


# ----------------------------------------------------------------------------- numerics and constants
def fault_11(I) -> Model:
    _, _, lam, Qu, e0 = _clean_parts(I)
    return to_model(np.round(Qu, 1), e0, lam, I.sizes)  # coefficients rounded to one decimal


def fault_12(I) -> Model:
    s = scores(I)
    w = I.alpha * I.r + I.gamma * s                     # beta and gamma exchanged
    return _finish(I, w, gamma=I.beta)


# ----------------------------------------------------------------------------- compound
def fault_13(I) -> Model:
    first_cost = list(I.types).index(COST) if COST in I.types else -1
    s = np.zeros(I.n)
    for q in range(I.Q):
        kind = I.types[q]
        if kind == COST and q != first_cost:            # only the first cost attribute is inverted
            kind = "benefit"
        s += I.omega[q] * column_desirability(I.v[:, q], kind)
    return _finish(I, I.beta * s)                       # and the relevance term is missing


def fault_14(I) -> Model:
    uniform = np.full(I.Q, 1.0 / I.Q)                   # attribute weights ignored
    w = linear_gain(I, _weighted(I, column_desirability, omega=uniform))
    labels = block_labels(I.sizes)
    chain = np.abs(labels[:, None] - labels[None, :]) == 1
    return _finish(I, w, c=I.c * chain)                 # and only consecutive tasks assumed dependent


def fault_15(I) -> Model:
    labels = block_labels(I.sizes)
    w = linear_gain(I, scores(I))
    A = np.abs(I.c) * (labels[:, None] != labels[None, :])
    C = sum(A[:, labels == j].max(axis=1) for j in range(I.m))
    typical = np.mean(np.abs(w) + 2.0 * abs(I.gamma) * C)               # average instead of worst case
    lam = float((1.0 + REL_MARGIN) * typical + ABS_MARGIN)
    return _finish(I, w, gamma=-I.gamma, lam=lam)                       # and compatibility sign flipped


FAULTS = [
    dict(id="F01", fn=fault_01, kind="single",
         description="scoring: spread is the median absolute deviation instead of the mean absolute deviation"),
    dict(id="F02", fn=fault_02, kind="single",
         description="scoring: multiplicative attributes are not log-transformed"),
    dict(id="F03", fn=fault_03, kind="single",
         description="scoring: median and spread computed per block instead of per instance"),
    dict(id="F04", fn=fault_04, kind="single",
         description="penalty: weight derived from linear gains only, compatibility omitted"),
    dict(id="F05", fn=fault_05, kind="single",
         description="penalty: within-block pair coefficient is lam instead of 2*lam"),
    dict(id="F06", fn=fault_06, kind="single",
         description="penalty: linear penalty term added with the wrong sign"),
    dict(id="F07", fn=fault_07, kind="single",
         description="indexing: last candidate of the final block is not penalised against its block mates"),
    dict(id="F08", fn=fault_08, kind="single",
         description="indexing: block membership taken as index mod m instead of contiguous ranges"),
    dict(id="F09", fn=fault_09, kind="single",
         description="symmetry: compatibility couplings halved in the upper-triangular matrix"),
    dict(id="F10", fn=fault_10, kind="single",
         description="conversion: J built as the average of Qu and its transpose, halving every coupling"),
    dict(id="F11", fn=fault_11, kind="single",
         description="numerics: QUBO coefficients rounded to one decimal place"),
    dict(id="F12", fn=fault_12, kind="single",
         description="constants: beta and gamma exchanged"),
    dict(id="F13", fn=fault_13, kind="compound",
         description="scoring: only the first cost attribute is inverted, and relevance is dropped"),
    dict(id="F14", fn=fault_14, kind="compound",
         description="uniform attribute weights, and compatibility kept only between consecutive blocks"),
    dict(id="F15", fn=fault_15, kind="compound",
         description="penalty from the average candidate instead of the maximum, and compatibility sign flipped"),
]
