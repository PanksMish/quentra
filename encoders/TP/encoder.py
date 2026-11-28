"""QUBO encoder for QoS-aware service composition (numpy only).

Pipeline: score -> linear weights -> penalty weight -> Ising (spins s=2x-1) -> QUBO (x in {0,1}).
Minimise E(x) = -U(x) + lam * sum_blocks (sum_{a in block} x_a - 1)^2.
"""
import numpy as np
from model import Model


def scores(I):
    """Per-candidate QoS utility in (0,1): weighted sum over attributes of sigmoid(z-score of log-value);
    z is negated for COST attributes so that higher is always better."""
    from instances import COST
    s = np.zeros(I.n)
    for q in range(I.Q):
        col = I.v[:, q].astype(float)
        if np.all(col > 0):
            col = np.log(col)                       # multiplicative aggregation <=> additive in log space
        sd = col.std()
        z = (col - col.mean()) / sd if sd > 0 else np.zeros_like(col)
        if I.types[q] == COST:
            z = -z
        s += I.omega[q] / I.omega.sum() * (1.0 / (1.0 + np.exp(-z)))
    return s


def linear_weights(I):
    return I.alpha * I.r + I.beta * scores(I)


def penalty_weight(I, w):
    """lam > max_a ( |w_a| + |gamma| * sum_b |c_ab| ).
    Proof sketch: from an infeasible x, either add one candidate to an empty block (penalty -lam, objective
    change <= L) or drop one candidate from a block with t>=2 selected (penalty -(2t-3)lam <= -lam,
    objective change <= L); with lam > L energy strictly decreases, so no infeasible x is a minimiser."""
    return 1.0 + float(np.max(np.abs(w) + abs(I.gamma) * np.abs(I.c).sum(1)))


def ising(I, w, lam):
    n = I.n
    hs = np.zeros(n); Js = np.zeros((n, n)); off = 0.0
    # -U with x=(1+s)/2
    hs -= w / 2; off -= w.sum() / 2
    C, g = I.c, I.gamma
    hs -= g / 4 * C.sum(1); Js -= g / 4 * C; off -= g / 4 * (C.sum() / 2)
    # lam*(sum x - 1)^2 per block
    for b in I.blocks():
        k = len(b)
        off += lam / 4 * ((k - 2) ** 2 + k)
        hs[b] += lam * (k - 2) / 2
        Js[np.ix_(b, b)] += lam / 2
    np.fill_diagonal(Js, 0.0)
    return hs, Js, off


def to_qubo(hs, Js, off):
    h = 2 * hs - 2 * Js.sum(1)
    J = 4 * Js
    e0 = off - hs.sum() + 0.5 * Js.sum()
    return h, J, e0


def encode(I):
    w = linear_weights(I)
    lam = penalty_weight(I, w)
    h, J, e0 = to_qubo(*ising(I, w, lam))
    return Model(h, J, float(e0), 0.0, float(lam), list(I.sizes))


def utility(I, X):
    X = np.atleast_2d(X).astype(float)
    return X @ linear_weights(I) + I.gamma * 0.5 * np.einsum("ij,ij->i", X @ I.c, X)
