"""Rank-based QUBO encoder for QoS-aware service composition."""
import numpy as np
from instances import COST
from model import Model


def _rank_scores(I):
    """Per-candidate score: for each attribute, rank-percentile over the whole instance
    (number of strictly smaller values / (n-1)), inverted for cost, weighted by omega."""
    n = I.n
    s = np.zeros(n)
    for q in range(I.Q):
        col = I.v[:, q]
        order = np.argsort(col, kind="stable")
        sorted_col = col[order]
        pos = np.searchsorted(sorted_col, col, side="left")      # count strictly smaller
        pct = pos / max(n - 1, 1)
        if I.types[q] == COST:
            pct = 1.0 - pct
        s += I.omega[q] * pct
    return s


def _linear_weights(I, score):
    return I.alpha * I.r + I.beta * score


def _penalty_weight(I, w):
    """Flipping variables inside a block changes the penalty by >= lam per unit of violation
    (lam*(s-1)^2 >= lam*|s-1|), and changes -U by at most sum over flipped vars of
    (|w_a| + gamma*sum_b |c_ab|). So any lam > max_a (|w_a| + gamma*rowabs_a) makes every
    global minimiser feasible; we take 1.25x that bound plus 0.1."""
    g = np.abs(w) + I.gamma * np.abs(I.c).sum(axis=1)
    return 1.25 * float(g.max()) + 0.1


def _assemble(I, w, lam):
    n = I.n
    h = -w - lam                      # -U linear part, plus lam*(-x) from (sum x - 1)^2
    J = -I.gamma * I.c                # -gamma * c_ab per pair
    for b in I.blocks():
        J[np.ix_(b, b)] += 2.0 * lam  # 2*lam*x_a*x_b within block
    np.fill_diagonal(J, 0.0)
    return Model(h=h, J=J, e0=lam * I.m, kappa=0.0, lam=lam, sizes=list(I.sizes))


def encode(I):
    w = _linear_weights(I, _rank_scores(I))
    return _assemble(I, w, _penalty_weight(I, w))


def utility(I, X):
    X = np.atleast_2d(X).astype(float)
    w = _linear_weights(I, _rank_scores(I))
    return X @ w + I.gamma * 0.5 * np.einsum("ij,ij->i", X @ I.c, X)
