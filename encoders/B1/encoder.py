"""QUBO encoder for QoS-aware service composition.

Scoring rule ("robust-z logistic desirability")
    For each attribute q:
      t = log(v) for multiplicative attributes, raw v otherwise
      z = (t - median(t)) / (1.4826 * MAD(t))     (std fallback, then 0, if the spread vanishes)
      z = -z for cost attributes
      d_q = 0.5 * (1 + tanh(z / 2))               (logistic desirability in (0,1))
    score_a = sum_q omega_q * d_q(a)

Construction
    The energy E = -U + lam * sum_blocks (sum_{a in B} x_a - 1)^2 is assembled in Ising spins
    s = 2x - 1 and then converted back to the binary model the container expects.

Penalty
    lam = 1.25 * G + 0.1, with G = max_a ( |w_a| + gamma * sum_b |c_ab| ), w = alpha r + beta score.
    See design_notes.md for the derivation (single-flip repair argument).
"""
import numpy as np
from instances import COST, MULT
import model

MAD_TO_SIGMA = 1.4826


def _desirability(I):
    n, Q = I.v.shape
    D = np.zeros((n, Q))
    for q in range(Q):
        t = I.v[:, q].astype(float)
        if I.types[q] == MULT:
            t = np.log(t)
        med = np.median(t)
        scale = MAD_TO_SIGMA * np.median(np.abs(t - med))
        if scale <= 1e-12:
            scale = t.std()
        z = (t - med) / scale if scale > 1e-12 else np.zeros(n)
        if I.types[q] == COST:
            z = -z
        D[:, q] = 0.5 * (1.0 + np.tanh(0.5 * z))
    return D


def _score(I):
    return _desirability(I) @ np.asarray(I.omega, float)


def _linear_weights(I):
    return I.alpha * np.asarray(I.r, float) + I.beta * _score(I)


def penalty_weight(I, w=None):
    if w is None:
        w = _linear_weights(I)
    C = I.gamma * np.abs(np.asarray(I.c, float))
    np.fill_diagonal(C, 0.0)
    G = float(np.max(np.abs(w) + C.sum(axis=1)))
    return 1.25 * G + 0.1


def _ising(I, lam, w):
    """Return (c0, g, Gm) with E(s) = c0 + g.s + sum_{a<b} Gm[a,b] s_a s_b (Gm strictly upper)."""
    n = I.n
    c0 = 0.0
    g = np.zeros(n)
    Gm = np.zeros((n, n))
    # -w_a x_a, x = (1+s)/2
    c0 += -0.5 * w.sum()
    g += -0.5 * w
    # -gamma c_ab x_a x_b for each unordered pair a<b
    K = -I.gamma * np.triu(np.asarray(I.c, float), 1)
    c0 += 0.25 * K.sum()
    g += 0.25 * (K.sum(axis=1) + K.sum(axis=0))
    Gm += 0.25 * K
    # lam * (sum_{a in B} x_a - 1)^2  =  lam/4 * [ k + 2 sum_{a<b} s_a s_b + 2(k-2) S + (k-2)^2 ]
    for B in I.blocks():
        k = len(B)
        c0 += 0.25 * lam * (k + (k - 2) ** 2)
        g[B] += 0.5 * lam * (k - 2)
        for i, a in enumerate(B):
            for b in B[i + 1:]:
                Gm[a, b] += 0.5 * lam
    return c0, g, Gm


def _ising_to_qubo(c0, g, Gm):
    """Substitute s = 2x - 1."""
    Gs = Gm + Gm.T
    h = 2.0 * g - 2.0 * Gs.sum(axis=1)
    J = 4.0 * Gs
    np.fill_diagonal(J, 0.0)
    e0 = c0 - g.sum() + np.triu(Gm, 1).sum()
    return h, J, float(e0)


def encode(I) -> model.Model:
    w = _linear_weights(I)
    lam = penalty_weight(I, w)
    c0, g, Gm = _ising(I, lam, w)
    h, J, e0 = _ising_to_qubo(c0, g, Gm)
    return model.Model(h=h, J=J, e0=e0, kappa=0.0, lam=float(lam), sizes=list(I.sizes))


def utility(I, X) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, float))
    w = _linear_weights(I)
    return X @ w + I.gamma * 0.5 * np.einsum("ij,ij->i", X @ np.asarray(I.c, float), X)
