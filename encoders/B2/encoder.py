"""QUBO encoder for QoS-aware service composition.

Scoring: each attribute is centred on its median, scaled by the mean absolute deviation about that median,
and passed through a softsign squash into (0, 1).
"""
import numpy as np

from instances import COST, MULT
from model import Model

# The penalty weight is the derived bound inflated by these, so that the strict inequality holds.
REL_MARGIN = 0.05
ABS_MARGIN = 0.01


# ----------------------------------------------------------------------------- scoring
def column_desirability(col, kind):
    """Map one raw attribute column to a higher-is-better value in (0, 1), using the whole instance."""
    t = np.asarray(col, dtype=float)
    if kind == MULT:                      # multiplicative quantities are compared on a ratio scale
        t = np.log(t)
    centre = np.median(t)
    spread = np.mean(np.abs(t - centre))
    if spread <= 0:                       # constant column carries no preference
        return np.full(t.shape, 0.5)
    z = (t - centre) / spread
    if kind == COST:
        z = -z
    return 0.5 * (1.0 + z / (1.0 + np.abs(z)))


def scores(I):
    total = np.zeros(I.n)
    for q in range(I.Q):
        total += I.omega[q] * column_desirability(I.v[:, q], I.types[q])
    return total


def linear_gain(I, s):
    """Utility earned by a candidate on its own."""
    return I.alpha * np.asarray(I.r, dtype=float) + I.beta * s


# ----------------------------------------------------------------------------- QUBO assembly
def block_labels(sizes):
    return np.repeat(np.arange(len(sizes)), sizes)


def penalty_weight(w, c, gamma, labels):
    """lam > max_a ( |w_a| + 2 |gamma| C_a ),  C_a = sum over other blocks j of max_{b in j} |c_ab|."""
    A = np.abs(c) * (labels[:, None] != labels[None, :])
    C = np.zeros(len(w))
    for j in range(int(labels.max()) + 1):
        members = labels == j
        if members.any():
            C += A[:, members].max(axis=1)
    bound = np.max(np.abs(w) + 2.0 * abs(gamma) * C)
    return float((1.0 + REL_MARGIN) * bound + ABS_MARGIN)


def upper_qubo(w, c, gamma, labels, lam):
    """Upper-triangular Qu and constant e0 with  E(x) = x' Qu x + e0 = -U(x) + lam * sum_i (n_i - 1)^2."""
    same = labels[:, None] == labels[None, :]
    pair = np.where(same, 2.0 * lam, -gamma * np.asarray(c, dtype=float))
    Qu = np.triu(pair, k=1)
    np.fill_diagonal(Qu, -w - lam)        # x_a^2 = x_a
    e0 = lam * (int(labels.max()) + 1)
    return Qu, float(e0)


def to_model(Qu, e0, lam, sizes):
    """Convert to the Model convention: E = h.x + 0.5 x'Jx + e0 with J symmetric, zero diagonal."""
    h = np.diag(Qu).copy()
    J = Qu + Qu.T
    np.fill_diagonal(J, 0.0)
    return Model(h=h, J=J, e0=e0, kappa=0.0, lam=lam, sizes=list(sizes))


# ----------------------------------------------------------------------------- public interface
def encode(I) -> Model:
    labels = block_labels(I.sizes)
    w = linear_gain(I, scores(I))
    lam = penalty_weight(w, I.c, I.gamma, labels)
    Qu, e0 = upper_qubo(w, I.c, I.gamma, labels, lam)
    return to_model(Qu, e0, lam, I.sizes)


def utility(I, X) -> np.ndarray:
    """Intended U for the rows of a one-hot matrix X."""
    X = np.atleast_2d(X).astype(float)
    a, b = np.triu_indices(I.n, k=1)
    compat = (X[:, a] * X[:, b]) @ I.c[a, b]
    return X @ linear_gain(I, scores(I)) + I.gamma * compat
