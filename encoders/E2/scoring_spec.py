"""Declared scoring rule: rank-percentile per attribute over the whole instance, cost inverted,
combined by the omega-weighted arithmetic mean. Ties share the lowest rank."""
import numpy as np
from instances import COST


def score(I):
    n = I.n
    out = np.zeros(n)
    for q in range(I.Q):
        col = np.asarray(I.v[:, q], dtype=float)
        smaller = (col[None, :] < col[:, None]).sum(axis=1)       # strictly smaller count
        p = smaller / float(n - 1) if n > 1 else np.zeros(n)
        p = 1.0 - p if I.types[q] == COST else p
        out = out + float(I.omega[q]) * p
    return out
