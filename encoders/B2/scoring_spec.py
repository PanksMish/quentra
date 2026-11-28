"""Declaration of the per-candidate QoS score.

For attribute q, let t be the raw column (its natural logarithm if the attribute is multiplicative),
M the median of t over all candidates, and S the mean of |t - M|. With d = t - M (d = M - t for cost):

    s = 1 - (S/2) / (S + d)    if d >= 0
    s =     (S/2) / (S - d)    if d <  0
    s = 1/2                    if S == 0

The score is the omega-weighted sum of s over the attributes.
"""
import numpy as np


def score(I) -> np.ndarray:
    n = I.v.shape[0]
    half = n // 2
    out = np.zeros(n)
    for weight, kind, raw in zip(I.omega, I.types, np.asarray(I.v, dtype=float).T):
        t = np.log(raw) if kind == "mult" else raw
        ordered = np.sort(t)
        M = 0.5 * (ordered[(n - 1) // 2] + ordered[half])
        # sum |t - M| equals (sum of the upper half) - (sum of the lower half)
        S = float(np.sum(ordered[n - half:] - ordered[:half])) / n
        if ordered[0] == ordered[-1]:
            out += 0.5 * weight
            continue
        d = M - t if kind == "cost" else t - M
        tail = 0.5 * S / (S + np.abs(d))
        out += weight * np.where(d >= 0, 1.0 - tail, tail)
    return out
