"""Declaration of the per-candidate scoring rule (robust-z logistic desirability).

Rule, stated independently of encoder.py:
  * orient every attribute so that larger is better: cost -> -v, benefit -> v, mult -> log v
    (a multiplicative quantity aggregates as a product, so its additive scale is the logarithm);
  * centre on the instance-wide median and divide by the normal-consistent MAD
    (1.4826 * median absolute deviation; population std if that is zero; no scaling if both are zero);
  * map through the logistic 1 / (1 + exp(-z)) to a (0,1) desirability;
  * combine with the attribute weights omega (a convex combination, so the score stays in (0,1)).

Normalisation is per instance, not per block.
"""
import numpy as np


def _sorted_median(x):
    s = sorted(float(t) for t in x)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def _logistic(z):
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def score(I) -> np.ndarray:
    n = I.v.shape[0]
    total = np.zeros(n)
    for q, kind in enumerate(I.types):
        col = [float(x) for x in I.v[:, q]]
        if kind == "mult":
            oriented = np.array([np.log(x) for x in col])
        elif kind == "cost":
            oriented = -np.array(col)
        elif kind == "benefit":
            oriented = np.array(col)
        else:
            raise ValueError(kind)
        centre = _sorted_median(oriented)
        dev = oriented - centre
        spread = 1.4826 * _sorted_median([abs(d) for d in dev])
        if spread <= 1e-12:
            spread = float(np.sqrt(np.mean(dev * dev) - np.mean(dev) ** 2))
        z = dev / spread if spread > 1e-12 else np.zeros(n)
        total += float(I.omega[q]) * _logistic(z)
    return total
