"""Clean (correct) QUBO encoder for QoS-aware service composition. Faults are modifications of THIS logic."""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
from instances import Inst, make_instance, COST, BENEFIT, MULT

@dataclass
class Model:
    h: np.ndarray      # (n,)   linear coefficients, binary variables x in {0,1}
    J: np.ndarray      # (n,n)  symmetric, zero diagonal; pair {a,b} contributes J[a,b]*x_a*x_b
    e0: float          # constant term
    kappa: float       # declared offset (leave 0.0)
    lam: float         # penalty weight used
    sizes: list        # block sizes (one-hot groups)
    def E(self, X):    # energy of each row of X
        X = np.atleast_2d(X)
        return X @ self.h + 0.5 * np.einsum("ij,ij->i", X @ self.J, X) + self.e0

def scores(I: Inst) -> np.ndarray:
    """Per-candidate QoS score: weighted sum of min-max normalised attributes (log for MULT; direction flipped for COST)."""
    qos = np.zeros(I.n)
    for q in range(I.Q):
        col = np.log(I.v[:, q]) if I.types[q] == MULT else I.v[:, q].astype(float)
        lo, hi = col.min(), col.max()
        s = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
        if I.types[q] == COST: s = 1.0 - s
        qos += I.omega[q] * s
    return qos

def encode(I: Inst) -> Model:
    """Minimise E(x) = -U(x) + lam * sum_blocks (sum_{a in block} x_a - 1)^2,
       U(x) = sum_a w_a x_a + gamma * sum_{pairs a<b} c_ab x_a x_b ,  w = alpha*r + beta*qos."""
    n = I.n
    w = I.alpha * I.r + I.beta * scores(I)
    C = I.gamma * I.c
    lam = 1.1 * np.max(np.abs(w) + np.abs(C).sum(1))
    h = -w.copy(); J = -C.copy(); e0 = 0.0
    for blk in I.blocks():
        h[blk] += -lam                                  # lam*(1 - 2*sum x)  linear part: -lam per member
        for a, b in itertools.combinations(blk, 2):
            J[a, b] += 2 * lam; J[b, a] += 2 * lam      # lam*2*x_a*x_b
        e0 += lam                                       # constant lam*1
    return Model(h, J, e0, 0.0, lam, list(I.sizes))
