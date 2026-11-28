"""Problem instances (do not modify)."""
from dataclasses import dataclass, replace
import numpy as np

COST, BENEFIT, MULT = "cost", "benefit", "mult"
TOL = 1e-9


# ----------------------------------------------------------------------------- instances
@dataclass
class Inst:
    sizes: list            # k_i per block (blocks are contiguous index ranges)
    v: np.ndarray          # n x Q raw QoS
    types: list            # per attribute: COST / BENEFIT / MULT
    r: np.ndarray          # relevance
    c: np.ndarray          # n x n symmetric compatibility on Ec (zero elsewhere)
    D: list                # dependency edges (i, i')
    alpha: float
    beta: float
    gamma: float
    omega: np.ndarray

    @property
    def n(self): return int(sum(self.sizes))
    @property
    def m(self): return len(self.sizes)
    @property
    def Q(self): return self.v.shape[1]
    def blocks(self):
        off = np.concatenate([[0], np.cumsum(self.sizes)])
        return [np.arange(off[i], off[i + 1]) for i in range(self.m)]


def make_instance(subject: str, m: int, k: int, seed: int) -> Inst:
    rng = np.random.default_rng(seed)
    n = m * k
    if subject == "S1":      # QSC: WS-DREAM-like response time + throughput
        v = np.column_stack([rng.lognormal(-0.3, 1.0, n), rng.lognormal(2.5, 1.2, n)])
        types = [COST, BENEFIT]; alpha, beta, gamma = 0.0, 1.0, 0.3
        r = np.zeros(n)
    elif subject == "S2":    # QWS-MQ: nine QWS attributes
        v = np.column_stack([
            rng.lognormal(5.5, 0.9, n),        # response time (ms)      cost
            rng.uniform(70, 100, n),           # availability (%)        multiplicative
            rng.lognormal(1.5, 1.0, n),        # throughput              benefit
            rng.uniform(60, 100, n),           # successability          benefit
            rng.uniform(40, 95, n),            # reliability (%)         multiplicative
            rng.uniform(60, 100, n),           # compliance              benefit
            rng.uniform(50, 95, n),            # best practices          benefit
            rng.lognormal(3.0, 1.0, n),        # latency                 cost
            rng.uniform(5, 95, n)])            # documentation           benefit
        types = [COST, MULT, BENEFIT, BENEFIT, MULT, BENEFIT, BENEFIT, COST, BENEFIT]
        alpha, beta, gamma = 0.0, 1.0, 0.3
        r = np.zeros(n)
    elif subject == "S3":    # LGC-Q: relevance + QoS + co-occurrence compatibility
        v = np.column_stack([rng.lognormal(5.0, 1.0, n), rng.lognormal(2.0, 1.1, n),
                             rng.uniform(60, 100, n)])
        types = [COST, BENEFIT, MULT]; alpha, beta, gamma = 0.3, 0.5, 0.2
        r = rng.beta(2, 2, n)
    else:
        raise ValueError(subject)
    Q = v.shape[1]
    omega = rng.dirichlet(np.ones(Q))
    if subject == "S3":      # random DAG, at least one edge
        D = [(i, j) for i in range(m) for j in range(i + 1, m) if rng.random() < 0.4]
        if not D: D = [(0, 1)]
    else:                    # chain
        D = [(i, i + 1) for i in range(m - 1)]
    c = np.zeros((n, n))
    for (i, j) in D:
        if subject == "S3":
            blk = rng.poisson(1.5, (k, k)).astype(float)
            blk = blk / max(blk.max(), 1.0)
        else:
            blk = rng.uniform(0, 1, (k, k))
        c[i * k:(i + 1) * k, j * k:(j + 1) * k] = blk
        c[j * k:(j + 1) * k, i * k:(i + 1) * k] = blk.T
    return Inst([k] * m, v, types, r, c, D, alpha, beta, gamma, omega)


# ----------------------------------------------------------------------------- reference utility (independent of Encoder)
def ref_weights(I: Inst) -> np.ndarray:
    w = I.alpha * I.r.copy()
    for q in range(I.Q):
        col = np.log(I.v[:, q]) if I.types[q] == MULT else I.v[:, q].astype(float)
        lo, hi = col.min(), col.max()
        s = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
        if I.types[q] == COST: s = 1.0 - s
        w = w + I.beta * I.omega[q] * s
    return w


def ref_U(I: Inst, X: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(X).astype(float)
    return X @ ref_weights(I) + I.gamma * 0.5 * np.einsum("ij,ij->i", X @ I.c, X)
