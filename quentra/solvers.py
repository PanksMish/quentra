"""Solver backends: EXACT, SA (dwave-samplers), QAOA-P (transverse-field mixer, penalty QUBO),
QAOA-XY (ring XY mixer, one-hot subspace). QAOA is simulated exactly on a statevector; the
angle optimisation is done once per QUBO and the R x S measurement shots are drawn from it."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from .core import Model, XF, Xall, exact_min, certified

_CACHE: dict = {}


NOISE = 0.0   # per-gate depolarising error rate (global-depolarising approximation of the sampled distribution)

def _key(mod: Model, *extra):
    return (mod.h.tobytes(), mod.J.tobytes(), round(mod.e0, 9), NOISE, *extra)


# ----------------------------------------------------------------------------- EXACT
def exact_runs(mod: Model, **_):
    x, *_ = exact_min(mod)
    return x[None, :]


# ----------------------------------------------------------------------------- SA
def sa_runs(mod: Model, R: int, S: int, rng, sweeps: int = 100, **_):
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler
    n = len(mod.h)
    iu, ju = np.triu_indices(n, 1)
    bqm = dimod.BinaryQuadraticModel.from_numpy_vectors(
        mod.h, (iu, ju, mod.J[iu, ju]), mod.e0, "BINARY")
    ss = SimulatedAnnealingSampler().sample(bqm, num_reads=R * S, num_sweeps=sweeps,
                                           seed=int(rng.integers(0, 2**31 - 1)))
    order = [list(ss.variables).index(i) for i in range(n)]
    X = ss.record.sample[:, order].astype(float).reshape(R, S, n)
    en = ss.record.energy.reshape(R, S)
    return X[np.arange(R), en.argmin(1)]


# ----------------------------------------------------------------------------- QAOA
def _apply_x_mixer(psi, beta, n):
    c, s = np.cos(beta), -1j * np.sin(beta)
    for q in range(n):
        v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
        psi = (c * v + s * v[:, ::-1, :]).reshape(-1)
    return psi


def _state_p(d, g, b, n):
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for gl, bl in zip(g, b):
        psi = psi * np.exp(-1j * gl * d)
        psi = _apply_x_mixer(psi, bl, n)
    return psi


_RING = {}


def _ring_eig(k):
    if k not in _RING:
        A = np.zeros((k, k))
        for j in range(k):
            A[j, (j + 1) % k] = A[(j + 1) % k, j] = 1.0
        _RING[k] = np.linalg.eigh(A)
    return _RING[k]


def _ring_unitaries(sizes, beta):
    Us = []
    for k in sizes:
        w, V = _ring_eig(k)
        Us.append((V * np.exp(-1j * beta * w)) @ V.conj().T)
    return Us


def _state_xy(d, g, b, sizes):
    psi = np.full(int(np.prod(sizes)), 1 / np.sqrt(np.prod(sizes)), dtype=complex).reshape(sizes)
    for gl, bl in zip(g, b):
        psi = psi * np.exp(-1j * gl * d.reshape(sizes))
        for ax, U in enumerate(_ring_unitaries(sizes, bl)):
            psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [ax])), 0, ax)
    return psi.reshape(-1)


def qaoa_distribution(mod: Model, kind: str, p: int, restarts: int = 2, maxiter_per_p: int = 20, seed: int = 0):
    """Optimise angles; return (X support, probabilities, energies)."""
    key = _key(mod, kind, p, restarts, maxiter_per_p)
    if key in _CACHE: return _CACHE[key]
    n = len(mod.h)
    if kind == "QAOA-P":
        X = Xall(n); e = mod.E(X)
    else:
        X = XF(mod.sizes); e = mod.E(X)
    d = (e - e.min()) / max(e.max() - e.min(), 1e-12)
    sizes = tuple(mod.sizes)
    run = (lambda g, b: _state_p(d, g, b, n)) if kind == "QAOA-P" else (lambda g, b: _state_xy(d, g, b, sizes))

    def f(theta):
        psi = run(theta[:p], theta[p:])
        return float(np.real(np.sum(np.abs(psi) ** 2 * d)))

    rng = np.random.default_rng(seed)
    best = None
    for r in range(restarts):
        if r == 0:      # linear-ramp / TQA-style initialisation
            tau = 6.0
            ramp = (np.arange(p) + 0.5) / p
            th0 = np.concatenate([tau / p * ramp * 2, tau / p * (1 - ramp)])
        else:
            th0 = rng.uniform(0, 1.0, 2 * p) * np.concatenate([np.full(p, 3.0), np.full(p, 1.5)])
        res = minimize(f, th0, method="L-BFGS-B", options={"maxiter": maxiter_per_p + 10 * p})
        if best is None or res.fun < best.fun: best = res
    psi = run(best.x[:p], best.x[p:])
    pr = np.abs(psi) ** 2; pr /= pr.sum()
    if NOISE > 0:                  # angles optimised noise-free, sampled through a depolarising channel
        G = p * (n + int(np.count_nonzero(np.triu(mod.J, 1))))
        eps = 1 - (1 - NOISE) ** G
        pr = (1 - eps) * pr + eps / len(pr)
    out = (X, pr, e)
    _CACHE[key] = out
    return out


def lemma6_shots(pi: float, delta: float, cap: int) -> int:
    if pi <= 0: return cap
    if pi >= 1: return 1
    return int(min(cap, max(1, np.ceil(np.log(delta) / np.log1p(-pi)))))


def qaoa_runs(mod: Model, kind: str, p: int, R: int, S: int, rng, restarts: int = 2, adaptive_delta=None, S_cap=16384, **_):
    X, pr, e = qaoa_distribution(mod, kind, p, restarts)
    if adaptive_delta is not None:       # Lemma 6: S >= ln(delta)/ln(1-pi*), pi* exact on the simulator
        S = lemma6_shots(float(pr[e <= e.min() + 1e-9 * (1 + abs(e.min()))].sum()), adaptive_delta, S_cap)
    idx = rng.choice(len(pr), size=(R, S), p=pr)
    best = idx[np.arange(R), e[idx].argmin(1)]
    return X[best]


def optimum_prob(mod: Model, kind: str, p: int, restarts: int = 2) -> float:
    X, pr, e = qaoa_distribution(mod, kind, p, restarts)
    return float(pr[e <= e.min() + 1e-9 * (1 + abs(e.min()))].sum())


def runs(solver: str, mod: Model, R: int, S: int, rng, p: int = 3, restarts: int = 2, sweeps: int = 100, adaptive_delta=None, S_cap=16384):
    if solver == "EXACT": return exact_runs(mod)
    if solver == "SA": return sa_runs(mod, R, S, rng, sweeps=sweeps)
    if solver in ("QAOA-P", "QAOA-XY"): return qaoa_runs(mod, solver, p, R, S, rng, restarts=restarts, adaptive_delta=adaptive_delta, S_cap=S_cap)
    raise ValueError(solver)
