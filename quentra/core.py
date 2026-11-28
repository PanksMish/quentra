"""QUENTRA core: composition instances, QUBO encoder (+11 mutation operators),
penalty-sufficiency certificate (PSC), energy conformance (ECO), metamorphic relations."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, replace
from functools import lru_cache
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


@lru_cache(maxsize=256)
def _XF(sizes: tuple) -> np.ndarray:
    n = sum(sizes); off = np.concatenate([[0], np.cumsum(sizes)])
    rows = []
    for combo in itertools.product(*[range(k) for k in sizes]):
        x = np.zeros(n)
        for i, j in enumerate(combo): x[off[i] + j] = 1
        rows.append(x)
    return np.array(rows)


def XF(I_or_sizes) -> np.ndarray:
    s = I_or_sizes.sizes if isinstance(I_or_sizes, Inst) else I_or_sizes
    return _XF(tuple(int(k) for k in s))


@lru_cache(maxsize=32)
def _Xall(n: int) -> np.ndarray:
    idx = np.arange(2 ** n, dtype=np.int64)
    return ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.float64)


def Xall(n): return _Xall(int(n))


def is_feasible(x, sizes) -> bool:
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    return all(abs(x[off[i]:off[i + 1]].sum() - 1) < 1e-9 for i in range(len(sizes)))


def feasible_rows(X, sizes) -> np.ndarray:
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    ok = np.ones(len(X), bool)
    for i in range(len(sizes)): ok &= np.abs(X[:, off[i]:off[i + 1]].sum(1) - 1) < 1e-9
    return ok


# ----------------------------------------------------------------------------- QUBO model + encoder
@dataclass
class Model:
    h: np.ndarray
    J: np.ndarray       # symmetric, zero diagonal, J[a,b] = J_ab for the pair {a,b}
    e0: float           # constant term present in E
    kappa: float        # declared offset: a conformant encoder has E(x) - kappa = -U(x) on F
    lam: float
    sizes: list

    def E(self, X):
        X = np.atleast_2d(X)
        return X @ self.h + 0.5 * np.einsum("ij,ij->i", X @ self.J, X) + self.e0


class Encoder:
    """Penalty encoder E = -U + lam*P. cfg injects one fault (see MUTATION OPERATORS)."""
    LAM_FACTOR = 1.1

    def __init__(self, **cfg): self.cfg = cfg

    def weights(self, I: Inst):
        cfg = self.cfg
        al, be, ga, om = I.alpha, I.beta, I.gamma, I.omega.copy()
        if cfg.get("swap_w") is not None:                          # SWP: two attribute weights swapped
            q1, q2 = cfg["swap_w"]; om[q1], om[q2] = om[q2], om[q1]
        if cfg.get("double_gamma"): ga = ga * 2.0
        if cfg.get("rel_scale"): al = al * 2.0                      # RLS: relevance counted twice
        if cfg.get("omega_scale"): om = om * 1.2                    # CPW: attribute weights no longer sum to one                  # DBL: coupling counted twice
        dw = cfg.get("drop_w")
        if dw == "alpha": al = 0.0
        elif dw == "beta": be = 0.0
        elif dw == "gamma": ga = 0.0
        elif isinstance(dw, tuple): om[dw[1]] = 0.0
        qos = np.zeros(I.n)
        for q in range(I.Q):
            col = I.v[:, q].astype(float)
            if I.types[q] == MULT and q != cfg.get("nolog_attr"): col = np.log(col)
            if q == cfg.get("z_attr"):                        # ZSC: z-score instead of min-max
                sd = col.std(); s = (col - col.mean()) / sd if sd > 0 else np.zeros_like(col)
                if I.types[q] == COST: s = -s
            elif q == cfg.get("nonorm_attr"):
                s = col
            else:
                lo, hi = col.min(), col.max()
                s = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
                if (I.types[q] == COST) ^ (q == cfg.get("dir_attr")): s = 1.0 - s
            if q == cfg.get("sqrt_attr"): s = np.sqrt(np.clip(s, 0, None))   # SQR: nonlinear score
            if q == cfg.get("blockrange_attr"):                     # OMN: min-max taken per block instead of over V
                s = s.copy()
                for blk in I.blocks():
                    lo_, hi_ = col[blk].min(), col[blk].max()
                    s[blk] = (col[blk] - lo_) / (hi_ - lo_) if hi_ > lo_ else 0.0
                    if (I.types[q] == COST) ^ (q == cfg.get("dir_attr")): s[blk] = 1.0 - s[blk]
            if q == cfg.get("clip_attr"): s = np.minimum(s, 0.9)   # CLP: normalised score clipped at 0.9
            qos += om[q] * s
        ib = cfg.get("idx_block")
        if ib is not None:
            blk = I.blocks()[ib]; qos[blk] = np.roll(qos[blk], 1)
        C = ga * I.c
        if cfg.get("transpose_edge") and I.D:                      # TRP: compatibility block of one edge transposed
            i_, j_ = I.D[0]; b = I.blocks(); C = C.copy()
            if len(b[i_]) == len(b[j_]):
                C[np.ix_(b[i_], b[j_])] = C[np.ix_(b[i_], b[j_])].T; C[np.ix_(b[j_], b[i_])] = C[np.ix_(b[i_], b[j_])].T
        if cfg.get("drop_pair") is not None:                       # DPR: one compatibility pair omitted
            a, b = cfg["drop_pair"]; C = C.copy(); C[a, b] = C[b, a] = 0.0
        w = al * I.r + be * qos
        if cfg.get("bias_cand") is not None: w = w.copy(); w[cfg["bias_cand"]] += 0.05   # BIA: constant bonus for one candidate
        return w, C

    def __call__(self, I: Inst) -> Model:
        cfg = self.cfg
        w, C = self.weights(I)
        n, m = I.n, I.m
        Lam = np.max(np.abs(w) + np.abs(C).sum(1))                    # Corollary 2
        lam = cfg.get("lam_override") or cfg.get("pen_scale", 1.0) * self.LAM_FACTOR * Lam
        h = -w.copy(); J = -C.copy(); e0 = 0.0
        for i, blk in enumerate(I.blocks()):
            if i == cfg.get("drop_block"): continue
            t = 2 if i == cfg.get("rhs_block") else 1
            h[blk] += lam * (1 - 2 * t)
            for a, b in itertools.combinations(blk, 2):
                J[a, b] += 2 * lam; J[b, a] += 2 * lam
            e0 += lam * t * t
        if cfg.get("flip_pair") is not None:
            a, b = cfg["flip_pair"]; J[a, b] = -J[a, b]; J[b, a] = J[a, b]
        if cfg.get("stale_offset"): e0 = 0.0          # OFF: penalty constant lam*sum(t^2) omitted from the model
        mod = Model(h, J, e0, 0.0, lam, list(I.sizes))   # declared offset kappa = 0 (E = -U on F)
        if cfg.get("ising_scale"):
            mod = _buggy_ising_roundtrip(mod)
        return mod


def _buggy_ising_roundtrip(mod: Model) -> Model:
    """QUBO -> Ising with J~ = J/2 (should be J/4) -> QUBO. Declared offset stays the encoder's belief."""
    h, J = mod.h, mod.J
    Jt = J / 2.0
    ht = -h / 2.0 - J.sum(1) / 4.0
    kt = mod.e0 + h.sum() / 2.0 + np.triu(J, 1).sum() / 4.0
    J2 = 4.0 * Jt
    h2 = -2.0 * ht - 2.0 * Jt.sum(1)
    e2 = kt + ht.sum() + np.triu(Jt, 1).sum()
    return Model(h2, J2, e2, mod.kappa, mod.lam, mod.sizes)


# ----------------------------------------------------------------------------- mutation operators (Table 3)
OPS = ["PEN", "CDR", "CRH", "SGN", "DIR", "AGG", "NRM", "WGT", "IDX", "OFF", "ISG"]
Q_ONLY_XY_EXCLUDED = {"PEN", "CDR", "CRH"}


def mutant_sites(I: Inst, seed: int, per_op: int = 2):
    """Sites for each operator on this instance: list of (op, site_label, cfg)."""
    rng = np.random.default_rng(seed + 7919)
    pick = lambda lst, k: [lst[i] for i in rng.permutation(len(lst))[:k]]
    out = [("PEN", f"x{rho}", {"pen_scale": rho}) for rho in (0.5, 0.1)]
    out += [("CDR", f"B{i}", {"drop_block": i}) for i in pick(list(range(I.m)), per_op)]
    out += [("CRH", f"B{i}", {"rhs_block": i}) for i in pick(list(range(I.m)), per_op)]
    pairs = [(a, b) for a in range(I.n) for b in range(a + 1, I.n) if I.c[a, b] > 0]
    out += [("SGN", f"{a}-{b}", {"flip_pair": (a, b)}) for a, b in pick(pairs, per_op)]
    out += [("DIR", f"q{q}", {"dir_attr": q}) for q in pick(list(range(I.Q)), per_op)]
    mult = [q for q in range(I.Q) if I.types[q] == MULT]
    out += [("AGG", f"q{q}", {"nolog_attr": q}) for q in pick(mult, per_op)]
    out += [("NRM", f"q{q}", {"nonorm_attr": q}) for q in pick(list(range(I.Q)), per_op)]
    ws = [x for x, val in (("alpha", I.alpha), ("beta", I.beta), ("gamma", I.gamma)) if val > 0]
    ws += [("omega", q) for q in range(I.Q)]
    out += [("WGT", str(x), {"drop_w": x}) for x in pick(ws, 3)]
    out += [("IDX", f"B{i}", {"idx_block": i}) for i in pick(list(range(I.m)), per_op)]
    out += [("OFF", "-", {"stale_offset": True}), ("ISG", "-", {"ising_scale": True})]
    return out


HELDOUT2_OPS = ["SQR", "OMN", "RLS", "BIA", "CPW", "TRP"]


def heldout2_sites(I: Inst, seed: int, per_op: int = 2):
    """Second, unseen operator set used only after the exact-increment relations were designed."""
    rng = np.random.default_rng(seed + 9001)
    pick = lambda lst, k: [lst[i] for i in rng.permutation(len(lst))[:k]]
    out = [("SQR", f"q{q}", {"sqrt_attr": q}) for q in pick(list(range(I.Q)), per_op)]
    out += [("OMN", f"q{q}", {"blockrange_attr": q}) for q in pick(list(range(I.Q)), per_op)]
    if I.alpha > 0: out += [("RLS", "-", {"rel_scale": True})]
    out += [("BIA", f"a{a}", {"bias_cand": a}) for a in pick(list(range(I.n)), per_op)]
    out += [("CPW", "-", {"omega_scale": True})]
    if I.D: out += [("TRP", "-", {"transpose_edge": True})]
    return out


HELDOUT_OPS = ["ZSC", "DPR", "CLP", "SWP", "DBL"]


def heldout_sites(I: Inst, seed: int, per_op: int = 2):
    """Operators NOT used when designing the encoding-level oracles (generalisation test)."""
    rng = np.random.default_rng(seed + 4243)
    pick = lambda lst, k: [lst[i] for i in rng.permutation(len(lst))[:k]]
    pairs = [(a, b) for a in range(I.n) for b in range(a + 1, I.n) if I.c[a, b] > 0]
    out = [("ZSC", f"q{q}", {"z_attr": q}) for q in pick(list(range(I.Q)), per_op)]
    out += [("DPR", f"{a}-{b}", {"drop_pair": (a, b)}) for a, b in pick(pairs, per_op)]
    out += [("CLP", f"q{q}", {"clip_attr": q}) for q in pick(list(range(I.Q)), per_op)]
    qp = [(a, b) for a in range(I.Q) for b in range(a + 1, I.Q)]
    out += [("SWP", f"{a}<->{b}", {"swap_w": (a, b)}) for a, b in pick(qp, per_op)]
    out += [("DBL", "-", {"double_gamma": True})]
    return out


# ----------------------------------------------------------------------------- PSC (Theorem 1)
def margins(mod: Model):
    h, J = mod.h, mod.J
    Jp, Jm = np.maximum(J, 0), np.minimum(J, 0)
    off = np.concatenate([[0], np.cumsum(mod.sizes)]).astype(int)
    ein, eout = [], []
    n = len(h)
    for i in range(len(mod.sizes)):
        blk = np.arange(off[i], off[i + 1]); out = np.setdiff1d(np.arange(n), blk)
        ein.append(-min(h[a] + Jp[a, out].sum() for a in blk))
        best = np.inf
        for a in blk:
            sm = Jm[a, blk].sum() - Jm[a, a]; om_ = Jm[a, out].sum()
            for b2 in blk:
                if b2 == a: continue
                best = min(best, h[a] + J[a, b2] + (sm - Jm[a, b2]) + om_)
        eout.append(best)
    return np.array(ein), np.array(eout)


def certified(mod: Model) -> bool:
    ein, eout = margins(mod)
    return bool(ein.min() > 0 and eout.min() > 0)


def Lambda_bound(I: Inst) -> float:
    w = ref_weights(I)
    return float(np.max(np.abs(w) + np.abs(I.gamma * I.c).sum(1)))


# ----------------------------------------------------------------------------- exact minimisation + equivalence filter
EXH_MAX_N = 20


def exact_min(mod: Model, cert: bool | None = None):
    """Return (argmin x, energy, tie_set_size). Enumerates F if certified, else {0,1}^n."""
    if cert is None: cert = certified(mod)
    X = XF(mod.sizes) if cert else Xall(len(mod.h))
    e = mod.E(X); j = int(np.argmin(e))
    return X[j].copy(), float(e[j]), X, e


def equivalent(mod0: Model, mod1: Model, I: Inst) -> bool:
    """Algorithm 2 equivalence test of a mutant against the original on instance I."""
    c0, c1 = certified(mod0), certified(mod1)
    if c0 and c1:
        X = XF(I); e0, e1 = mod0.E(X), mod1.E(X)
    else:
        X = Xall(I.n); e0, e1 = mod0.E(X), mod1.E(X)
    s0 = e0 <= e0.min() + TOL * (1 + abs(e0.min())); s1 = e1 <= e1.min() + TOL * (1 + abs(e1.min()))
    if not np.array_equal(s0, s1): return False
    XFm = XF(I)
    d0 = mod0.E(XFm) - mod0.kappa; d1 = mod1.E(XFm) - mod1.kappa
    return bool(np.all(np.abs(d0 - d1) <= TOL * (1 + np.abs(d0))))


# ----------------------------------------------------------------------------- ECO (conformance)
def eco_pass(mod: Model, I: Inst, eps: float = TOL, nsamp: int | None = None, rng=None) -> bool:
    X = XF(I)
    if nsamp is not None and nsamp < len(X):
        X = X[rng.integers(0, len(X), nsamp)]
    d = mod.E(X) - mod.kappa + ref_U(I, X)
    return bool(np.all(np.abs(d) <= eps * (1 + np.abs(ref_U(I, X)))))


def psc_exhaustive_kill(mod: Model, I: Inst) -> bool:
    """PSC fails AND exhaustive minimisation finds an infeasible minimiser (Alg. 3 lines 5-6)."""
    if certified(mod): return False
    if I.n > EXH_MAX_N: return False
    X = Xall(I.n); e = mod.E(X)
    ok = e <= e.min() + TOL * (1 + abs(e.min()))
    return bool(np.any(~feasible_rows(X[ok], I.sizes)))


# ----------------------------------------------------------------------------- metamorphic relations (Table 4)
MRS = ["MR1", "MR2", "MR3", "MR4", "MR5"]          # the five relations of the draft
MRS_EXT = MRS + ["MR6"]                            # + MR6 BEST (extension, see README)


def _reindex(I: Inst, new_sizes, src_idx, v, r, c) -> Inst:
    return replace(I, sizes=new_sizes, v=v, r=r, c=c)


def mr_followup(name: str, I: Inst, rng) -> tuple | None:
    """Return (I', info) or None when the relation is not applicable."""
    n = I.n
    if name == "MR1":                                    # PERM
        perm = np.concatenate([b[rng.permutation(len(b))] for b in I.blocks()])
        return replace(I, v=I.v[perm], r=I.r[perm], c=I.c[np.ix_(perm, perm)]), {}
    if name == "MR2":                                    # DOMI
        bi = int(rng.integers(0, I.m)); blk = I.blocks()[bi]; a = int(rng.choice(blk))
        lo, hi = I.v.min(0), I.v.max(0)
        va = I.v[a].copy(); vn = np.empty_like(va)
        for q in range(I.Q):
            worse_hi = (I.types[q] == COST)             # worse = larger for cost, smaller for benefit/mult
            vn[q] = va[q] + rng.random() * (hi[q] - va[q]) if worse_hi else lo[q] + rng.random() * (va[q] - lo[q])
        rn = I.r[a] * rng.random(); eta = rng.random()
        end = blk[-1] + 1
        v = np.insert(I.v, end, vn, axis=0); r = np.insert(I.r, end, rn)
        c = np.insert(I.c, end, eta * I.c[a], axis=0)
        col = np.insert(I.c[:, a] * eta, end, 0.0)      # new column for a'
        c = np.insert(c, end, col, axis=1)
        c[end, end] = 0.0
        sizes = list(I.sizes); sizes[bi] += 1
        return _reindex(I, sizes, None, v, r, c), {}
    if name == "MR3":                                    # UNIT
        q = int(rng.integers(0, I.Q)); s = float(np.exp(rng.uniform(np.log(0.1), np.log(10))))
        v = I.v.copy(); v[:, q] *= s
        return replace(I, v=v), {}
    if name == "MR4":                                    # IMPR (precondition: a is not the extremum of attribute q)
        cands = [(a, q) for a in range(n) for q in range(I.Q)
                 if I.v[:, q].min() < I.v[a, q] < I.v[:, q].max()]
        if not cands: return None
        a, q = cands[int(rng.integers(0, len(cands)))]
        lo, hi = I.v[:, q].min(), I.v[:, q].max()
        v = I.v.copy(); old = v[a, q]
        target = lo if I.types[q] == COST else hi        # better direction
        new = old + rng.uniform(0.2, 0.9) * (target - old)
        v[a, q] = new; I2 = replace(I, v=v)
        delta = float(ref_weights(I2)[a] - ref_weights(I)[a])
        if delta <= 1e-12: return None
        return I2, {"a": a, "delta": delta}
    if name == "MR6":                                    # BEST: add a globally dominant candidate; it must be selected
        bi = int(rng.integers(0, I.m)); blk = I.blocks()[bi]; end = blk[-1] + 1
        lo, hi = I.v.min(0), I.v.max(0)
        vn = np.array([lo[q] if I.types[q] == COST else hi[q] for q in range(I.Q)])
        rn = float(I.r.max()); crow = I.c[blk].max(0)
        v = np.insert(I.v, end, vn, axis=0); r = np.insert(I.r, end, rn)
        c = np.insert(I.c, end, crow, axis=0)
        c = np.insert(c, end, np.insert(crow, end, 0.0)[:I.n + 1] if False else np.concatenate([crow[:end], [0.0], crow[end:]]), axis=1)
        c[end, end] = 0.0
        sizes = list(I.sizes); sizes[bi] += 1
        return _reindex(I, sizes, None, v, r, c), {"idx": int(end), "lo": int(blk[0]), "hi": int(end)}
    if name == "MR5":                                    # DROP
        if not I.D: return None
        e = I.D[int(rng.integers(0, len(I.D)))]
        c = I.c.copy(); b = I.blocks()
        c[np.ix_(b[e[0]], b[e[1]])] = 0.0; c[np.ix_(b[e[1]], b[e[0]])] = 0.0
        return replace(I, c=c, D=[d for d in I.D if d != e]), {}
    raise ValueError(name)


def y_hat(mod: Model, x) -> float:
    return float(-(mod.E(x)[0] - mod.kappa))


def mr_relation(name: str, y, y2, info, xhat, xhat2=None, mod2=None, eps=TOL) -> bool:
    tol = 1e-7 * max(1.0, abs(y))
    if name == "MR6":   # monotone value, and swapping the dominant candidate in cannot make the reported value worse
        xs = xhat2.copy(); xs[info["lo"]:info["hi"] + 1] = 0.0; xs[info["idx"]] = 1.0
        return (y2 >= y - tol) and (y_hat(mod2, xs) >= y2 - 1e-7 * max(1.0, abs(y2)))
    if name in ("MR1", "MR2", "MR3"): return abs(y2 - y) <= tol
    if name == "MR4":
        d = info["delta"]
        if not (y - tol <= y2 <= y + d + tol): return False
        if xhat[info["a"]] > 0.5: return abs(y2 - (y + d)) <= tol
        return True
    if name == "MR5": return y2 <= y + tol
    raise ValueError(name)


# ----------------------------------------------------------------------------- encoding-level oracles (reference-free, solver-free)
# These compare the encoder's own QUBO coefficients (and the penalty weight lam it declares, Definition 4)
# on related instances. They need neither a reference implementation of U nor any solver run.
EMR_NAMES = ["EMR_UNIT", "EMR_POW", "EMR_PERM", "EMR_ATTR", "EMR_REL", "EMR_COMPAT", "EMR_INCR"]


def _obj_part(mod: Model):
    """Objective part of the QUBO given the declared penalty weight: f_h = h + lam, f_J = J - 2 lam on same-block pairs."""
    n = len(mod.h); off = np.concatenate([[0], np.cumsum(mod.sizes)]).astype(int)
    same = np.zeros((n, n), bool)
    for i in range(len(mod.sizes)): same[off[i]:off[i + 1], off[i]:off[i + 1]] = True
    np.fill_diagonal(same, False)
    return mod.h + mod.lam, mod.J - 2.0 * mod.lam * same, same


def _eq(a, b, tol=1e-9): return bool(np.all(np.abs(a - b) <= tol * (1 + np.abs(a))))


def _edge_mask(I: Inst):
    em = np.zeros((I.n, I.n), bool); b = I.blocks()
    for (i, j) in I.D:
        em[np.ix_(b[i], b[j])] = True; em[np.ix_(b[j], b[i])] = True
    return em


def wf_audit_pass(mod: Model, I: Inst) -> bool:
    """One-hot penalty well-formedness: same-block couplings = 2*lam, constant = lam*m, no coupling on non-dependent pairs."""
    fh, fJ, same = _obj_part(mod)
    ok_same = _eq(fJ[same], 0.0) if same.any() else True
    ok_off = abs(mod.e0 - mod.lam * len(mod.sizes)) <= 1e-9 * (1 + mod.lam * len(mod.sizes))
    cross = ~same & ~np.eye(len(mod.h), dtype=bool)
    ok_non = _eq(fJ[cross & ~_edge_mask(I)], 0.0)
    return bool(ok_same and ok_off and ok_non)


def emr_checks(enc: Encoder, I: Inst, mod: Model, rng) -> dict:
    """Return {name: violated?} for the six encoding-level metamorphic relations."""
    out = {k: False for k in EMR_NAMES}
    fh, fJ, _ = _obj_part(mod); blocks = I.blocks()
    def f2(I2): return _obj_part(enc(I2))[:2]
    for q in range(I.Q):                                              # UNIT: v_q -> s v_q leaves f unchanged
        v = I.v.copy(); v[:, q] *= float(np.exp(rng.uniform(np.log(0.1), np.log(10))))
        h2, J2 = f2(replace(I, v=v))
        if not (_eq(fh, h2) and _eq(fJ, J2)): out["EMR_UNIT"] = True
        if I.types[q] == MULT:                                        # POW: v_q -> v_q^s (ln v scaled) leaves f unchanged
            v = I.v.copy(); v[:, q] = v[:, q] ** float(rng.uniform(0.5, 2.0))
            h2, J2 = f2(replace(I, v=v))
            if not (_eq(fh, h2) and _eq(fJ, J2)): out["EMR_POW"] = True
    perm = np.concatenate([b[rng.permutation(len(b))] for b in blocks])   # PERM: candidates relabelled inside blocks
    h2, J2 = f2(replace(I, v=I.v[perm], r=I.r[perm], c=I.c[np.ix_(perm, perm)]))
    if not (_eq(fh[perm], h2) and _eq(fJ[np.ix_(perm, perm)], J2)): out["EMR_PERM"] = True
    for blk in blocks:                                                # ATTR: improving one attribute lowers only that candidate's f_h
        for q in range(I.Q):
            lo, hi = I.v[:, q].min(), I.v[:, q].max()
            cands = [a for a in blk if lo < I.v[a, q] < hi]
            if not cands: continue
            a = int(rng.choice(cands)); v = I.v.copy()
            target = lo if I.types[q] == COST else hi
            v[a, q] += rng.uniform(0.2, 0.9) * (target - v[a, q])
            h2, J2 = f2(replace(I, v=v)); keep = np.arange(I.n) != a
            if not (h2[a] < fh[a] - 1e-12 and _eq(fh[keep], h2[keep]) and _eq(fJ, J2)): out["EMR_ATTR"] = True
            # INCR: the decrement must equal beta * omega_q * (change of the min-max score), a spec property needing no U
            def _sc(x): return (np.log(x) if I.types[q] == MULT else x)
            L0, L1 = _sc(lo), _sc(hi)
            dphi = abs(_sc(v[a, q]) - _sc(I.v[a, q])) / (L1 - L0)
            if abs((fh[a] - h2[a]) - I.beta * I.omega[q] * dphi) > 1e-9 * (1 + abs(fh[a])): out["EMR_INCR"] = True
            # near-extreme probe: pushes the normalised score towards 1 (exposes clipping / saturation faults)
            v3 = I.v.copy(); v3[a, q] = target - 0.01 * (target - I.v[a, q]) if False else (lo + 0.01 * (hi - lo) if I.types[q] == COST else hi - 0.01 * (hi - lo))
            if lo < v3[a, q] < hi:
                h3, J3 = f2(replace(I, v=v3))
                d3 = abs(_sc(v3[a, q]) - _sc(I.v[a, q])) / (L1 - L0)
                dec = fh[a] - h3[a]; exp_ = I.beta * I.omega[q] * d3 * (1 if (I.types[q] == COST) == (v3[a, q] < I.v[a, q]) or (I.types[q] != COST and v3[a, q] > I.v[a, q]) else -1)
                if abs(dec - exp_) > 1e-9 * (1 + abs(fh[a])): out["EMR_INCR"] = True
    if I.alpha > 0:                                                   # REL: raising a relevance lowers only that candidate's f_h
        for blk in blocks:
            a = int(rng.choice(blk)); r2 = I.r.copy(); r2[a] += 0.2
            h2, J2 = f2(replace(I, r=r2)); keep = np.arange(I.n) != a
            if not (h2[a] < fh[a] - 1e-12 and _eq(fh[keep], h2[keep]) and _eq(fJ, J2)): out["EMR_REL"] = True
            if abs((fh[a] - h2[a]) - I.alpha * 0.2) > 1e-9 * (1 + abs(fh[a])): out["EMR_INCR"] = True
    if I.gamma > 0 and I.D:                                           # COMPAT: raising every compatibility lowers every edge coupling
        em = _edge_mask(I); c2 = I.c + 0.1 * em
        h2, J2 = f2(replace(I, c=c2))
        if not (_eq(fh, h2) and np.all(J2[em] < fJ[em] - 1e-12) and _eq(fJ[~em], J2[~em])): out["EMR_COMPAT"] = True
        if not np.allclose(fJ[em] - J2[em], I.gamma * 0.1, atol=1e-9, rtol=1e-9): out["EMR_INCR"] = True
        pairs = [(a, b) for a in range(I.n) for b in range(a + 1, I.n) if em[a, b]]   # single-pair probes
        for t in rng.permutation(len(pairs))[:6]:
            a, b = pairs[t]; c3 = I.c.copy(); c3[a, b] += 0.3; c3[b, a] += 0.3
            h3, J3 = f2(replace(I, c=c3)); want = fJ.copy(); want[a, b] -= I.gamma * 0.3; want[b, a] -= I.gamma * 0.3
            if not (_eq(fh, h3) and np.allclose(J3, want, atol=1e-9, rtol=1e-9)): out["EMR_INCR"] = True
    return out


# ----------------------------------------------------------------------------- specification-parameterised oracle (QUENTRA-SPEC)
def minmax_log_scores(I: Inst) -> np.ndarray:
    """Default declared scoring spec: min-max normalised (log for MULT; cost inverted), omega-weighted. Written from the problem statement."""
    s = np.zeros(I.n)
    for q in range(I.Q):
        col = np.log(I.v[:, q]) if I.types[q] == MULT else I.v[:, q].astype(float)
        lo, hi = col.min(), col.max()
        x = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
        s += I.omega[q] * ((1.0 - x) if I.types[q] == COST else x)
    return s


def spec_checks(enc, I: Inst, mod: Model, score_fn, rng) -> dict:
    """Scoring-parameterised conformance of the encoder's node and edge coefficients to a DECLARED scoring function
    (not a full reference: no U, no solver, no penalty or construction knowledge).
    SPEC_NODE: f_h = -(alpha*r + beta*score_fn(I)) on I and on random follow-ups (attribute edits, rescalings, relevance edits, block permutation).
    SPEC_EDGE: f_J = -gamma*c on dependency pairs on I and on a compatibility follow-up."""
    out = {"SPEC_NODE": False, "SPEC_EDGE": False}
    fh, fJ, _ = _obj_part(mod); em = _edge_mask(I); blocks = I.blocks()
    want = lambda I_: -(I_.alpha * I_.r + I_.beta * score_fn(I_))
    if not _eq(fh, want(I), 1e-9): out["SPEC_NODE"] = True
    if em.any() and not _eq(fJ[em], -(I.gamma * I.c)[em], 1e-9): out["SPEC_EDGE"] = True
    if not _eq(fJ[~em], 0.0, 1e-9): out["SPEC_EDGE"] = True
    variants = []
    for _ in range(3):                                      # attribute edit towards better / worse
        q = int(rng.integers(0, I.Q)); a = int(rng.integers(0, I.n)); v = I.v.copy(); lo, hi = I.v[:, q].min(), I.v[:, q].max()
        v[a, q] = lo + rng.random() * (hi - lo) if hi > lo else v[a, q]; variants.append(replace(I, v=v))
    q = int(rng.integers(0, I.Q)); v = I.v.copy(); v[:, q] *= float(np.exp(rng.uniform(np.log(0.1), np.log(10)))); variants.append(replace(I, v=v))
    if I.alpha > 0:
        r2 = I.r.copy(); r2[int(rng.integers(0, I.n))] += 0.2; variants.append(replace(I, r=r2))
    for I2 in variants:
        m2 = enc(I2); h2, J2, _ = _obj_part(m2)
        if not _eq(h2, want(I2), 1e-9): out["SPEC_NODE"] = True
    if em.any():
        c2 = I.c + 0.1 * em; m2 = enc(replace(I, c=c2)); _, J2, _ = _obj_part(m2)
        if not _eq(J2[em], -(I.gamma * c2)[em], 1e-9): out["SPEC_EDGE"] = True
    return out


# --------------------------------------------------------------------------- device-precision oracles (RQ5)
def device_grid(mod: Model, bits: int):
    """Uniform quantisation of h and J onto the 2**bits levels a device can represent over their full range."""
    co = np.concatenate([mod.h.ravel(), mod.J.ravel()]); A = float(np.abs(co).max())
    step = 2.0 * A / (2 ** bits - 1)
    q = lambda x: np.round(x / step) * step
    return Model(q(mod.h), q(mod.J), mod.e0, 0.0, mod.lam, list(mod.sizes)), step


def prec_checks(mod: Model, I: Inst, bits: int = 8) -> dict:
    """Does a mathematically correct encoding survive the device's coefficient precision?

    PREC_SOUND  solver-free conservative certificate. Each coefficient moves by at most step/2 under
                quantisation, and a one-hot solution reads m linear and |D| quadratic coefficients, so its
                energy moves by at most (m+|D|)*step/2. Two feasible solutions can only stay distinguishable
                if their energy gap exceeds twice that. No false negatives; loose, so it over-warns.
    PREC_DET    deterministic check on the actual grid: the feasible optimum must be unchanged after
                quantisation. Exact, and costs one feasible-set evaluation (as ECO does).
    PRECISION_RATIO  max|coef| / min nonzero |coef| — the dynamic range the device must represent.
    """
    co = np.concatenate([mod.h.ravel(), mod.J[np.triu_indices(I.n, 1)]])
    nz = np.abs(co[np.abs(co) > 1e-12])
    mq, step = device_grid(mod, bits)
    X = XF(I); Ee = mod.E(X)
    E = np.sort(np.unique(np.round(Ee, 12))); gap = float(E[1] - E[0]) if len(E) > 1 else float("inf")
    budget = (I.m + len(I.D)) * step
    return {"PREC_SOUND": bool(gap <= budget),
            "PREC_DET": bool(int(np.argmin(mq.E(X))) != int(np.argmin(Ee))),
            "PRECISION_RATIO": float(nz.max() / nz.min()),
            "FEASIBLE_GAP": gap, "QUANT_BUDGET": float(budget)}
