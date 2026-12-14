"""Verdict engine (SDT), baselines, and per-encoder evaluation."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.stats import binom
from .core import *
from . import solvers as sv

BASELINES = ["OOV", "DIFFQ", "REFBF", "REFBFP", "MORPHQ", "RANDT", "SPECTRAL"]


@dataclass
class Cfg:
    solver: str = "EXACT"
    R: int = 30
    S: int = 1024
    p: int = 3
    delta: float = 0.01
    q: float = 0.05
    n_tau: int = 1          # random follow-ups drawn per metamorphic relation
    sweeps: int = 100
    restarts: int = 2
    eps: float = TOL
    mrs: tuple = tuple(MRS)
    adaptive: bool = False   # Lemma 6 shot budget for QAOA
    S_cap: int = 16384
    tag: str = ""
    spec: object = None      # declared scoring function Inst -> (n,) for QUENTRA-SPEC
    only_spec: bool = False  # skip solvers, MRs and baselines (solver-free oracles only)

    @property
    def Reff(self): return 1 if self.solver == "EXACT" else self.R


# ---------------------------------------------------------------- SDT (Proposition 7 + Benjamini-Hochberg)
def pvalue(V: int, R: int, delta: float) -> float:
    if V <= 0: return 1.0
    if delta <= 0: return 0.0
    return float(binom.sf(V - 1, R, min(1.0, 2 * delta)))


def bh_reject(pvals, q):
    L = len(pvals)
    if L == 0: return np.zeros(0, bool)
    order = np.argsort(pvals); ps = np.asarray(pvals)[order]
    ok = np.where(ps <= (np.arange(1, L + 1) * q / L))[0]
    rej = np.zeros(L, bool)
    if len(ok): rej[order[:ok.max() + 1]] = True
    return rej


# ---------------------------------------------------------------- per-instance context for baselines
class Ctx:
    def __init__(self, I: Inst, seed: int):
        self.I = I
        self.XF = XF(I); self.U = ref_U(I, self.XF); self.vstar = float(self.U.max())
        self.heur = self._heuristic(seed)
        n_edges = len(I.D)
        self.hi = I.m * (I.alpha + I.beta) + I.gamma * n_edges * 1.0 * 1.0 + 1e-9  # documented QoS range

    def _heuristic(self, seed, restarts=20):
        I = self.I; rng = np.random.default_rng(seed + 1); blocks = I.blocks(); best = -np.inf
        for _ in range(restarts):
            x = np.zeros(I.n)
            for b in blocks: x[rng.choice(b)] = 1
            improved = True; cur = ref_U(I, x)[0]
            while improved:
                improved = False
                for b in blocks:
                    a0 = b[np.argmax(x[b])]
                    for a in b:
                        if a == a0: continue
                        x2 = x.copy(); x2[a0] = 0; x2[a] = 1
                        u = ref_U(I, x2)[0]
                        if u > cur + 1e-12: x, cur, improved = x2, u, True; a0 = a
            best = max(best, cur)
        return float(best)


# ---------------------------------------------------------------- MORPHQ: circuit-level metamorphic relations on the QAOA circuit
def morphq_kill(mod: Model, max_n: int = 13) -> bool:
    n = len(mod.h)
    if n > max_n: return False
    X = Xall(n); d = mod.E(X); d = (d - d.min()) / max(d.max() - d.min(), 1e-12)
    g, b = [0.7], [0.4]
    base = float(np.real(np.sum(np.abs(sv._state_p(d, g, b, n)) ** 2 * d)))
    # R1: qubit relabelling leaves <H_C> unchanged
    perm = np.random.default_rng(0).permutation(n)
    dp = mod.E(X[:, np.argsort(perm)]); dp = (dp - dp.min()) / max(dp.max() - dp.min(), 1e-12)
    # (relabelled model, relabelled diagonal)
    Xp = X[:, perm]; dperm = np.empty_like(d); idx = (Xp @ (2 ** np.arange(n))).astype(int); dperm[idx] = d
    r1 = float(np.real(np.sum(np.abs(sv._state_p(dperm, g, b, n)) ** 2 * dperm)))
    # R2: mixer angle periodicity beta -> beta + pi
    r2 = float(np.real(np.sum(np.abs(sv._state_p(d, g, [b[0] + np.pi], n)) ** 2 * d)))
    return not (abs(r1 - base) < 1e-8 and abs(r2 - base) < 1e-8 and np.isfinite(base))


# ---------------------------------------------------------------- evaluation of one encoder on one instance
def feas(x, sizes): return is_feasible(x, sizes)


def _spec_flag(o):
    # structural + scoring-independent relations + declared-scoring conformance (no scoring-dependent EMR_ATTR/EMR_INCR, no MR2/4/6)
    return bool(o["PSC"] or o["WF"] or o["SPEC_NODE"] or o["SPEC_EDGE"] or any(o[k] for k in ("EMR_UNIT", "EMR_POW", "EMR_PERM", "EMR_REL", "EMR_COMPAT")))


def evaluate(I: Inst, enc: Encoder, ctx: Ctx, cfg: Cfg, seed: int) -> dict:
    import time as _t; _t0 = _t.time()
    rng = np.random.default_rng(seed)
    mod = enc(I)
    out = {}
    if cfg.only_spec:
        out["PSC"] = psc_exhaustive_kill(mod, I); out["WF"] = not wf_audit_pass(mod, I)
        out.update(emr_checks(enc, I, mod, np.random.default_rng(seed + 77))); out.update(spec_checks(enc, I, mod, cfg.spec or minmax_log_scores, np.random.default_rng(seed + 91)))
        out["QUENTRA_SPEC"] = _spec_flag(out); return out
    Xs = sv.runs(cfg.solver, mod, cfg.R, cfg.S, rng, p=cfg.p, restarts=cfg.restarts, sweeps=cfg.sweeps, adaptive_delta=(cfg.delta if cfg.adaptive else None), S_cap=cfg.S_cap)
    Rn = len(Xs)
    dr = 0.0 if cfg.solver == "EXACT" else cfg.delta

    # --- solver-free oracles
    out["PSC"] = psc_exhaustive_kill(mod, I)
    out["PSC_warn"] = not certified(mod)
    out["ECO"] = not eco_pass(mod, I, cfg.eps)

    # --- encoding-level oracles (reference-free and solver-free)
    out["WF"] = not wf_audit_pass(mod, I)
    emr = emr_checks(enc, I, mod, np.random.default_rng(seed + 77))
    out.update(emr)
    out["EMR_any1"] = bool(any(v for k_, v in emr.items() if k_ != "EMR_INCR"))
    out["EMR_any"] = bool(any(emr.values()))
    out["QUENTRA_E1"] = bool(out["PSC"] or out["WF"] or out["EMR_any1"])  # v1: structural relations only
    out["QUENTRA_E"] = bool(out["PSC"] or out["WF"] or out["EMR_any"])    # v2: + exact-increment relation (no U, no solver)

    # --- metamorphic relations
    pv, owner, Vs = [], [], []
    mr_rng = np.random.default_rng(seed + 31)
    for name in cfg.mrs:
        for _ in range(cfg.n_tau):
            r = mr_followup(name, I, mr_rng)
            if r is None: continue
            I2, info = r; mod2 = enc(I2)
            X2 = sv.runs(cfg.solver, mod2, cfg.R, cfg.S, rng, p=cfg.p, restarts=cfg.restarts, sweeps=cfg.sweeps, adaptive_delta=(cfg.delta if cfg.adaptive else None), S_cap=cfg.S_cap)
            V = 0
            for j in range(Rn):
                x, x2 = Xs[j], X2[j]
                if not (feas(x, I.sizes) and feas(x2, I2.sizes)): V += 1; continue
                if not mr_relation(name, y_hat(mod, x), y_hat(mod2, x2), info, x, x2, mod2): V += 1
            pv.append(pvalue(V, Rn, dr)); owner.append(name); Vs.append(V)
    rej = bh_reject(pv, cfg.q)
    for name in MRS_EXT: out[name] = bool(any(r_ for r_, o in zip(rej, owner) if o == name))
    out["MR_any"] = bool(rej.any()) if len(rej) else False

    if cfg.spec is not None:
        out.update(spec_checks(enc, I, mod, cfg.spec, np.random.default_rng(seed + 91))); out["QUENTRA_SPEC"] = _spec_flag(out)
        out["QUENTRA_SPEC_MR"] = bool(out["QUENTRA_SPEC"] or any(out.get(m) for m in ("MR1", "MR3", "MR5")))
    out["QUENTRA_noref"] = bool(out["QUENTRA_E"] or out["MR_any"])   # reference-free: PSC + WF + EMR + solver MRs
    out["QUENTRA"] = bool(out["QUENTRA_noref"] or out["ECO"])        # + reference conformance (optional)
    out["MR_only"] = out["MR_any"]

    # --- baselines (same SDT treatment on the source QUBO's runs)
    emin = exact_min(mod)[1]
    def base_fail(fn):
        V = sum(1 for x in Xs if fn(x)); return pvalue(V, Rn, dr) <= cfg.q
    def refbf(x): return (not feas(x, I.sizes)) or ref_U(I, x)[0] < ctx.vstar - 1e-9
    out["REFBF"] = base_fail(refbf)
    out["REFBFP"] = base_fail(lambda x: refbf(x) or abs(y_hat(mod, x) - ref_U(I, x)[0]) > 1e-7 * (1 + abs(ctx.vstar)))
    out["OOV"] = base_fail(lambda x: (not feas(x, I.sizes)) or ref_U(I, x)[0] < ctx.heur - 1e-9)
    out["DIFFQ"] = base_fail(lambda x: mod.E(x)[0] > emin + 1e-9 * (1 + abs(emin)))
    out["RANDT"] = base_fail(lambda x: (not feas(x, I.sizes)) or not (-1e-9 <= y_hat(mod, x) <= ctx.hi))
    out["MORPHQ"] = morphq_kill(mod)
    # SPECTRAL: the Hamiltonian check of MetaMorphQ (Nguyen et al. 2026, layer L6) ported to this subject.
    # Diagonalise the mutant Hamiltonian over {0,1}^n and compare its ground-state energy with the energy a
    # faithful encoding must attain, which by Definition 4 is -vstar since the penalty vanishes on feasible x.
    # Reference-based and solver-free; tolerance is the relative one used by REFBF+ rather than their
    # absolute 0.01, which is the more generous choice for the baseline.
    out["SPECTRAL"] = bool(abs(emin - (-ctx.vstar)) > 1e-7 * (1 + abs(ctx.vstar)))
    out["n_checks"] = len(pv)
    # detection cost: QUBO solves until the first kill (sequence PSC -> ECO -> MR checks in order; source solve counted once)
    calls = None
    if out["PSC"] or out["ECO"]: calls = 0
    else:
        for j, (r_, o) in enumerate(zip(rej, owner)):
            if r_: calls = 1 + (j + 1); break
    out["calls_first_kill"] = calls if calls is not None else -1
    cn = None
    if out["PSC"]: cn = 0
    else:
        for j, r_ in enumerate(rej):
            if r_: cn = 1 + (j + 1); break
    out["calls_noref"] = cn if cn is not None else -1
    out["t_eval"] = _t.time() - _t0
    return out
