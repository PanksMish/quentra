"""Faulty variants of encoder.py.

Each fault is a copy of the clean pipeline (score -> penalty -> Ising assembly -> binary conversion)
with one or two plausible bugs switched on. `_build(I, **bugs)` with no bugs reproduces encoder.encode.
"""
import numpy as np
from instances import COST, MULT
import model


def _desirability(I, no_cost_flip=False, no_mult_log=False, raw_mad=False, per_block=False):
    n, Q = I.v.shape
    D = np.zeros((n, Q))
    groups = I.blocks() if per_block else [np.arange(n)]
    for q in range(Q):
        t_all = I.v[:, q].astype(float)
        if I.types[q] == MULT and not no_mult_log:
            t_all = np.log(t_all)
        for idx in groups:
            t = t_all[idx]
            med = np.median(t)
            mad = np.median(np.abs(t - med))
            scale = mad if raw_mad else 1.4826 * mad
            if scale <= 1e-12:
                scale = t.std()
            z = (t - med) / scale if scale > 1e-12 else np.zeros(len(idx))
            if I.types[q] == COST and not no_cost_flip:
                z = -z
            D[idx, q] = 0.5 * (1.0 + np.tanh(0.5 * z))
    return D


def _build(I, no_cost_flip=False, no_mult_log=False, raw_mad=False, per_block=False,
           lam_no_compat=False, field_k_minus_1=False, last_block_short=False,
           compat_double=False, conv_h_half=False, compat_quarter_as_half=False,
           round_scores=False, swap_alpha_beta=False, e0_sign=False):
    n = I.n
    score = _desirability(I, no_cost_flip, no_mult_log, raw_mad, per_block) @ np.asarray(I.omega, float)
    if round_scores:
        score = np.round(score, 2)
    a_w, b_w = (I.beta, I.alpha) if swap_alpha_beta else (I.alpha, I.beta)
    w = a_w * np.asarray(I.r, float) + b_w * score

    # penalty weight
    C = I.gamma * np.abs(np.asarray(I.c, float))
    np.fill_diagonal(C, 0.0)
    G = float(np.max(np.abs(w))) if lam_no_compat else float(np.max(np.abs(w) + C.sum(axis=1)))
    lam = 1.25 * G + 0.1

    # Ising assembly
    c0 = 0.0
    g = np.zeros(n)
    Gm = np.zeros((n, n))
    c0 += -0.5 * w.sum()
    g += -0.5 * w
    K = -I.gamma * (np.asarray(I.c, float) if compat_double else np.triu(np.asarray(I.c, float), 1))
    if compat_double:
        np.fill_diagonal(K, 0.0)
        K = K + K.T            # "symmetrise" a matrix that was already symmetric
        K = np.triu(K, 1)
    qk = 0.5 if compat_quarter_as_half else 0.25
    c0 += 0.25 * K.sum()
    g += 0.25 * (K.sum(axis=1) + K.sum(axis=0))
    Gm += qk * K

    off = np.concatenate([[0], np.cumsum(I.sizes)])
    for i in range(I.m):
        end = off[i + 1] - 1 if (last_block_short and i == I.m - 1) else off[i + 1]
        B = np.arange(off[i], end)
        k = len(B) if not (last_block_short and i == I.m - 1) else I.sizes[i]
        c0 += 0.25 * lam * (k + (k - 2) ** 2)
        g[B] += 0.5 * lam * ((k - 1) if field_k_minus_1 else (k - 2))
        for j, a in enumerate(B):
            for b in B[j + 1:]:
                Gm[a, b] += 0.5 * lam

    # Ising -> binary
    Gs = Gm + Gm.T
    h = 2.0 * g - (1.0 if conv_h_half else 2.0) * Gs.sum(axis=1)
    J = 4.0 * Gs
    np.fill_diagonal(J, 0.0)
    e0 = c0 + (g.sum() if e0_sign else -g.sum()) + np.triu(Gm, 1).sum()
    return model.Model(h=h, J=J, e0=float(e0), kappa=0.0, lam=float(lam), sizes=list(I.sizes))


def fault_01(I): return _build(I, no_cost_flip=True)
def fault_02(I): return _build(I, no_mult_log=True)
def fault_03(I): return _build(I, raw_mad=True)
def fault_04(I): return _build(I, per_block=True)
def fault_05(I): return _build(I, lam_no_compat=True)
def fault_06(I): return _build(I, field_k_minus_1=True)
def fault_07(I): return _build(I, last_block_short=True)
def fault_08(I): return _build(I, compat_double=True)
def fault_09(I): return _build(I, conv_h_half=True)
def fault_10(I): return _build(I, compat_quarter_as_half=True)
def fault_11(I): return _build(I, round_scores=True)
def fault_12(I): return _build(I, swap_alpha_beta=True)
def fault_13(I): return _build(I, no_mult_log=True, lam_no_compat=True)
def fault_14(I): return _build(I, last_block_short=True, conv_h_half=True)
def fault_15(I): return _build(I, raw_mad=True, e0_sign=True)


FAULTS = [
    dict(id="F01", fn=fault_01, kind="single",
         description="scoring: cost attributes not inverted, so slower/cheaper-is-better columns reward high values"),
    dict(id="F02", fn=fault_02, kind="single",
         description="scoring: multiplicative attributes normalised on the raw scale instead of the log scale"),
    dict(id="F03", fn=fault_03, kind="single",
         description="scoring constant: raw MAD used as the spread, missing the 1.4826 normal-consistency factor"),
    dict(id="F04", fn=fault_04, kind="single",
         description="scoring: median/MAD computed per block instead of over the whole instance"),
    dict(id="F05", fn=fault_05, kind="single",
         description="penalty: bound uses only max|w_a| and omits the compatibility row sums, lambda can be too small"),
    dict(id="F06", fn=fault_06, kind="single",
         description="penalty in spins: one-hot field uses (k-1) instead of (k-2), shifting every penalised linear term"),
    dict(id="F07", fn=fault_07, kind="single",
         description="indexing: off-by-one end index, last candidate of the last block is left out of its one-hot penalty"),
    dict(id="F08", fn=fault_08, kind="single",
         description="symmetry: already-symmetric c is symmetrised again, doubling every compatibility coefficient"),
    dict(id="F09", fn=fault_09, kind="single",
         description="conversion: Ising->QUBO linear term subtracts sum_b G_ab once instead of twice"),
    dict(id="F10", fn=fault_10, kind="single",
         description="constants: compatibility spin coupling uses K/2 instead of K/4 (field and constant left at K/4)"),
    dict(id="F11", fn=fault_11, kind="single",
         description="numerics: per-candidate scores rounded to two decimals before weighting"),
    dict(id="F12", fn=fault_12, kind="single",
         description="constants: alpha and beta swapped between the relevance and QoS terms"),
    dict(id="F13", fn=fault_13, kind="compound",
         description="F02 + F05: mult attributes not logged, and lambda bound ignores compatibility"),
    dict(id="F14", fn=fault_14, kind="compound",
         description="F07 + F09: last block's last candidate unpenalised, and halved coupling correction in conversion"),
    dict(id="F15", fn=fault_15, kind="compound",
         description="F03 + sign error: raw MAD spread, and the Ising field sum added rather than subtracted in e0"),
]
