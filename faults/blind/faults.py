"""Faulty QUBO encoders. Each fault is Inst -> Model; descriptions are in faults_doc.md."""
import numpy as np
from encoder_clean import encode, scores, Model, Inst
from instances import COST, MULT


# ---- building blocks, identical to the clean logic; each fault changes what it needs
def _scores(I, log_mult=True, flip=lambda q, t: t == COST, norm=None, omega=None, attrs=None):
    om = I.omega if omega is None else omega
    qos = np.zeros(I.n)
    for q in range(I.Q) if attrs is None else attrs:
        col = np.log(I.v[:, q]) if (log_mult and I.types[q] == MULT) else I.v[:, q].astype(float)
        if norm is None:
            lo, hi = col.min(), col.max()
            s = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
        else:
            s = norm(I, col)
        if flip(q, I.types[q]):
            s = 1.0 - s
        qos += om[q] * s
    return qos


def _terms(I, qos=None):
    w = I.alpha * I.r + I.beta * (scores(I) if qos is None else qos)
    return w, I.gamma * I.c


def _lam(w, C):
    return 1.1 * np.max(np.abs(w) + np.abs(C).sum(1))


def _build(I, w, C, lam=None, groups=None, pairs=None, lin=1.0, quad=2.0):
    lam = _lam(w, C) if lam is None else lam
    groups = I.blocks() if groups is None else groups
    pairs = (lambda b: [(a, c) for k, a in enumerate(b) for c in b[k + 1:]]) if pairs is None else pairs
    h = -w.copy()
    J = -C.copy()
    e0 = 0.0
    for blk in groups:
        h[blk] += -lin * lam
        for a, b in pairs(blk):
            J[a, b] += quad * lam
            J[b, a] += quad * lam
        e0 += lam
    return Model(h, J, e0, 0.0, lam, list(I.sizes))


def _to_ising(m):                       # x = (1+s)/2 ; E = hs.s + 0.5 s.Js.s + off
    Js = m.J / 4.0
    hs = m.h / 2.0 + m.J.sum(1) / 4.0
    off = m.e0 + m.h.sum() / 2.0 + m.J.sum() / 8.0
    return hs, Js, off


def _from_ising(m, hs, Js, off):
    J = 4.0 * Js
    h = 2.0 * hs - 2.0 * Js.sum(1)
    e0 = off - hs.sum() + 0.5 * Js.sum()
    return Model(h, J, float(e0), 0.0, m.lam, m.sizes)


def _drop_edge(I, C, edge):
    C = C.copy()
    bl = I.blocks()
    i, j = edge
    C[np.ix_(bl[i], bl[j])] = 0.0
    C[np.ix_(bl[j], bl[i])] = 0.0
    return C


def _per_block_norm(I, col):
    s = np.zeros_like(col)
    for b in I.blocks():
        lo, hi = col[b].min(), col[b].max()
        if hi > lo:
            s[b] = (col[b] - lo) / (hi - lo)
    return s


def fault_max_only_norm(I):
    return _build(I, *_terms(I, _scores(I, norm=lambda I, c: c / c.max())))


def fault_mult_not_logged(I):
    return _build(I, *_terms(I, _scores(I, log_mult=False)))


def fault_pooled_norm(I):
    cols = [np.log(I.v[:, q]) if I.types[q] == MULT else I.v[:, q] for q in range(I.Q)]
    lo, hi = np.min(cols), np.max(cols)
    return _build(I, *_terms(I, _scores(I, norm=lambda I, c: (c - lo) / (hi - lo))))


def fault_per_block_norm(I):
    return _build(I, *_terms(I, _scores(I, norm=_per_block_norm)))


def fault_epsilon_too_large(I):
    return _build(I, *_terms(I, _scores(I, norm=lambda I, c: (c - c.min()) / (c.max() - c.min() + 1e-2))))


def fault_cost_not_flipped(I):
    return _build(I, *_terms(I, _scores(I, flip=lambda q, t: False)))


def fault_last_cost_not_flipped(I):
    last = max(q for q, t in enumerate(I.types) if t == COST)
    return _build(I, *_terms(I, _scores(I, flip=lambda q, t: t == COST and q != last)))


def fault_linear_sign(I):
    m = _build(I, *_terms(I))
    w, _ = _terms(I)
    m.h = m.h + 2 * w
    return m


def fault_compat_sign(I):
    m = _build(I, *_terms(I))
    m.J = m.J + 2 * I.gamma * I.c
    return m


def fault_alpha_beta_swapped(I):
    return _build(I, I.beta * I.r + I.alpha * scores(I), I.gamma * I.c)


def fault_omega_rolled(I):
    return _build(I, *_terms(I, _scores(I, omega=np.roll(I.omega, 1))))


def fault_last_attribute_dropped(I):
    return _build(I, *_terms(I, _scores(I, attrs=range(I.Q - 1))))


def fault_relevance_omitted(I):
    return _build(I, I.beta * scores(I), I.gamma * I.c)


def fault_gamma_twice(I):
    w, C = _terms(I)
    return _build(I, w, I.gamma * C)


def fault_last_edge_dropped(I):
    w, C = _terms(I)
    return _build(I, w, _drop_edge(I, C, I.D[-1]))


def fault_first_edge_transposed(I):
    w, C = _terms(I)
    C = C.copy()
    bl = I.blocks()
    i, j = I.D[0]
    T = C[np.ix_(bl[i], bl[j])].T.copy()
    C[np.ix_(bl[i], bl[j])] = T
    C[np.ix_(bl[j], bl[i])] = T.T
    return _build(I, w, C)


def fault_small_compat_pruned(I):
    w, C = _terms(I)
    return _build(I, w, np.where(I.c < 0.15, 0.0, C))


def fault_penalty_no_margin(I):
    w, C = _terms(I)
    return _build(I, w, C, lam=_lam(w, C) / 1.1)


def fault_pair_coeff_halved(I):
    return _build(I, *_terms(I), quad=1.0)


def fault_linear_coeff_doubled(I):
    return _build(I, *_terms(I), lin=2.0)


def fault_constant_counted_once(I):
    m = _build(I, *_terms(I))
    m.e0 = float(m.lam)
    return m


def fault_last_block_unpenalised(I):
    w, C = _terms(I)
    return _build(I, w, C, groups=I.blocks()[:-1])


def fault_adjacent_pairs_only(I):
    return _build(I, *_terms(I), pairs=lambda b: zip(b[:-1], b[1:]))


def fault_lambda_from_first_block(I):
    w, C = _terms(I)
    b = I.blocks()[0]
    return _build(I, w, C, lam=1.1 * np.max(np.abs(w[b]) + np.abs(C[b]).sum(1)))


def fault_small_blocks_skipped(I):
    w, C = _terms(I)
    return _build(I, w, C, groups=[b for b in I.blocks() if len(b) > 2])


def fault_groups_shifted(I):
    w, C = _terms(I)
    return _build(I, w, C, groups=[(b + 1) % I.n for b in I.blocks()])


def fault_groups_interleaved(I):
    w, C = _terms(I)
    return _build(I, w, C, groups=[np.arange(i, I.n, I.m) for i in range(I.m)])


def fault_last_block_weights_reversed(I):
    w, C = _terms(I)
    m = _build(I, w, C)
    b = I.blocks()[-1]
    m.h[b] += w[b] - w[b][::-1]
    return m


def fault_couplings_double_counted(I):
    m = _build(I, *_terms(I))
    m.J = m.J + m.J.T
    return m


def fault_compat_halved(I):
    w, C = _terms(I)
    U = np.triu(C)
    return _build(I, w, 0.5 * (U + U.T))


def fault_constant_sign(I):
    m = _build(I, *_terms(I))
    m.e0 = -m.e0
    return m


def fault_spin_convention_mismatch(I):
    m = _build(I, *_terms(I))
    hs, Js, off = _to_ising(m)
    return _from_ising(m, -hs, Js, off)


def fault_ising_field_missing_coupling(I):
    m = _build(I, *_terms(I))
    _, Js, off = _to_ising(m)
    return _from_ising(m, m.h / 2.0, Js, off)


def fault_ising_offset_missing_coupling(I):
    m = _build(I, *_terms(I))
    hs, Js, off = _to_ising(m)
    return _from_ising(m, hs, Js, off - m.J.sum() / 8.0)


def fault_coeffs_rounded(I):
    m = _build(I, *_terms(I))
    m.h, m.J = np.round(m.h, 1), np.round(m.J, 1)
    return m


def fault_autoscale_without_offset(I):
    m = _build(I, *_terms(I))
    s = max(np.abs(m.h).max(), np.abs(m.J).max())
    m.h, m.J = m.h / s, m.J / s
    return m


def fault_coeffs_clipped(I):
    m = _build(I, *_terms(I))
    m.h, m.J = np.clip(m.h, -4, 4), np.clip(m.J, -4, 4)
    return m


def fault_huge_penalty_float32(I):
    w, C = _terms(I)
    m = _build(I, w, C, lam=1e8)
    m.h, m.J = m.h.astype(np.float32), m.J.astype(np.float32)
    return m


def fault_c_weak_lambda_and_half_pairs(I):
    w, C = _terms(I)
    return _build(I, w, C, lam=np.max(np.abs(w)), quad=1.0)


def fault_c_no_log_and_epsilon(I):
    q = _scores(I, log_mult=False, norm=lambda I, c: (c - c.min()) / (c.max() - c.min() + 1e-2))
    return _build(I, *_terms(I, q))


def fault_c_unpenalised_block_but_constant_kept(I):
    w, C = _terms(I)
    m = _build(I, w, C, groups=I.blocks()[:-1])
    m.e0 = float(m.lam * I.m)
    return m


def fault_c_halved_compat_and_unscaled_lambda(I):
    w, C = _terms(I)
    U = np.triu(C)
    return _build(I, w, 0.5 * (U + U.T), lam=_lam(w, I.c))


def fault_c_omega_shift_and_edge_drop(I):
    w, C = _terms(I, _scores(I, omega=np.roll(I.omega, -1)))
    return _build(I, w, _drop_edge(I, C, I.D[0]))


def fault_c_integer_quantisation(I):
    m = _build(I, *_terms(I))
    m.h, m.J = np.trunc(10 * m.h), np.trunc(10 * m.J)
    return m


def fault_c_block_norm_and_reversed_cost(I):
    q = _scores(I, norm=_per_block_norm, flip=lambda q, t: t == COST and q != 0)
    return _build(I, *_terms(I, q))


def fault_c_ising_scale_and_offset(I):
    m = _build(I, *_terms(I))
    hs, Js, off = _to_ising(m)
    return _from_ising(m, hs, 2.0 * Js, m.e0)


FAULTS = [
    dict(id="F01", fn=fault_max_only_norm, kind="single", description='Attributes divided by the column max instead of min-max scaled.'),
    dict(id="F02", fn=fault_mult_not_logged, kind="single", description='Multiplicative attributes aggregated without the log transform.'),
    dict(id="F03", fn=fault_pooled_norm, kind="single", description='One min/max over the whole attribute matrix.'),
    dict(id="F04", fn=fault_per_block_norm, kind="single", description='Min-max computed within each block, not over all candidates.'),
    dict(id="F05", fn=fault_epsilon_too_large, kind="single", description='Large epsilon (1e-2) in the min-max denominator.'),
    dict(id="F06", fn=fault_cost_not_flipped, kind="single", description='Cost attributes not inverted.'),
    dict(id="F07", fn=fault_last_cost_not_flipped, kind="single", description='Only the last cost attribute is left un-inverted.'),
    dict(id="F08", fn=fault_linear_sign, kind="single", description='Node utility enters with the wrong sign (+w).'),
    dict(id="F09", fn=fault_compat_sign, kind="single", description='Compatibility enters with +C, so compatible pairs are penalised.'),
    dict(id="F10", fn=fault_alpha_beta_swapped, kind="single", description='alpha and beta swapped.'),
    dict(id="F11", fn=fault_omega_rolled, kind="single", description='Attribute weights shifted by one position.'),
    dict(id="F12", fn=fault_last_attribute_dropped, kind="single", description='Last QoS attribute never accumulated.'),
    dict(id="F13", fn=fault_relevance_omitted, kind="single", description='Relevance term missing (visible only when alpha > 0).'),
    dict(id="F14", fn=fault_gamma_twice, kind="single", description='gamma applied twice to compatibility.'),
    dict(id="F15", fn=fault_last_edge_dropped, kind="single", description='Compatibility of the last dependency edge omitted.'),
    dict(id="F16", fn=fault_first_edge_transposed, kind="single", description='Candidate indices swapped (c[b,a] for c[a,b]) on the first edge only.'),
    dict(id="F17", fn=fault_small_compat_pruned, kind="single", description='Weak compatibilities (< 0.15) set to zero.'),
    dict(id="F18", fn=fault_penalty_no_margin, kind="single", description='Safety factor 1.1 missing from the penalty weight.'),
    dict(id="F19", fn=fault_pair_coeff_halved, kind="single", description='Pair penalty is lam instead of 2*lam.'),
    dict(id="F20", fn=fault_linear_coeff_doubled, kind="single", description='Linear penalty is -2*lam.'),
    dict(id="F21", fn=fault_constant_counted_once, kind="single", description='Penalty constant added once, not once per block.'),
    dict(id="F22", fn=fault_last_block_unpenalised, kind="single", description='Last block receives no one-hot penalty.'),
    dict(id="F23", fn=fault_adjacent_pairs_only, kind="single", description='Only neighbouring candidates in a block are penalised pairwise (matters for k >= 3).'),
    dict(id="F24", fn=fault_lambda_from_first_block, kind="single", description='Penalty bound computed from the first block only.'),
    dict(id="F25", fn=fault_small_blocks_skipped, kind="single", description='Blocks with two or fewer candidates get no penalty.'),
    dict(id="F26", fn=fault_groups_shifted, kind="single", description='One-hot groups shifted by one variable.'),
    dict(id="F27", fn=fault_groups_interleaved, kind="single", description='Penalty groups use column-major indexing (task and candidate swapped).'),
    dict(id="F28", fn=fault_last_block_weights_reversed, kind="single", description='Node utilities of the last block assigned in reverse order.'),
    dict(id="F29", fn=fault_couplings_double_counted, kind="single", description='Q + Q.T taken on an already symmetric matrix, doubling every coupling.'),
    dict(id="F30", fn=fault_compat_halved, kind="single", description='Upper-triangular compatibility averaged with its transpose, halving it.'),
    dict(id="F31", fn=fault_constant_sign, kind="single", description='Constant offset has the wrong sign.'),
    dict(id="F32", fn=fault_spin_convention_mismatch, kind="single", description='Forward conversion uses x=(1+s)/2, backward uses x=(1-s)/2.'),
    dict(id="F33", fn=fault_ising_field_missing_coupling, kind="single", description='Ising field omits the coupling row-sum contribution.'),
    dict(id="F34", fn=fault_ising_offset_missing_coupling, kind="single", description='Ising offset omits the coupling term; h and J stay right.'),
    dict(id="F35", fn=fault_coeffs_rounded, kind="single", description='h and J rounded to one decimal.'),
    dict(id="F36", fn=fault_autoscale_without_offset, kind="single", description='h and J rescaled to hardware range but the offset (and declared lam) are not.'),
    dict(id="F37", fn=fault_coeffs_clipped, kind="single", description='Coefficients clipped to [-4, 4].'),
    dict(id="F38", fn=fault_huge_penalty_float32, kind="single", description='Big-M penalty (1e8) stored in float32, so the objective is lost to rounding.'),
    dict(id="F39", fn=fault_c_weak_lambda_and_half_pairs, kind="compound", description='(a) lambda ignores couplings; (b) pair penalty is lam, not 2*lam.'),
    dict(id="F40", fn=fault_c_no_log_and_epsilon, kind="compound", description='(a) no log for multiplicative attributes; (b) 1e-2 epsilon in the denominator.'),
    dict(id="F41", fn=fault_c_unpenalised_block_but_constant_kept, kind="compound", description='(a) last block unpenalised; (b) constant still lam*m.'),
    dict(id="F42", fn=fault_c_halved_compat_and_unscaled_lambda, kind="compound", description='(a) compatibility halved by triangle averaging; (b) lambda computed from c before gamma.'),
    dict(id="F43", fn=fault_c_omega_shift_and_edge_drop, kind="compound", description='(a) weights shifted by one; (b) first dependency edge omitted.'),
    dict(id="F44", fn=fault_c_integer_quantisation, kind="compound", description='(a) coefficients scaled by 10 and truncated; (b) offset and lam not scaled.'),
    dict(id="F45", fn=fault_c_block_norm_and_reversed_cost, kind="compound", description='(a) per-block normalisation; (b) first attribute (a cost) not inverted.'),
    dict(id="F46", fn=fault_c_ising_scale_and_offset, kind="compound", description='(a) Ising J is J/2 instead of J/4; (b) QUBO constant reused as Ising offset.'),
]
