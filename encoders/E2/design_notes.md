# Design notes (rank-based encoder)

NOTE: written by an LLM session that had read the QUENTRA README (not core.py). This is NOT a fully held-out encoder.

## Scoring rule
- For each attribute q, take the whole-instance rank percentile: (# candidates with strictly smaller value) / (n-1).
- Ties share the lowest rank. `mult` attributes are treated like benefit attributes (rank is invariant to the log).
- Cost attributes are inverted: 1 - percentile.
- score_a = sum_q omega_q * percentile_q(a) (weighted arithmetic mean), in [0,1].
- Linear weight w_a = alpha*r_a + beta*score_a; compatibility enters as gamma*c_ab per pair.

## Penalty rule
- E(x) = -U(x) + lam * sum_blocks (sum_{a in block} x_a - 1)^2, expanded with x^2 = x:
  h = -w - lam, J_within_block = 2*lam, J_compat = -gamma*c, e0 = lam*m.
- lam = 1.25 * max_a(|w_a| + gamma * sum_b |c_ab|) + 0.1.

## Penalty bound derivation
A block with s selected candidates costs lam*(s-1)^2 >= lam*|s-1|, while each flipped variable changes -U by at most
|w_a| + gamma*sum_b|c_ab| <= g_max, so lam > g_max makes every violation strictly worse than its repair.

## Faults
- F01: cost attributes not inverted.
- F02: omega ignored, plain mean of ranks.
- F03: rank percentile divided by block size k instead of n-1 (scores inflated).
- F04: ranks computed per block instead of per instance.
- F05: lam scaled by 0.2 (one-hot not enforced).
- F06: intra-block coupling lam instead of 2*lam.
- F07: last block's linear terms rolled by one candidate (off-by-one).
- F08: compatibility kept in upper triangle only (J asymmetric).
- F09: omega vector reversed.
- F10: sign of compatibility flipped.
- F11: penalty linear term -2*lam instead of -lam.
- F12: scores rounded to 1 decimal (numerics).
- F13 (compound): alpha dropped AND compat upper triangle only.
- F14 (compound): only first cost attribute inverted AND intra-block coupling lam.
- F15 (compound): first dependency edge coupling doubled AND e0 dropped.
