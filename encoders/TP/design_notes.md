# Design notes
1. Scoring: log-transform every strictly positive attribute (so multiplicative aggregation becomes additive), z-score over all candidates (population std), negate z for COST, squash with a logistic to (0,1).
2. Combination: score_a = sum_q (omega_q / sum omega) * sigmoid(z_aq); linear weight w_a = alpha*r_a + beta*score_a; compatibility enters as gamma*c_ab per selected pair.
3. Penalty: E = -U + lam * sum_blocks (sum x - 1)^2 with lam = 1 + max_a(|w_a| + |gamma| * sum_b |c_ab|); this exceeds the largest possible objective change from adding/removing one candidate, so every infeasible x can be strictly improved and global minimisers are feasible.
4. Construction: build Ising coefficients in spins s = 2x-1 (objective and per-block penalty), then convert to QUBO: h = 2hs - 2 sum_b Js_ab, J = 4 Js, e0 = off - sum hs + 0.5 sum Js.
5. Variable a = position of candidate in the instance; J is symmetric with zero diagonal, pair {a,b} contributes J_ab x_a x_b.

Faults
- F01 cost attributes not inverted (z sign not flipped).
- F02 multiplicative attributes z-scored on raw values instead of log values.
- F03 np.std with ddof=1 instead of population std (small scale drift).
- F04 attribute weights divided by max(omega) instead of sum(omega).
- F05 relevance term alpha*r left out of linear weights (only matters when alpha>0, i.e. S3).
- F06 penalty weight = max|w| with no margin and no compatibility term (too small; breaks feasibility on many instances).
- F07 constant offset of the one-hot penalty omitted (energies shifted, minimiser unchanged).
- F08 one-hot pair terms only between neighbouring candidates (equivalent only for block size 2).
- F09 block loop stops early, so the last block has no one-hot penalty.
- F10 weights reversed inside each block while compatibility indexing is not (index mapping mismatch).
- F11 only the upper triangle of J filled, not symmetrised (couplings halved by the 0.5 x^T J x convention).
- F12 penalty weight scaled by 1e10 "to be safe": float cancellation corrupts energies of feasible points (~1e-4).
- F13 (compound) Ising->QUBO uses factor 2 instead of 4 on J and a sign error in the constant.
- F14 (compound) omega ignored (uniform attribute weights) and compatibility doubled (ordered pairs).
- F15 (compound) dependency graph assumed to be a chain (non-adjacent S3 edges lost) and compat constant dropped.
