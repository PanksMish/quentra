"""Independent third-party encoder: composition QUBO built with the real dimod library (v0.12.x, all mined fixes present),
plus re-creations of the PRE-FIX behaviour of mined real faults at the API-usage level (RQ1 reproduction)."""
import numpy as np, dimod
from .core import Model, Inst

def _lam(w, C): return 1.5 * float(np.max(np.abs(w) + np.abs(C).sum(1)))   # own penalty rule, differs from the paper's 1.1*Lambda

class DimodEncoder:
    """fault in {None,'wrong_const','drop_offset','ising_identity','gamma_sign','objective_sign','var_order','node_order','lost_constraint'}"""
    def __init__(self, fault=None): self.fault = fault; self.cfg = {"fault": fault}

    def __call__(self, I: Inst) -> Model:
        from .core import Encoder
        w, C = Encoder().weights(I)            # attribute scoring is shared; only the QUBO construction differs (library under test)
        f = self.fault; n = I.n; blocks = I.blocks()
        if f == "gamma_sign": C = -C           # qokit d6371a0: gamma sign flipped
        if f == "objective_sign": w = -w; C = -C   # qokit 1aa27c1: sign of cost wrong
        if f == "half_coupling": C = 0.5 * C                       # triangle double-count/halving bug in coupling assembly
        if f == "term_scale":                  # qokit 94e3024: hardcoded scaling factor used in place of term-specific weights
            nz = C != 0
            if nz.any(): C = np.where(nz, float(np.abs(C[nz]).mean()) * np.sign(C), 0.0)
        if f == "var_order":                   # qiskit-optimization b606c9a: slack/variable order shifted
            w = w.copy(); b = blocks[0]; w[b] = np.roll(w[b], 1)
        lam = _lam(w, C)
        bqm = dimod.BinaryQuadraticModel("BINARY")
        for a in range(n): bqm.add_variable(a, -w[a])
        for a in range(n):
            for b in range(a + 1, n):
                if C[a, b] != 0: bqm.add_quadratic(a, b, -C[a, b])
        for i, blk in enumerate(blocks):
            if f == "offbyone_block" and i == 0: blk = [int(v) + 1 for v in blk[:-1]] + [int(blk[-1])] if len(blk) > 1 else blk   # slice shifted by one
            if f == "lost_constraint" and i == 0: continue          # dimod 846611f: discrete constraint no longer marked/applied
            const = 0.0 if (f == "wrong_const" and i == 0) else -1.0  # dimod c39677b: wrong constant passed to equality constraint
            if f == "penalty_swap":
                # openqaoa a9b0869: the two penalty strengths were assigned to the wrong terms.
                # lam*(sum x - 1)^2 = lam*(-sum x) + 2*lam*sum_{a<b} x_a x_b + lam. The unbalanced-penalisation
                # form carries a separate strength on each part; pre-fix they were swapped.
                l_lin, l_quad = lam, 2.0 * lam          # correct assignment reproduces the clean expansion
                for v in blk: bqm.add_linear(int(v), -l_quad)                   # swapped: should be -l_lin
                for ii, v in enumerate(blk):
                    for v2 in blk[ii + 1:]: bqm.add_quadratic(int(v), int(v2), l_lin)   # swapped: should be l_quad
                bqm.offset += lam
                continue
            bqm.add_linear_equality_constraint([(int(v), 1.0) for v in blk], lagrange_multiplier=(lam / 3 if (f == 'weak_block' and i == 0) else lam), constant=const)
        if f == "ising_identity":              # qiskit-optimization 77e4776: identity term dropped in Ising round trip
            sp = bqm.change_vartype("SPIN", inplace=False); sp.offset = 0.0
            bqm = sp.change_vartype("BINARY", inplace=False)
        h = np.array([bqm.get_linear(a) for a in range(n)])
        if f == "linear_scale": h = h * 1.1
        J = np.zeros((n, n))
        for (a, b), v in bqm.quadratic.items(): J[a, b] = J[b, a] = v
        if f == "upper_only": J = np.triu(J)                        # only upper triangle stored; Model reads symmetric J
        e0 = 0.0 if f == "drop_offset" else float(bqm.offset)      # dimod d1ccb7e / openqaoa 9d39cb1: offset not applied
        if f == "node_order":                  # openqaoa dd31429: linear coeffs mapped by string-sorted node order
            perm = np.array(sorted(range(n), key=str)); h = h[perm]
        return Model(h, J, e0, 0.0, lam, list(I.sizes))

FAULTS_C = ["offbyone_block", "upper_only", "half_coupling", "weak_block", "linear_scale"]
FAULTS = ["wrong_const", "drop_offset", "ising_identity", "gamma_sign", "objective_sign", "var_order", "node_order", "lost_constraint",
          "penalty_swap", "term_scale"]
ORIGIN = {"wrong_const": "dimod c39677b4a7", "drop_offset": "dimod d1ccb7ed25, 8a8a90359c; openqaoa 9d39cb140f", "ising_identity": "qiskit-optimization 77e4776af7",
          "gamma_sign": "qokit d6371a0fe5", "objective_sign": "qokit 1aa27c12de", "var_order": "qiskit-optimization b606c9ac55",
          "node_order": "openqaoa dd314293a1", "lost_constraint": "dimod 846611f5e3",
          "penalty_swap": "openqaoa a9b0869784", "term_scale": "qokit 94e302488c"}
# F0 (dimod 40046bec52, BQM.add_bqm not summing duplicate terms) is NOT reproduced: this encoder's construction
# never emits a duplicate term — penalty pairs are within-block and compatibility pairs are between blocks, so
# the two sets are disjoint and an overwrite-instead-of-sum merge is a no-op here. Reported as found in the wild
# and not reproducible in this subject.
CATEGORY = {"wrong_const": "F2", "drop_offset": "F6", "ising_identity": "F7", "gamma_sign": "F3",
            "objective_sign": "F3", "var_order": "F5", "node_order": "F5", "lost_constraint": "F2",
            "penalty_swap": "F1", "term_scale": "F4"}
