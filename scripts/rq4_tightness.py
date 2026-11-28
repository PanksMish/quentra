"""RQ4: certificate tightness (Lambda / lambda_min) and penalty heuristics vs. lambda_min."""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from quentra.core import *
from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo

def glob_min_feasible(I, lam):
    mod = Encoder(lam_override=lam)(I); X = Xall(I.n); e = mod.E(X)
    ok = e <= e.min() + 1e-9 * (1 + abs(e.min()))
    return bool(np.all(feasible_rows(X[ok], I.sizes)))

def lam_min(I, hi):
    lo = 1e-9
    assert glob_min_feasible(I, hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if glob_min_feasible(I, mid): hi = mid
        else: lo = mid
    return hi

def qiskit_penalty(I):
    w = ref_weights(I); qp = QuadraticProgram()
    for a in range(I.n): qp.binary_var(f"x{a}")
    quad = {(f"x{a}", f"x{b}"): -I.gamma * I.c[a, b] for a in range(I.n) for b in range(a + 1, I.n) if I.c[a, b] > 0}
    qp.minimize(linear={f"x{a}": -w[a] for a in range(I.n)}, quadratic=quad)
    for i, blk in enumerate(I.blocks()): qp.linear_constraint({f"x{a}": 1 for a in blk}, "==", 1, f"b{i}")
    conv = QuadraticProgramToQubo(); conv.convert(qp); return float(conv.penalty)

def moc_penalty(I):
    """Ayodele (EvoCOP 2022) MOC: max(1, max_i |W^c_i / W^g_i|) for the one-hot constraint QUBO (re-implemented)."""
    w = ref_weights(I); C = I.gamma * I.c; k = np.array(I.sizes)
    Wc = []; Wg = []
    for i, blk in enumerate(I.blocks()):
        for a in blk:
            cii = -w[a]; offs = -C[a]                      # objective: diagonal -w, couplings -gamma*c
            Wc.append(max(abs(cii + np.maximum(offs, 0).sum()), abs(cii + np.minimum(offs, 0).sum())))
            gii = -1.0; gj = 2.0 * (len(blk) - 1)          # constraint: diagonal -1, in-block couplings +2
            Wg.append(max(abs(gii + gj), abs(gii)))
    return float(max(1.0, max(abs(c / g) for c, g in zip(Wc, Wg) if g > 0)))

rows = []
for subj in ["S1", "S2", "S3"]:
    for (m, k) in [(m, k) for k in (2, 3, 4) for m in (2, 3, 4, 5, 6) if m * k <= 14]:
        for s in range(5):
            seed = 300000 + 1000 * (m * 10 + k) + s
            I = make_instance(subj, m, k, seed)
            Lam = Lambda_bound(I); lam_enc = 1.1 * Lam
            lmin = lam_min(I, lam_enc * 1.0)
            row = dict(subject=subj, m=m, k=k, n=I.n, seed=seed, Lambda=Lam, lam_min=lmin, tightness=Lam / lmin)
            for name, lam in [("QISKITAP", qiskit_penalty(I)), ("AYOPW", moc_penalty(I)), ("LAM_ENC", lam_enc)]:
                row[name] = lam; row[name + "_below"] = not glob_min_feasible(I, lam)
            # does PSC accept each heuristic penalty? (certificate holds => feasible minimiser guaranteed)
            for name in ("QISKITAP", "AYOPW"):
                row[name + "_psc"] = certified(Encoder(lam_override=row[name])(I))
            rows.append(row)
df = pd.DataFrame(rows); df.to_csv("results/rq4_tightness.csv", index=False)
print(df.groupby("subject")[["tightness"]].median().round(2))
print("median tightness overall", df.tightness.median().round(2), " IQR", df.tightness.quantile([.25,.75]).round(2).tolist())
print(df[["QISKITAP_below","AYOPW_below","QISKITAP_psc","AYOPW_psc"]].mean().round(3))
