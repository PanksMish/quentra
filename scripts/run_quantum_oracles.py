"""XENC localisation + shot-complexity accounting (the two quantum-facing gaps).

    python3 scripts/run_quantum_oracles.py
Writes tables/xenc_localisation.csv, tables/xenc_sampled.csv, tables/shot_cost.csv
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from quentra.core import make_instance, Encoder, equivalent, psc_exhaustive_kill, wf_audit_pass, emr_checks
from quentra.xenc import xenc_exact, xenc_sampled
from quentra.thirdparty import DimodEncoder, FAULTS, FAULTS_C, CATEGORY
import quentra.solvers as SV

GRID = [(m, k) for k in (2, 3, 4) for m in (2, 3, 4, 5) if m * k <= 12]


def localisation():
    rows = []
    for subj in ("S1", "S2", "S3"):
        for (m, k) in GRID:
            for s in range(3):
                I = make_instance(subj, m, k, 2500000 + (m * 10 + k) * 7 + s)
                clean = DimodEncoder()(I)
                rows.append(dict(fault="NONE", cat="-", **xenc_exact(clean, I), equivalent=False))
                for f in FAULTS + FAULTS_C:
                    mod = DimodEncoder(f)(I)
                    eq = bool(equivalent(clean, mod, I))
                    rows.append(dict(fault=f, cat=CATEGORY.get(f, "new"), equivalent=eq, **xenc_exact(mod, I)))
    d = pd.DataFrame(rows); d.to_csv("results/xenc.csv", index=False)
    neg = d[d.fault == "NONE"]; pos = d[(d.fault != "NONE") & (~d.equivalent)]
    t = pos.groupby(["fault", "cat"]).agg(N=("XENC", "size"),
                                          XENC_fires=("XENC", lambda x: round(100 * x.mean(), 1)),
                                          infeasible_optimum=("XENC_INFEASIBLE", lambda x: round(100 * x.mean(), 1))).reset_index()
    t = t.sort_values("XENC_fires", ascending=False)
    t.to_csv("tables/xenc_localisation.csv", index=False)
    print("XENC on correct encoder: fires on %.1f%% of %d clean instances\n" % (100 * neg.XENC.mean(), len(neg)))
    print(t.to_string(index=False))
    return d


def sampled(nmax=18):
    rows = []
    rng = np.random.default_rng(3)
    for subj in ("S2", "S3"):
        for (m, k) in [(3, 2), (3, 3), (2, 4)]:
            for s in range(3):
                I = make_instance(subj, m, k, 2600000 + (m * 10 + k) * 7 + s)
                clean = DimodEncoder()(I)
                rows.append(dict(fault="NONE", **xenc_sampled(clean, I, rng), equivalent=False))
                for f in ("penalty_swap", "weak_block", "lost_constraint", "wrong_const", "objective_sign", "term_scale"):
                    mod = DimodEncoder(f)(I)
                    rows.append(dict(fault=f, equivalent=bool(equivalent(clean, mod, I)), **xenc_sampled(mod, I, rng)))
    d = pd.DataFrame(rows); pos = d[(d.fault != "NONE") & (~d.equivalent)]; neg = d[d.fault == "NONE"]
    t = pos.groupby("fault").XENC_S.agg(N="size", fires=lambda x: round(100 * x.mean(), 1)).reset_index()
    t.to_csv("tables/xenc_sampled.csv", index=False)
    print(f"\nSAMPLED (QAOA-P vs QAOA-XY, p=3, R=8, S=512): false alarms on correct encoder "
          f"{100*neg.XENC_S.mean():.1f}% of {len(neg)}")
    print(t.to_string(index=False))


def shot_cost():
    """Measured shots per mutant evaluation, by instrumenting the sampler."""
    calls = {"n": 0, "shots": 0}
    orig = SV.qaoa_runs

    def counted(mod, kind, p, R, S, rng, **kw):
        out = orig(mod, kind, p, R, S, rng, **kw)
        calls["n"] += 1; calls["shots"] += R * S
        return out
    SV.qaoa_runs = counted

    import quentra.evaluate as EV
    from quentra.evaluate import Cfg
    from quentra.core import MRS
    I = make_instance("S2", 3, 3, 2700000)
    rows = []
    specs = [("PSC + WF + EMR (coefficient-level)", dict(only_spec=True, mrs=())),
             ("+ declared scoring spec", dict(only_spec=True, mrs=(), spec=None)),
             ("+ metamorphic relations", dict(mrs=tuple(MRS), solver="QAOA-P")),
             ("energy conformance (needs reference)", dict(mrs=(), solver="QAOA-P"))]
    from quentra.core import minmax_log_scores
    for label, kw in specs:
        if "spec" in kw: kw["spec"] = minmax_log_scores
        calls["n"] = 0; calls["shots"] = 0
        SV._CACHE.clear()
        cfg = Cfg(R=30, S=1024, p=3, n_tau=1, tag="cost", **kw)
        ctx = EV.Ctx(I, 1); enc = Encoder()
        EV.evaluate(I, enc, ctx, cfg, 1)
        rows.append(dict(configuration=label, sampler_calls=calls["n"], shots=calls["shots"]))
    SV.qaoa_runs = orig
    t = pd.DataFrame(rows); t.to_csv("tables/shot_cost.csv", index=False)
    print("\nSHOT COST per mutant evaluation (R=30, S=1024, p=3, one follow-up per relation)\n")
    print(t.to_string(index=False))


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True); os.makedirs("tables", exist_ok=True)
    localisation(); sampled(); shot_cost()
