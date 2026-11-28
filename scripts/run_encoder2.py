"""Run QUENTRA on the SECOND independent encoder (held-out validation of QUENTRA-SPEC).

Expects the second author's deliverables in one directory:  encoder.py, scoring_spec.py, encoder_faults.py
    python3 scripts/run_encoder2.py /path/to/encoder_dir [--with-mrs] [--label=encoder3]
Writes results/<label>[_mr].csv and tables/<label>_detection[_mr].csv (label defaults to encoder2).

This is a ONE-SHOT held-out experiment: the spec mechanism was designed after seeing the first third-party
encoder, so this is the only evidence that it generalises. Report whatever comes out, including false alarms.
"""
import sys, os, importlib.util
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from multiprocessing import Pool
from quentra.core import make_instance, Model, equivalent, MRS, MRS_EXT
import quentra.evaluate as EV
from quentra.evaluate import Cfg

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
LABEL = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--label=")), "encoder2")
WITH_MRS = "--with-mrs" in sys.argv
MRSET = tuple(MRS) if WITH_MRS else ()
SUF = "_mr" if WITH_MRS else ""
TPD = os.path.abspath(ARGS[0] if ARGS else "encoders/E2")
sys.path.insert(0, TPD)


def _mod(name):
    s = importlib.util.spec_from_file_location(name, os.path.join(TPD, f"{name}.py"))
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


TE = _mod("encoder"); SP = _mod("scoring_spec"); FA = _mod("encoder_faults")
M = lambda mo: Model(np.asarray(mo.h, float), np.asarray(mo.J, float), float(mo.e0), 0.0, float(mo.lam), list(mo.sizes))


def job(a):
    subj, m, k, seed = a
    I = make_instance(subj, m, k, seed)
    # the second author's utility is the reference for ECO/OOV/REFBF on THEIR encoder
    EV.ref_U = lambda I_, X: np.asarray(TE.utility(I_, X), float)
    cfg = Cfg(solver="EXACT", n_tau=1, mrs=MRSET, tag="E2", spec=lambda I_: np.asarray(SP.score(I_), float))
    ctx = EV.Ctx(I, seed); mod0 = M(TE.encode(I)); rows = []

    class Wrap:                       # re-encodes follow-up instances; falls back to clean on error
        def __init__(self, fn): self.fn = fn
        def __call__(self, I_):
            try: return M(self.fn(I_))
            except Exception: return M(TE.encode(I_))

    rows.append(dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault="NONE", kind="clean", equivalent=False,
                     **EV.evaluate(I, Wrap(TE.encode), ctx, cfg, seed * 13 + 1)))
    for j, f in enumerate(FA.FAULTS):
        try: mod = M(f["fn"](I))
        except Exception: continue
        eq = equivalent(mod0, mod, I)
        rec = dict(subject=subj, m=m, k=k, n=I.n, seed=seed, fault=f["id"], kind=f.get("kind", "single"), equivalent=bool(eq))
        if not eq: rec.update(EV.evaluate(I, Wrap(f["fn"]), ctx, cfg, seed * 13 + 100 + j))
        rows.append(rec)
    return rows


if __name__ == "__main__":
    print("metamorphic relations: " + ("ENABLED" if WITH_MRS else "disabled"))
    METH = ["OOV", "REFBF", "REFBFP", "DIFFQ", "MORPHQ", "RANDT", "QUENTRA_E", "MR_any", "QUENTRA_SPEC", "QUENTRA_SPEC_MR", "QUENTRA_noref", "QUENTRA"]
    jobs = [(s, m, k, 1700000 + 1000 * (m * 10 + k) + i) for s in ("S1", "S2", "S3")
            for k in (2, 3, 4) for m in (2, 3, 4, 5, 6) if m * k <= 16 for i in range(3)]
    with Pool(2) as p: rr = p.map(job, jobs, chunksize=1)
    d = pd.DataFrame([x for r in rr for x in r]); os.makedirs("results", exist_ok=True); os.makedirs("tables", exist_ok=True)
    d.to_csv(f"results/{LABEL}{SUF}.csv", index=False)
    neg = d[d.fault == "NONE"]; pos = d[(d.fault != "NONE") & (~d.equivalent.astype(bool))]
    have = [m for m in METH if m in d]
    print(f"clean instances {len(neg)}   non-equivalent faults {len(pos)}\n")
    print(f"{'method':18s} {'detection %':12s} false alarm %")
    rows = []
    for m in have:
        det = 100 * pos[m].astype(float).mean(); far = 100 * neg[m].astype(float).mean()
        rows.append(dict(method=m, detection=round(det, 1), false_alarm=round(far, 1)))
        print(f"{m:18s} {det:8.1f}     {far:8.1f}")
    pd.DataFrame(rows).to_csv(f"tables/{LABEL}_detection{SUF}.csv", index=False)
    print("\nper fault:")
    print(pos.groupby("fault")[have].mean().mul(100).round(1).to_string())
    if neg["QUENTRA_SPEC"].astype(float).mean() > 0:
        print("\nFALSE ALARMS on the correct encoder: the spec mechanism does NOT generalise. Report this.")
        print(neg[[c for c in ("PSC","WF","SPEC_NODE","SPEC_EDGE","EMR_UNIT","EMR_POW","EMR_PERM","EMR_REL","EMR_COMPAT") if c in neg]].astype(float).mean().round(3).to_string())
