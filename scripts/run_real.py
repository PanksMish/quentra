"""QUENTRA on real QoS data (WS-DREAM dataset 1).

Needs data/wsdream/{rtMatrix.txt,tpMatrix.txt,wslist.txt,userlist.txt} (or set WSDREAM_DIR).
Run from the package root:  python3 scripts/run_real.py
Writes: results/real_wsdream.csv          per-mutant raw rows
        tables/real_detection.csv         detection rate + 95% CI per method
        tables/real_by_operator.csv       detection rate per fault operator
        tables/real_env.txt               environment + data fingerprint (for reproducibility)
Seeds 1500000+ : disjoint from every earlier suite (design 500000, held-out A 800000, unseen B 1000000,
scale 900000, dimod 1100000, blind 1300000).
"""
import sys, os, platform, hashlib, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import quentra.runner as R
from quentra.realqos import make_real_instance, DATA
from quentra.evaluate import Cfg
from quentra.core import MRS

R.make_instance = make_real_instance     # Pool workers fork, so they inherit this
SEED_BASE = 1500000
SEEDS_PER_CELL = 5
METHODS = ["OOV", "DIFFQ", "MORPHQ", "RANDT", "REFBF", "REFBFP", "SPECTRAL", "QUENTRA_E", "QUENTRA_noref", "QUENTRA"]
LAB = {"OOV": "OOV", "DIFFQ": "DIFFQ", "MORPHQ": "MORPHQ", "RANDT": "RANDT", "REFBF": "REFBF", "REFBFP": "REFBF+",
       "SPECTRAL": "SPECTRAL", "QUENTRA_E": "QUENTRA-E (no ref, no solver)", "QUENTRA_noref": "QUENTRA (reference-free)", "QUENTRA": "QUENTRA (full, with ref U)"}


def boot_ratio(d, cols, B=2000, seed=7, group="seed"):
    """detection/false-alarm rate + 95% CI, bootstrap over instances (not mutants)."""
    rng = np.random.default_rng(seed)
    g = d.groupby(group)[cols].sum(); n = d.groupby(group).size().values.astype(float)
    X = g.values.astype(float); mean = X.sum(0) / n.sum()
    idx = rng.integers(0, len(g), (B, len(g))); bs = X[idx].sum(1) / n[idx].sum(1)[:, None]
    return {c: (100 * mean[i], 100 * np.percentile(bs[:, i], 2.5), 100 * np.percentile(bs[:, i], 97.5)) for i, c in enumerate(cols)}


if __name__ == "__main__":
    t0 = time.time()
    WITH_MRS = "--with-mrs" in sys.argv
    cfg = Cfg(solver="EXACT", n_tau=1, mrs=(tuple(MRS) if WITH_MRS else ()), tag="REAL")
    SUF = "_mr" if WITH_MRS else ""
    print("metamorphic relations: " + ("ENABLED (" + ", ".join(MRS) + ")" if WITH_MRS else "disabled"))
    os.makedirs("results", exist_ok=True); os.makedirs("tables", exist_ok=True)
    # three fault families on the same real instances: the 11 design operators, held-out set A, unseen set B.
    # Held-out A and unseen B are the scientifically meaningful numbers: those operators were NOT used when
    # designing the oracles, so they are not detected by construction.
    SUITES = [("Design operators", 0, SEED_BASE), ("Held-out A", 1, SEED_BASE + 200000), ("Unseen B", 2, SEED_BASE + 400000)]
    parts, out = [], []
    for name, ho, sb in SUITES:
        d = R.run_grid(["REAL"], R.cells(16), SEEDS_PER_CELL, sb, cfg, tag=f"real/{name}", heldout=ho)
        d["suite"] = name; parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d.to_csv(f"results/real_wsdream{SUF}.csv", index=False)
    d["equivalent"] = d.equivalent.astype(bool)
    have = [m for m in METHODS if m in d]

    for name, _, _ in SUITES:
        s = d[d.suite == name]
        pos = s[(s.op != "NONE") & (~s.equivalent)]; neg = s[s.op == "NONE"]
        P = boot_ratio(pos, have); N = boot_ratio(neg, have)
        for m in have:
            out.append(dict(suite=name, method=LAB[m], N=len(pos),
                            detection=round(P[m][0], 1), det_lo=round(P[m][1], 1), det_hi=round(P[m][2], 1),
                            false_alarm=round(N[m][0], 1), fa_lo=round(N[m][1], 1), fa_hi=round(N[m][2], 1)))
    T = pd.DataFrame(out); T.to_csv(f"tables/real_detection{SUF}.csv", index=False)

    pos_all = d[(d.op != "NONE") & (~d.equivalent)]; neg = d[d.op == "NONE"]
    O = pos_all.groupby(["suite", "op"])[have].agg(lambda s: 100.0 * s.astype(float).mean()).round(1)
    O.insert(0, "N", pos_all.groupby(["suite", "op"]).size())
    O.rename(columns=LAB).to_csv(f"tables/real_by_operator{SUF}.csv")
    pos = pos_all

    # fingerprint so we can confirm the co-author used the real dataset
    fp = {}
    for f in ("rtMatrix.txt", "tpMatrix.txt", "wslist.txt", "userlist.txt"):
        p = os.path.join(DATA, f)
        if os.path.exists(p):
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
            fp[f] = f"{os.path.getsize(p)} bytes  sha256:{h}"
    with open(f"tables/real_env{SUF}.txt", "w") as fh:
        fh.write(f"python {platform.python_version()} on {platform.platform()}\n")
        fh.write(f"numpy {np.__version__}  pandas {pd.__version__}\n")
        try:
            import scipy, dimod; fh.write(f"scipy {scipy.__version__}  dimod {dimod.__version__}\n")
        except Exception: pass
        fh.write(f"metamorphic relations {'enabled' if WITH_MRS else 'disabled'}\n")
        fh.write(f"seed_base {SEED_BASE}  seeds_per_cell {SEEDS_PER_CELL}  cells {R.cells(16)}\n")
        fh.write(f"instances {d.seed.nunique()}  rows {len(d)}  non-equivalent mutants {len(pos)}  clean runs {len(neg)}\n")
        fh.write(f"equivalent mutants filtered {int(d.equivalent.sum())}\n")
        fh.write(f"runtime {time.time()-t0:.0f}s\n")
        for k, v in fp.items(): fh.write(f"data {k}: {v}\n")

    print(f"\ninstances {d.seed.nunique()}   non-equivalent mutants {len(pos)}   clean runs {len(neg)}   "
          f"equivalent filtered {int(d.equivalent.sum())}")
    for name, _, _ in SUITES:
        t = T[T.suite == name]
        print(f"\n--- {name}  (N={int(t.N.iloc[0])} non-equivalent mutants)")
        print(f"{'method':32s} {'detection % [95% CI]':26s} false alarm % [95% CI]")
        for _, r in t.iterrows():
            print(f"{r.method:32s} {r.detection:5.1f} [{r.det_lo:5.1f}, {r.det_hi:5.1f}]    "
                  f"{r.false_alarm:5.1f} [{r.fa_lo:5.1f}, {r.fa_hi:5.1f}]")
    print(f"\nwrote results/real_wsdream{SUF}.csv and tables/real_*{SUF}.* ({time.time()-t0:.0f}s)")
