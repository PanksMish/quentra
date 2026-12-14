"""Compound (two blind faults summed at coefficient level) and randomised coefficient-perturbation faults."""
import sys, os, itertools; sys.path.insert(0, '.'); sys.path.insert(0, 'faults/blind')
import numpy as np, pandas as pd
from multiprocessing import Pool
from quentra.core import make_instance, Model, equivalent, MRS_EXT
from quentra.evaluate import Cfg, Ctx, evaluate
import encoder_clean as ec, faults as F
cfg = Cfg(solver="EXACT", n_tau=6, mrs=tuple(MRS_EXT), tag="RANDOM")
SINGLE = [f for f in F.FAULTS if f["kind"] == "single" and f["id"] not in ("F18", "F37", "F24")]   # drop always-equivalent faults
def M(m): return Model(np.asarray(m.h, float), np.asarray(m.J, float), float(m.e0), 0.0, float(m.lam), list(m.sizes))
def safe(fn, I, clean):
    try: return M(fn(I))
    except Exception: return clean
class Enc:
    def __init__(self, kind, spec, key): self.kind, self.spec, self.key, self.cfg = kind, spec, key, {}
    def __call__(self, I):
        c = M(ec.encode(I)); rng = np.random.default_rng([self.key, I.n, I.m]); h, J, e0 = c.h.copy(), c.J.copy(), c.e0; n = I.n
        if self.kind == "pair":
            a, b = [safe(f["fn"], I, c) for f in self.spec]
            h = c.h + (a.h - c.h) + (b.h - c.h); J = c.J + (a.J - c.J) + (b.J - c.J); e0 = c.e0 + (a.e0 - c.e0) + (b.e0 - c.e0)
        elif self.kind == "h1": i = rng.integers(n); h[i] *= 1 + self.spec
        elif self.kind == "J1":
            nz = np.argwhere(np.triu(J, 1) != 0); i, j = nz[rng.integers(len(nz))]; J[i, j] *= 1 + self.spec; J[j, i] = J[i, j]
        elif self.kind == "rel10":
            idx = rng.random(n) < .1; h[idx] *= 1 + self.spec * rng.standard_normal(idx.sum())
            Z = np.triu(rng.random((n, n)) < .1, 1); N = self.spec * rng.standard_normal((n, n)); D = np.where(Z, J * N, 0); J = J + D + D.T
        elif self.kind == "abs":
            s = np.abs(h).mean(); h = h + self.spec * s * rng.standard_normal(n); N = np.triu(self.spec * s * rng.standard_normal((n, n)), 1); J = J + N + N.T
        return Model(h, J, e0, 0.0, c.lam, list(c.sizes))
def job(a):
    subj, m, k, seed = a; I = make_instance(subj, m, k, seed); ctx = Ctx(I, seed); mod0 = M(ec.encode(I)); rng = np.random.default_rng(seed); rows = []
    jobs = [("pair", [SINGLE[i] for i in rng.choice(len(SINGLE), 2, replace=False)], "compound") for _ in range(15)]
    jobs += [(kd, sp, kd + f"_{sp:g}") for kd, sps in [("h1", (1e-2, 1e-1)), ("J1", (1e-2, 1e-1)), ("rel10", (1e-3, 1e-2, 1e-1)), ("abs", (1e-3, 1e-2))] for sp in sps]
    for j, (kd, sp, lab) in enumerate(jobs):
        enc = Enc(kd, sp, seed + j); mm = enc(I); changed = float(np.max(np.abs(mm.h - mod0.h)) + np.max(np.abs(mm.J - mod0.J)) + abs(mm.e0 - mod0.e0)) > 1e-12
        if not changed: continue
        eq = equivalent(mod0, mm, I); rec = dict(subject=subj, m=m, k=k, n=I.n, seed=seed, kind=lab, pair="+".join(f["id"] for f in sp) if kd == "pair" else "", equivalent=eq)
        rec.update(evaluate(I, enc, ctx, cfg, seed * 13 + 100 + j)); rows.append(rec)
    return rows
if __name__ == "__main__":
    jobs = [(s, m, k, 1400000 + 1000 * (m * 10 + k) + i) for s in ["S1", "S2", "S3"] for k in (2, 3, 4) for m in (2, 3, 4, 5, 6) if m * k <= 16 for i in range(3)]
    with Pool(2) as p: res = p.map(job, jobs, chunksize=1)
    df = pd.DataFrame([x for rr in res for x in rr]); df.to_csv("results/random_compound.csv", index=False)
    Ms = ["QUENTRA_E", "QUENTRA_noref", "QUENTRA", "REFBFP", "REFBF", "OOV", "RANDT"]
    for name, d in [("NON-EQUIVALENT (changes the optimum)", df[~df.equivalent]), ("EQUIVALENT but coefficients changed (optimum unchanged)", df[df.equivalent])]:
        t = d.groupby(d.kind.str.replace(r"_.*", "", regex=True) if False else "kind")[Ms].apply(lambda x: (x.astype(float).mean() * 100).round(1)); t.insert(0, "N", d.groupby("kind").size()); t.loc["ALL"] = [len(d)] + [round(d[m].astype(float).mean() * 100, 1) for m in Ms]
        print("\n" + name); print(t.to_string()); t.to_csv("tables/random_" + ("noneq" if "NON" in name else "equiv") + ".csv")
