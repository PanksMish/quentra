"""Experiment runner: per instance, evaluate the unmutated encoder (false alarms) and every non-equivalent mutant."""
from __future__ import annotations
import itertools, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from .core import *
from .evaluate import Cfg, Ctx, evaluate


def cells(max_n, ks=(2, 3, 4), ms=(2, 3, 4, 5, 6)):
    return [(m, k) for k in ks for m in ms if m * k <= max_n]


def _job(args):
    subj, m, k, seed, cfgs, ops, heldout = args
    if not isinstance(cfgs, (list, tuple)): cfgs = [cfgs]
    I = make_instance(subj, m, k, seed)
    ctx = Ctx(I, seed)
    mod0 = Encoder()(I)
    rows = []
    for cfg in cfgs:
        base = dict(subject=subj, m=m, k=k, n=I.n, seed=seed, cfg=cfg.tag, solver=cfg.solver, p=cfg.p, S=cfg.S)
        r = evaluate(I, Encoder(), ctx, cfg, seed * 13 + 1)
        rows.append(dict(base, op="NONE", site="-", equivalent=False, **r))
    for j, (op, site, mc) in enumerate((heldout2_sites(I, seed) if heldout == 2 else heldout_sites(I, seed)) if heldout else mutant_sites(I, seed)):
        if ops is not None and op not in ops: continue
        mm = Encoder(**mc)(I)
        eq = equivalent(mod0, mm, I)
        for cfg in cfgs:
            base = dict(subject=subj, m=m, k=k, n=I.n, seed=seed, cfg=cfg.tag, solver=cfg.solver, p=cfg.p, S=cfg.S)
            rec = dict(base, op=op, site=site, equivalent=eq)
            if not eq:
                rec.update(evaluate(I, Encoder(**mc), ctx, cfg, seed * 13 + 100 + j))
            rows.append(rec)
    return rows


def run_grid(subjects, grid, seeds_per_cell, seed_base, cfg: Cfg, ops=None, procs=2, tag="", heldout=False):
    jobs = []
    for subj in subjects:
        for (m, k) in grid:
            for s in range(seeds_per_cell):
                jobs.append((subj, m, k, seed_base + 1000 * (m * 10 + k) + s, cfg, ops, heldout))
    t = time.time()
    with Pool(procs) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr])
    print(f"[{tag}] {len(jobs)} instances, {len(df)} rows, {time.time()-t:.0f}s", flush=True)
    return df


DET = ["OOV", "DIFFQ", "REFBF", "REFBFP", "MORPHQ", "RANDT", "QUENTRA_noref", "QUENTRA"]


def mutation_scores(df, methods=DET, drop_ops=()):
    d = df[(df.op != "NONE") & (~df.equivalent) & (~df.op.isin(drop_ops))]
    return {m: 100.0 * d[m].mean() for m in methods if m in d}, len(d)
