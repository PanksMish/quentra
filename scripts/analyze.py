"""Build all tables (CSV + LaTeX) and figures from results/*.csv."""
import sys, os, glob; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

WONG = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"], "font.size": 11,
                     "axes.labelsize": 12, "legend.fontsize": 9.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)

def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=600, bbox_inches="tight"); fig.savefig(f"figures/{name}.pdf", bbox_inches="tight"); plt.close(fig)

MR5 = ["MR1", "MR2", "MR3", "MR4", "MR5"]; MR6 = MR5 + ["MR6"]
OPS = ["PEN", "CDR", "CRH", "SGN", "DIR", "AGG", "NRM", "WGT", "IDX", "OFF", "ISG"]
METH = ["OOV", "DIFFQ", "REFBF", "REFBFP", "MORPHQ", "RANDT", "QUENTRA_noref", "QUENTRA"]
LAB = {"OOV": "OOV", "DIFFQ": "DIFFQ", "REFBF": "REFBF", "REFBFP": "REFBF+", "MORPHQ": "MORPHQ", "RANDT": "RANDT",
       "QUENTRA_noref": "QUENTRA-NR", "QUENTRA": "QUENTRA"}

def derive(df):
    df = df.copy()
    for c in ["PSC", "ECO"] + MR6 + METH:
        if c in df: df[c] = df[c].fillna(False).astype(bool)
    df["MR_all6"] = df[MR6].any(axis=1) if "MR6" in df else df[MR5].any(axis=1)
    df["MR_5"] = df[MR5].any(axis=1)
    df["QUENTRA_noref5"] = df.PSC | df.MR_5
    return df

def nonequiv(df): return df[(df.op != "NONE") & (~df.equivalent.astype(bool))]

def per_instance(df, methods, group=("subject", "seed")):
    d = nonequiv(df)
    return d.groupby(list(group))[methods].mean().mul(100)

def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] > y[None, :]).sum() + 0.5 * (x[:, None] == y[None, :]).sum()) / (len(x) * len(y)))

def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty_like(p); m = len(p)
    q[o] = np.minimum.accumulate((p[o] * m / (np.arange(m) + 1))[::-1])[::-1]; return np.minimum(q, 1)

def tex_table(df, path, caption, label, fmt=None):
    s = df.to_latex(escape=True, float_format=(fmt or "%.1f"), column_format="l" + "r" * (df.shape[1]))
    open(path, "w").write(s)

# ============================================================== RQ2: exact solver
ex = derive(pd.read_csv("results/final_exact.csv"))
pi = per_instance(ex, METH + ["QUENTRA_noref5"])
rows = []; ps = []
for subj in ["S1", "S2", "S3"]:
    d = nonequiv(ex[ex.subject == subj]); p = pi.loc[subj]
    row = {"Subject": subj, "#Mutants": len(d)}
    for m in METH: row[LAB[m]] = f"{p[m].mean():.1f}±{p[m].std():.1f}"
    rows.append(row)
tab10 = pd.DataFrame(rows)
allp = pi
foot = {"Subject": "A12 vs QUENTRA", "#Mutants": ""}; pv = []
for m in METH[:-1]:
    try: pv.append(wilcoxon(allp["QUENTRA"], allp[m]).pvalue)
    except ValueError: pv.append(1.0)
adj = bh(pv)
for m, a in zip(METH[:-1], adj):
    foot[LAB[m]] = f"{a12(allp['QUENTRA'], allp[m]):.2f}" + ("*" if a < 0.05 else "")
foot["QUENTRA"] = "-"
tab10 = pd.concat([tab10, pd.DataFrame([foot])]); tab10.to_csv("tables/table10_mutation_score_exact.csv", index=False)
tex_table(tab10, "tables/table10_mutation_score_exact.tex", "", "")
d = nonequiv(ex)
print("== Table 10 (exact, held-out) ==\n", tab10.to_string(index=False))
print("pooled MS:", {LAB[m]: round(100 * d[m].mean(), 1) for m in METH + []}, "| QUENTRA-NR (5MR only):", round(100 * d.QUENTRA_noref5.mean(), 1))

# decision vs value faults (exact solver: REFBF kills iff the minimiser is not an optimal composition)
d = d.assign(kind=np.where(d.REFBF, "decision", "value"))
split = d.groupby("kind")[METH + ["QUENTRA_noref5"]].mean().mul(100).round(1).T
split["n"] = d.groupby("kind").size()
print("== decision vs value faults ==\n", split.to_string()); split.to_csv("tables/fault_kind_split.csv")

# per-operator mutation score
pop = d.groupby("op")[METH].mean().mul(100).reindex(OPS).round(1); pop["n"] = d.groupby("op").size().reindex(OPS)
pop.columns = [LAB.get(c, c) for c in pop.columns]; pop.to_csv("tables/per_operator_ms.csv"); print("== per operator ==\n", pop.to_string())
tex_table(pop, "tables/per_operator_ms.tex", "", "")

# ablation (Table 12)
allm = ex[ex.op != "NONE"]
d = d.assign(full=d.PSC | d.ECO | d.MR_all6, noPSC=d.ECO | d.MR_all6, noECO=d.PSC | d.MR_all6,
             noMR=d.PSC | d.ECO, noMR6=d.PSC | d.ECO | d.MR_5)
ms = lambda col: 100 * d[col].mean()
abl = pd.DataFrame([
    ("QUENTRA (full)", ms("full")), ("without PSC", ms("noPSC")), ("without ECO", ms("noECO")),
    ("without MR1-MR6", ms("noMR")), ("without MR6 (paper's five MRs)", ms("noMR6")),
    ("without equivalence filter", 100 * (allm.PSC | allm.ECO | allm.MR_all6).sum() / len(allm)),
    ("ECO only (reference implementation required)", ms("ECO")), ("PSC + MR1-MR6 (reference-free, QUENTRA-NR)", ms("noECO"))], columns=["Variant", "MS"])
abl["Delta"] = abl.MS - abl.MS.iloc[0]; abl.to_csv("tables/table12_ablation.csv", index=False)
tex_table(abl, "tables/table12_ablation.tex", "", ""); print("== ablation ==\n", abl.round(1).to_string(index=False))

# Fig. 2: kill-rate heatmap (operators x oracles)
orc = ["PSC", "ECO"] + MR6
H = d.groupby("op")[orc].mean().reindex(OPS).T
fig, ax = plt.subplots(figsize=(7.4, 3.9))
im = ax.imshow(H.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(OPS))); ax.set_xticklabels(OPS); ax.set_yticks(range(len(orc))); ax.set_yticklabels(orc)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > .6 else "black")
cb = fig.colorbar(im, ax=ax, pad=0.02); cb.set_label("kill rate"); ax.spines[:].set_visible(False)
save(fig, "fig2_kill_rate_heatmap"); H.round(3).to_csv("tables/fig2_kill_rate.csv")

# Fig. 5: detection cost CDF (solver calls until first kill, exact solver)
fig, ax = plt.subplots(figsize=(5.4, 3.6)); xs = np.arange(0, 40)
if "calls_noref" in d:
    series = {"QUENTRA": d.calls_first_kill.where(d.calls_first_kill >= 0, np.inf), "QUENTRA-NR": d.calls_noref.where(d.calls_noref >= 0, np.inf),
              "REFBF": pd.Series(np.where(d.REFBF, 1, np.inf)), "RANDT": pd.Series(np.where(d.RANDT, 1, np.inf))}
    for (k, s), c in zip(series.items(), WONG):
        ax.step(xs, [(np.asarray(s) <= x).mean() for x in xs], where="post", label=k, color=c, lw=1.8)
    ax.set_xlabel("QUBO solves until first kill"); ax.set_ylabel("fraction of mutants killed"); ax.set_ylim(0, 1.02); ax.legend(frameon=False, loc="lower right")
    save(fig, "fig5_detection_cost_cdf")
tcost = ex.groupby("subject").t_eval.mean() if "t_eval" in ex else None
if tcost is not None: print("mean seconds per encoder evaluation (exact):", tcost.round(3).to_dict())

# ============================================================== RQ4: certificate tightness
if os.path.exists("results/rq4_tightness.csv"):
    t = pd.read_csv("results/rq4_tightness.csv")
    print("== RQ4 ==\nmedian Lambda/lam_min: %.2f  (IQR %.2f-%.2f)" % (t.tightness.median(), t.tightness.quantile(.25), t.tightness.quantile(.75)))
    print("share of instances where heuristic penalty < lam_min:", t[["QISKITAP_below", "AYOPW_below"]].mean().round(3).to_dict())
    fig, ax = plt.subplots(figsize=(5.2, 4.2)); lo, hi = 0.05, t[["Lambda", "QISKITAP", "AYOPW", "lam_min"]].values.max() * 1.5
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label=r"$y=\lambda_{\min}$")
    for name, c, mk in [("Lambda", WONG[0], "o"), ("QISKITAP", WONG[1], "s"), ("AYOPW", WONG[2], "^")]:
        ax.scatter(t.lam_min, t[name], s=16, c=c, marker=mk, alpha=.75, label={"Lambda": r"PSC bound $\Lambda$", "QISKITAP": "QISKITAP", "AYOPW": "AYOPW (MOC)"}[name])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(r"empirical minimum penalty $\lambda_{\min}$"); ax.set_ylabel("chosen penalty"); ax.legend(frameon=False, loc="lower right")
    save(fig, "fig6_penalty_vs_lammin"); t.groupby("subject")[["tightness"]].median().round(2).to_csv("tables/rq4_tightness_by_subject.csv")

# ============================================================== RQ3: stochastic solvers
def load(sol):
    f = f"results/final_{sol}.csv"; return derive(pd.read_csv(f)) if os.path.exists(f) else None
ST = {s: load(s) for s in ["SA", "QAOA-P", "QAOA-XY"]}
SM = ["QUENTRA", "QUENTRA_noref", "REFBF", "REFBFP", "OOV", "DIFFQ", "MORPHQ", "RANDT"]
def ms_by_cfg(df, solver):
    d = nonequiv(df)
    if solver == "QAOA-XY": d = d[~d.op.isin(["PEN", "CDR", "CRH"])]
    return d
summ = []
for sol, df in ST.items():
    if df is None: continue
    d = ms_by_cfg(df, sol)
    for cfg, g in d.groupby("cfg"):
        pi_ = g.groupby(["subject", "seed"])[SM].mean().mul(100)
        row = {"solver": sol, "cfg": cfg, "N": len(g)}; row.update({m: pi_[m].mean() for m in SM}); row.update({m + "_se": pi_[m].std() / np.sqrt(len(pi_)) for m in SM})
        summ.append(row)
if summ:
    S = pd.DataFrame(summ); S.to_csv("tables/rq3_mutation_score_by_config.csv", index=False)
    print("== RQ3 mutation score by solver config ==\n", S[["cfg", "N"] + SM].round(1).to_string(index=False))
    def sweep_fig(sol, key, xs, xlabel, name, filt):
        sub = S[(S.solver == sol)]
        fig, ax = plt.subplots(figsize=(5.4, 3.6)); ok = False
        for m, c, mk in zip(["QUENTRA", "QUENTRA_noref", "REFBFP", "REFBF", "OOV", "DIFFQ"], WONG, "osd^vx"):
            ys, es, xx = [], [], []
            for x in xs:
                r = sub[sub.cfg == filt(x)]
                if len(r): ys.append(r[m].iloc[0]); es.append(r[m + "_se"].iloc[0]); xx.append(x)
            if ys: ax.errorbar(xx, ys, yerr=es, color=c, marker=mk, ms=5, lw=1.5, capsize=3, label=LAB[m]); ok = True
        if ok:
            ax.set_ylim(0, 105); ax.set_xlabel(xlabel); ax.set_ylabel("mutation score (%)"); ax.legend(frameon=False, ncol=2, loc="lower right")
            if key == "S": ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
            else: ax.set_xticks(xs)
            save(fig, name)
        else: plt.close(fig)
    for sol in ["QAOA-P", "QAOA-XY"]:
        sweep_fig(sol, "p", [1, 2, 3, 4, 5], "QAOA depth $p$", f"fig3_ms_vs_depth_{sol}", lambda p, sol=sol: f"{sol}|p{p}|S1024")
        sweep_fig(sol, "S", [256, 1024, 4096], "shots $S$", f"fig4_ms_vs_shots_{sol}", lambda S_, sol=sol: f"{sol}|p3|S{S_}")
    sweep_fig("SA", "S", [64, 256, 1024], "reads", "fig4_ms_vs_reads_SA", lambda S_: f"SA|p0|S{S_}")

# Table 11: false alarms
if os.path.exists("results/final_far.csv"):
    f = derive(pd.read_csv("results/final_far.csv")); f = f[f.op == "NONE"]
    T = f.groupby(["cfg", "subject"])[["QUENTRA", "QUENTRA_noref", "REFBF", "OOV", "DIFFQ", "RANDT"]].mean().mul(100).round(1)
    T.to_csv("tables/table11_false_alarms.csv"); print("== Table 11 false-alarm rate (%) ==\n", T.unstack("subject").round(1).to_string())
    P = f.groupby("cfg")[["QUENTRA", "QUENTRA_noref", "REFBF", "OOV", "DIFFQ"]].agg(["mean", "size"]); print(P.round(3).to_string())
