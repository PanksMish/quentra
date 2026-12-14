"""Comparative evaluation: 8 single-axis figures + metric tables. Output: figures/cmp_*.{png,pdf}, tables/cmp_*.csv"""
import sys, os; sys.path.insert(0, '.')
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman"], "font.size": 11, "axes.labelsize": 12,
                     "legend.fontsize": 9.5, "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
os.makedirs("figures", exist_ok=True); os.makedirs("tables", exist_ok=True)
rng = np.random.default_rng(0); B = 2000
def save(fig, n): fig.savefig(f"figures/{n}.png", dpi=600, bbox_inches="tight"); fig.savefig(f"figures/{n}.pdf", bbox_inches="tight"); plt.close(fig)

LAB = {"QUENTRA_E": "QUENTRA-E (no reference)", "QUENTRA_noref": "QUENTRA-NR (no reference, + MR)", "QUENTRA": "QUENTRA (full, uses reference)",
       "REFBFP": "REFBF+", "REFBF": "REFBF", "OOV": "OOV", "DIFFQ": "DIFFQ", "RANDT": "RANDT", "MORPHQ": "MORPHQ"}
COL = {"QUENTRA_E": "#0072B2", "QUENTRA_noref": "#56B4E9", "QUENTRA": "#009E73", "REFBFP": "#D55E00", "REFBF": "#E69F00",
       "OOV": "#CC79A7", "DIFFQ": "#F0E442", "RANDT": "#999999", "MORPHQ": "#000000"}
ALL = list(LAB)

def load(f, opcol="op"):
    d = pd.read_csv(f"results/{f}.csv"); d["op"] = d[opcol]; d["equivalent"] = d["equivalent"].astype(bool)
    d["inst"] = d.subject.astype(str) + "|" + d.m.astype(str) + "|" + d.k.astype(str) + "|" + d.seed.astype(str)
    for c in ALL + ["PSC", "WF", "EMR_any", "ECO", "MR_any"]:
        if c in d: d[c] = d[c].fillna(False).astype(bool)
    return d
S = {"Design (11 ops)": load("final_exact"), "Held-out A (5 ops)": load("final_heldout_ops"), "Unseen B (6 ops)": load("final_heldout2_ops"),
     "Scale n=24-32": load("final_scale"), "dimod: mined faults": load("rq1_reproduced", "fault"), "dimod: new faults": load("rq1_unanticipated", "fault")}
NONE = {"final": "NONE"}
def pos(d): return d[(d.op != "NONE") & (~d.equivalent)]
def neg(d): return d[d.op == "NONE"]

def boot_ratio(d, cols, group="inst", extra=None):
    """detection rate + 95% CI, instance bootstrap. returns dict col->(mean,lo,hi)"""
    g = d.groupby(group)[cols].sum(); n = d.groupby(group).size().values.astype(float); X = g.values.astype(float)
    mean = X.sum(0) / n.sum(); idx = rng.integers(0, len(g), (B, len(g)))
    bs = X[idx].sum(1) / n[idx].sum(1)[:, None]
    return {c: (100 * mean[i], 100 * np.percentile(bs[:, i], 2.5), 100 * np.percentile(bs[:, i], 97.5)) for i, c in enumerate(cols)}

def bars(ax, groups, series, vals, w=0.8):
    k = len(series); bw = w / k
    for j, s in enumerate(series):
        m = np.array([vals[g][s][0] for g in groups]); lo = np.array([vals[g][s][1] for g in groups]); hi = np.array([vals[g][s][2] for g in groups])
        ax.bar(np.arange(len(groups)) - w / 2 + bw * (j + .5), m, bw, color=COL.get(s, None), edgecolor="black", linewidth=.5, label=LAB.get(s, s),
               yerr=[m - lo, hi - m], error_kw=dict(elinewidth=.8, capsize=1.8, ecolor="black"))
    ax.set_xticks(range(len(groups))); ax.set_ylim(0, 105)

# ---- Fig 1: detection rate (mutation score) by suite
fig, ax = plt.subplots(figsize=(11, 4.6)); V = {g: boot_ratio(pos(d), ALL) for g, d in S.items()}
bars(ax, list(S), ALL, V); ax.set_xticklabels([g.replace("dimod: ","dimod:\n").replace(" (","\n(") for g in S]); ax.set_ylabel("Detection rate (%)"); ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False)
save(fig, "cmp_fig1_detection_by_suite")
pd.DataFrame({LAB[m]: {g: f"{V[g][m][0]:.1f} [{V[g][m][1]:.1f}, {V[g][m][2]:.1f}]" for g in S} for m in ALL}).to_csv("tables/cmp_detection_by_suite.csv")
Nn = pd.Series({g: len(pos(d)) for g, d in S.items()}); Nn.to_csv("tables/cmp_suite_sizes.csv")

# ---- Fig 2: per-operator heatmap
HM = ["QUENTRA_E", "QUENTRA", "REFBFP", "REFBF", "OOV", "RANDT"]; cols = []; M = []
for g in ["Design (11 ops)", "Held-out A (5 ops)", "Unseen B (6 ops)"]:
    p = pos(S[g])
    for o in p.op.unique():
        q = p[p.op == o]; cols.append(o + ("" if g.startswith("Design") else ("ᴬ" if "A" in g.split()[1] else "ᴮ"))); M.append([100 * q[m].mean() for m in HM])
M = np.array(M).T; fig, ax = plt.subplots(figsize=(11, 3.4)); im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45, ha="right"); ax.set_yticks(range(len(HM))); ax.set_yticklabels([LAB[m].split(" (")[0] for m in HM])
for i in range(M.shape[0]):
    for j in range(M.shape[1]): ax.text(j, i, f"{M[i,j]:.0f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 60 else "black")
cb = fig.colorbar(im, ax=ax, pad=.01); cb.set_label("Detection rate (%)"); ax.spines[:].set_visible(False); save(fig, "cmp_fig2_per_operator")
pd.DataFrame(M, index=[LAB[m] for m in HM], columns=cols).round(1).to_csv("tables/cmp_per_operator.csv")

# ---- Fig 3: classification metrics (pooled exact suites)
ex = [S[g] for g in ["Design (11 ops)", "Held-out A (5 ops)", "Unseen B (6 ops)", "Scale n=24-32"]]
P = pd.concat([pos(d) for d in ex]); Ng = pd.concat([neg(d) for d in ex]); CM = ["QUENTRA_E", "QUENTRA", "REFBFP", "REFBF", "OOV", "RANDT"]
def counts(m):
    a = P.groupby("inst")[m].agg(tp="sum", n="size"); b = Ng.groupby("inst")[m].agg(fp="sum", nn="size")
    c = a.join(b, how="outer").fillna(0); c["fn"] = c.n - c.tp; c["tn"] = c.nn - c.fp; return c[["tp", "fn", "fp", "tn"]].values.astype(float)
def metrics(X):
    tp, fn, fp, tn = X.sum(0); rec = tp / (tp + fn); pre = tp / (tp + fp) if tp + fp else 1.0; f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)); mcc = (tp * tn - fp * fn) / den if den else 0; far = fp / (fp + tn)
    return np.array([rec, pre, f1, mcc, far, rec - far])
MN = ["Recall", "Precision", "F1", "MCC", "False-alarm rate", "Youden J"]; MV = {}
for m in CM:
    X = counts(m); pt = metrics(X); idx = rng.integers(0, len(X), (500, len(X))); bs = np.array([metrics(X[i]) for i in idx])
    MV[m] = {MN[i]: (100 * pt[i], 100 * np.percentile(bs[:, i], 2.5), 100 * np.percentile(bs[:, i], 97.5)) for i in range(6)}
pd.DataFrame({LAB[m]: {k: f"{v[0]:.1f} [{v[1]:.1f}, {v[2]:.1f}]" for k, v in MV[m].items()} for m in CM}).T.to_csv("tables/cmp_classification_metrics.csv")
G = ["Recall", "Precision", "F1", "MCC"]; fig, ax = plt.subplots(figsize=(8.5, 4.4))
bars(ax, G, CM, {g: {m: MV[m][g] for m in CM} for g in G}); ax.set_xticklabels(G); ax.set_ylabel("Score (%)"); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=8.5)
save(fig, "cmp_fig3_classification_metrics")

# ---- Fig 4: detection vs problem size
P2 = P.copy(); P2["bin"] = pd.cut(P2.n, [0, 8, 12, 16, 24, 32], labels=["n ≤ 8", "9–12", "13–16", "24", "32"])
LM = ["QUENTRA_E", "QUENTRA", "REFBFP", "REFBF", "OOV", "RANDT"]; fig, ax = plt.subplots(figsize=(7.2, 4.4)); bl = ["n ≤ 8", "9–12", "13–16", "24", "32"]
for m in LM:
    r = [boot_ratio(P2[P2.bin == b], [m])[m] for b in bl]; y = np.array([x[0] for x in r])
    ax.errorbar(np.arange(5) + (LM.index(m) - 2.5) * .04, y, yerr=[y - [x[1] for x in r], [x[2] for x in r] - y], color=COL[m], marker="o", ms=4.5, lw=1.4, capsize=2, label=LAB[m].split(" (")[0])
ax.set_xticks(range(5)); ax.set_xticklabels(bl); ax.set_xlabel("Number of binary variables"); ax.set_ylabel("Detection rate (%)"); ax.set_ylim(0, 105); ax.legend(frameon=False, ncol=2, loc="lower left")
save(fig, "cmp_fig4_detection_vs_size")

# ---- Fig 5: detection vs solver-execution budget (unseen-operator suite, where E and NR differ)
D = pos(S["Unseen B (6 ops)"]); bud = [0, 1, 2, 3, 5, 8, 12, 20, 37]; fig, ax = plt.subplots(figsize=(7.2, 4.4))
def curve(fn):
    out = []
    for b in bud:
        d = D.assign(_k=fn(D, b).astype(int)); out.append(boot_ratio(d, ["_k"])["_k"])
    return np.array(out)
series = {"QUENTRA-E (0 executions)": ("QUENTRA_E", lambda d, b: d.QUENTRA_E), "MR checks only": ("MORPHQ", lambda d, b: (d.calls_noref >= 0) & (d.calls_noref < b)),
          "QUENTRA-NR (E ∪ MR)": ("QUENTRA_noref", lambda d, b: d.QUENTRA_E | ((d.calls_noref >= 0) & (d.calls_noref < b)))}
for (name, (c, fn)), col in zip(series.items(), ["#0072B2", "#E69F00", "#56B4E9"]):
    r = curve(fn); y = r[:, 0]; ax.errorbar(bud, y, yerr=[y - r[:, 1], r[:, 2] - y], color=col, marker="o", ms=4.5, lw=1.4, capsize=2, label=name)
for m in ["REFBFP", "REFBF", "OOV"]:
    r = boot_ratio(D, [m])[m]; ax.errorbar([1], [r[0]], yerr=[[r[0] - r[1]], [r[2] - r[0]]], color=COL[m], marker="s", ms=7, capsize=3, ls="none", label=LAB[m] + " (1 run + reference)")
ax.set_xlabel("Solver / follow-up executions allowed"); ax.set_ylabel("Detection rate (%)"); ax.set_ylim(0, 105); ax.set_xlim(-1, 38); ax.legend(frameon=False, loc="lower right", fontsize=8.5)
save(fig, "cmp_fig5_detection_vs_budget")

# ---- Fig 6: per-fault, dimod reproduced + new faults
R = pd.concat([pos(S["dimod: mined faults"]), pos(S["dimod: new faults"])]); fl = list(dict.fromkeys(R.op)); FM = ["QUENTRA_E", "REFBFP", "REFBF", "OOV", "RANDT"]
V6 = {f: boot_ratio(R[R.op == f], FM) for f in fl}; fig, ax = plt.subplots(figsize=(12, 4.4)); bars(ax, fl, FM, V6)
ax.set_xticklabels([f.replace("_", " ") for f in fl], rotation=35, ha="right"); ax.set_ylabel("Detection rate (%)"); ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.0))
save(fig, "cmp_fig6_dimod_faults"); pd.DataFrame({LAB[m]: {f: round(V6[f][m][0], 1) for f in fl} for m in FM}).to_csv("tables/cmp_dimod_faults.csv")

# ---- Fig 7: noise robustness
Nz = load("final_noise"); P7 = pos(Nz); fig, ax = plt.subplots(figsize=(7.2, 4.4)); lv = sorted(P7.noise.unique()); xs = np.arange(len(lv))
for m in ["QUENTRA_E", "REFBFP", "REFBF", "MR_any"]:
    for sv, ls in [("QAOA-P", "-"), ("QAOA-XY", "--")]:
        r = [boot_ratio(P7[(P7.solver == sv) & (P7.noise == z)], [m])[m] for z in lv]; y = np.array([a[0] for a in r])
        ax.errorbar(xs + (0.03 if sv == "QAOA-XY" else -0.03), y, yerr=[y - [a[1] for a in r], [a[2] for a in r] - y], color={"QUENTRA_E": COL["QUENTRA_E"], "REFBFP": COL["REFBFP"], "REFBF": COL["REFBF"], "MR_any": "#009E73"}[m], ls=ls, marker="o" if sv == "QAOA-P" else "^", ms=4.5, lw=1.3, capsize=2,
                    label=f"{'MR checks' if m=='MR_any' else LAB[m].split(' (')[0]}, {sv}")
ax.set_xticks(xs); ax.set_xticklabels([f"{z:g}" for z in lv]); ax.set_xlabel("Per-gate depolarising error"); ax.set_ylabel("Detection rate (%)"); ax.set_ylim(0, 105); ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower left")
save(fig, "cmp_fig7_noise_robustness")

# ---- Fig 8: ablation (components alone / combined)
ab = {"PSC": lambda d: d.PSC, "WF": lambda d: d.WF, "EMR": lambda d: d.EMR_any, "MR": lambda d: d.MR_any, "ECO": lambda d: d.ECO,
      "QUENTRA-E\n(PSC∪WF∪EMR)": lambda d: d.QUENTRA_E, "QUENTRA-NR\n(E∪MR)": lambda d: d.QUENTRA_noref, "QUENTRA\n(NR∪ECO)": lambda d: d.QUENTRA}
GS = ["Design (11 ops)", "Held-out A (5 ops)", "Unseen B (6 ops)"]; V8 = {}
for k, fn in ab.items():
    V8[k] = {g: boot_ratio(pos(S[g]).assign(_k=lambda d, fn=fn: fn(d).astype(int)), ["_k"])["_k"] for g in GS}
fig, ax = plt.subplots(figsize=(10, 4.4)); wc = ["#0072B2", "#E69F00", "#CC79A7"]; w = .8 / 3
for j, g in enumerate(GS):
    y = np.array([V8[k][g][0] for k in ab]); lo = np.array([V8[k][g][1] for k in ab]); hi = np.array([V8[k][g][2] for k in ab])
    ax.bar(np.arange(len(ab)) - .4 + w * (j + .5), y, w, color=wc[j], edgecolor="black", lw=.5, yerr=[y - lo, hi - y], error_kw=dict(elinewidth=.8, capsize=1.8), label=g)
ax.set_xticks(range(len(ab))); ax.set_xticklabels(list(ab), fontsize=9); ax.set_ylim(0, 105); ax.set_ylabel("Detection rate (%)"); ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0))
save(fig, "cmp_fig8_ablation")
pd.DataFrame({k: {g: f"{V8[k][g][0]:.1f} [{V8[k][g][1]:.1f}, {V8[k][g][2]:.1f}]" for g in GS} for k in ab}).T.to_csv("tables/cmp_ablation.csv")

# ---- stats: per-instance mutation score, Wilcoxon + Vargha-Delaney A12 (QUENTRA-E vs baselines)
rows = []
for g, d in S.items():
    p = pos(d); s = p.groupby("inst")[ALL].mean()
    for m in ALL:
        if m == "QUENTRA_E": continue
        a, b = s.QUENTRA_E.values, s[m].values; diff = a - b
        try: pv = wilcoxon(a, b).pvalue if np.any(diff != 0) else 1.0
        except ValueError: pv = 1.0
        A12 = ((a[:, None] > b[None, :]).mean() + .5 * (a[:, None] == b[None, :]).mean())
        rows.append(dict(suite=g, baseline=LAB[m], n_instances=len(s), mean_diff_pp=round(100 * diff.mean(), 1), A12=round(A12, 3), p=pv))
st = pd.DataFrame(rows)
def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = p[o] * len(p) / (np.arange(len(p)) + 1); r = np.minimum.accumulate(r[::-1])[::-1]; out = np.empty_like(r); out[o] = np.minimum(r, 1); return out
st["p_BH"] = bh(st.p); st.to_csv("tables/cmp_stats_QUENTRA_E_vs.csv", index=False)
print(pd.read_csv("tables/cmp_detection_by_suite.csv").to_string()); print(pd.read_csv("tables/cmp_classification_metrics.csv").to_string()); print(Nn.to_dict())
print(st[st.baseline.isin(["REFBF+", "REFBF", "OOV"])].to_string())
