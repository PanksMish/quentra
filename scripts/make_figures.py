"""Nine figures for the manuscript. Wong palette, serif, 600 DPI, PNG+PDF, no in-figure titles,
no panel layouts, y-axes from zero, error bars on every comparative figure."""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

W = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5, "legend.fontsize": 8.2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "patch.linewidth": 0.5, "figure.dpi": 150,
})
OUT = "figures"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig); print(f"  {name}.png / .pdf")


def ci(cell):
    """'96.3 [94.6, 97.9]' -> (96.3, 1.7, 1.6)"""
    m = re.match(r"\s*([-\d.]+)\s*\[\s*([-\d.]+),\s*([-\d.]+)\]", str(cell))
    if not m: return float(cell), 0.0, 0.0
    v, lo, hi = map(float, m.groups()); return v, v - lo, hi - v


def ybars(ax, top=105):
    ax.set_ylim(0, top); ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.grid(axis="y", lw=0.4, color="0.85", zorder=0); ax.set_axisbelow(True)


# --------------------------------------------------------------------- 1  detection by suite
def fig1():
    t = pd.read_csv("tables/real_detection_mr.csv")
    order = ["QUENTRA (reference-free)", "QUENTRA-E (no ref, no solver)", "REFBF+", "SPECTRAL",
             "REFBF", "OOV", "RANDT", "MORPHQ"]
    short = [r"QUENTRA$_{\mathrm{NR}}$", r"QUENTRA$_{\mathrm{E}}$", "REFBF+", "SPECTRAL",
             "REFBF", "OOV", "RANDT", "MORPHQ\nDIFFQ"]
    suites = ["Design operators", "Held-out A", "Unseen B"]
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    x = np.arange(len(order)); w = 0.26
    for i, su in enumerate(suites):
        s = t[t.suite == su].set_index("method")
        v = [s.loc[m, "detection"] for m in order]
        lo = [s.loc[m, "detection"] - s.loc[m, "det_lo"] for m in order]
        hi = [s.loc[m, "det_hi"] - s.loc[m, "detection"] for m in order]
        ax.bar(x + (i - 1) * w, v, w, yerr=[lo, hi], capsize=1.8, label=su,
               color=W[[2, 1, 5][i]], edgecolor="black", error_kw=dict(lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(short, fontsize=6.8)
    ax.set_ylabel("Fault detection rate (%)")
    ybars(ax); ax.set_ylim(0, 124); ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False,
              handlelength=1.4, columnspacing=1.4, fontsize=8)
    save(fig, "fig1_detection_by_suite")


# --------------------------------------------------------------------- 2  classification metrics
def fig2():
    t = pd.read_csv("tables/real_metrics.csv").set_index("method")
    meth = ["QUENTRA (reference-free)", "QUENTRA-E (no reference, no solver)", "REFBF+", "REFBF", "RANDT"]
    short = [r"QUENTRA$_{\mathrm{NR}}$", r"QUENTRA$_{\mathrm{E}}$", "REFBF+", "REFBF", "RANDT"]
    mets = ["F1", "MCC", "Youden J"]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    x = np.arange(len(meth)); w = 0.26
    for i, me in enumerate(mets):
        vals = [ci(t.loc[m, me]) for m in meth]
        ax.bar(x + (i - 1) * w, [v[0] for v in vals], w,
               yerr=[[v[1] for v in vals], [v[2] for v in vals]], capsize=1.8, label=me,
               color=W[[3, 6, 7][i]], edgecolor="black", error_kw=dict(lw=0.6))
    ax.set_xticks(x); ax.set_xticklabels(short); ax.set_ylabel("Score (%)")
    ybars(ax); ax.legend(loc="upper right", ncol=3)
    save(fig, "fig2_classification_metrics")


# --------------------------------------------------------------------- 3  ablation
def fig3():
    a = pd.read_csv("tables/real_ablation.csv")
    a["v"] = a["Unseen B"].map(lambda c: ci(c)[0]); a["lo"] = a["Unseen B"].map(lambda c: ci(c)[1])
    a["hi"] = a["Unseen B"].map(lambda c: ci(c)[2])
    lab = [r.component.replace("$\\cup$", "+").replace("QUENTRA-E (PSC+WF+EMR)", "QUENTRA-E = PSC+WF+EMR")
           .replace("QUENTRA-NR (E+MR)", "QUENTRA-NR = E+MR").replace("QUENTRA (NR+ECO)", "QUENTRA = NR+ECO")
           for r in a.itertuples()]
    comp = [i for i, l in enumerate(lab) if "=" not in l]
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    y = np.arange(len(lab))[::-1]
    cols = [W[2] if i in comp else W[5] for i in range(len(lab))]
    ax.barh(y, a.v, 0.62, xerr=[a.lo, a.hi], capsize=1.8, color=cols, edgecolor="black", error_kw=dict(lw=0.6))
    ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlabel("Fault detection rate, unseen B (%)")
    ax.set_xlim(0, 105); ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.grid(axis="x", lw=0.4, color="0.85"); ax.set_axisbelow(True)
    h = [plt.Rectangle((0, 0), 1, 1, fc=W[2], ec="black", lw=0.5), plt.Rectangle((0, 0), 1, 1, fc=W[5], ec="black", lw=0.5)]
    ax.legend(h, ["individual oracle", "composite"], loc="upper right", bbox_to_anchor=(1.0, 1.02))
    save(fig, "fig3_ablation")


# --------------------------------------------------------------------- 4  per-operator heatmap
def fig4():
    P = pd.read_csv("tables/real_per_operator.csv", index_col=0)
    cols = ["QUENTRA (reference-free)", "QUENTRA-E (no reference, no solver)", "REFBF+", "REFBF", "OOV", "RANDT", "DIFFQ"]
    short = [r"QUENTRA$_{\mathrm{NR}}$", r"QUENTRA$_{\mathrm{E}}$", "REFBF+", "REFBF", "OOV", "RANDT", "DIFFQ/MORPHQ"]
    M = P[cols].values
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    im = ax.imshow(M, cmap="cividis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(short, rotation=40, ha="right")
    ax.set_yticks(range(len(P))); ax.set_yticklabels([f"{i}  (N={n})" for i, n in zip(P.index, P.N)])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i,j]:.0f}", ha="center", va="center", fontsize=7.2,
                    color="white" if M[i, j] < 55 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.set_label("Detection (%)")
    cb.outline.set_linewidth(0.6); ax.set_ylabel("Fault operator (unseen B)")
    for s in ax.spines.values(): s.set_visible(True); s.set_linewidth(0.6)
    save(fig, "fig4_per_operator")


# --------------------------------------------------------------------- 5  RQ1 by taxonomy category
def fig5():
    t = pd.read_csv("tables/rq1_reproduced_detection.csv", index_col=0)
    t = t.sort_values("cat")
    cols = [("QUENTRA_E", "QUENTRA-E"), ("REFBFP", "REFBF+"), ("REFBF", "REFBF"), ("RANDT", "RANDT")]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    x = np.arange(len(t)); w = 0.2
    for i, (c, lab) in enumerate(cols):
        ax.bar(x + (i - 1.5) * w, t[c].astype(float), w, label=lab,
               color=W[[2, 5, 1, 6][i]], edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i.replace('_','-')}\n{c}" for i, c in zip(t.index, t.cat)], rotation=35, ha="right")
    ax.set_ylabel("Detection on mined faults (%)"); ybars(ax); ax.legend(ncol=4, loc="lower left")
    save(fig, "fig5_rq1_by_category")


# --------------------------------------------------------------------- 6  RQ5 precision
def fig6():
    b = pd.read_csv("tables/precision_breaks.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    mk = ["o", "s", "^", "D"]
    for i, c in enumerate(b.columns):
        ax.plot(b.index, b[c].astype(float), marker=mk[i], ms=4, color=W[[0, 5, 1, 6][i]],
                label=rf"$\lambda \times {c}$")
    ax.set_xlabel("Coefficient precision (bits)"); ax.set_ylabel("Correct encodings losing\nthe feasible optimum (%)")
    ax.set_ylim(0, 126); ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xticks(list(b.index)); ax.grid(lw=0.4, color="0.88"); ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
              handlelength=1.4, columnspacing=1.0, fontsize=7.5)
    save(fig, "fig6_device_precision")


# --------------------------------------------------------------------- 7  RQ6 XENC localisation
def fig7():
    t = pd.read_csv("tables/xenc_localisation.csv")
    t = t.sort_values(["XENC_fires", "fault"], ascending=[False, True])
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    y = np.arange(len(t))[::-1]
    cols = [W[6] if v > 50 else W[2] for v in t.XENC_fires]
    ax.barh(y, t.XENC_fires, 0.64, color=cols, edgecolor="black")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{f.replace('_','-')}  [{c}]" for f, c in zip(t.fault, t.cat)])
    ax.set_xlabel("Instances on which XENC fires (%)"); ax.set_xlim(0, 105)
    ax.xaxis.set_major_locator(MultipleLocator(20)); ax.grid(axis="x", lw=0.4, color="0.85"); ax.set_axisbelow(True)
    h = [plt.Rectangle((0, 0), 1, 1, fc=W[6], ec="black", lw=0.5), plt.Rectangle((0, 0), 1, 1, fc=W[2], ec="black", lw=0.5)]
    ax.legend(h, ["penalty structure perturbed", "objective coefficients perturbed"], loc="lower right")
    save(fig, "fig7_xenc_localisation")


# --------------------------------------------------------------------- 8  shots vs detection
def fig8():
    """Quantum-resource cost of each configuration, with the detection it buys."""
    t = pd.read_csv("tables/shot_cost.csv")
    det = {0: 90.5, 6: 96.3, 1: 100.0}
    lab = {0: "PSC + WF + EMR\n(coefficient-level)", 6: "+ metamorphic\nrelations",
           1: "energy conformance\n(needs a reference)"}
    rows = sorted({(int(r.shots), det[r.sampler_calls], lab[r.sampler_calls]) for r in t.itertuples()
                   if r.sampler_calls in det})
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    y = np.arange(len(rows))[::-1]
    sh = [r[0] for r in rows]
    ax.barh(y, [max(v, 0) for v in sh], 0.55, color=[W[2], W[5], W[1]], edgecolor="black", log=False)
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlim(0, 1.2e6)
    ax.set_yticks(y); ax.set_yticklabels([r[2] for r in rows])
    for yy, (shots, d, _) in zip(y, rows):
        xt = max(shots, 1) * 1.7 if shots > 0 else 130
        ax.text(xt, yy, f"{shots:,} shots  |  {d:.1f}% detected", va="center", fontsize=8.2, color="0.15")
    ax.set_xlabel("Measurement shots per mutant evaluation (log scale)")
    ax.grid(axis="x", lw=0.4, color="0.88"); ax.set_axisbelow(True)
    save(fig, "fig8_shot_cost")


# --------------------------------------------------------------------- 9  noise robustness
def fig9():
    n = pd.read_csv("tables/noise_detection.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    styles = {"QAOA-P": ("-", "o"), "QAOA-XY": ("--", "s")}
    for i, (col, lab) in enumerate([("QUENTRA_noref", "QUENTRA (ref-free)"), ("REFBFP", "REFBF+"),
                                    ("REFBF", "REFBF"), ("MR_any", "MR only")]):
        for sv, (ls, mk) in styles.items():
            d = n[n.solver == sv].sort_values("noise")
            ax.plot(d.noise * 100 + (0.0 if sv=="QAOA-P" else 0.0), d[col], ls=ls, marker=mk, ms=4, color=W[[2, 5, 1, 3][i]],
                    label=lab if sv == "QAOA-P" else None)
    ax.set_xlabel("Depolarising error rate (%)"); ax.set_ylabel("Detection (%)")
    ax.set_ylim(0, 105); ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.grid(lw=0.4, color="0.88"); ax.set_axisbelow(True)
    h, l = ax.get_legend_handles_labels()
    h += [plt.Line2D([], [], color="0.3", ls="-", marker="o", ms=4),
          plt.Line2D([], [], color="0.3", ls="--", marker="s", ms=4)]
    l += ["transverse-field mixer", "$XY$ mixer"]
    ax.legend(h, l, loc="lower center", ncol=3, columnspacing=1.0, handlelength=1.8)
    ax.set_ylim(0, 112)
    save(fig, "fig9_noise_robustness")


if __name__ == "__main__":
    mpl.rcParams["text.usetex"] = False
    for k in mpl.rcParams: pass
    print("writing figures:")
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9):
        try: f()
        except Exception as e: print(f"  !! {f.__name__}: {type(e).__name__}: {e}")
