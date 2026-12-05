"""Figure 1 of manuscript v5 (fig_coverage_v5.pdf/.png). Panels a-e as in v4; panel f (secondary): coverage against set size
relative to the BN-adapted oracle for every label-free method in the seven natural-shift settings.
Usage: python -I make_fig_v5.py <research_root> <out_dir> <secondary_methods_long.csv> <v5_cov_vs_size_natural.csv>
v4 docstring follows.
As v3, but the open diamonds show the exact coverage under the non-empty rule (empty LAC set -> top label),
computed from the stored posteriors (secondary_methods_long.csv from secondary_analysis.py), for the methods whose
posteriors were re-generated: standard CP, prevalence-only and BN-only.
Usage: python -I make_fig_coverage_domains_v4.py <research_root> <out_dir> <secondary_methods_long.csv>
Needs d4s_study/audit/secondary_long_table.csv and secondary_decomposition.csv (made by the secondary analysis)
and d4s_study/results/camelyon/camelyon_analysis.json."""
import json
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, OUT, SECL, CVS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
D = pd.read_csv(os.path.join(R, "d4s_study/audit/secondary_long_table.csv"))
A = json.load(open(os.path.join(R, "d4s_study/results/camelyon/camelyon_analysis.json")))
SL = pd.read_csv(SECL)
NE = {"M1_standard": "std_ne", "M2_prevalence_only": "prev_cal_ne", "M3_bn_only": "bn_transfer_ne"}


def ne_cov(domain, settings, method):
    s = SL[(SL.domain == domain) & SL.setting.isin(settings) & (SL.method == NE[method])]
    return s.groupby("seed")["cov"].mean().mean()

conf = D[D.file.str.startswith("confirm")]
ps = conf.groupby(["ds", "cond", "method", "seed"])[["cov", "acc"]].mean().reset_index()
MS = ["M1_standard", "M2_prevalence_only", "M5a_ECP", "M3_bn_only", "M4_cb_bn", "M5b_EACP", "D4S", "M6_oracle_source", "M9_oracle_adapted"]
LAB = ["Standard CP", "Prevalence-only", "ECP", "BN-only", "Class-bal. BN", "EACP", "D4-S", "Oracle (source)", "Oracle (adapted)"]
BNM = {"M3_bn_only", "M4_cb_bn", "M5b_EACP", "D4S"}; ORC = {"M6_oracle_source", "M9_oracle_adapted"}
COMMON = {"M1_standard", "M5a_ECP", "M3_bn_only", "M4_cb_bn", "M5b_EACP"}  # one threshold for all labels
BLUE, GREY, BLACK = "#1f5fa8", "#6b6b6b", "#111111"
col = lambda m: BLUE if m in BNM else (BLACK if m in ORC else GREY)
joint = ["prevalence+defocus_blur", "prevalence+contrast_down", "prevalence+pixelate"]
panels = []
for ds in ("bloodmnist", "dermamnist"):
    s = ps[(ps.ds == ds) & ps.cond.isin(joint)].groupby(["method", "seed"])[["cov", "acc"]].mean().reset_index()
    panels.append({m: (s[s.method == m]["cov"].values, ne_cov(f"synthetic {ds}", joint, m) if m in NE else None) for m in MS})
s = ps[(ps.ds == "dermamnist") & (ps.cond == "natural_rosendahl")]
panels.append({m: (s[s.method == m]["cov"].values, ne_cov("natural dermamnist", ["natural_rosendahl"], m) if m in NE else None) for m in MS})
for k in ("H1 natural", "H2 natural"):
    cs = A["cells"][k]
    panels.append({m: (np.array(cs[m]["cov_per_seed"]), ne_cov("camelyon17", [k], m) if m in NE else None) for m in MS})
TITLES = ["BloodMNIST\nsynthetic joint", "DermaMNIST\nsynthetic joint", "Dermatology\nsite shift", "Camelyon17\nhospital 1", "Camelyon17\nhospital 2"]
fig = plt.figure(figsize=(7.16, 2.15))
gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, 1, 1.35], wspace=0.13)
y = np.arange(len(MS))[::-1]
for i in range(5):
    ax = fig.add_subplot(gs[0, i]); dat = panels[i]
    ax.axvline(90, ls="--", lw=0.8, color="#999999", zorder=0)
    for yy, m in zip(y, MS):
        c, lo = dat[m]
        ax.scatter(c * 100, np.full(len(c), yy), s=9, color=col(m), facecolor="white" if m in ORC else col(m), lw=0.8, zorder=3)
        ax.plot([c.mean() * 100] * 2, [yy - 0.32, yy + 0.32], color=col(m), lw=1.4, zorder=4)
        if lo is not None and abs(lo - c.mean()) > 0.005:
            ax.scatter([lo * 100], [yy], marker="D", s=12, facecolor="white", edgecolor=col(m), lw=0.8, zorder=5)
    ax.set_xlim(25, 102); ax.set_xticks([40, 60, 80, 100]); ax.set_ylim(-0.7, len(MS) - 0.3)
    ax.set_yticks(y); ax.set_yticklabels(LAB if i == 0 else [])
    ax.set_title(TITLES[i], fontsize=7, loc="left")
    ax.text(-0.75 if i == 0 else -0.10, 1.18, "abcde"[i], transform=ax.transAxes, fontweight="bold", fontsize=9)
    if i == 2:
        ax.set_xlabel("Coverage (%), target 90% (dashed)")
ax6 = fig.add_subplot(gs[0, 5])
CV = pd.read_csv(CVS)
ax6.add_patch(plt.Rectangle((0.1, 87), 1.5 - 0.1, 13, color="#e8eef7", zorder=0, lw=0))
ax6.axhline(90, ls="--", lw=0.8, color="#999999", zorder=1)
ax6.axvline(1.0, lw=0.6, color="#bbbbbb", zorder=1)
ORANGE = "#c8641e"
for fam, colr, fill in (("registered", GREY, True), ("secondary", ORANGE, False)):
    for dom, mk in (("natural dermamnist", "^"), ("camelyon17", "o")):
        s_ = CV[(CV.family == fam) & (CV.domain == dom)]
        ax6.scatter(s_.rel_size, 100 * s_["cov"], marker=mk, s=12, facecolor=colr if fill else "white", edgecolor=colr, lw=0.8, zorder=3,
                    label=f"{'Reg.' if fam == 'registered' else 'Sec.'} {'derm.' if dom.startswith('natural') else 'Cam17'}")
ax6.set_xscale("log"); ax6.set_xlim(0.18, 3.2); ax6.set_ylim(17, 102)
ax6.set_xticks([0.25, 0.5, 1, 2]); ax6.set_xticklabels(["0.25", "0.5", "1", "2"])
ax6.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax6.set_xlabel("Set size / oracle set size"); ax6.set_ylabel("Coverage (%)", labelpad=1)
ax6.set_title("Natural shifts: label-free\nmethods vs. oracle (secondary)", fontsize=7, loc="left")
ax6.legend(fontsize=5.5, loc="lower right", markerfirst=False, handletextpad=0.2, borderaxespad=0.1, frameon=False)
ax6.yaxis.set_label_position("right"); ax6.yaxis.tick_right()
ax6.spines["right"].set_visible(True); ax6.spines["left"].set_visible(False)
ax6.text(-0.30, 1.18, "f", transform=ax6.transAxes, fontweight="bold", fontsize=9)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig_coverage_v5.{ext}"))
print("saved")
