"""Paper figure from results/confirm_summary.json (plain matplotlib; no project-specific helpers).
Usage: python -I make_figures.py <d4s_study_dir> <out_dir>
Fig. 1 (one IEEE column, 3.5 in): coverage of every method in three settings on one shared axis:
synthetic joint shift on BloodMNIST and DermaMNIST (mean over the 3 combined cells per training seed) and the natural
ViDIR->Rosendahl site shift. Dots = training-seed means (n = 3 seeds), tick = mean over seeds."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(D, "results", "confirm_summary.json")))["cells"]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 8,
                     "legend.fontsize": 7, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight", "legend.frameon": False})
ADAPT, NONADAPT, REF, TEXT = "#1f6fbf", "#8a8a8a", "#222222", "#333333"
METHODS = [("M1_standard", "Standard CP", NONADAPT), ("M2_prevalence_only", "Prevalence-only", NONADAPT),
           ("M5a_ECP", "ECP", NONADAPT), ("M3_bn_only", "BN-only", ADAPT), ("M4_cb_bn", "Class-bal. BN", ADAPT),
           ("M5b_EACP", "EACP", ADAPT), ("D4S", "D4-S", ADAPT), ("M6_oracle_source", "Oracle (source)", REF), ("M9_oracle_adapted", "Oracle (adapted)", REF)]


def seed_means(keys, m):
    per = np.array([S[k]["stats"][m]["cov_per_seed"] for k in keys])  # cells x seeds
    return 100 * per.mean(0)


PANELS = [("Blood\nsynthetic", [k for k in S if k.startswith("confirm_synth|bloodmnist") and "+" in k]),
          ("Derma\nsynthetic", [k for k in S if k.startswith("confirm_synth|dermamnist") and "+" in k]),
          ("Derma\nnatural", ["confirm_natural|dermamnist|natural_rosendahl"])]
PANELS = [(t, ks) for t, ks in PANELS if ks and all(k in S for k in ks)]
fig, axes = plt.subplots(1, len(PANELS), figsize=(2.6, 2.6), sharey=True, gridspec_kw={"wspace": 0.06})
for ax, (title, keys) in zip(np.atleast_1d(axes), PANELS):
    for i, (m, lab, col) in enumerate(METHODS):
        ys = seed_means(keys, m)
        hollow = m.startswith("M6") or m.startswith("M9")
        ax.scatter(ys, [i] * len(ys), s=10, facecolors="none" if hollow else col, edgecolors=col, linewidths=0.7, zorder=3)
        ax.plot([ys.mean()] * 2, [i - 0.32, i + 0.32], color=col, lw=1.6, zorder=4, solid_capstyle="butt")
    ax.axvline(90, color=TEXT, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(30, 100)
    ax.set_xticks([40, 60, 80])
    ax.set_title(title, loc="left", fontsize=7, color=TEXT)
    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([lab for _, lab, _ in METHODS])
    ax.set_ylim(len(METHODS) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    for t, (_, _, col) in zip(ax.get_yticklabels(), METHODS):
        t.set_color(col if col != NONADAPT else TEXT)
for ax in np.atleast_1d(axes)[1:]:
    ax.tick_params(axis="y", labelleft=False)
mid = np.atleast_1d(axes)[len(PANELS) // 2]
mid.set_xlabel("Coverage (%), target 90%")
png = os.path.join(OUT, "fig_coverage.png")
fig.savefig(os.path.join(OUT, "fig_coverage.pdf"))
fig.savefig(os.path.join(OUT, "fig_coverage.svg"))
fig.savefig(png)

# layout check: overlapping text boxes and saved width (rule: fits one 3.5 in column)
fig.canvas.draw()
r = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
ov = [(a, b) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:] if ba.overlaps(bb)]
from PIL import Image  # noqa: E402
im = Image.open(png)
print("figure written; saved width %.2f in; text overlaps: %s" % (im.size[0] / 400, ov or "none"))
