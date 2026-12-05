"""Write LaTeX macros for every number quoted in the manuscript text, read from results/confirm_summary.json.
Usage: python -I make_results_macros.py <d4s_study_dir> <out_tex>
Purpose: no number in the paper text is typed by hand."""
import json
import os
import sys

D, OUT = sys.argv[1], sys.argv[2]
J = json.load(open(os.path.join(D, "results", "confirm_summary.json")))
S, G = J["cells"], J["gates"]
ALPHA = "0123456789"
M = []


def name(s):  # LaTeX macro names: letters only
    return "".join(c if c.isalpha() else "" for c in s.title())


def put(key, val):
    M.append(f"\\newcommand{{\\{key}}}{{{val}}}")


def sg(x):  # signed number with a typographic minus/plus
    return f"${x:+.1f}$"


def pct(x):
    return f"{100 * x:.1f}"


SHORT = {"M1_standard": "Std", "M2_prevalence_only": "Prev", "M3_bn_only": "BN", "M4_cb_bn": "CBBN", "M5a_ECP": "ECP",
         "M5b_EACP": "EACP", "M6_oracle_source": "OrcS", "M9_oracle_adapted": "OrcA", "D4S": "DfS", "abl_no_shrink": "NoShrink",
         "abl_no_cbbn": "NoCBBN", "abl_loop3": "Loop", "A_D4_original": "PilotDf", "explore_plus_gate": "Gate", "explore_plus_union": "Union"}
CELLS = {"confirm_natural|dermamnist|natural_rosendahl": "NatR", "confirm_natural|dermamnist|natural_vidir_heldout": "NatC"}
for k in S:
    if k.startswith("confirm_synth"):
        _, ds, c = k.split("|")
        CELLS[k] = ("B" if ds == "bloodmnist" else "D") + name(c.replace("prevalence", "p").replace("defocus_blur", "def")
                                                              .replace("contrast_down", "con").replace("pixelate", "pix").replace("none", "none"))
for k, tag in CELLS.items():
    if k not in S:
        continue
    st = S[k]["stats"]
    for m, sm in SHORT.items():
        if m in st:
            put(f"{tag}{sm}Cov", pct(st[m]["cov"]))
            put(f"{tag}{sm}Size", f"{st[m]['size']:.2f}")
            put(f"{tag}{sm}Acc", pct(st[m]["acc"]))
            if st[m].get("prior_L1_err") is not None:
                put(f"{tag}{sm}Prior", f"{st[m]['prior_L1_err']:.2f}")
            if st[m].get("worst_class_cov_n30") is not None:
                put(f"{tag}{sm}Worst", pct(st[m]["worst_class_cov_n30"]))
    dl = S[k]["delta"]
    put(f"{tag}Delta", sg(100 * dl['mean']))
    put(f"{tag}DeltaLo", sg(100 * dl['ci95'][0]))
    put(f"{tag}DeltaHi", sg(100 * dl['ci95'][1]))
    put(f"{tag}DeltaSeedMin", sg(100 * min(dl['per_seed'])))
    put(f"{tag}DeltaSeedMax", sg(100 * max(dl['per_seed'])))
    put(f"{tag}S", {"M1_standard": "standard CP", "M2_prevalence_only": "prevalence-only", "M3_bn_only": "BN-only",
                    "M4_cb_bn": "class-balanced BN", "M5a_ECP": "ECP", "M5b_EACP": "EACP"}[S[k]["S"]])
# ranges used in the text
comb = [k for k in S if k.startswith("confirm_synth") and "+" in k.split("|")[2]]
ds_ = [100 * S[k]["delta"]["mean"] for k in comb]
put("CombDeltaMin", sg(min(ds_)))
put("CombDeltaMax", sg(max(ds_)))
nat = S["confirm_natural|dermamnist|natural_rosendahl"]["stats"]
bnb = ["M3_bn_only", "M4_cb_bn", "M5b_EACP", "D4S"]
put("NatBNMin", pct(min(nat[m]["cov"] for m in bnb)))
put("NatBNMax", pct(max(nat[m]["cov"] for m in bnb)))
put("GOneCells", str(G["G1_baselines_fail"]["n_cells"]))
put("GTwoCells", str(len(G["G2_D4S_improves_synthetic"]["cells"])))
# pilot D4 guardrail sentence (same rule as G3, applied descriptively to the pilot method)
single = [k for k in S if k.startswith("confirm_synth") and "+" not in k.split("|")[2]]
bad = [k for k in single if "A_D4_original" in S[k]["stats"] and S[k]["stats"]["A_D4_original"]["cov"] < min(0.87, S[k]["stats"]["M3_bn_only"]["cov"] - 0.01)]
if bad:
    parts = [f"{k.split('|')[1].replace('mnist', 'MNIST').replace('blood', 'Blood').replace('derma', 'Derma')} {k.split('|')[2].replace('_', ' ')} "
             f"{pct(S[k]['stats']['A_D4_original']['cov'])}\\%" for k in bad]
    put("PilotNoShiftSentence", f"it fell below the guardrail in {len(bad)} of {len(single)} settings ({'; '.join(parts)}).")
else:
    put("PilotNoShiftSentence", "it also passed the guardrail in all settings.")
# ablation group means and no-shift draw-level variability
joint = [k for k in S if k.startswith("confirm_synth") and "+" in k.split("|")[2]]
for m, sm in [("D4S", "DfS"), ("abl_no_shrink", "NoShrink"), ("abl_loop3", "Loop"), ("A_D4_original", "PilotDf"), ("abl_no_cbbn", "NoCBBN")]:
    put(f"AblJoint{sm}", pct(sum(S[k]["stats"][m]["cov"] for k in joint) / len(joint)))
    if "confirm_synth|dermamnist|none" in S:
        put(f"DNone{sm}DrawSD", pct(S["confirm_synth|dermamnist|none"]["stats"][m]["draw_sd"]))
# measured wall-clock seconds per draw (one batch of all target inputs), 2 vCPU
for k, tag in [("confirm_synth|bloodmnist|prevalence+defocus_blur", "TimeB"), ("confirm_natural|dermamnist|natural_rosendahl", "TimeNat")]:
    st = S[k]["stats"]
    for m, sm in [("M3_bn_only", "BN"), ("M5b_EACP", "EACP"), ("D4S", "DfS")]:
        if st[m].get("time_s") is not None:
            put(f"{tag}{sm}", f"{st[m]['time_s']:.1f}")
put("Decision", G.get("decision", "pending"))
open(OUT, "w").write("% generated by make_results_macros.py from confirm_summary.json; do not edit\n" + "\n".join(M) + "\n")
print(len(M), "macros")
