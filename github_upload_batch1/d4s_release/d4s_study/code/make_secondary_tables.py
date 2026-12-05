"""Secondary (non-registered) analyses for manuscript v3, from stored results only (no inference):
writes tab_camelyon.tex (all six Camelyon17 settings) and secondary_text.tex (LaTeX number macros).
Inputs: d4s_study/results/camelyon/camelyon_analysis.json, d4s_study/audit/secondary_decomposition.csv,
d4s_study/audit/nonempty_coverage_bounds.csv, d4s_study/audit/secondary_long_table.csv.
Usage: python -I make_secondary_tables.py <research_root> <manuscript_dir>"""
import json
import os
import sys

import numpy as np
import pandas as pd

R, OUT = sys.argv[1], sys.argv[2]
A = json.load(open(os.path.join(R, "d4s_study/results/camelyon/camelyon_analysis.json")))
X = pd.read_csv(os.path.join(R, "d4s_study/audit/secondary_decomposition.csv"))
B = pd.read_csv(os.path.join(R, "d4s_study/audit/nonempty_coverage_bounds.csv"))
L = pd.read_csv(os.path.join(R, "d4s_study/audit/secondary_long_table.csv"))
pct = lambda v: f"{100 * v:.1f}"

# ---------------- Table II: Camelyon17
cols = ["H1 natural", "H1 tumour 0.2", "H1 tumour 0.8", "H2 natural", "H2 tumour 0.2", "H2 tumour 0.8"]
rows = [("Standard CP / ECP", "M1_standard"), ("Prevalence-only", "M2_prevalence_only"), ("BN-only", "M3_bn_only"),
        ("Class-bal.\\ BN", "M4_cb_bn"), ("EACP", "M5b_EACP"), ("D4-S", "D4S"),
        ("Oracle (source)$^\\dagger$", "M6_oracle_source"), ("Oracle (adapted)$^\\dagger$", "M9_oracle_adapted")]
f = lambda cs, m: f"{100 * cs[m]['cov']:.1f}/{cs[m]['size']:.2f}".replace("/0.", "/.").replace("/1.", "/1.")
T = ["\\begin{table}[t]\\centering\\scriptsize",
     "\\caption{Camelyon17-WILDS (registered before its data were seen): coverage (\\%) / mean set size of 2 labels, "
     "mean over 3 training seeds (10 draws each). Nat = natural tumour prevalence; 0.2, 0.8 = resampled. "
     "For $K{=}2$, ECP reduces to standard CP (entropy ${\\le}\\ln2<1$). $^\\dagger$Labelled target recalibration. "
     "Last rows: top-1 accuracy (\\%) of the source and BN-adapted models.}",
     "\\label{tab:cam}\\setlength{\\tabcolsep}{2.2pt}",
     "\\begin{tabular}{lcccccc}\\toprule",
     " & \\multicolumn{3}{c}{Hospital 1} & \\multicolumn{3}{c}{Hospital 2}\\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Method & Nat & 0.2 & 0.8 & Nat & 0.2 & 0.8\\\\\\midrule"]
for i, (lab, m) in enumerate(rows):
    if i == 6:
        T.append("\\midrule")
    T.append(lab + " & " + " & ".join(f(A["cells"][c], m) for c in cols) + "\\\\")
T.append("\\midrule")
T.append("Acc.\\ source & " + " & ".join(pct(A["cells"][c]["M1_standard"]["acc"]) for c in cols) + "\\\\")
T.append("Acc.\\ BN-adapted & " + " & ".join(pct(A["cells"][c]["M3_bn_only"]["acc"]) for c in cols) + "\\\\")
T += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "tab_camelyon.tex"), "w").write("\n".join(T) + "\n")

# ---------------- macros
M = {}
nat = X[X.domain.isin(["dermatology natural", "camelyon17"])]
gaps = np.concatenate([nat.thr_gap_src.values, nat.thr_gap_bn.values])
M["SecGapMin"], M["SecGapMax"] = pct(gaps.min()), pct(gaps.max())
d = X[X.domain == "dermatology natural"].iloc[0]
M["SecGapDermSrc"], M["SecGapDermBN"] = pct(d.thr_gap_src), pct(d.thr_gap_bn)
cn = X[(X.domain == "camelyon17") & X.setting.str.contains("natural")]
M["SecGapCamBNMin"], M["SecGapCamBNMax"] = pct(cn.thr_gap_bn.min()), pct(cn.thr_gap_bn.max())
sh = X[~X.setting.isin(["none", "ViDIR held-out"])]
M["SecRAccCov"] = f"{np.corrcoef(sh.acc_gain, sh.bn_effect)[0, 1]:.2f}"
M["SecNShift"] = str(len(sh))
ok = B[B.bound_valid]
bn = ok[ok.method.isin(["M3_bn_only", "M4_cb_bn", "M5b_EACP"])]
blood = bn[bn.setting.str.startswith("bloodmnist prevalence+")]
M["SecBloodBoundMin"], M["SecBloodBoundMax"] = pct(blood.lo.min()), pct(blood.lo.max())
camn = bn[bn.setting.str.contains("camelyon17 H. natural", regex=True)]
M["SecCamBoundMin"], M["SecCamBoundMax"] = pct(camn.lo.min()), pct(camn.lo.max())
camlow = bn[bn.setting.str.contains("tumour 0.2")]
M["SecCamLowBoundMax"] = pct(camlow.lo.max())
dn = ok[ok.setting == "dermamnist natural_rosendahl"]
M["SecDermUpperMax"] = pct(dn.hi.max())
M["SecDermEmptyStd"] = pct(dn[dn.method == "M1_standard"]["empty"].iloc[0])
bloodemp = ok[ok.setting.str.startswith("bloodmnist prevalence+") & ok.method.isin(["M3_bn_only"])]
M["SecBloodEmptyMin"], M["SecBloodEmptyMax"] = pct(bloodemp["empty"].min()), pct(bloodemp["empty"].max())
camemp = B[B.setting.str.contains("camelyon17 H. natural", regex=True) & B.method.isin(["M3_bn_only"])]
M["SecCamEmptyLB"] = f"{100 * camemp.empty_lb.min():.0f}"
prevcam = [A["cells"][c]["M2_prevalence_only"]["cov"] for c in cols]
M["SecCamPrevMin"], M["SecCamPrevMax"] = pct(min(prevcam)), pct(max(prevcam))
conf = L[L.file.str.startswith("confirm") & (L.cond == "none")]
acc_none = conf[conf.method == "M1_standard"].groupby("ds").acc.mean()
cov_none = conf[conf.method == "M1_standard"].groupby("ds")["cov"].mean()
M["SecNoneAccDerm"], M["SecNoneCovDerm"] = pct(acc_none["dermamnist"]), pct(cov_none["dermamnist"])
M["SecNoneAccBlood"], M["SecNoneCovBlood"] = pct(acc_none["bloodmnist"]), pct(cov_none["bloodmnist"])
out = ["% Generated by d4s_study/code/make_secondary_tables.py (secondary, non-registered analyses of stored results). Do not edit."]
out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
open(os.path.join(OUT, "secondary_text.tex"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
print(open(os.path.join(OUT, "tab_camelyon.tex")).read())
