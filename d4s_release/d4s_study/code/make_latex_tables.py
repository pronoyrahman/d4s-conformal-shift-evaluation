"""LaTeX tables for the manuscript from results/confirm_summary.json.
Usage: python -I make_latex_tables.py <d4s_study_dir> <out_dir>"""
import json
import os
import sys

D, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
J = json.load(open(os.path.join(D, "results", "confirm_summary.json")))
S, G = J["cells"], J["gates"]
NAMES = [("M1_standard", "Standard CP"), ("M2_prevalence_only", "Prevalence-only~\\cite{podkopaev2021}"),
         ("M3_bn_only", "BN-only~\\cite{schneider2020}"), ("M4_cb_bn", "Class-bal.\\ BN~\\cite{su2024tribe}"),
         ("M5a_ECP", "ECP~\\cite{kasa2025}"), ("M5b_EACP", "EACP~\\cite{kasa2025}"), ("D4S", "\\textbf{D4-S}"),
         ("M6_oracle_source", "Oracle (source model)$^\\dagger$"), ("M9_oracle_adapted", "Oracle (BN-adapted)$^\\dagger$")]
COLS = [("confirm_synth|bloodmnist|prevalence+defocus_blur", "B: P+Blur"), ("confirm_synth|bloodmnist|prevalence+contrast_down", "B: P+Con"),
        ("confirm_synth|bloodmnist|prevalence+pixelate", "B: P+Pix$^\\ast$"), ("confirm_synth|dermamnist|prevalence+defocus_blur", "D: P+Blur"),
        ("confirm_synth|dermamnist|prevalence+contrast_down", "D: P+Con"), ("confirm_synth|dermamnist|prevalence+pixelate", "D: P+Pix$^\\ast$"),
        ("confirm_natural|dermamnist|natural_rosendahl", "D: V$\\to$R")]
COLS = [c for c in COLS if c[0] in S]


def fmt(c, m):
    st = S[c]["stats"].get(m)
    if st is None:
        return "--"
    return f"{100 * st['cov']:.1f}\\,/\\,{st['size']:.2f}"


lines = ["\\begin{table*}[t]\\centering\\scriptsize", "\\caption{Joint-shift results: coverage (\\%) / mean set size, mean over 3 training seeds "
         "($\\alpha{=}0.1$, target 90\\%). B = BloodMNIST, D = DermaMNIST; P = prevalence shift; Blur = defocus blur, Con = contrast reduction, Pix = pixelation "
         "(severity 3; $^\\ast$held out); V$\\to$R = natural ViDIR$\\to$Rosendahl site shift. $^\\dagger$Recalibrated on labelled target data (reference only); "
         "the BN-adapted oracle is the set-size reference for the strongest-baseline rule. $\\Delta$ = D4-S minus the strongest label-free baseline; "
         "the range is over the 3 training seeds (each the mean of 10 or 20 draws).}",
         "\\label{tab:main}", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{l" + "c" * len(COLS) + "}", "\\toprule",
         "Method & " + " & ".join(h for _, h in COLS) + " \\\\", "\\midrule"]
for m, n in NAMES:
    if m == "M6_oracle_source":
        lines.append("\\midrule")
    lines.append(n + " & " + " & ".join(fmt(c, m) for c, _ in COLS) + " \\\\")
lines.append("\\midrule")
lines.append("$\\Delta$ vs.\\ strongest baseline (pts) & " + " & ".join(f"${100 * S[c]['delta']['mean']:+.1f}$" for c, _ in COLS) + " \\\\")
lines.append("Per-seed $\\Delta$ range (pts) & " + " & ".join(f"[${100 * min(S[c]['delta']['per_seed']):+.1f}$, ${100 * max(S[c]['delta']['per_seed']):+.1f}$]" for c, _ in COLS) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
open(os.path.join(OUT, "tab_main.tex"), "w").write("\n".join(lines))

# guardrail / single-shift table
SING = [k for k in S if k.startswith("confirm_synth") and "+" not in k.split("|")[2]] + \
       [k for k in S if k.endswith("natural_vidir_heldout")]
lines = ["\\begin{table}[t]\\centering\\scriptsize", "\\caption{No-shift and single-shift settings (guardrail): coverage (\\%) / size.}",
         "\\label{tab:guard}", "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{llccc}", "\\toprule", "Data & Setting & Standard & BN-only & D4-S \\\\", "\\midrule"]
for k in SING:
    _, ds, c = k.split("|")
    lines.append(f"{ds[:5].capitalize()} & {c.replace('_', ' ')} & {fmt(k, 'M1_standard')} & {fmt(k, 'M3_bn_only')} & {fmt(k, 'D4S')} \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "tab_guard.tex"), "w").write("\n".join(lines))

# ablation table (mean over joint-shift cells and natural)
AB = [("D4S", "D4-S (selected)"), ("abl_no_shrink", "$-$ shrinkage ($\\kappa{=}0$)"), ("abl_no_cbbn", "$-$ class-balanced BN"),
      ("abl_loop3", "+ 3-round loop"), ("A_D4_original", "Pilot D4"), ("explore_plus_gate", "+ shift gate"),
      ("explore_plus_union", "+ union rule")]
GROUPS = [("Synth.\\ joint", [k for k in S if k.startswith("confirm_synth") and "+" in k.split("|")[2]]),
          ("Synth.\\ single/none", [k for k in S if k.startswith("confirm_synth") and "+" not in k.split("|")[2]]),
          ("Natural V$\\to$R", [k for k in S if k.endswith("natural_rosendahl")])]
lines = ["\\begin{table}[t]\\centering\\scriptsize", "\\caption{Ablations: mean coverage (\\%) / mean size (seed means) over the 6 synthetic joint cells, the 10 synthetic single/no-shift cells, and the natural V$\\to$R shift. "
         "Gate and union are exploratory (not selected in development).}", "\\label{tab:abl}", "\\setlength{\\tabcolsep}{2.5pt}",
         "\\begin{tabular}{l" + "c" * len(GROUPS) + "}", "\\toprule", "Variant & " + " & ".join(g for g, _ in GROUPS) + " \\\\", "\\midrule"]
for m, n in AB:
    row = []
    for _, ks in GROUPS:
        vals = [S[k]["stats"][m] for k in ks if m in S[k]["stats"]]
        row.append("--" if not vals else f"{100 * sum(v['cov'] for v in vals) / len(vals):.1f}\\,/\\,{sum(v['size'] for v in vals) / len(vals):.2f}")
    lines.append(n + " & " + " & ".join(row) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
open(os.path.join(OUT, "tab_abl.tex"), "w").write("\n".join(lines))
print("tables written")
