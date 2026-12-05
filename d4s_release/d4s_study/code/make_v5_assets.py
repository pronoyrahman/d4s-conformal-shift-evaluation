"""Manuscript v5 assets from stored results (secondary, not registered, unless marked registered).
Inputs: <v5_dir>/v5_methods_long.csv, v5_perclass_derm.csv, v5_label_budget_long.csv (secondary2_analysis.py),
registered confirm_summary-derived tables in the v4 manuscript (tab_main.tex, tab_camelyon.tex) and per-draw files.
Writes into <ms_dir>: tab_main.tex, tab_camelyon.tex, tab_secondary.tex, secondary_v5_text.tex, fig_coverage_v5.pdf/.png
Usage: python -I make_v5_assets.py <research_root> <v5_dir> <v4_ms_dir> <v5_ms_dir>
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, V5, MS4, MS5 = sys.argv[1:5]
L = pd.read_csv(os.path.join(V5, "v5_methods_long.csv"))
# APS and EM-from-training-prior rows come from round 1 (randomised APS needs the round-1 random stream)
L1 = pd.read_csv(os.path.join(R, "d4s_study/results/secondary/secondary_methods_long.csv"))
L = pd.concat([L, L1[L1.method.isin(["aps", "prev_train"]) & ~L1.method.isin(L.method.unique())]], ignore_index=True)
_r1 = pd.read_csv(os.path.join(R, "d4s_study/results/secondary/secondary_methods_long.csv"))
L = pd.concat([L, _r1[_r1.method == "aps"]], ignore_index=True)  # APS (randomised) from round 1, same draws
PC = pd.read_csv(os.path.join(V5, "v5_perclass_derm.csv"))
B = pd.read_csv(os.path.join(V5, "v5_label_budget_long.csv"))
M = {}
pct = lambda x: f"{100 * x:.1f}"
JOINT = ["prevalence+defocus_blur", "prevalence+contrast_down", "prevalence+pixelate"]
CAMN = ["H1 natural", "H2 natural"]
CAMS = ["H1 tumour 0.2", "H1 tumour 0.8", "H2 tumour 0.2", "H2 tumour 0.8"]
SETTINGS = ([("synthetic bloodmnist", s) for s in JOINT] + [("synthetic dermamnist", s) for s in JOINT]
            + [("natural dermamnist", "natural_rosendahl")] + [("camelyon17", s) for s in CAMN + CAMS])
seedm = L.groupby(["domain", "setting", "method", "seed"])[["cov", "size", "empty"]].mean().reset_index()


def sm(dom, settings, method, col="cov"):
    s = seedm[(seedm.domain == dom) & seedm.setting.isin(settings) & (seedm.method == method)]
    if s.empty:
        return np.nan, np.nan, np.nan
    per_seed = s.groupby("seed")[col].mean()
    return per_seed.mean(), per_seed.min(), per_seed.max()


def boot_ci(dom, settings, method, B_=4000, seed=0):
    """Two-level bootstrap: resample training seeds, then draws within each seed (per setting pooled)."""
    d = L[(L.domain == dom) & L.setting.isin(settings) & (L.method == method)]
    groups = {s: g["cov"].values for s, g in d.groupby("seed")}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(B_):
        ks = rng.choice(keys, len(keys), replace=True)
        stats.append(np.mean([rng.choice(groups[k], len(groups[k]), replace=True).mean() for k in ks]))
    return np.percentile(stats, [2.5, 97.5])


# ---------------------------------------------------------------- registered values for methods without posteriors
reg_cells = {}
A = json.load(open(os.path.join(R, "d4s_study/results/camelyon/camelyon_analysis.json")))
for st in CAMN + CAMS:
    for m in ("M4_cb_bn", "M5b_EACP", "D4S", "M5a_ECP"):
        reg_cells[("camelyon17", st, m)] = (A["cells"][st][m]["cov"], A["cells"][st][m]["size"])
for f in glob.glob(os.path.join(R, "d4s_study/results/confirm_*_m[0-9].jsonl")):
    dom = ("natural " if "natural" in f else "synthetic ") + os.path.basename(f).split("_")[2]
    for line in open(f):
        r = json.loads(line)
        for m in ("M4_cb_bn", "M5b_EACP", "D4S", "M5a_ECP"):
            reg_cells.setdefault((dom, r["cond"], m, "list"), []).append((r["model_index"], r[m]["coverage"], r[m]["size"]))
for k, v in list(reg_cells.items()):
    if len(k) == 4:
        df = pd.DataFrame(v, columns=["seed", "cov", "size"]).groupby("seed").mean().mean()
        reg_cells[k[:3]] = (df["cov"], df["size"])

# ---------------------------------------------------------------- strongest-baseline rule with all label-free variants
LF_SEC = ["std", "std_ne", "prev_cal", "bbse", "aps", "bn_transfer", "bn_transfer_ne", "bn_cons", "bn_perdomain",
          "bn_perdomain_ne", "dc_weighted", "extra_weighted"]
NAMES = {"std": "standard CP", "std_ne": "standard CP, non-empty", "prev_cal": "prevalence-only", "bbse": "BBSE",
         "aps": "APS", "bn_transfer": "BN-only", "bn_transfer_ne": "BN-only, non-empty", "bn_cons": "BN, target-BN calibration",
         "bn_perdomain": "BN, per-domain calibration", "bn_perdomain_ne": "BN, per-domain, non-empty",
         "dc_weighted": "domain-classifier weights", "extra_weighted": "exponential-tilt weights",
         "M4_cb_bn": "class-balanced BN", "M5b_EACP": "EACP", "D4S": "D4-S", "M5a_ECP": "ECP"}
ok_by_setting, rule_rows, cands_by_setting = {}, [], {}
for dom, st in SETTINGS:
    o = sm(dom, [st], "oracle_bn", "size")[0]
    cands = {}
    for m in LF_SEC:
        c, s = sm(dom, [st], m)[0], sm(dom, [st], m, "size")[0]
        if not np.isnan(c):
            cands[m] = (c, s)
    for m in ("M4_cb_bn", "M5b_EACP", "D4S", "M5a_ECP"):
        if (dom, st, m) in reg_cells:
            cands[m] = reg_cells[(dom, st, m)]
    cands_by_setting[(dom, st)] = (cands, o, sm(dom, [st], 'oracle_src', 'size')[0], 2 if dom == 'camelyon17' else (8 if 'blood' in dom else 7))
    ok = {m: v for m, v in cands.items() if v[0] >= 0.87 and v[1] <= 1.5 * o}
    ok_by_setting[(dom, st)] = ok
    rule_rows.append({"domain": dom, "setting": st, "oracle_bn_size": o, "n_ok": len(ok),
                      "ok_methods": ";".join(f"{m}:{100*v[0]:.1f}/{v[1]:.2f}" for m, v in sorted(ok.items(), key=lambda kv: -kv[1][0]))})
pd.DataFrame(rule_rows).to_csv(os.path.join(V5, "v5_strongest_rule.csv"), index=False)
n_settings = len(SETTINGS)
n_any = sum(1 for v in ok_by_setting.values() if v)
counts = {}
for v in ok_by_setting.values():
    for m in v:
        counts[m] = counts.get(m, 0) + 1
best_m = max(counts, key=counts.get)
M["VfRuleSettings"] = str(n_settings)
M["VfRuleAny"] = str(n_any)
M["VfRuleBestCount"] = str(counts[best_m])
M["VfRuleBestName"] = NAMES[best_m]
M["VfRuleSynthAny"] = str(sum(1 for (d, s), v in ok_by_setting.items() if d.startswith("synthetic") and v))
none_settings = [f"{d}|{s}" for (d, s), v in ok_by_setting.items() if not v]
print("settings with no label-free method >=87% within 1.5x:", none_settings)
print("method counts:", {NAMES[k]: v for k, v in sorted(counts.items(), key=lambda kv: -kv[1])})
# near-trivial binary sets among the Camelyon17 'successes'
triv = sum(1 for (d, s), v in ok_by_setting.items() if d == "camelyon17" and v and min(t[1] for t in v.values()) > 1.5)
M["VfCamTrivialSuccess"] = str(triv)
M["VfRuleNontrivial"] = str(n_any - triv)
# alternative size allowances: 1.5x the source-model oracle, and an oracle-free cap of half the label set
alt_src = sum(1 for (c, o_bn, o_src, K_) in cands_by_setting.values() if any(v[0] >= 0.87 and v[1] <= 1.5 * o_src for v in c.values()))
alt_half = sum(1 for (c, o_bn, o_src, K_) in cands_by_setting.values() if any(v[0] >= 0.87 and v[1] <= K_ / 2 + 0.005 for v in c.values()))
M["VfRuleAltSrc"], M["VfRuleAltHalf"] = str(alt_src), str(alt_half)
print("alt criteria:", alt_src, alt_half, "nontrivial", n_any - triv)
# worst case of each single method over the 7 natural settings
NAT = [("natural dermamnist", "natural_rosendahl")] + [("camelyon17", s) for s in CAMN + CAMS]
worst = {}
for m in LF_SEC:
    v = [sm(d, [s], m)[0] for d, s in NAT]
    if not any(np.isnan(v)):
        worst[m] = min(v)
bw = max(worst, key=worst.get)
M["VfNatBestWorst"], M["VfNatBestWorstName"] = pct(worst[bw]), NAMES[bw]
print("worst-case:", {NAMES[k]: round(100 * v, 1) for k, v in worst.items()})

# ---------------------------------------------------------------- key numbers with bootstrap intervals
def put(name, dom, settings, method):
    c = sm(dom, settings, method)
    lo, hi = boot_ci(dom, settings, method)
    M[name] = pct(c[0])
    M[name + "CI"] = f"{100 * lo:.1f}--{100 * hi:.1f}"
put("VfDermBN", "natural dermamnist", ["natural_rosendahl"], "bn_transfer")
put("VfDermPrev", "natural dermamnist", ["natural_rosendahl"], "prev_cal")
put("VfDermOrcBN", "natural dermamnist", ["natural_rosendahl"], "oracle_bn")
for h, hw in (("H1", "Hone"), ("H2", "Htwo")):
    put(f"Vf{hw}BN", "camelyon17", [f"{h} natural"], "bn_transfer")
    put(f"Vf{hw}BNne", "camelyon17", [f"{h} natural"], "bn_transfer_ne")
    put(f"Vf{hw}Orc", "camelyon17", [f"{h} natural"], "oracle_bn")
# per-domain and other secondary variants (ranges over settings)
def rng_str(key, items, method, col="cov"):
    v = [sm(d, [s], method, col)[0] for d, s in items]
    v = [x for x in v if not np.isnan(x)]
    if not v:
        return
    f = pct if col in ("cov", "empty") else (lambda x: f"{x:.2f}")
    M[key + "Min"], M[key + "Max"] = f(min(v)), f(max(v))
SYNB = [("synthetic bloodmnist", s) for s in JOINT]
SYND = [("synthetic dermamnist", s) for s in JOINT]
CN = [("camelyon17", s) for s in CAMN]
CS = [("camelyon17", s) for s in CAMS]
DR = [("natural dermamnist", "natural_rosendahl")]
for tag, items in (("SynB", SYNB), ("SynD", SYND), ("Derm", DR), ("CamN", CN), ("CamS", CS), ("CamAll", CN + CS)):
    for m, mk in (("bn_perdomain", "Pd"), ("bn_cons", "Tb"), ("dc_weighted", "Dc"), ("extra_weighted", "Ex"),
                  ("bn_transfer_ne", "BNne"), ("std_ne", "Stdne"), ("bn_transfer", "BN"), ("bbse", "Bbse"), ("aps", "Aps"),
                  ("oracle_bn", "Orc"), ("prev_cal", "Prev")):
        rng_str(f"Vf{tag}{mk}", items, m)
        rng_str(f"Vf{tag}{mk}Size", items, m, "size")
# per-domain vs registered transfer: mean absolute difference (does per-domain normalisation change the threshold?)
diffs = []
for d, s in SETTINGS:
    a, b = sm(d, [s], "bn_perdomain")[0], sm(d, [s], "bn_transfer")[0]
    if not np.isnan(a):
        diffs.append(abs(a - b))
if diffs:
    M["VfPdDiffMax"] = f"{100 * max(diffs):.1f}"
E_ = L[L.method == "_dc_ess"]
if len(E_):
    ed = E_[E_.domain == "natural dermamnist"]["cov"]; ec = E_[E_.domain == "camelyon17"]["cov"]
    M["VfEssDermMed"] = pct(ed.median()); M["VfEssCamMed"] = pct(ec.median()) if len(ec) else "--"
# empty-set rates
for tag, items in (("SynB", SYNB), ("SynD", SYND), ("Derm", DR), ("CamN", CN), ("CamS", CS)):
    for m, mk in (("std", "Std"), ("bn_transfer", "BN")):
        rng_str(f"Vf{tag}Empty{mk}", items, m, "empty")
# ---------------------------------------------------------------- class-conditional coverage (dermatology)
names = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
g = PC.groupby(["method", "cls"])[["hits", "n"]].sum()
for m, mk in (("prev_cal", "Prev"), ("oracle_src", "OrcS"), ("oracle_bn", "OrcB"), ("bn_transfer", "BN"), ("std", "Std")):
    for k, nm in enumerate(names):
        if (m, k) in g.index:
            M[f"VfPc{mk}{nm.capitalize()}"] = f"{100 * g.loc[(m, k), 'hits'] / g.loc[(m, k), 'n']:.0f}"
# ---------------------------------------------------------------- label budget (natural shifts, BN-adapted posteriors)
nat_mask = ((B.domain == "natural dermamnist") & (B.setting == "natural_rosendahl")) | (B.domain == "camelyon17")
Bn = B[nat_mask & (B.post == "bn")]
WORD = {25: "TwentyFive", 50: "Fifty", 100: "Hundred", 200: "TwoHundred"}
for n in (25, 50, 100, 200):
    x = Bn[Bn.n_lab == n]["cov"]
    M[f"VfBud{WORD[n]}Mean"] = pct(x.mean())
    M[f"VfBud{WORD[n]}Pten"] = pct(np.percentile(x, 10))
Bs = B[((B.domain.str.startswith("synthetic")) & B.setting.isin(JOINT)) & (B.post == "bn")]
for n in (25, 50, 100, 200):
    x = Bs[Bs.n_lab == n]["cov"]
    M[f"VfBudS{WORD[n]}Mean"] = pct(x.mean())
    M[f"VfBudS{WORD[n]}Pten"] = pct(np.percentile(x, 10))
import re
bad = [k for k in M if re.search(r"[^A-Za-z]", k)]
assert not bad, bad

open(os.path.join(MS5, "secondary_v5_text.tex"), "w").write(
    "% Secondary (not registered) numbers for manuscript v5, written by make_v5_assets.py\n" +
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")

# ---------------------------------------------------------------- Table III: secondary label-free variants
COLS = [("B joint", SYNB), ("D joint", SYND), ("D V$\\to$R", DR), ("C nat.", CN), ("C 0.2/0.8", CS)]
ROWS3 = [("Standard CP, non-empty", "std_ne"), ("BBSE~\\cite{lipton2018}", "bbse"), ("APS~\\cite{romano2020}", "aps"),
         ("BN-only, non-empty", "bn_transfer_ne"), ("BN, target-BN calibration", "bn_cons"),
         ("BN, per-domain calibration", "bn_perdomain"), ("Domain-classifier weights~\\cite{tibshirani2019}", "dc_weighted"),
         ("Exponential-tilt weights~\\cite{choi2026}", "extra_weighted"), ("Oracle (BN-adapted)$^\\dagger$", "oracle_bn")]
fc = lambda c: "100" if c >= 0.9995 else f"{100 * c:.1f}"
lines = ["\\begin{table}[t]\\centering\\scriptsize",
         "\\caption{Secondary analyses (not registered): coverage (\\%) / mean set size of label-free variants, mean over settings and "
         "3 training seeds. B, D joint: the three BloodMNIST and DermaMNIST prevalence+corruption settings; D V$\\to$R: dermatology "
         "site shift; C nat., C 0.2/0.8: Camelyon17 hospitals 1--2 at natural and resampled tumour prevalence. Non-empty: an empty "
         "set is replaced by the top label. Target-BN and per-domain calibration: calibration images scored with BN statistics of "
         "the target batch or of the calibration batch. $^\\dagger$Labelled target recalibration.}",
         "\\label{tab:sec}\\setlength{\\tabcolsep}{2.0pt}", "\\begin{tabular}{lccccc}\\toprule",
         "Method & " + " & ".join(c for c, _ in COLS) + "\\\\\\midrule"]
for lab, m in ROWS3:
    cells = []
    for _, items in COLS:
        c = np.nanmean([sm(d, [s], m)[0] for d, s in items])
        z = np.nanmean([sm(d, [s], m, "size")[0] for d, s in items])
        cells.append("--" if np.isnan(c) else f"{fc(c)}/{z:.2f}")
    if m == "oracle_bn":
        lines.append("\\midrule")
    lines.append(lab + " & " + " & ".join(cells) + "\\\\")
lines += ["\\bottomrule\\end{tabular}", "\\end{table}"]
open(os.path.join(MS5, "tab_secondary.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Table I and II: registered rows + empty-set / accuracy rows
t1 = open(os.path.join(MS4, "tab_main.tex")).read()
T1COLS = SYNB + SYND + DR
emp = " & ".join(f"{100 * sm(d, [s], 'std', 'empty')[0]:.0f}\\,/\\,{100 * sm(d, [s], 'bn_transfer', 'empty')[0]:.0f}" for d, s in T1COLS)
acc = " & ".join(f"{100 * sm(d, [s], '_acc_src')[0]:.1f}\\,/\\,{100 * sm(d, [s], '_acc_bn')[0]:.1f}" for d, s in T1COLS)
anchor = "\\midrule\n$\\Delta$ vs.\\ strongest baseline"
t1 = t1.replace(t1[t1.index("\\caption{"):t1.index("\\label{tab:main}")],
    "\\caption{Registered joint-shift results: coverage (\\%) / mean set size, mean over 3 training seeds ($\\alpha{=}0.1$). B, D = BloodMNIST, "
    "DermaMNIST; P = prevalence shift; Blur, Con, Pix = defocus blur, contrast reduction, pixelation ($^\\ast$held out); V$\\to$R = dermatology "
    "site shift. $^\\dagger$Labelled target recalibration. $\\Delta$ = D4-S minus the strongest label-free baseline, with its range over seeds.}\n")
assert t1.count(anchor) == 1
t1 = t1.replace(anchor, "\\midrule\nAccuracy, source\\,/\\,BN (\\%) & " + acc + " \\\\\nEmpty sets, std\\,/\\,BN (\\%) & " + emp + " \\\\\n" + anchor)
open(os.path.join(MS5, "tab_main.tex"), "w").write(t1)
t2 = open(os.path.join(MS4, "tab_camelyon.tex")).read()
a = t2.index("\\midrule\n\\multicolumn{7}{l}{\\emph{Secondary, not registered}}")
b = t2.index("\\midrule\nOracle (source)")
CAM6 = ["H1 natural", "H1 tumour 0.2", "H1 tumour 0.8", "H2 natural", "H2 tumour 0.2", "H2 tumour 0.8"]
fs = lambda z: f"{z:.2f}".lstrip("0") if z < 1 else f"{z:.2f}"
ROWS2 = [("BBSE", "bbse"), ("APS", "aps"),
         ("BN, target-BN cal.", "bn_cons"), ("BN, per-domain cal.", "bn_perdomain"), ("Domain-classifier w.", "dc_weighted"),
         ("Exponential-tilt w.", "extra_weighted")]
sec = ["\\midrule", "\\multicolumn{7}{l}{\\emph{Secondary, not registered}}\\\\"]
for lab, m in ROWS2:
    cells = []
    for st in CAM6:
        c, z = sm("camelyon17", [st], m)[0], sm("camelyon17", [st], m, "size")[0]
        cells.append("--" if np.isnan(c) else f"{fc(c)}/{fs(z)}")
    sec.append(lab + " & " + " & ".join(cells) + "\\\\")
t2 = t2[:a] + "\n".join(sec) + "\n" + t2[b:]
emp2 = " & ".join(f"{100 * sm('camelyon17', [s_], 'std', 'empty')[0]:.0f}/{100 * sm('camelyon17', [s_], 'bn_transfer', 'empty')[0]:.0f}" for s_ in CAM6)
t2 = t2.replace("\\bottomrule\\end{tabular}", "Empty, std/BN (\\%) & " + emp2 + "\\\\\n\\bottomrule\\end{tabular}")
cap_a = t2.index("Secondary rows:"); cap_b = t2.index("Last rows:")
t2 = t2[:cap_a] + ("Secondary rows: target-BN and per-domain cal. = calibration images scored with the BN statistics of the target or the "
                   "calibration batch; w. = weights. With $K{=}2$, replacing empty sets by the top label gives coverage equal to top-1 accuracy. ") + t2[cap_b:]
t2 = t2.replace("Last rows: top-1 accuracy (\\%) of the source and BN-adapted models.}",
                "Last rows: top-1 accuracy of the source and BN-adapted models, and empty sets for standard CP and BN-only.}")
t2 = t2.replace("(registered before its data were seen)", "(protocol fixed before its data were seen)")
t2 = t2.replace("\\setlength{\\tabcolsep}{2.2pt}", "\\setlength{\\tabcolsep}{1.7pt}")
open(os.path.join(MS5, "tab_camelyon.tex"), "w").write(t2)

# ---------------------------------------------------------------- figure panel data: coverage vs relative set size
rows = []
for d, s in [("natural dermamnist", "natural_rosendahl")] + [("camelyon17", x) for x in CAMN + CAMS]:
    o = sm(d, [s], "oracle_bn", "size")[0]
    for m in LF_SEC:
        c, z = sm(d, [s], m)[0], sm(d, [s], m, "size")[0]
        if not np.isnan(c):
            rows.append({"domain": d, "setting": s, "method": m, "cov": c, "rel_size": z / o,
                         "family": "registered" if m in ("std", "prev_cal", "bn_transfer") else "secondary"})
    for m in ("M4_cb_bn", "M5b_EACP", "D4S"):
        if (d, s, m) in reg_cells:
            c, z = reg_cells[(d, s, m)]
            rows.append({"domain": d, "setting": s, "method": m, "cov": c, "rel_size": z / o, "family": "registered"})
pd.DataFrame(rows).to_csv(os.path.join(V5, "v5_cov_vs_size_natural.csv"), index=False)
for k, v in sorted(M.items()):
    print(k, v)

# ---------------------------------------------------------------- hyperparameter sensitivity (stored features)
sp = os.path.join(V5, "v5_sensitivity_summary.csv")
if os.path.exists(sp):
    G = pd.read_csv(sp)
    cam = G[G.domain == "camelyon17"]; der = G[(G.domain == "natural dermamnist") & (G.setting == "natural_rosendahl")]
    f1 = lambda x: f"{100 * x:.1f}"
    dc_c = cam[cam.method.str.startswith("dc_")].groupby("setting")["cov"].max()
    M["VfSensDcCamMax"] = f1(dc_c.max()); M["VfSensDcCamMin"] = f1(dc_c.min())
    M["VfSensDcDermMax"] = f1(der[der.method.str.startswith("dc_")]["cov"].max())
    e = lambda d, lam, col: d[d.method == f"extra_lam{lam}"][col]
    M["VfSensExDermTen"] = f1(e(der, 10.0, "cov").iloc[0]); M["VfSensExDermTenSize"] = f"{e(der, 10.0, 'size').iloc[0]:.2f}"
    M["VfSensExCamTenMin"] = f1(e(cam, 10.0, "cov").min()); M["VfSensExCamTenMax"] = f1(e(cam, 10.0, "cov").max())
    M["VfSensExCamTenthMin"] = f1(e(cam, 0.1, "cov").min()); M["VfSensExCamTenthMax"] = f1(e(cam, 0.1, "cov").max())
    M["VfSensExCamTenthSizeMax"] = f"{e(cam, 0.1, 'size').max():.2f}"
    M["VfSensExCamSmallMin"] = f1(e(cam, 0.01, "cov").min()); M["VfSensExCamSmallSizeMin"] = f"{e(cam, 0.01, 'size').min():.2f}"
    with open(os.path.join(MS5, "secondary_v5_text.tex"), "a") as fh:
        for k in sorted(k for k in M if k.startswith("VfSens")):
            assert k.isalpha(), k
            fh.write("\\newcommand{\\" + k + "}{" + M[k] + "}\n")

# ---------------------------------------------------------------- extra class-conditional coverage (post hoc)
pe = os.path.join(V5, "v5_perclass_extra.csv")
if os.path.exists(pe):
    P = pd.read_csv(pe)
    def cc(dom, setting, method, cls):
        r = P[(P.domain == dom) & (P.setting == setting) & (P.method == method) & (P.cls == cls)]
        return 100 * r["cov"].iloc[0]
    X = {}
    for h, hw in (("H1", "Hone"), ("H2", "Htwo")):
        X[f"VfPcCam{hw}Normal"] = f"{cc('camelyon17', h + ' natural', 'bn_ne', 0):.1f}"
        X[f"VfPcCam{hw}Tumour"] = f"{cc('camelyon17', h + ' natural', 'bn_ne', 1):.1f}"
    b = P[P.domain == "synthetic bloodmnist"]
    worst = lambda m: b[b.method == m].groupby("setting")["cov"].min() * 100
    X["VfPcBloodWorstNeMin"], X["VfPcBloodWorstNeMax"] = f"{worst('bn_ne').min():.1f}", f"{worst('bn_ne').max():.1f}"
    X["VfPcBloodWorstStdMin"], X["VfPcBloodWorstStdMax"] = f"{worst('std').min():.1f}", f"{worst('std').max():.1f}"
    with open(os.path.join(MS5, "secondary_v5_text.tex"), "a") as fh:
        for k in sorted(X):
            assert k.isalpha(), k
            fh.write("\\newcommand{\\" + k + "}{" + X[k] + "}\n")
