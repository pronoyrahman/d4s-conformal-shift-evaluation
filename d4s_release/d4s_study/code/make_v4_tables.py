"""Manuscript v4: add the secondary (post hoc, not registered) rows to Table I and Table II and write the macros
of secondary_v4_text.tex. Registered rows are copied unchanged from the v3 tables.
Usage: python -I make_v4_tables.py <secondary_methods_summary.csv> <secondary_methods_long.csv> <v3_dir> <v4_dir>
"""
import os
import sys

import numpy as np
import pandas as pd

SUMF, LONGF, V3, V4 = sys.argv[1:5]
S = pd.read_csv(SUMF)
L = pd.read_csv(LONGF)
ROWS = [("Std CP, non-empty", "std_ne"), ("Prev.-only, train prior", "prev_train"), ("BBSE~\\cite{lipton2018}", "bbse"),
        ("APS~\\cite{romano2020}", "aps"), ("BN-only, non-empty", "bn_transfer_ne"), ("BN, consistent", "bn_cons"),
        ("BN, consistent + BBSE", "bn_cons_bbse"), ("APS, BN consistent", "aps_bn_cons")]


def seedmean(domain, settings, method, col="cov"):
    s = L[(L.domain == domain) & L.setting.isin(settings) & (L.method == method)]
    per_seed = s.groupby("seed")[col].mean()
    return per_seed.mean(), per_seed.min(), per_seed.max()


# ---------------------------------------------------------------- Table I: registered rows only (unchanged from v3)
open(os.path.join(V4, "tab_main.tex"), "w").write(open(os.path.join(V3, "tab_main.tex")).read())

# ---------------------------------------------------------------- Table II: Camelyon17, registered rows + secondary rows
CAM = ["H1 natural", "H1 tumour 0.2", "H1 tumour 0.8", "H2 natural", "H2 tumour 0.2", "H2 tumour 0.8"]
fmt_s = lambda s: f"{s:.2f}".lstrip("0") if s < 1 else f"{s:.2f}"
fmt_c = lambda c: "100" if c >= 0.9995 else f"{100 * c:.1f}"
t2 = open(os.path.join(V3, "tab_camelyon.tex")).read()
lines = []
for lab, m in ROWS:
    if m == "prev_train":
        continue  # equals prevalence-only here: training and calibration priors agree
    cells = [f"{fmt_c(seedmean('camelyon17', [st], m)[0])}/{fmt_s(seedmean('camelyon17', [st], m, 'size')[0])}" for st in CAM]
    lines.append(lab + " & " + " & ".join(cells) + "\\\\")
block = "\\midrule\n\\multicolumn{7}{l}{\\emph{Secondary, not registered}}\\\\\n" + "\n".join(lines) + "\n"
anchor = "\\midrule\nOracle (source)"
assert t2.count(anchor) == 1
t2 = t2.replace(anchor, block + anchor).replace("\\setlength{\\tabcolsep}{2.2pt}", "\\setlength{\\tabcolsep}{1.7pt}")
t2 = t2.replace("Last rows: top-1 accuracy (\\%) of the source and BN-adapted models.}",
                "Secondary rows: non-empty = an empty set is replaced by the top label; consistent = the BN-adapted network also scores "
                "the calibration images. Last rows: top-1 accuracy (\\%) of the source and BN-adapted models.}")
open(os.path.join(V4, "tab_camelyon.tex"), "w").write(t2)

# ---------------------------------------------------------------- macros
M = {}
pct = lambda x: f"{100 * x:.1f}"
joint = ["prevalence+defocus_blur", "prevalence+contrast_down", "prevalence+pixelate"]
# non-empty rule
for key, dom, st in [("CamNat", "camelyon17", ["H1 natural", "H2 natural"]),
                     ("CamSkew", "camelyon17", ["H1 tumour 0.2", "H1 tumour 0.8", "H2 tumour 0.2", "H2 tumour 0.8"])]:
    vals = [seedmean(dom, [s], "bn_transfer_ne")[0] for s in st]
    M[f"V{key}BNneMin"], M[f"V{key}BNneMax"] = pct(min(vals)), pct(max(vals))
    seedmins = [seedmean(dom, [s], "bn_transfer_ne")[1] for s in st]
    seedmaxs = [seedmean(dom, [s], "bn_transfer_ne")[2] for s in st]
    M[f"V{key}BNneSeedMin"], M[f"V{key}BNneSeedMax"] = pct(min(seedmins)), pct(max(seedmaxs))
vals = [seedmean("synthetic bloodmnist", [s], "bn_transfer_ne")[0] for s in joint]
M["VBloodJointBNneMin"], M["VBloodJointBNneMax"] = pct(min(vals)), pct(max(vals))
vals = [seedmean("synthetic bloodmnist", [s], "bn_transfer")[0] for s in joint]
M["VBloodJointBNMin"], M["VBloodJointBNMax"] = pct(min(vals)), pct(max(vals))
M["VDermBNne"] = pct(seedmean("natural dermamnist", ["natural_rosendahl"], "bn_transfer_ne")[0])
M["VDermStdne"] = pct(seedmean("natural dermamnist", ["natural_rosendahl"], "std_ne")[0])
# consistent scoring
for key, dom, st in [("Derm", "natural dermamnist", ["natural_rosendahl"]),
                     ("CamNat", "camelyon17", ["H1 natural", "H2 natural"]),
                     ("CamAll", "camelyon17", CAM)]:
    cv = [seedmean(dom, [s], "bn_cons")[0] for s in st]
    sz = [seedmean(dom, [s], "bn_cons", "size")[0] for s in st]
    M[f"V{key}ConsMin"], M[f"V{key}ConsMax"] = pct(min(cv)), pct(max(cv))
    M[f"V{key}ConsSizeMin"], M[f"V{key}ConsSizeMax"] = f"{min(sz):.2f}", f"{max(sz):.2f}"
M["VDermConsBBSE"] = pct(seedmean("natural dermamnist", ["natural_rosendahl"], "bn_cons_bbse")[0])
M["VDermConsBBSESize"] = f"{seedmean('natural dermamnist', ['natural_rosendahl'], 'bn_cons_bbse', 'size')[0]:.2f}"
for ds, k in [("bloodmnist", "Blood"), ("dermamnist", "DermS")]:
    cv = [seedmean(f"synthetic {ds}", [s], "bn_cons")[0] for s in joint]
    M[f"V{k}JointConsMin"], M[f"V{k}JointConsMax"] = pct(min(cv)), pct(max(cv))
    cv = [seedmean(f"synthetic {ds}", [s], "bn_transfer")[0] for s in joint]
    M[f"V{k}JointBNMin"], M[f"V{k}JointBNMax"] = pct(min(cv)), pct(max(cv))
# adapted network on source calibration images (why consistent thresholds loosen)
for key, dom, st in [("CamNat", "camelyon17", ["H1 natural", "H2 natural"]), ("Derm", "natural dermamnist", ["natural_rosendahl"])]:
    a = [seedmean(dom, [s], "_acc_bn_cal")[0] for s in st]
    b = [seedmean(dom, [s], "_acc_src_cal")[0] for s in st]
    M[f"V{key}AccBNcalMin"], M[f"V{key}AccBNcalMax"] = pct(min(a)), pct(max(a))
    M[f"V{key}AccSrccal"] = pct(np.mean(b))
# label-shift corrections in dermatology
for m, k in [("prev_cal", "PrevCal"), ("prev_train", "PrevTrain"), ("bbse", "BBSE"), ("aps", "APS"), ("aps_bn_cons", "APSBN")]:
    M[f"VDerm{k}"] = pct(seedmean("natural dermamnist", ["natural_rosendahl"], m)[0])
    M[f"VDerm{k}Size"] = f"{seedmean('natural dermamnist', ['natural_rosendahl'], m, 'size')[0]:.2f}"
for m, k in [("_prior_err_cal", "ErrCal"), ("_prior_err_train", "ErrTrain"), ("_prior_err_bbse", "ErrBBSE")]:
    M[f"VDerm{k}"] = f"{seedmean('natural dermamnist', ['natural_rosendahl'], m)[0]:.2f}"
cv = [seedmean("camelyon17", [s], "aps")[0] for s in CAM]
M["VCamAPSMin"], M["VCamAPSMax"] = pct(min(cv)), pct(max(cv))
# best label-free secondary coverage with sets no larger than 1.5x the BN oracle (natural shifts)
best = []
for dom, st in [("natural dermamnist", "natural_rosendahl")] + [("camelyon17", s) for s in CAM]:
    o = seedmean(dom, [st], "oracle_bn", "size")[0]
    cands = [(seedmean(dom, [st], m)[0], m) for _, m in ROWS if seedmean(dom, [st], m, "size")[0] <= 1.5 * o]
    best.append((dom, st, max(cands) if cands else (np.nan, None)))
M["VNatBestSizeMatchedMax"] = pct(max(b[2][0] for b in best))
# worst case over the seven natural-shift settings, per label-free method (secondary methods + replayed registered ones)
NAT = [("natural dermamnist", "natural_rosendahl")] + [("camelyon17", s) for s in CAM]
worst = {m: min(seedmean(d, [s], m)[0] for d, s in NAT) for m in [r[1] for r in ROWS] + ["std", "prev_cal", "bn_transfer", "prev_cal_ne"]}
bm = max(worst, key=worst.get)
M["VNatBestWorst"] = pct(worst[bm])
print("worst-case per method over natural settings:", {k: round(100 * v, 1) for k, v in worst.items()}, "best:", bm)
cs = [seedmean("camelyon17", [s], "bn_cons_bbse")[0] for s in CAM]
M["VCamConsBBSEMin"], M["VCamConsBBSEMax"] = pct(min(cs)), pct(max(cs))
M["VCamHoneConsBBSE"] = pct(seedmean("camelyon17", ["H1 tumour 0.2"], "bn_cons_bbse")[0])
M["VCamHoneConsBBSESize"] = f"{seedmean('camelyon17', ['H1 tumour 0.2'], 'bn_cons_bbse', 'size')[0]:.2f}"
M["VCamHoneOracleSize"] = f"{seedmean('camelyon17', ['H1 tumour 0.2'], 'oracle_bn', 'size')[0]:.2f}"
M["VDermPrevCalSeedMin"], M["VDermPrevCalSeedMax"] = pct(seedmean("natural dermamnist", ["natural_rosendahl"], "prev_cal")[1]), pct(seedmean("natural dermamnist", ["natural_rosendahl"], "prev_cal")[2])
M["VDermOracleSrc"] = pct(seedmean("natural dermamnist", ["natural_rosendahl"], "oracle_src")[0])
M["VDermOracleSrcSize"] = f"{seedmean('natural dermamnist', ['natural_rosendahl'], 'oracle_src', 'size')[0]:.2f}"
open(os.path.join(V4, "secondary_v4_text.tex"), "w").write(
    "% Secondary (not registered) numbers for manuscript v4, written by make_v4_tables.py\n" +
    "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n")
for b in best:
    print(b)
for k, v in sorted(M.items()):
    print(k, v)
