"""Descriptive failure analysis from stored per-draw results (no new runs).
Usage: python -I failure_analysis.py <d4s_study_dir>  -> audit/failure_analysis.json
Per-class coverage on Rosendahl is pooled over all draws and seeds; correlations are across the 60 Rosendahl draws
(3 seeds x 20) and are descriptive only (draws within a seed are not independent)."""
import glob, json, os, sys
import numpy as np
D = sys.argv[1]
S = json.load(open(os.path.join(D, "results", "confirm_summary.json")))["cells"]
cls = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
st = S["confirm_natural|dermamnist|natural_rosendahl"]["stats"]
out = {"rosendahl_per_class_coverage_pct": {m: {c: (None if v is None else round(100 * v, 1)) for c, v in zip(cls, st[m]["pc_cov"])}
                                             for m in ["M1_standard", "M2_prevalence_only", "M3_bn_only", "M4_cb_bn", "M5b_EACP", "D4S",
                                                       "abl_no_shrink", "M6_oracle_source", "M9_oracle_adapted"]},
       "rosendahl_pooled_test_counts": dict(zip(cls, st["M1_standard"]["pc_n"]))}
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(D, "results", "confirm_natural_dermamnist_m*.jsonl"))) for l in open(f) if l.strip()]
rr = [r for r in rows if r["cond"] == "natural_rosendahl"]
corr = {}
for m in ["M2_prevalence_only", "D4S", "abl_no_shrink"]:
    pe = np.array([r[m]["prior_L1_err"] for r in rr]); cv = np.array([r[m]["coverage"] for r in rr]); sz = np.array([r[m]["size"] for r in rr])
    corr[m] = {"n_draws": len(rr), "r_prior_err_vs_cov": round(float(np.corrcoef(pe, cv)[0, 1]), 2),
               "r_size_vs_cov": round(float(np.corrcoef(sz, cv)[0, 1]), 2), "prior_err_mean": round(float(pe.mean()), 2)}
out["rosendahl_draw_level_correlations"] = corr
acc = {k.split("|", 1)[1]: round(100 * (v["stats"]["M3_bn_only"]["acc"] - v["stats"]["M1_standard"]["acc"]), 1) for k, v in S.items()}
out["bn_minus_standard_accuracy_pts"] = acc
os.makedirs(os.path.join(D, "audit"), exist_ok=True)
json.dump(out, open(os.path.join(D, "audit", "failure_analysis.json"), "w"), indent=1)
print(json.dumps({"M3": out["rosendahl_per_class_coverage_pct"]["M3_bn_only"], "corr": corr}, indent=0))
