"""Apply the pre-registered D4-S development selection rule (protocols/dev_protocol.json).
Usage: python -I analyze_dev.py <d4s_study_dir>"""
import glob
import json
import os
import sys

import numpy as np

D = sys.argv[1]
P = json.load(open(os.path.join(D, "protocols", "dev_protocol.json")))
rows = []
for f in sorted(glob.glob(os.path.join(D, "results", "dev_*_m0.jsonl"))):
    ds = os.path.basename(f).split("_")[1]
    for line in open(f):
        r = json.loads(line)
        r["ds"] = ds
        rows.append(r)
combos = sorted({(r["ds"], r["cond"]) for r in rows})
methods = [k for k, v in rows[0].items() if isinstance(v, dict) and "coverage" in v]


def agg(ds, cond, m):
    rr = [r[m] for r in rows if r["ds"] == ds and r["cond"] == cond]
    cov = np.array([x["coverage"] for x in rr]); size = np.array([x["size"] for x in rr])
    out = {"cov": cov.mean(), "cov_sd": cov.std(ddof=1), "size": size.mean(), "n": len(rr)}
    if "shift_detected" in rr[0]:
        out["gate_on"] = float(np.mean([x["shift_detected"] for x in rr]))
    if "prior_L1_err" in rr[0]:
        out["l1"] = float(np.mean([x["prior_L1_err"] for x in rr]))
    return out


T = {(ds, c, m): agg(ds, c, m) for ds, c in combos for m in methods}
lines = ["# D4-S development results (seed-0 models, 10 draws per condition; dev-only conditions)", "",
         "Mean coverage % (SD) / mean set size. M9 = adapted-model oracle (uses target labels).", ""]
for ds in sorted({c[0] for c in combos}):
    lines += [f"## {ds}", "", "| Method | " + " | ".join(c for d_, c in combos if d_ == ds) + " |",
              "|---|" + "---|" * len([1 for d_, c in combos if d_ == ds])]
    for m in methods:
        cells = []
        for d_, c in combos:
            if d_ != ds:
                continue
            a = T[(ds, c, m)]
            s = f"{100 * a['cov']:.1f} ({100 * a['cov_sd']:.1f}) / {a['size']:.2f}"
            if "gate_on" in a and m.endswith(("gate", "gate_union")):
                s += f" g{a['gate_on']:.1f}"
            cells.append(s)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    lines.append("")

# selection rule
cands = [v["name"] for v in P["d4s_variants"] if v["name"].startswith("V_")]
summary = {}
for v in cands:
    covs = [T[(ds, c, v)]["cov"] for ds, c in combos]
    ratios = [T[(ds, c, v)]["size"] / T[(ds, c, "M9_oracle_adapted")]["size"] for ds, c in combos]
    summary[v] = {"min_cov": float(min(covs)), "mean_cov": float(np.mean(covs)), "max_size_ratio": float(max(ratios)),
                  "mean_size_ratio": float(np.mean(ratios)), "feasible": bool(max(ratios) <= 1.5)}
feas = [v for v in cands if summary[v]["feasible"]]
pool = feas if feas else cands
best_min = max(summary[v]["min_cov"] for v in pool)
tied = [v for v in pool if summary[v]["min_cov"] >= best_min - 0.005]
chosen = min(tied, key=lambda v: summary[v]["mean_size_ratio"])
lines += ["## Pre-registered selection", "", "| Variant | min cov | mean cov | max size/M9 | mean size/M9 | feasible |", "|---|---|---|---|---|---|"]
for v in cands:
    s = summary[v]
    lines.append(f"| {v} | {100 * s['min_cov']:.1f} | {100 * s['mean_cov']:.1f} | {s['max_size_ratio']:.2f} | {s['mean_size_ratio']:.2f} | {s['feasible']} |")
lines += ["", f"**Chosen:** {chosen} (feasible set non-empty: {bool(feas)}; tied within 0.5 pt: {tied})", ""]
open(os.path.join(D, "results", "dev_tables.md"), "w").write("\n".join(lines))
json.dump({"summary": summary, "chosen": chosen, "feasible_nonempty": bool(feas), "tied": tied},
          open(os.path.join(D, "results", "dev_selection.json"), "w"), indent=1)
print("\n".join(lines))
