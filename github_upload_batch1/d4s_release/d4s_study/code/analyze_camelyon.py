"""Camelyon17 analysis: applies the registered rules C1-C3 of protocols/camelyon17_protocol.json
(registered 2026-12-04T06:13:14Z, before any Camelyon17 data were seen) to the per-draw .jsonl files.

Usage: python -I analyze_camelyon.py <results_dir> <out_dir>
  results_dir holds camelyon_d4s_res32_seed{0,1,2}.jsonl and, optionally, part files
  camelyon_d4s_res32_seed{S}_part*.jsonl. A part file comes from a second runtime that ran the same seed
  through the code's own resume mechanism. Placeholder lines carry "placeholder": true and are dropped.
  Draws are keyed by (seed, target hospital, tumour prevalence, draw). The draw generator replays the
  registered order on resume, so a key computed twice must give identical numbers; this is checked.
Writes camelyon_analysis.json and camelyon_analysis.md to out_dir.
"""
import glob
import json
import os
import sys

import numpy as np

RES_DIR, OUT_DIR = sys.argv[1], sys.argv[2]
METHODS = ["M1_standard", "M2_prevalence_only", "M3_bn_only", "M4_cb_bn", "M5a_ECP", "M5b_EACP",
           "M6_oracle_source", "M9_oracle_adapted", "D4S"]
LABEL_FREE = ["M1_standard", "M2_prevalence_only", "M3_bn_only", "M4_cb_bn", "M5a_ECP", "M5b_EACP"]
NORM_ADAPT = ["M3_bn_only", "M4_cb_bn", "M5b_EACP", "D4S"]
REF = "M9_oracle_adapted"
SEEDS, HOSP, PREVS, DRAWS = (0, 1, 2), (1, 2), (None, 0.2, 0.8), 10

rows, dup_checked, dup_mismatch = {}, 0, []
for f in sorted(glob.glob(os.path.join(RES_DIR, "camelyon_d4s_res32_seed*.jsonl"))):
    for line in open(f):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("placeholder"):
            continue
        k = (r["seed"], r["target_hospital"], r["tumour_prev"], r["draw"])
        if k in rows:
            dup_checked += 1
            a, b = rows[k], r
            if any(abs(a[m]["coverage"] - b[m]["coverage"]) > 1e-12 or abs(a[m]["size"] - b[m]["size"]) > 1e-12 for m in METHODS):
                dup_mismatch.append(list(k))
            continue
        rows[k] = r

missing = [[s, h, p, d] for s in SEEDS for h in HOSP for p in PREVS for d in range(DRAWS) if (s, h, p, d) not in rows]


def cell(h, p):
    out = {}
    for m in METHODS:
        cov = [float(np.mean([rows[(s, h, p, d)][m]["coverage"] for d in range(DRAWS) if (s, h, p, d) in rows])) for s in SEEDS]
        size = [float(np.mean([rows[(s, h, p, d)][m]["size"] for d in range(DRAWS) if (s, h, p, d) in rows])) for s in SEEDS]
        acc = [float(np.mean([rows[(s, h, p, d)][m]["acc"] for d in range(DRAWS) if (s, h, p, d) in rows])) for s in SEEDS]
        hits = np.sum([rows[(s, h, p, d)][m]["pc_hits"] for s in SEEDS for d in range(DRAWS) if (s, h, p, d) in rows], 0)
        ns = np.sum([rows[(s, h, p, d)][m]["pc_n"] for s in SEEDS for d in range(DRAWS) if (s, h, p, d) in rows], 0)
        out[m] = {"cov": float(np.mean(cov)), "cov_per_seed": cov, "size": float(np.mean(size)), "size_per_seed": size,
                  "acc": float(np.mean(acc)), "pc_cov": [float(a / b) for a, b in zip(hits, ns)], "pc_n": [int(x) for x in ns]}
    prev = [float(np.mean([rows[(s, h, p, d)]["target_prev_test"] for d in range(DRAWS) if (s, h, p, d) in rows])) for s in SEEDS]
    out["target_prev_test"] = float(np.mean(prev))
    return out


def per_seed_delta(h, p, a, b):
    return [float(np.mean([rows[(s, h, p, d)][a]["coverage"] - rows[(s, h, p, d)][b]["coverage"]
                           for d in range(DRAWS) if (s, h, p, d) in rows])) for s in SEEDS]


C = {(h, p): cell(h, p) for h in HOSP for p in PREVS}
name = lambda p: "natural" if p is None else f"tumour {p}"

# C1: replication of the collapse (natural prevalence, at least one target hospital)
c1_h = {}
for h in HOSP:
    cs = C[(h, None)]
    c1_h[h] = {m: {"seed_mean_cov": cs[m]["cov"], "per_seed": cs[m]["cov_per_seed"],
                   "below": cs[m]["cov"] < 0.87 and max(cs[m]["cov_per_seed"]) < 0.87} for m in NORM_ADAPT}
    c1_h[h]["all_below"] = all(c1_h[h][m]["below"] for m in NORM_ADAPT)
C1 = {"by_hospital": {f"H{h}": v for h, v in c1_h.items()},
      "verdict": "REPLICATES" if any(c1_h[h]["all_below"] for h in HOSP) else "DOES NOT REPLICATE"}

# C2: baseline-failure cells
c2 = {}
for (h, p), cs in C.items():
    ref = cs[REF]["size"]
    ok = [m for m in LABEL_FREE if cs[m]["cov"] >= 0.87 and cs[m]["size"] <= 1.5 * ref]
    c2[f"H{h} {name(p)}"] = {"baseline_ok": ok, "failure": not ok}
C2 = {"cells": c2, "n_failure": sum(v["failure"] for v in c2.values()), "of": len(c2)}

# C3: D4S vs strongest label-free baseline (N1 rule), descriptive
c3 = {}
for (h, p), cs in C.items():
    ref = cs[REF]["size"]
    ok = [m for m in LABEL_FREE if cs[m]["size"] <= 1.5 * ref]
    pool = ok if ok else LABEL_FREE
    S = max(pool, key=lambda m: cs[m]["cov"])
    ps = per_seed_delta(h, p, "D4S", S)
    c3[f"H{h} {name(p)}"] = {"S": S, "S_qualified": bool(ok), "S_cov": cs[S]["cov"], "D4S_cov": cs["D4S"]["cov"],
                             "delta_per_seed": ps, "delta_mean": float(np.mean(ps)), "D4S_size_over_M9": cs["D4S"]["size"] / ref}

out = {"protocol": "camelyon17_natural_shift_v1 (registered 2026-12-04T06:13:14Z)",
       "n_draws": len(rows), "expected": len(SEEDS) * len(HOSP) * len(PREVS) * DRAWS, "missing": missing,
       "duplicate_keys_checked": dup_checked, "duplicate_mismatches": dup_mismatch,
       "cells": {f"H{h} {name(p)}": v for (h, p), v in C.items()}, "C1": C1, "C2": C2, "C3": c3}
os.makedirs(OUT_DIR, exist_ok=True)
json.dump(out, open(os.path.join(OUT_DIR, "camelyon_analysis.json"), "w"), indent=1)

L = ["# Camelyon17-WILDS natural hospital shift: registered analysis", "",
     f"Draws: {len(rows)} of {out['expected']}; missing {len(missing)}; duplicate keys checked {dup_checked}, mismatches {len(dup_mismatch)}.",
     "Coverage % (seed mean; per-seed range) / mean set size. alpha = 0.10, target 90%. Source hospitals 0, 3, 4; H1 = WILDS val, H2 = WILDS test.", ""]
L += ["| Cell | test tumour prev | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
for (h, p), cs in C.items():
    L.append(f"| H{h} {name(p)} | {cs['target_prev_test']:.2f} | " + " | ".join(
        f"{100 * cs[m]['cov']:.1f} [{100 * min(cs[m]['cov_per_seed']):.1f}, {100 * max(cs[m]['cov_per_seed']):.1f}] / {cs[m]['size']:.2f}"
        for m in METHODS) + " |")
L += ["", f"## C1 (collapse replicates?): **{C1['verdict']}**", ""]
for h in HOSP:
    L.append(f"- H{h} natural: " + "; ".join(f"{m} {100 * c1_h[h][m]['seed_mean_cov']:.1f}% (max seed {100 * max(c1_h[h][m]['per_seed']):.1f}%)"
                                            for m in NORM_ADAPT) + f" -> all below 87%: {c1_h[h]['all_below']}")
L += ["", f"## C2: baseline-failure cells = {C2['n_failure']} of {C2['of']}", ""]
L += [f"- {k}: {'FAIL' if v['failure'] else 'ok via ' + ', '.join(v['baseline_ok'])}" for k, v in c2.items()]
L += ["", "## C3 (descriptive): D4S - strongest label-free baseline S", "", "| Cell | S | S cov | D4S cov | delta mean (pts) | per seed | D4S size / M9 |", "|---|---|---|---|---|---|---|"]
L += [f"| {k} | {v['S']}{'' if v['S_qualified'] else ' (no baseline within 1.5x M9 size)'} | {100 * v['S_cov']:.1f} | {100 * v['D4S_cov']:.1f} | "
      f"{100 * v['delta_mean']:+.1f} | " + ", ".join(f"{100 * x:+.1f}" for x in v["delta_per_seed"]) + f" | {v['D4S_size_over_M9']:.2f} |" for k, v in c3.items()]
open(os.path.join(OUT_DIR, "camelyon_analysis.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
