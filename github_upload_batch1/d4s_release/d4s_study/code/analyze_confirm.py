"""Confirmatory analysis: seed-level statistics, strongest baseline, pre-registered gates, tables.
Usage: python -I analyze_confirm.py <d4s_study_dir>
Reads results/confirm_synth_*.jsonl and results/confirm_natural_*.jsonl (whatever exists)."""
import glob
import json
import os
import sys

import numpy as np

D = sys.argv[1]
T = json.load(open(os.path.join(D, "protocols", "confirm_protocol_template.json")))
BASE = T["baselines"]
REF = "M9_oracle_adapted"
rng = np.random.default_rng(0)


def load(tag):
    rows = []
    for f in sorted(glob.glob(os.path.join(D, "results", f"{tag}_*_m*.jsonl"))):
        ds = os.path.basename(f).split("_")[2]
        for line in open(f):
            r = json.loads(line)
            r["ds"] = ds
            rows.append(r)
    return rows


def cell_stats(rows, ds, cond, methods):
    rr = [r for r in rows if r["ds"] == ds and r["cond"] == cond]
    seeds = sorted({r["model_index"] for r in rr})
    out = {"seeds": seeds, "n_draws": len(rr)}
    for m in methods:
        if m not in rr[0]:
            continue
        per_seed_cov = [np.mean([r[m]["coverage"] for r in rr if r["model_index"] == s]) for s in seeds]
        per_seed_size = [np.mean([r[m]["size"] for r in rr if r["model_index"] == s]) for s in seeds]
        per_seed_acc = [np.mean([r[m]["acc"] for r in rr if r["model_index"] == s]) for s in seeds]
        draw_sd = np.mean([np.std([r[m]["coverage"] for r in rr if r["model_index"] == s], ddof=1) for s in seeds])
        hits = np.sum([r[m]["pc_hits"] for r in rr], 0)
        ns = np.sum([r[m]["pc_n"] for r in rr], 0)
        d = {"cov": float(np.mean(per_seed_cov)), "cov_seed_sd": float(np.std(per_seed_cov, ddof=1)) if len(seeds) > 1 else 0.0,
             "cov_per_seed": [float(x) for x in per_seed_cov], "size": float(np.mean(per_seed_size)),
             "size_per_seed": [float(x) for x in per_seed_size], "acc": float(np.mean(per_seed_acc)), "draw_sd": float(draw_sd),
             "pc_cov": [float(h / n) if n > 0 else None for h, n in zip(hits, ns)], "pc_n": [int(x) for x in ns]}
        valid_pc = [c for c, n in zip(d["pc_cov"], ns) if n >= 30]
        d["worst_class_cov_n30"] = float(min(valid_pc)) if valid_pc else None
        if "shift_detected" in rr[0][m]:
            d["gate_on_rate"] = float(np.mean([r[m]["shift_detected"] for r in rr]))
        if "prior_L1_err" in rr[0][m]:
            d["prior_L1_err"] = float(np.mean([r[m]["prior_L1_err"] for r in rr]))
        if "timing_s" in rr[0]:
            key = {"M2_prevalence_only": "M2", "M3_bn_only": "M3", "M4_cb_bn": "M4", "M5b_EACP": "M5b"}.get(m, m)
            ts = [r["timing_s"].get(key) for r in rr if r["timing_s"].get(key) is not None]
            d["time_s"] = float(np.mean(ts)) if ts else None
        out[m] = d
    return out, rr


def strongest(cs):
    ref = cs[REF]["size"]
    ok = [m for m in BASE if m in cs and cs[m]["size"] <= 1.5 * ref]
    pool = ok if ok else [m for m in BASE if m in cs]
    return max(pool, key=lambda m: cs[m]["cov"]), bool(ok)


def paired(rr, a, b):
    seeds = sorted({r["model_index"] for r in rr})
    per_seed = [np.mean([r[a]["coverage"] - r[b]["coverage"] for r in rr if r["model_index"] == s]) for s in seeds]
    # hierarchical bootstrap
    by = {s: np.array([r[a]["coverage"] - r[b]["coverage"] for r in rr if r["model_index"] == s]) for s in seeds}
    bs = []
    for _ in range(2000):
        ss = rng.choice(seeds, size=len(seeds), replace=True)
        bs.append(np.mean([rng.choice(by[s], size=len(by[s]), replace=True).mean() for s in ss]))
    return {"mean": float(np.mean(per_seed)), "per_seed": [float(x) for x in per_seed],
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


report = {}
lines = ["# D4-S confirmatory results", "",
         "Coverage % is the mean over training seeds, with the seed SD in brackets; size is the mean set size. α = 0.10, target 90%.",
         "S = strongest baseline (pre-registered rule). Δ = D4S − S, with per-seed values and a hierarchical-bootstrap 95% CI.", ""]
for tag, label in (("confirm_synth", "Synthetic"), ("confirm_natural", "Natural site shift")):
    rows = load(tag)
    if not rows:
        continue
    methods = [k for k, v in rows[0].items() if isinstance(v, dict) and "coverage" in v]
    for ds in sorted({r["ds"] for r in rows}):
        conds = []
        for r in rows:
            if r["ds"] == ds and r["cond"] not in conds:
                conds.append(r["cond"])
        lines += [f"## {label}: {ds}", ""]
        hdr = "| Method | " + " | ".join(conds) + " |"
        lines += [hdr, "|---|" + "---|" * len(conds)]
        CS = {}
        for c in conds:
            CS[c], _ = cell_stats(rows, ds, c, methods)
        for m in methods:
            lines.append(f"| {m} | " + " | ".join(
                f"{100 * CS[c][m]['cov']:.1f} ({100 * CS[c][m]['cov_seed_sd']:.1f}) / {CS[c][m]['size']:.2f}" for c in conds) + " |")
        lines.append("")
        lines += ["| Cell | S | S cov | D4S cov | Δ mean (pts) | Δ per seed | 95% CI | D4S size / M9 | any baseline ≥87% within size |", "|---|---|---|---|---|---|---|---|---|"]
        for c in conds:
            cs, rr = cell_stats(rows, ds, c, methods)
            S, qualified = strongest(cs)
            pd_ = paired(rr, "D4S", S)
            ref = cs[REF]["size"]
            any_ok = any(cs[m]["cov"] >= 0.87 and cs[m]["size"] <= 1.5 * ref for m in BASE if m in cs)
            report[(tag, ds, c)] = {"S": S, "S_cov": cs[S]["cov"], "D4S_cov": cs["D4S"]["cov"], "delta": pd_,
                                    "size_ratio": cs["D4S"]["size"] / ref, "any_baseline_ok": any_ok,
                                    "M3_cov": cs["M3_bn_only"]["cov"], "stats": cs}
            lines.append(f"| {c} | {S} | {100 * cs[S]['cov']:.1f} | {100 * cs['D4S']['cov']:.1f} | {100 * pd_['mean']:+.1f} | "
                         + ", ".join(f"{100 * x:+.1f}" for x in pd_["per_seed"]) + f" | [{100 * pd_['ci95'][0]:+.1f}, {100 * pd_['ci95'][1]:+.1f}] | "
                         f"{cs['D4S']['size'] / ref:.2f} | {any_ok} |")
        lines.append("")

# gates
G = {}
syn = {k: v for k, v in report.items() if k[0] == "confirm_synth"}
comb = {k: v for k, v in syn.items() if "+" in k[2]}
single = {k: v for k, v in syn.items() if "+" not in k[2]}
if comb:
    G["G1_baselines_fail"] = {"n_cells": sum(not v["any_baseline_ok"] for v in comb.values()), "of": len(comb)}
    G["G1_baselines_fail"]["pass"] = G["G1_baselines_fail"]["n_cells"] >= 3
    ok2 = [k for k, v in comb.items() if v["delta"]["mean"] >= 0.03 and min(v["delta"]["per_seed"]) > 0 and v["size_ratio"] <= 1.5]
    G["G2_D4S_improves_synthetic"] = {"cells": ["/".join(k[1:]) for k in ok2], "pass": len(ok2) >= 3}
    bad3 = [k for k, v in single.items() if v["D4S_cov"] < min(0.87, v["M3_cov"] - 0.01)]
    G["G3_guardrail"] = {"failing_cells": ["/".join(k[1:]) for k in bad3], "pass": len(bad3) == 0}
nat = {k: v for k, v in report.items() if k[0] == "confirm_natural"}
if nat:
    r = nat.get(("confirm_natural", "dermamnist", "natural_rosendahl"))
    if r:
        G["N1_natural_improves"] = {"delta_mean": r["delta"]["mean"], "per_seed": r["delta"]["per_seed"], "size_ratio": r["size_ratio"],
                                    "pass": r["delta"]["mean"] >= 0.03 and min(r["delta"]["per_seed"]) > 0 and r["size_ratio"] <= 1.5}
    c = nat.get(("confirm_natural", "dermamnist", "natural_vidir_heldout"))
    if c:
        G["N2_natural_control"] = {"D4S_cov": c["D4S_cov"], "M3_cov": c["M3_cov"], "pass": c["D4S_cov"] >= min(0.87, c["M3_cov"] - 0.01)}
need = ["G1_baselines_fail", "G2_D4S_improves_synthetic", "G3_guardrail", "N1_natural_improves", "N2_natural_control"]
if all(k in G for k in need):
    p = {k: G[k]["pass"] for k in need}
    if all(p.values()):
        dec = "GO"
    elif p["G1_baselines_fail"] and p["G3_guardrail"] and p["N2_natural_control"] and (p["G2_D4S_improves_synthetic"] != p["N1_natural_improves"]):
        dec = "CONDITIONAL GO"
    else:
        dec = "NO-GO (method claim) -> backup benchmark paper"
    G["decision"] = dec
lines += ["## Pre-registered gates", "", "```", json.dumps(G, indent=1), "```"]
open(os.path.join(D, "results", "confirm_tables.md"), "w").write("\n".join(lines))
json.dump({"gates": G, "cells": {"|".join(k): {kk: vv for kk, vv in v.items()} for k, v in report.items()}},
          open(os.path.join(D, "results", "confirm_summary.json"), "w"), indent=1, default=float)
print("\n".join(lines[-40:]))
