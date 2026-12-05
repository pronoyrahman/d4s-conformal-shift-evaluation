"""Sensitivity of the two weighted-CP variants (post hoc, not registered) to their hyperparameters.
Domain classifier: inverse L2 strength C. Exponential tilt: L2 penalty lam on theta. Same stored features and draws as
secondary2_analysis.py. Usage: python -I sens_secondary2.py <research_root> <out_dir>"""
import os, sys, warnings
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "secondary2_analysis.py")).read()
head = src[:src.index("rows, pc_rows, budget_rows")]
ns = {"__file__": os.path.join(HERE, "secondary2_analysis.py"), "__name__": "sa2"}
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
exec(compile(head, "secondary2_analysis_head", "exec"), ns)
import numpy as np, pandas as pd
sa = ns["sa"]; norm = ns["norm"]
CS_ = [0.001, 0.01, 0.1, 1.0, 10.0]
LAMS = [0.01, 0.1, 1.0, 10.0, 100.0]
rows = []
for meta, D, tp, Z2, kind in ns["iter_all"]():
    if Z2 is None:
        continue
    K = D["Pcal"].shape[1]
    ycal, yt, n_u = D["cal_y"], D["test_y"], int(D["n_u"])
    Pcal, PT = norm(D["Pcal"]), norm(D["PT"]); Pt = PT[n_u:]
    if kind == "camelyon":
        k2 = ns["r2_key"](meta, D, kind)
    else:
        conds = [str(c) for c in Z2["conditions"]]; k2 = f"c{conds.index(meta['setting'])}_r{meta['draw']}_"
    if k2 + "Fcal" not in Z2.files:
        continue
    Fcal, FT = Z2[k2 + "Fcal"].astype(np.float64), Z2[k2 + "FT"].astype(np.float64)
    s_cal = 1 - Pcal[np.arange(len(ycal)), ycal]
    def rec(name, sets):
        rows.append({**meta, "method": name, "cov": float(sets[np.arange(len(yt)), yt].mean()), "size": float(sets.sum(1).mean())})
    for C in CS_:
        wc, wT = ns["domain_classifier_weights"](Fcal, FT, C=C)
        rec(f"dc_C{C}", ns["weighted_sets_pointwise"](s_cal, wc, Pt, wT[n_u:]))
    sd = np.concatenate([Fcal[:, :16], FT[:, :16]]).std(0) + 1e-6
    Tc, TTt = Fcal[:, :16] / sd, FT[:, :16] / sd
    for lam in LAMS:
        try:
            wf = ns["extra_weights"](Tc, ycal, TTt, PT, K, lam=lam)
            rec(f"extra_lam{lam}", ns["weighted_sets_pointwise"](s_cal, wf(Tc, ycal), Pt, wf(TTt[n_u:])))
        except Exception as e:
            print("fail", lam, e)
L = pd.DataFrame(rows); L.to_csv(os.path.join(sys.argv[2], "v5_sensitivity_long.csv"), index=False)
g = L.groupby(["domain", "setting", "method", "seed"])[["cov", "size"]].mean().groupby(["domain", "setting", "method"]).mean().reset_index()
g.to_csv(os.path.join(sys.argv[2], "v5_sensitivity_summary.csv"), index=False)
print(len(L))
