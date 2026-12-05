"""Class-conditional coverage of BN-only with the non-empty rule (post hoc, not registered), from stored round-1 posteriors.
Pooled over draws and seeds. Usage: python -I perclass_extra.py <research_root> <out_csv>"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import secondary_analysis as sa
R, OUT = sys.argv[1], sys.argv[2]
SEC = os.path.join(R, "d4s_study/results/secondary")
rows = []
def one(meta, D, dom):
    K = D["Pcal"].shape[1]; ycal, yt, n_u = D["cal_y"], D["test_y"], int(D["n_u"])
    Pcal = D["Pcal"].astype(np.float64); Pcal /= Pcal.sum(1, keepdims=True)
    PTA = D["PT_A"].astype(np.float64); PTA /= PTA.sum(1, keepdims=True); PtA = PTA[n_u:]
    PT = D["PT"].astype(np.float64); PT /= PT.sum(1, keepdims=True); Pt = PT[n_u:]
    thr = sa.lac_thresholds(Pcal, ycal, np.ones(K))
    for name, sets in (("bn_ne", sa.nonempty(sa.lac_sets(PtA, thr), PtA)), ("std", sa.lac_sets(Pt, thr))):
        hit = sets[np.arange(len(yt)), yt]
        for k in range(K):
            if (yt == k).any():
                rows.append(dict(domain=dom, setting=meta["setting"], method=name, cls=k, hits=int(hit[yt == k].sum()), n=int((yt == k).sum())))
for meta, D, tp in sa.iter_camelyon(os.path.join(SEC, "camelyon")):
    if meta["setting"] in ("H1 natural", "H2 natural"):
        one(meta, D, "camelyon17")
for meta, D, tp in sa.iter_medmnist(SEC):
    if meta["domain"] == "synthetic bloodmnist" and meta["setting"].startswith("prevalence+"):
        one(meta, D, "synthetic bloodmnist")
df = pd.DataFrame(rows).groupby(["domain", "setting", "method", "cls"], as_index=False)[["hits", "n"]].sum()
df["cov"] = df.hits / df.n
df.to_csv(OUT, index=False)
print(df.assign(cov=(100 * df["cov"]).round(1)).to_string())
