"""Secondary analyses, round 2 (post hoc, not registered), for manuscript v5.

From the round-1 stored posteriors (results/secondary) and the registered per-draw files:
  (a) gate G1 re-evaluated with the secondary label-free variants (best coverage within 1.5x the BN-oracle size);
  (b) class-conditional coverage (dermatology site shift);
  (c) two-level bootstrap intervals (training seeds, then draws within seed) for key coverages;
  (d) label budget: split CP recalibrated on n labelled target cases (n = 25, 50, 100, 200), BN-adapted posteriors;
  (e) empty-set rate and accuracy per setting.
From the round-2 stored outputs (results/secondary2), when present:
  (f) per-domain BN calibration scores ("consistent, per-domain"): calibration scored with BN statistics re-estimated
      on the calibration batch, test scored with BN statistics re-estimated on the target batch;
  (g) domain-classifier weighted CP (Tibshirani et al. 2019): w(x) from an L2-regularised logistic regression on
      32 principal components of source-model penultimate features (calibration vs unlabelled+test target inputs);
  (h) exponential-tilt (ExTRA, Maity et al. 2023) weighted CP: w(x, y) = exp(theta_y^T T(x) + alpha_y) fitted by the
      KL objective of their Lemma 3.1 with T = first 16 principal components and eta = source posteriors; label-
      dependent weights enter split CP as in Podkopaev & Ramdas (test weight w(x, y) for candidate label y).
      T is standardised; L2 penalty 1.0 on theta (results are sensitive to this choice under near-disjoint support).
Usage: python -I secondary2_analysis.py <research_root> <out_dir>
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import secondary_analysis as sa  # noqa: E402

ALPHA = 0.10
ROOT, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEC = os.path.join(ROOT, "d4s_study", "results", "secondary")
SEC2 = os.path.join(ROOT, "d4s_study", "results", "secondary2")


def rng_for(*key):
    return np.random.default_rng(int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:8], 16))


def norm(P):
    P = P.astype(np.float64)
    return P / P.sum(1, keepdims=True)


# ------------------------------------------------------------------ weighted split CP with per-test-point weights
def weighted_sets_pointwise(s_cal, w_cal, P_test, w_test):
    """LAC sets with calibration weights w_cal (n,) and test weights w_test (m,) or (m, K) (label-dependent)."""
    o = np.argsort(s_cal, kind="stable")
    s, cw = s_cal[o], w_cal[o]
    cum = np.cumsum(cw)
    W = cum[-1]
    m, K = P_test.shape
    wt = np.broadcast_to(w_test.reshape(m, -1), (m, K)) if w_test.ndim == 1 else w_test
    target = (1 - ALPHA) * (W + wt)  # need cum >= target
    idx = np.searchsorted(cum, target, side="left")
    thr = np.where(idx >= len(s), np.inf, s[np.minimum(idx, len(s) - 1)])
    return (1 - P_test) <= thr


def domain_classifier_weights(Fcal, FT, C=1.0):
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate([Fcal, FT]).astype(np.float64)
    y = np.r_[np.zeros(len(Fcal)), np.ones(len(FT))]
    clf = LogisticRegression(C=C, max_iter=2000).fit(X, y)
    p = np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    w = p / (1 - p) * len(Fcal) / len(FT)
    return w[:len(Fcal)], w[len(Fcal):]


def extra_weights(Tcal, ycal, TT, eta_T, K, lam=1e-3):
    """ExTRA (Maity et al. 2023, Lemma 3.1): maximise
         mean_T log sum_k eta_k(x) exp(theta_k.T(x) + a_k) - log mean_S exp(theta_y.T(x) + a_y)  - lam*||theta||^2
    over theta (K x p) and a (K). Returns the source-normalised weight function w(T, y)."""
    p = Tcal.shape[1]

    def unpack(z):
        return z[:K * p].reshape(K, p), z[K * p:]

    def f(z):
        th, a = unpack(z)
        LT = TT @ th.T + a                       # (m, K)
        mx = LT.max(1, keepdims=True)
        num = eta_T * np.exp(LT - mx)
        sT = num.sum(1)
        term1 = np.mean(np.log(sT) + mx[:, 0])
        LS = np.einsum("ij,ij->i", Tcal, th[ycal]) + a[ycal]
        mS = LS.max()
        eS = np.exp(LS - mS)
        term2 = np.log(eS.mean()) + mS
        obj = term1 - term2 - lam * (th ** 2).sum()
        # gradients
        r = num / sT[:, None]                    # (m, K) responsibilities
        g_th = (r.T @ TT) / len(TT)
        g_a = r.mean(0)
        q = eS / eS.sum()                        # source softmax weights
        g_th2 = np.zeros_like(th)
        np.add.at(g_th2, ycal, q[:, None] * Tcal)
        g_a2 = np.bincount(ycal, weights=q, minlength=K)
        g = np.r_[(g_th - g_th2 - 2 * lam * th).ravel(), g_a - g_a2]
        return -obj, -g

    z0 = np.zeros(K * p + K)
    res = minimize(f, z0, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    th, a = unpack(res.x)
    LS = np.einsum("ij,ij->i", Tcal, th[ycal]) + a[ycal]
    c = np.log(np.mean(np.exp(LS - LS.max()))) + LS.max()   # normalise: mean source weight = 1
    return lambda T, y=None: np.exp(T @ th.T + a - c) if y is None else np.exp(np.einsum("ij,ij->i", T, th[y]) + a[y] - c)


# ------------------------------------------------------------------ iterate round-1 + round-2 draws together
def iter_all():
    r2 = {}
    for f in glob.glob(os.path.join(SEC2, "confirm_*_m[0-9].npz")) + glob.glob(os.path.join(SEC2, "camelyon_secondary2_seed[0-9].npz")):
        r2[os.path.basename(f)] = np.load(f)
    for meta, D, tp in sa.iter_medmnist(SEC):
        tag = f"confirm_{'natural' if meta['domain'].startswith('natural') else 'synth'}_{meta['domain'].split()[1]}_m{meta['seed']}.npz"
        Z2 = r2.get(tag)
        yield meta, D, tp, Z2, None
    for meta, D, tp in sa.iter_camelyon(os.path.join(SEC, "camelyon")):
        Z2 = r2.get(f"camelyon_secondary2_seed{meta['seed']}.npz")
        yield meta, D, tp, Z2, "camelyon"


def r2_key(meta, D, kind):
    if kind == "camelyon":
        h, rest = meta["setting"].split(" ", 1)
        prev = "nat" if rest == "natural" else rest.replace("tumour ", "")
        return f"h{h[1:]}_{prev}_r{meta['draw']}_"
    return None


rows, pc_rows, budget_rows = [], [], []
cond_index = {}
for meta, D, tp, Z2, kind in iter_all():
    K = D["Pcal"].shape[1]
    ycal, yt, yo, n_u = D["cal_y"], D["test_y"], D["o_y"], int(D["n_u"])
    Pcal, PT, Po, PcalA, PTA, PoA = [norm(D[k]) for k in ("Pcal", "PT", "Po", "Pcal_A", "PT_A", "Po_A")]
    Pt, PtA = PT[n_u:], PTA[n_u:]
    one = np.ones(K)
    base = dict(meta)

    def add(name, sets):
        cov = sets[np.arange(len(yt)), yt]
        rows.append({**base, "method": name, "cov": float(cov.mean()), "size": float(sets.sum(1).mean()),
                     "empty": float((~sets.any(1)).mean())})
        if meta["domain"] == "natural dermamnist" and meta["setting"] == "natural_rosendahl":
            for k in range(K):
                if (yt == k).any():
                    pc_rows.append({**base, "method": name, "cls": k, "hits": int(cov[yt == k].sum()), "n": int((yt == k).sum())})

    thr = sa.lac_thresholds(Pcal, ycal, one)
    s_std = sa.lac_sets(Pt, thr); add("std", s_std); add("std_ne", sa.nonempty(s_std, Pt))
    pi = sa.smoothed_prior(ycal, K)
    q = sa.em_prior(PT, pi); s_prev = sa.lac_sets(Pt, sa.lac_thresholds(Pcal, ycal, q / pi)); add("prev_cal", s_prev)
    w = sa.bbse_weights(Pcal, ycal, PT, K); add("bbse", sa.lac_sets(Pt, sa.lac_thresholds(Pcal, ycal, np.maximum(w, 1e-6))))
    s_bn = sa.lac_sets(PtA, thr); add("bn_transfer", s_bn); add("bn_transfer_ne", sa.nonempty(s_bn, PtA))
    add("bn_cons", sa.lac_sets(PtA, sa.lac_thresholds(PcalA, ycal, one)))
    add("oracle_src", sa.lac_sets(Pt, sa.lac_thresholds(Po, yo, one)))
    add("oracle_bn", sa.lac_sets(PtA, sa.lac_thresholds(PoA, yo, one)))
    rows.append({**base, "method": "_acc_src", "cov": float((Pt.argmax(1) == yt).mean())})
    rows.append({**base, "method": "_acc_bn", "cov": float((PtA.argmax(1) == yt).mean())})
    # label budget on BN-adapted posteriors (and source posteriors), B random labelled subsets per draw
    g = rng_for("budget", meta["domain"], meta["setting"], meta["seed"], meta["draw"])
    for nlab in (25, 50, 100, 200):
        if nlab > len(yo):
            continue
        for b in range(20):
            sel = g.choice(len(yo), nlab, replace=False)
            for post, Pcal_o, Ptest in (("bn", PoA, PtA), ("src", Po, Pt)):
                sets = sa.lac_sets(Ptest, sa.lac_thresholds(Pcal_o[sel], yo[sel], one))
                budget_rows.append({**base, "post": post, "n_lab": nlab, "rep": b,
                                    "cov": float(sets[np.arange(len(yt)), yt].mean()), "size": float(sets.sum(1).mean())})
    # ---------------- round-2 methods
    if Z2 is not None:
        if kind == "camelyon":
            k2 = r2_key(meta, D, kind)
        else:
            conds = [str(c) for c in Z2["conditions"]]
            k2 = f"c{conds.index(meta['setting'])}_r{meta['draw']}_"
        if k2 + "Pcal_C" in Z2.files:
            PcalC = norm(Z2[k2 + "Pcal_C"])
            sC = sa.lac_sets(PtA, sa.lac_thresholds(PcalC, ycal, one))
            add("bn_perdomain", sC); add("bn_perdomain_ne", sa.nonempty(sC, PtA))
            Fcal, FT = Z2[k2 + "Fcal"].astype(np.float64), Z2[k2 + "FT"].astype(np.float64)
            s_cal = 1 - Pcal[np.arange(len(ycal)), ycal]
            wc, wT = domain_classifier_weights(Fcal, FT)
            add("dc_weighted", weighted_sets_pointwise(s_cal, wc, Pt, wT[n_u:]))
            rows.append({**base, "method": "_dc_ess", "cov": float(wc.sum() ** 2 / (wc ** 2).sum() / len(wc))})
            try:
                sd = np.concatenate([Fcal[:, :16], FT[:, :16]]).std(0) + 1e-6   # standardised T(x), 16 PCs
                Tc, TTt = Fcal[:, :16] / sd, FT[:, :16] / sd
                wf = extra_weights(Tc, ycal, TTt, PT, K, lam=1.0)
                add("extra_weighted", weighted_sets_pointwise(s_cal, wf(Tc, ycal), Pt, wf(TTt[n_u:])))
            except Exception as e:  # noqa: BLE001
                print("ExTRA failed", meta, e)

L = pd.DataFrame(rows)
L.to_csv(os.path.join(OUT, "v5_methods_long.csv"), index=False)
PC = pd.DataFrame(pc_rows)
PC.to_csv(os.path.join(OUT, "v5_perclass_derm.csv"), index=False)
B = pd.DataFrame(budget_rows)
B.to_csv(os.path.join(OUT, "v5_label_budget_long.csv"), index=False)
print(L.groupby("domain").size().to_dict(), "budget rows", len(B), "methods", sorted(L.method.unique()))
