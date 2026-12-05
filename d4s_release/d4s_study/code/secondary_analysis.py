"""Secondary (post hoc, not registered) analyses from the stored per-draw posteriors written by
run_secondary_infer.py (MedMNIST) and camelyon_secondary_infer.py (Camelyon17).

Methods (alpha = 0.10, LAC score 1 - p_y unless stated):
  source posteriors
    std          standard split CP (registered M1, replayed)
    prev_cal     label-shift weighted CP, EM started from the calibration prior (registered M2, replayed)
    prev_train   as prev_cal, but EM started from the training prior (the prior implicit in the posteriors);
                 weights q / pi_cal (pi_cal = smoothed calibration prior, the sampling prior of the scores)
    bbse         as prev_cal, weights from black-box shift estimation (Lipton et al. 2018): w = C^-1 mu,
                 C = joint confusion of hard predictions on the calibration set, mu = predicted-label
                 frequencies on the unlabelled+test target inputs; w clipped at 0
    aps          randomised APS (Romano et al. 2020) calibrated and applied with the source model
  BN-adapted posteriors (BN statistics re-estimated on the unlabelled+test target inputs)
    bn_transfer  source-calibrated threshold applied to adapted posteriors (registered M3, replayed)
    bn_cons      consistent score: the adapted network scores the source calibration images, and its
                 threshold is applied to adapted target posteriors
    bn_cons_bbse bn_cons with BBSE label-shift weights from the adapted network
    aps_bn_cons  randomised APS, consistent score with the adapted network
  references (labelled target recalibration)
    oracle_src, oracle_bn
Each LAC method is also scored with the 'non-empty' rule (an empty set is replaced by the top label): suffix _ne.
Usage: python -I secondary_analysis.py <research_root> <out_dir>
"""
import glob
import hashlib
import os
import sys

import numpy as np
import pandas as pd

ALPHA = 0.10


def lac_thresholds(P, y, w_class):
    """Label-shift weighted split CP thresholds (Podkopaev & Ramdas 2021), identical to d4s_methods.weighted_thresholds."""
    s = 1 - P[np.arange(len(y)), y]
    o = np.argsort(s, kind="stable")
    s, cw = s[o], w_class[y][o]
    K = len(w_class)
    thr = np.empty(K)
    for k in range(K):
        cdf = np.cumsum(cw) / (cw.sum() + w_class[k])
        i = np.searchsorted(cdf, 1 - ALPHA)
        thr[k] = np.inf if i >= len(s) else s[i]
    return thr


def lac_sets(P, thr):
    return (1 - P) <= np.asarray(thr)[None, :]


def em_prior(p, prior_src, iters=500, tol=1e-8):
    q = prior_src.copy()
    for _ in range(iters):
        post = p * (q / prior_src)
        post /= post.sum(1, keepdims=True)
        qn = post.mean(0)
        if np.abs(qn - q).max() < tol:
            return qn
        q = qn
    return q


def bbse_weights(Pcal, ycal, PT, K):
    yh = Pcal.argmax(1)
    C = np.zeros((K, K))
    np.add.at(C, (yh, ycal), 1.0)
    C /= len(ycal)
    mu = np.bincount(PT.argmax(1), minlength=K) / len(PT)
    w = np.linalg.lstsq(C, mu, rcond=None)[0]
    return np.clip(w, 0, None)


def aps_scores(P, U):
    """Randomised APS score of every label: mass of strictly more probable labels + U * p_label."""
    o = np.argsort(-P, axis=1, kind="stable")
    Ps = np.take_along_axis(P, o, 1)
    cum_excl = np.cumsum(Ps, 1) - Ps
    S = np.empty_like(P)
    np.put_along_axis(S, o, cum_excl, 1)
    return S + U[:, None] * P


def aps_sets(Pcal, ycal, Ptest, rng):
    sc = aps_scores(Pcal, rng.random(len(ycal)))[np.arange(len(ycal)), ycal]
    n = len(sc)
    k = int(np.ceil((n + 1) * (1 - ALPHA)))
    tau = np.inf if k > n else np.sort(sc)[k - 1]
    return aps_scores(Ptest, rng.random(len(Ptest))) <= tau


def nonempty(sets, P):
    s = sets.copy()
    e = ~s.any(1)
    s[np.where(e)[0], P[e].argmax(1)] = True
    return s


def smoothed_prior(y, K):
    c = np.bincount(y, minlength=K).astype(float)
    return (c + 0.5) / (c.sum() + 0.5 * K)


def score(sets, y):
    return dict(cov=float(sets[np.arange(len(y)), y].mean()), size=float(sets.sum(1).mean()),
                empty=float((~sets.any(1)).mean()))


def draw_metrics(D, train_prior, seed_rng):
    K = D["Pcal"].shape[1]
    ycal, yt, yo, n_u = D["cal_y"], D["test_y"], D["o_y"], int(D["n_u"])
    Pcal, PT, Po = [D[k].astype(np.float64) for k in ("Pcal", "PT", "Po")]
    PcalA, PTA, PoA = [D[k].astype(np.float64) for k in ("Pcal_A", "PT_A", "Po_A")]
    for A in (Pcal, PT, Po, PcalA, PTA, PoA):
        A /= A.sum(1, keepdims=True)
    Pt, PtA = PT[n_u:], PTA[n_u:]
    pi = smoothed_prior(ycal, K)
    one = np.ones(K)
    out = {}

    def add(name, sets, P, lac=True):
        out[name] = score(sets, yt)
        if lac:
            out[name + "_ne"] = score(nonempty(sets, P), yt)

    thr = lac_thresholds(Pcal, ycal, one)
    add("std", lac_sets(Pt, thr), Pt)
    q = em_prior(PT, pi)
    add("prev_cal", lac_sets(Pt, lac_thresholds(Pcal, ycal, q / pi)), Pt)
    qt = em_prior(PT, train_prior)
    add("prev_train", lac_sets(Pt, lac_thresholds(Pcal, ycal, qt / pi)), Pt)
    w = bbse_weights(Pcal, ycal, PT, K)
    add("bbse", lac_sets(Pt, lac_thresholds(Pcal, ycal, np.maximum(w, 1e-6))), Pt)
    add("aps", aps_sets(Pcal, ycal, Pt, seed_rng), Pt, lac=False)
    add("bn_transfer", lac_sets(PtA, thr), PtA)
    thrA = lac_thresholds(PcalA, ycal, one)
    add("bn_cons", lac_sets(PtA, thrA), PtA)
    wA = bbse_weights(PcalA, ycal, PTA, K)
    add("bn_cons_bbse", lac_sets(PtA, lac_thresholds(PcalA, ycal, np.maximum(wA, 1e-6))), PtA)
    add("aps_bn_cons", aps_sets(PcalA, ycal, PtA, seed_rng), PtA, lac=False)
    add("oracle_src", lac_sets(Pt, lac_thresholds(Po, yo, one)), Pt)
    add("oracle_bn", lac_sets(PtA, lac_thresholds(PoA, yo, one)), PtA)
    out["_acc_src"] = float((Pt.argmax(1) == yt).mean())
    out["_acc_bn"] = float((PtA.argmax(1) == yt).mean())
    out["_acc_bn_cal"] = float((PcalA.argmax(1) == ycal).mean())
    out["_acc_src_cal"] = float((Pcal.argmax(1) == ycal).mean())
    out["_prior_err_cal"] = float(np.abs(q - np.bincount(yt, minlength=K) / len(yt)).sum())
    out["_prior_err_train"] = float(np.abs(qt - np.bincount(yt, minlength=K) / len(yt)).sum())
    out["_prior_err_bbse"] = float(np.abs(w * pi / max((w * pi).sum(), 1e-12) - np.bincount(yt, minlength=K) / len(yt)).sum())
    return out


def iter_medmnist(sec_dir):
    for f in sorted(glob.glob(os.path.join(sec_dir, "confirm_*_m[0-9].npz"))):
        tag = os.path.basename(f)[:-4]
        study = "natural" if "natural" in tag else "synthetic"
        ds, seed = tag.split("_")[2], int(tag[-1])
        Z = np.load(f)
        conds = [str(c) for c in Z["conditions"]]
        keys = sorted({k.split("_Pcal")[0] for k in Z.files if k.endswith("_Pcal")})
        for k in keys:
            ci, r = int(k.split("_")[0][1:]), int(k.split("_")[1][1:])
            D = {n: Z[f"{k}_{n}"] for n in ("cal_y", "test_y", "o_y", "n_u", "Pcal", "PT", "Po", "Pcal_A", "PT_A", "Po_A")}
            yield dict(domain=f"{study} {ds}", setting=conds[ci], seed=seed, draw=r), D, Z["train_prior"]


def iter_camelyon(sec_dir):
    for f in sorted(glob.glob(os.path.join(sec_dir, "camelyon_secondary_seed[0-9].npz"))):
        seed = int(f[-5])
        Z = np.load(f)
        keys = sorted({k.split("_Pcal")[0] for k in Z.files if k.endswith("_Pcal")})
        for k in keys:
            h, prev, r = k.split("_")
            D = {n: Z[f"{k}_{n}"] for n in ("cal_y", "test_y", "o_y", "n_u", "Pcal", "PT", "Po", "Pcal_A", "PT_A", "Po_A")}
            yield dict(domain="camelyon17", setting=f"H{h[1:]} {'natural' if prev == 'nat' else 'tumour ' + prev}",
                       seed=seed, draw=int(r[1:])), D, Z["train_prior"]


def main(root, out):
    os.makedirs(out, exist_ok=True)
    rows = []
    sec = os.path.join(root, "d4s_study", "results", "secondary")
    for it in (iter_medmnist(sec), iter_camelyon(os.path.join(sec, "camelyon"))):
        for meta, D, tp in it:
            key = f"{meta['domain']}|{meta['setting']}|{meta['seed']}|{meta['draw']}".encode()
            rng = np.random.default_rng(int(hashlib.md5(key).hexdigest()[:8], 16))  # fixed APS randomisation per draw
            m = draw_metrics(D, np.asarray(tp, float), rng)
            for name, v in m.items():
                if name.startswith("_"):
                    rows.append({**meta, "method": name, "cov": v, "size": np.nan, "empty": np.nan})
                else:
                    rows.append({**meta, "method": name, **v})
    L = pd.DataFrame(rows)
    L.to_csv(os.path.join(out, "secondary_methods_long.csv"), index=False)
    S = (L.groupby(["domain", "setting", "method", "seed"])[["cov", "size", "empty"]].mean()
         .groupby(["domain", "setting", "method"]).agg(["mean", "min", "max"]))
    S.columns = ["_".join(c) for c in S.columns]
    S.reset_index().to_csv(os.path.join(out, "secondary_methods_summary.csv"), index=False)
    print(len(L), "rows;", L.groupby("domain").draw.count().to_dict())
    return L, S


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
