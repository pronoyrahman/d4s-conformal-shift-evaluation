"""D4-S study: methods added on top of d4lib (unchanged copy of the pilot library).

New pieces:
  * map_em            - EM prior estimation with a Dirichlet (MAP) prior centred at the source prior
                        (shrinkage; cf. Sulc & Matas, ICCVW 2019). kappa = 0 gives Saerens et al. (2002) MLE-EM.
  * weighted_thresholds - per-candidate-label thresholds of label-shift weighted split CP
                        (Podkopaev & Ramdas 2021, Eq. 8-9), LAC score.
  * prior_matching_weights - per-sample weights that re-balance the target batch to the source prior
                        (used for class-balanced BN re-estimation in D4/D4-S).
  * uniform_balancing_weights - per-sample weights that re-balance to a uniform class mix using mean
                        predicted class frequencies (TRIBE/DELTA-style balanced BN statistics; BN component only).
  * null_shift_threshold - bootstrap null distribution of the prior-shift statistic, built from the
                        LABELLED source calibration set only (no target labels).
  * d4s               - the safeguarded pipeline (single round, MAP-EM, shift gate, union safeguard),
                        with switches for ablations.
No coverage guarantee is claimed for any adaptive method under joint shift.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from d4lib import bn_reestimate, predict, to_tensor


@torch.no_grad()
def bn_reestimate_predict(model, imgs, weights=None):
    """Same statistics as d4lib.bn_reestimate (identical hook), but also returns the softmax outputs of that
    single forward pass: in eval mode each BN layer normalises with the statistics just written by its
    pre-hook, so the outputs equal predict(adapted_model, imgs). Saves one forward pass."""
    m = copy.deepcopy(model).eval()
    x = to_tensor(imgs)
    w = torch.ones(len(x), dtype=torch.float32) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    hooks = []

    def pre_hook(mod, inp):
        a = inp[0]
        ww = w.view(-1, 1, 1, 1)
        hw = a.shape[2] * a.shape[3]
        mean = (a * ww).sum(dim=(0, 2, 3)) / hw
        var = (((a - mean.view(1, -1, 1, 1)) ** 2) * ww).sum(dim=(0, 2, 3)) / hw
        mod.running_mean.copy_(mean)
        mod.running_var.copy_(var)

    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            hooks.append(mod.register_forward_pre_hook(pre_hook))
    probs = torch.softmax(m(x), 1).double().numpy()
    for h in hooks:
        h.remove()
    return m.eval(), probs


def map_em(p, prior_src, kappa=0.0, iters=1000, tol=1e-10):
    """Maximise sum_i log sum_k p_ik q_k/pi_k + kappa * sum_k pi_k log q_k  (Dirichlet(1 + kappa*pi) prior).
    M-step: q_k = (sum_i post_ik + kappa*pi_k) / (m + kappa)."""
    m = len(p)
    q = prior_src.copy()
    for _ in range(iters):
        post = p * (q / prior_src)
        post /= post.sum(1, keepdims=True)
        qn = (post.sum(0) + kappa * prior_src) / (m + kappa)
        if np.abs(qn - q).max() < tol:
            return qn
        q = qn
    return q


def weighted_thresholds(cal_probs, cal_y, w_class, alpha):
    """Label-shift weighted split CP (LAC score). Candidate label k: calibration weights w(Y_i), test weight w(k).
    Returns a length-K vector of score thresholds (set = {k : 1 - p_k(x) <= thr[k]})."""
    s = 1 - cal_probs[np.arange(len(cal_y)), cal_y]
    o = np.argsort(s, kind="stable")
    s, cw = s[o], w_class[cal_y][o]
    K = len(w_class)
    thr = np.empty(K)
    for k in range(K):
        cdf = np.cumsum(cw) / (cw.sum() + w_class[k])
        i = np.searchsorted(cdf, 1 - alpha)
        thr[k] = np.inf if i >= len(s) else s[i]
    return thr


def sets_from_thresholds(test_probs, thr):
    return (1 - test_probs) <= np.asarray(thr)[None, :]


def prior_matching_weights(P, prior_src, q):
    # floor q at 1e-6: MLE-EM (kappa = 0) can drive a class prior to exactly 0 when a class is absent from the
    # target sample, which would give infinite weights (bug found in the natural-shift code check, 3 Dec 2026)
    w = (P * (prior_src / np.clip(q, 1e-6, None))[None, :]).sum(1)
    return w / w.mean()


def uniform_balancing_weights(P):
    pbar = P.mean(0)
    K = P.shape[1]
    w = (P * ((1.0 / K) / np.clip(pbar, 1e-6, None))[None, :]).sum(1)
    return w / w.mean()


def null_shift_threshold(cal_probs_src_model, prior_src, m, kappa, rng, B=200, level=0.95):
    """Bootstrap resamples of size m from the labelled source calibration probabilities (no shift by
    construction); statistic = L1(map_em(.), prior_src). Returns the `level` quantile."""
    n = len(cal_probs_src_model)
    stats = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, size=m)
        stats[b] = np.abs(map_em(cal_probs_src_model[idx], prior_src, kappa) - prior_src).sum()
    return float(np.quantile(stats, level))


def d4s(model, tgt_imgs, n_u, cal_probs, cal_y, prior_src, alpha, kappa, t_null=None, use_gate=True,
        use_union=True, rounds=1, P_A=None, model_A=None, cache=None):
    """Safeguarded prevalence-aware adaptation + weighted CP.

    tgt_imgs: unlabelled target inputs (U followed by test inputs); the last len-n_u rows are the test points.
    Steps: (A) BN re-estimation on target inputs -> P_A;  (B) for r in 1..rounds: q = MAP-EM(P_current),
    per-sample prior-matching weights, weighted BN re-estimation from the SOURCE model;  final q_B = MAP-EM(P_B);
    (C) gate: if L1(q_B, prior_src) <= t_null, prevalence correction is disabled (fallback = plain BN
    adaptation, unweighted source threshold);  (D) union safeguard: per-label threshold
    max(weighted threshold, unweighted source threshold).
    Returns dict with test sets, test probabilities, q_B, gate flag."""
    thr_unw = weighted_thresholds(cal_probs, cal_y, np.ones(len(prior_src)), alpha)
    if P_A is None:
        model_A, P_A = bn_reestimate_predict(model, tgt_imgs)
    key = (round(float(kappa), 6), rounds)
    if cache is not None and key in cache:
        P_B = cache[key]
    else:
        P_cur = P_A
        for _ in range(rounds):
            q = map_em(P_cur, prior_src, kappa)
            w = prior_matching_weights(P_cur, prior_src, q)
            _, P_cur = bn_reestimate_predict(model, tgt_imgs, weights=w)
        P_B = P_cur
        if cache is not None:
            cache[key] = P_B
    q_B = map_em(P_B, prior_src, kappa)
    stat = float(np.abs(q_B - prior_src).sum())
    shift_detected = True if (not use_gate or t_null is None) else stat > t_null
    if shift_detected:
        P_fin = P_B[n_u:]
        thr = weighted_thresholds(cal_probs, cal_y, q_B / prior_src, alpha)
        if use_union:
            thr = np.maximum(thr, thr_unw)
    else:
        P_fin = P_A[n_u:]
        thr = thr_unw
    return {"sets": sets_from_thresholds(P_fin, thr), "probs": P_fin, "q": q_B, "stat": stat,
            "shift_detected": bool(shift_detected), "P_B_all": P_B}
