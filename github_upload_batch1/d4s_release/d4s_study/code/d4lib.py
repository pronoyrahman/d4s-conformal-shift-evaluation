"""Library for pilot_d4: corruptions, test-time adaptation (BN re-estimation, weighted BN, ETA),
label-shift estimation, and conformal set construction (standard, label-shift weighted, ECP)."""
import copy
import math
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "third_party"))
from medmnistc_corruptions.registry import CORRUPTIONS_DS  # noqa: E402  (official MedMNIST-C code)

MEAN, STD = 0.5, 0.5


def to_tensor(imgs_uint8):
    x = imgs_uint8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


# ---------------------------------------------------------------- corruptions
def medmnistc_corrupt(imgs, dataset, corruption, severity_index, seed):
    """Apply the official MedMNIST-C corruption at 224x224 (upsampled from 28), then back to 28."""
    corr = CORRUPTIONS_DS[dataset][corruption]
    np.random.seed(seed)
    import random
    random.seed(seed)
    out = np.empty_like(imgs)
    for i, im in enumerate(imgs):
        big = Image.fromarray(im).resize((224, 224), Image.BICUBIC)
        c = np.asarray(corr.apply(big, severity=severity_index)).astype(np.uint8)
        if c.ndim == 2:
            c = np.stack([c] * 3, -1)
        out[i] = cv2.resize(c[..., :3], (28, 28), interpolation=cv2.INTER_AREA)
    return out


# ---------------------------------------------------------------- inference
@torch.no_grad()
def predict(model, imgs, bs=512):
    model.eval()
    x = to_tensor(imgs)
    return torch.cat([torch.softmax(model(x[i:i + bs]), 1) for i in range(0, len(x), bs)]).double().numpy()


@torch.no_grad()
def bn_reestimate(model, imgs, weights=None):
    """Replace every BatchNorm2d's statistics by (optionally sample-weighted) statistics of the target
    inputs, computed layer by layer in one forward pass over all target images."""
    m = copy.deepcopy(model).eval()
    x = to_tensor(imgs)
    w = torch.ones(len(x), dtype=torch.float32) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    w = w / w.sum()
    hooks = []

    def pre_hook(mod, inp):
        a = inp[0]  # (N, C, H, W)
        ww = w.view(-1, 1, 1, 1)
        hw = a.shape[2] * a.shape[3]
        mean = (a * ww).sum(dim=(0, 2, 3)) / hw
        var = (((a - mean.view(1, -1, 1, 1)) ** 2) * ww).sum(dim=(0, 2, 3)) / hw
        mod.running_mean.copy_(mean)
        mod.running_var.copy_(var)

    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            hooks.append(mod.register_forward_pre_hook(pre_hook))
    m(x)
    for h in hooks:
        h.remove()
    return m.eval()


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)


def eta_adapt_predict(model, imgs_stream, K, lr=0.00025, bs=64, d_margin=0.05, seed=0):
    """ETA (Niu et al., 2022) following the official EATA code: BN affine params, BN batch statistics,
    reliability + redundancy filtering, entropy re-weighting, one SGD step per batch. Returns the
    softmax outputs of the forward pass taken before each update (as in the official code)."""
    torch.manual_seed(seed)
    m = copy.deepcopy(model)
    m.train()
    m.requires_grad_(False)
    params = []
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm2d):
            mod.requires_grad_(True)
            mod.track_running_stats = False
            mod.running_mean = None
            mod.running_var = None
            params += [mod.weight, mod.bias]
    opt = torch.optim.SGD(params, lr, momentum=0.9)
    e_margin = 0.4 * math.log(K)
    cur = None
    outs = []
    x_all = to_tensor(imgs_stream)
    for i in range(0, len(x_all), bs):
        x = x_all[i:i + bs]
        logits = m(x)
        probs = logits.softmax(1)
        outs.append(probs.detach().double().numpy())
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(1)
        ids1 = torch.where(ent < e_margin)[0]
        ent1 = ent[ids1]
        if cur is not None and len(ids1) > 0:
            cos = F.cosine_similarity(cur.unsqueeze(0), probs[ids1].detach(), dim=1)
            ids2 = torch.where(torch.abs(cos) < d_margin)[0]
            sel_ent = ent1[ids2]
            new = probs[ids1][ids2].detach()
        else:
            sel_ent = ent1
            new = probs[ids1].detach()
        if len(new) > 0:
            cur = new.mean(0) if cur is None else 0.9 * cur + 0.1 * new.mean(0)
        if len(sel_ent) > 0:
            coeff = 1 / torch.exp(sel_ent.detach() - e_margin)
            loss = (sel_ent * coeff).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return np.concatenate(outs)


# ---------------------------------------------------------------- label shift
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


# ---------------------------------------------------------------- conformal
def split_threshold_lac(cal_probs, cal_y, alpha):
    s = np.sort(1 - cal_probs[np.arange(len(cal_y)), cal_y])
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else s[k - 1]


def sets_standard(test_probs, thr):
    return (1 - test_probs) <= thr


def sets_label_shift_weighted(cal_probs, cal_y, test_probs, w_class, alpha):
    """Podkopaev & Ramdas (2021): candidate label k uses calibration weights w(Y_i) and test weight w(k)."""
    s = 1 - cal_probs[np.arange(len(cal_y)), cal_y]
    o = np.argsort(s)
    s, cw = s[o], w_class[cal_y][o]
    K = test_probs.shape[1]
    thr = np.empty(K)
    for k in range(K):
        cdf = np.cumsum(cw) / (cw.sum() + w_class[k])
        i = np.searchsorted(cdf, 1 - alpha)
        thr[k] = np.inf if i >= len(s) else s[i]
    return (1 - test_probs) <= thr[None, :]


def sets_ecp(cal_probs, cal_y, test_probs, target_probs_for_u, alpha):
    """Kasa et al. ECP1: positive score p(y|x); tau = floor(alpha(n+1))-th smallest calibration score;
    u = (1-alpha)-quantile of prediction entropy over target inputs; set {y : p*max(1,u) >= tau}."""
    sc = np.sort(cal_probs[np.arange(len(cal_y)), cal_y])
    n = len(sc)
    j = int(np.floor(alpha * (n + 1)))
    tau = -np.inf if j < 1 else sc[j - 1]
    u = np.quantile(entropy(target_probs_for_u), 1 - alpha)
    return test_probs * max(1.0, u) >= tau, float(u)


def summarize_sets(sets, y, K):
    cov = sets[np.arange(len(y)), y]
    per_class_hits = np.array([cov[y == k].sum() for k in range(K)])
    per_class_n = np.array([(y == k).sum() for k in range(K)])
    return {"coverage": float(cov.mean()), "size": float(sets.sum(1).mean()),
            "pc_hits": per_class_hits, "pc_n": per_class_n}
