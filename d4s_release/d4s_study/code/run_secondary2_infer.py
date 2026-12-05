"""Secondary inference, round 2 (post hoc, not registered), for the D4-S confirmatory draws.

Replays the registered draws exactly (as run_d4s.py / run_secondary_infer.py) and stores, per draw:
  Pcal_C : calibration posteriors with BN statistics re-estimated on the calibration batch itself
           ("per-domain normalisation": the calibration counterpart of BN re-estimation on the target batch)
  Fcal, FT : source-model penultimate features (512-d, training BN statistics) of the calibration and of the
           unlabelled+test target inputs, projected on the top 32 principal components of their union (float16),
           for domain-classifier weighted CP and exponential-tilt (ExTRA) weights.
Round-1 description follows.


Replays the registered draws exactly (same protocol, same RNG sequence as run_d4s.py) and stores, per draw,
the posteriors needed for analyses that the registered run did not keep:
  source model:      calibration, unlabelled+test target, oracle set
  BN-adapted model:  the same three sets (BN statistics re-estimated on the unlabelled+test target inputs,
                     exactly as M3_bn_only in run_d4s.py; the adapted network is then applied unchanged
                     to the source calibration images, which gives the consistent-score variant)
No training, no tuning; registered result files are not touched.
Usage: python -I run_secondary_infer.py <research_root> <protocol.json> <dataset> <model_index> <tag>
Writes d4s_study/results/secondary2/<tag>_<dataset>_m<model_index>.npz and a _check.json (replayed M1_standard
coverage vs the registered per-draw value).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT, PROTO_PATH, DS, MI, TAG = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "source_code"))
from d4lib import predict  # noqa
from d4s_methods import bn_reestimate_predict, sets_from_thresholds, weighted_thresholds  # noqa
from data_preprocessing.medmnist_data import evaluation_pool, load_verified  # noqa
from models.resnet import build_model  # noqa

P = json.load(open(PROTO_PATH))
ALPHA, SIZES, STUDY = P["alpha"], P["sizes"][DS], P["study"]
CACHE = os.path.join(HERE, "..", "cache")
OUT = os.path.join(HERE, "..", "results", "secondary2")
REG = os.path.join(HERE, "..", "results", f"{TAG}_{DS}_m{MI}.jsonl")
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))

d = load_verified(DS)
ck = torch.load(os.path.join(ROOT, P["models"][DS][MI]), weights_only=False)
model = build_model(ck.get("arch", "resnet18"), ck["num_classes"])
model.load_state_dict(ck["model"])
model.eval()
K = ck["num_classes"]
_feat = {}
model.fc.register_forward_pre_hook(lambda mod, inp: _feat.__setitem__("x", inp[0].detach()))


@torch.no_grad()
def predict_feat(imgs, bs=512):
    """Source-model posteriors and penultimate features (input of the final linear layer)."""
    from d4lib import to_tensor
    model.eval()
    x = to_tensor(imgs)
    P, F = [], []
    for i in range(0, len(x), bs):
        P.append(torch.softmax(model(x[i:i + bs]), 1))
        F.append(_feat["x"])
    return torch.cat(P).double().numpy(), torch.cat(F).float().numpy()

# ---------------------------------------------------------------- data pools (identical to run_d4s.py)
if STUDY in ("dev", "confirm_synth"):
    imgs, y, _ = evaluation_pool(d)
    src_freq = np.bincount(y, minlength=K) / len(y)
    pv = P["prevalence"][DS]
    tgt = src_freq.copy()
    if pv["type"] == "set_one":
        tgt = src_freq * (1 - pv["value"]) / (1 - src_freq[pv["class"]])
        tgt[pv["class"]] = pv["value"]
    else:
        tgt[pv["classes"]] *= pv["factor"]
        tgt /= tgt.sum()
    IM = {"clean": imgs}
    for c in P["corruptions"]:
        IM[c] = np.load(os.path.join(CACHE, f"{DS}_{c}_sev{P['severity_index'] + 1}.npy"))
    train_prior = np.bincount(d["train_labels"].reshape(-1), minlength=K) / len(d["train_labels"])
else:
    meta = pd.read_csv(os.path.join(ROOT, P["site_table"]))
    assert hashlib.md5(open(os.path.join(ROOT, P["site_table"]), "rb").read()).hexdigest() == P["site_table_md5"]
    arrs = {sp: (d[f"{sp}_images"], d[f"{sp}_labels"].reshape(-1)) for sp in ("train", "val", "test")}
    train_hash = {hashlib.md5(im.tobytes()).hexdigest() for im in d["train_images"]}
    vid_train_lesions = set(meta[(meta.site == "vidir_vienna") & (meta.split == "train")].lesion_id)
    rows_src, rows_tgt = [], []
    for _, r in meta.iterrows():
        im, lab = arrs[r.split][0][r["index"]], arrs[r.split][1][r["index"]]
        if r.site == "vidir_vienna" and r.split != "train" and r.lesion_id not in vid_train_lesions \
                and hashlib.md5(im.tobytes()).hexdigest() not in train_hash:
            rows_src.append((im, lab, r.lesion_id))
        if r.site == "rosendahl_queensland":
            rows_tgt.append((im, lab, r.lesion_id))
    S_im = np.stack([a for a, _, _ in rows_src]); S_y = np.array([b for _, b, _ in rows_src]); S_g = np.array([c for _, _, c in rows_src])
    T_im = np.stack([a for a, _, _ in rows_tgt]); T_y = np.array([b for _, b, _ in rows_tgt]); T_g = np.array([c for _, _, c in rows_tgt])
    tr = meta[(meta.site == "vidir_vienna") & (meta.split == "train")]
    train_prior = np.bincount(arrs["train"][1][tr["index"].values], minlength=K) / len(tr)

rng = np.random.default_rng(P["seed"] + 1000 * MI + (0 if DS == "bloodmnist" else 7))
KEEP = [c for c in os.environ.get("CONDS", "").split(",") if c]  # optional subset of conditions to evaluate


def counts_for(prev, n):
    c = np.floor(np.asarray(prev) * n).astype(int)
    c[np.argmax(prev)] += n - c.sum()
    return c


def draw_synth(prev_target):
    pool = {k: np.where(y == k)[0] for k in range(K)}
    out = []
    for prev, n in [(src_freq, SIZES["cal"]), (prev_target, SIZES["u"]), (prev_target, SIZES["oracle"]), (prev_target, SIZES["test"])]:
        idx = []
        for k, c in enumerate(counts_for(prev, n)):
            pick = rng.choice(pool[k], size=c, replace=False)
            pool[k] = np.setdiff1d(pool[k], pick)
            idx.append(pick)
        out.append(rng.permutation(np.concatenate(idx)))
    return out


def group_split(groups, fracs):
    ug = rng.permutation(np.unique(groups))
    order = np.concatenate([np.where(groups == g)[0] for g in ug])
    cuts = np.round(np.cumsum(fracs)[:-1] * len(order)).astype(int)
    return np.split(order, cuts)


def draw_natural(cond):
    if cond == "natural_rosendahl":
        cal = group_split(S_g, [SIZES["cal"] / len(S_g), 1 - SIZES["cal"] / len(S_g)])[0]
        u, o, t = group_split(T_g, P["target_fracs"])
        return (S_im[cal], S_y[cal]), (T_im[u], T_y[u]), (T_im[o], T_y[o]), (T_im[t], T_y[t])
    a, b = group_split(S_g, [P["control_cal_frac"], 1 - P["control_cal_frac"]])
    u, o, t = [b[i] for i in group_split(S_g[b], P["target_fracs"])]
    return (S_im[a], S_y[a]), (S_im[u], S_y[u]), (S_im[o], S_y[o]), (S_im[t], S_y[t])


reg = {(j["cond"], j["draw"]): j for j in map(json.loads, open(REG))}
store, checks = {"train_prior": train_prior, "K": np.array(K)}, []
t_start = time.time()
f16 = lambda a: a.astype(np.float32)
for ci_, cond in enumerate(P["conditions"]):
    for r in range(P["draws_per_model"]):
        if STUDY == "natural":
            (cal_im, cal_y), (u_im, _), (o_im, o_y), (t_im, yt) = draw_natural(cond)
            prev_true = np.bincount(yt, minlength=K) / len(yt)
        else:
            corr = next((c for c in P["corruptions"] if c in cond), None)
            prev_t = tgt if cond.startswith("prevalence") else src_freq
            ci, ui, oi, ti = draw_synth(prev_t)
            key = corr or "clean"
            cal_im, cal_y = IM["clean"][ci], y[ci]
            u_im, o_im, o_y, t_im, yt = IM[key][ui], IM[key][oi], y[oi], IM[key][ti], y[ti]
            prev_true = np.asarray(prev_t)
        if KEEP and cond not in KEEP:
            continue  # draw generated (RNG replay) but not evaluated
        t0 = time.time()
        n_u = len(u_im)
        tgt_imgs = np.concatenate([u_im, t_im])
        _, Pcal_C = bn_reestimate_predict(model, cal_im)
        Pcal, Fcal = predict_feat(cal_im)
        PT, FT = predict_feat(tgt_imgs)
        Z = np.concatenate([Fcal, FT]).astype(np.float64)
        mu, sd = Z.mean(0), Z.std(0) + 1e-6
        Zs = (Z - mu) / sd
        _, sv, Vt = np.linalg.svd(Zs, full_matrices=False)
        proj = Zs @ Vt[:32].T
        k = f"c{ci_}_r{r}_"
        store[k + "Pcal_C"] = Pcal_C.astype(np.float32)
        store[k + "Fcal"] = proj[:len(Fcal)].astype(np.float16)
        store[k + "FT"] = proj[len(Fcal):].astype(np.float16)
        store[k + "evr32"] = np.array((sv[:32] ** 2).sum() / (sv ** 2).sum())
        thr = weighted_thresholds(Pcal, cal_y, np.ones(K), ALPHA)
        c1 = sets_from_thresholds(PT[n_u:], thr)[np.arange(len(yt)), yt].mean()
        R = reg[(cond, r)]
        checks.append({"cond": cond, "draw": r, "M1_replay": float(c1), "M1_reg": R["M1_standard"]["coverage"]})
        print(DS, MI, cond, r, round(c1, 3), R["M1_standard"]["coverage"], f"{time.time() - t0:.1f}s", flush=True)
store["conditions"] = np.array(P["conditions"])
np.savez_compressed(os.path.join(OUT, f"{TAG}_{DS}_m{MI}.npz"), **store)
json.dump({"checks": checks, "minutes": round((time.time() - t_start) / 60, 1),
           "max_abs_diff_M1": max(abs(c["M1_replay"] - c["M1_reg"]) for c in checks)},
          open(os.path.join(OUT, f"{TAG}_{DS}_m{MI}_check.json"), "w"), indent=1)
print("done minutes", round((time.time() - t_start) / 60, 1))
