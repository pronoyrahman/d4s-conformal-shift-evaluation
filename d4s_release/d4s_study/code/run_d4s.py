"""D4-S study runner (synthetic and natural shift).

Usage: python -I run_d4s.py <research_root> <protocol.json> <dataset> <model_index> <tag>
Writes results/<tag>_<dataset>_m<model_index>.jsonl (one line per draw x condition).
All label-free methods see the same unlabelled target inputs (U + test inputs, transductive).
Target labels are used only by the two oracle references and for scoring.
"""
import json
import os
import sys
import time
import hashlib

import numpy as np
import pandas as pd
import torch

ROOT, PROTO_PATH, DS, MI, TAG = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "source_code"))
from d4lib import bn_reestimate, em_prior, eta_adapt_predict, medmnistc_corrupt, predict, sets_ecp, summarize_sets  # noqa
from d4s_methods import (bn_reestimate_predict, d4s, map_em, null_shift_threshold, sets_from_thresholds, uniform_balancing_weights,  # noqa
                         weighted_thresholds)
from data_preprocessing.medmnist_data import evaluation_pool, load_verified  # noqa
from models.resnet import build_model  # noqa

# NumPy >= 2.x removed the binary mode of np.fromstring, which the official MedMNIST-C motion_blur uses.
# Compatibility shim with identical semantics for that call (bytes -> uint8 array); the vendored file is unchanged.
_np_fromstring = np.fromstring
np.fromstring = lambda s, dtype=float, *a, **k: np.frombuffer(s, dtype=dtype).copy() if isinstance(s, (bytes, bytearray)) else _np_fromstring(s, dtype, *a, **k)

P = json.load(open(PROTO_PATH))
ALPHA = P["alpha"]
SIZES = P["sizes"][DS]
STUDY = P["study"]
OUT = os.path.join(HERE, "..", "results")
CACHE = os.path.join(HERE, "..", "cache")
os.makedirs(OUT, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
torch.set_num_threads(2)

d = load_verified(DS)
ck_path = P["models"][DS][MI]
ck = torch.load(os.path.join(ROOT, ck_path), weights_only=False)
model = build_model(ck.get("arch", "resnet18"), ck["num_classes"])
model.load_state_dict(ck["model"])
model.eval()
K = ck["num_classes"]


def smoothed_prior(labels):
    c = np.bincount(labels, minlength=K).astype(float)
    return (c + 0.5) / (c.sum() + 0.5 * K)


# ------------------------------------------------------------------ data pools
if STUDY in ("dev", "confirm_synth"):
    imgs, y, pool_rec = evaluation_pool(d)
    group = np.arange(len(y))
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
        f = os.path.join(CACHE, f"{DS}_{c}_sev{P['severity_index'] + 1}.npy")
        if not os.path.exists(f):
            t0 = time.time()
            np.save(f, medmnistc_corrupt(imgs, DS, c, P["severity_index"], seed=1234))
            print(f"corrupted {DS} {c} in {time.time() - t0:.0f}s", flush=True)
        IM[c] = np.load(f)
else:  # natural site shift, DermaMNIST only
    assert DS == "dermamnist"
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
    pool_rec = {"source_pool_vidir_clean": int(len(S_y)), "target_pool_rosendahl": int(len(T_y)),
                "source_counts": np.bincount(S_y, minlength=K).tolist(), "target_counts": np.bincount(T_y, minlength=K).tolist()}
    print(pool_rec, flush=True)

rng = np.random.default_rng(P["seed"] + 1000 * MI + (0 if DS == "bloodmnist" else 7))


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
            assert c <= len(pool[k]), f"class {k}: need {c}, have {len(pool[k])}"
            pick = rng.choice(pool[k], size=c, replace=False)
            pool[k] = np.setdiff1d(pool[k], pick)
            idx.append(pick)
        out.append(rng.permutation(np.concatenate(idx)))
    return out


def group_split(groups, fracs):
    """Split item indices by lesion group into consecutive fractions (lesion-disjoint)."""
    ug = rng.permutation(np.unique(groups))
    order = np.concatenate([np.where(groups == g)[0] for g in ug])
    cuts = np.round(np.cumsum(fracs)[:-1] * len(order)).astype(int)
    return np.split(order, cuts)


def draw_natural(cond):
    if cond == "natural_rosendahl":
        cal = group_split(S_g, [SIZES["cal"] / len(S_g), 1 - SIZES["cal"] / len(S_g)])[0]
        u, o, t = group_split(T_g, P["target_fracs"])
        return (S_im[cal], S_y[cal]), (T_im[u], T_y[u]), (T_im[o], T_y[o]), (T_im[t], T_y[t])
    # no-shift control: lesion-disjoint ViDIR calibration and ViDIR held-out target
    a, b = group_split(S_g, [P["control_cal_frac"], 1 - P["control_cal_frac"]])
    u, o, t = [b[i] for i in group_split(S_g[b], P["target_fracs"])]
    return (S_im[a], S_y[a]), (S_im[u], S_y[u]), (S_im[o], S_y[o]), (S_im[t], S_y[t])


OUT_FILE = os.path.join(OUT, f"{TAG}_{DS}_m{MI}.jsonl")
DONE = set()
if os.path.exists(OUT_FILE):  # resume: draws are regenerated in the same order (RNG replay) and completed ones skipped
    DONE = {(json.loads(l)["cond"], json.loads(l)["draw"]) for l in open(OUT_FILE) if l.strip()}
    print("resuming; completed draws:", len(DONE), flush=True)
fout = open(OUT_FILE, "a")
t_start = time.time()
for cond in P["conditions"]:
    for r in range(P["draws_per_model"]):
        t0 = time.time()
        if STUDY == "natural":
            (cal_im, cal_y), (u_im, _), (o_im, o_y), (t_im, yt) = draw_natural(cond)
            prev_true = np.bincount(yt, minlength=K) / len(yt)
            if (cond, r) in DONE:
                continue
        else:
            corr = next((c for c in P["corruptions"] if c in cond), None)
            prev_t = tgt if cond.startswith("prevalence") else src_freq
            key = corr or "clean"
            ci, ui, oi, ti = draw_synth(prev_t)
            cal_im, cal_y = IM["clean"][ci], y[ci]
            u_im, o_im, o_y, t_im, yt = IM[key][ui], IM[key][oi], y[oi], IM[key][ti], y[ti]
            prev_true = prev_t
        if (cond, r) in DONE:
            continue
        n_u = len(u_im)
        tgt_imgs = np.concatenate([u_im, t_im])
        pi = smoothed_prior(cal_y)
        Pcal = predict(model, cal_im)
        Psrc_T = predict(model, tgt_imgs)
        Psrc_t = Psrc_T[n_u:]
        res = {"cond": cond, "draw": r, "model_index": MI, "n_cal": int(len(cal_y)), "n_u": int(n_u), "n_test": int(len(yt))}
        timing = {}

        def rec(name, sets, probs_for_acc, extra=None):
            s = summarize_sets(sets, yt, K)
            s["acc"] = float((probs_for_acc.argmax(1) == yt).mean())
            s["pc_hits"] = s["pc_hits"].tolist()
            s["pc_n"] = s["pc_n"].tolist()
            s["empty"] = float((sets.sum(1) == 0).mean())
            if extra:
                s.update(extra)
            res[name] = s

        thr_unw = weighted_thresholds(Pcal, cal_y, np.ones(K), ALPHA)
        rec("M1_standard", sets_from_thresholds(Psrc_t, thr_unw), Psrc_t)
        tt = time.time()
        q2 = em_prior(Psrc_T, pi)
        rec("M2_prevalence_only", sets_from_thresholds(Psrc_t, weighted_thresholds(Pcal, cal_y, q2 / pi, ALPHA)), Psrc_t,
            {"prior_L1_err": float(np.abs(q2 - prev_true).sum())})
        timing["M2"] = time.time() - tt
        tt = time.time()
        mA, P_A = bn_reestimate_predict(model, tgt_imgs)
        rec("M3_bn_only", sets_from_thresholds(P_A[n_u:], thr_unw), P_A[n_u:])
        timing["M3"] = time.time() - tt
        tt = time.time()
        _, P_CB = bn_reestimate_predict(model, tgt_imgs, weights=uniform_balancing_weights(P_A))
        P_CB = P_CB[n_u:]
        rec("M4_cb_bn", sets_from_thresholds(P_CB, thr_unw), P_CB)
        timing["M4"] = time.time() - tt
        s5a, u5a = sets_ecp(Pcal, cal_y, Psrc_t, Psrc_T, ALPHA)
        rec("M5a_ECP", s5a, Psrc_t, {"u": u5a})
        if P.get("run_eacp", True):
            tt = time.time()
            g = np.random.default_rng(P["seed"] * 7 + 1000 * MI + r + 7919 * P["conditions"].index(cond))
            pu_, pt_ = g.permutation(n_u), g.permutation(len(t_im))
            Pstream = eta_adapt_predict(model, np.concatenate([u_im[pu_], t_im[pt_]]), K, seed=P["seed"] + r)
            P5bt = np.empty_like(Pstream[n_u:])
            P5bt[pt_] = Pstream[n_u:]
            s5b, u5b = sets_ecp(Pcal, cal_y, P5bt, Pstream, ALPHA)
            rec("M5b_EACP", s5b, P5bt, {"u": u5b})
            timing["M5b"] = time.time() - tt
        # oracles (use labelled target oracle-calibration set)
        P_o_src = predict(model, o_im)
        rec("M6_oracle_source", sets_from_thresholds(Psrc_t, weighted_thresholds(P_o_src, o_y, np.ones(K), ALPHA)), Psrc_t)
        P_o_A = predict(mA, o_im)
        rec("M9_oracle_adapted", sets_from_thresholds(P_A[n_u:], weighted_thresholds(P_o_A, o_y, np.ones(K), ALPHA)), P_A[n_u:])
        # D4-S variants and ablations
        m_tot = len(tgt_imgs)
        nulls, pb_cache = {}, {}
        for v in P["d4s_variants"]:
            tt = time.time()
            kappa = v["kappa_frac"] * m_tot
            t_null = None
            if v.get("gate", False):
                if kappa not in nulls:
                    nulls[kappa] = null_shift_threshold(Pcal, pi, m_tot, kappa, np.random.default_rng(P["seed"] + r + 17 * MI),
                                                        B=P["null_bootstrap"], level=P["null_level"])
                t_null = nulls[kappa]
            out = d4s(model, tgt_imgs, n_u, Pcal, cal_y, pi, ALPHA, kappa, t_null=t_null, use_gate=v.get("gate", False),
                      use_union=v.get("union", False), rounds=v.get("rounds", 1), P_A=P_A, model_A=mA, cache=pb_cache)
            rec(v["name"], out["sets"], out["probs"], {"prior_L1_err": float(np.abs(out["q"] - prev_true).sum()),
                                                      "stat": out["stat"], "t_null": t_null, "shift_detected": out["shift_detected"]})
            timing[v["name"]] = time.time() - tt
        res["timing_s"] = {k: round(v, 2) for k, v in timing.items()}
        res["seconds"] = round(time.time() - t0, 1)
        fout.write(json.dumps(res) + "\n")
        fout.flush()
        print(DS, MI, cond, r, {m: (round(v["coverage"], 3), round(v["size"], 2)) for m, v in res.items()
                                if isinstance(v, dict) and "coverage" in v}, res["seconds"], "s", flush=True)
fout.close()
json.dump({"dataset": DS, "model": ck_path, "pool": pool_rec, "protocol": PROTO_PATH,
           "minutes": round((time.time() - t_start) / 60, 1)},
          open(os.path.join(OUT, f"{TAG}_{DS}_m{MI}_meta.json"), "w"), indent=1)
print("total minutes", round((time.time() - t_start) / 60, 1))
