"""Secondary inference round 2 (post hoc, not registered) for the registered Camelyon17 draws: per draw, the
calibration posteriors with BN statistics re-estimated on the calibration batch itself (Pcal_C), and source-model
penultimate features of calibration and unlabelled+test inputs projected on 32 principal components (Fcal, FT).
Round-1 description follows.
Replays the draws of camelyon_d4s.py `evaluate` exactly (same RNG, same order) and stores per-draw posteriors of the
source model and the BN-adapted model on the calibration, unlabelled+test and oracle sets. No training; the
registered result files are only read (for a replay check of M1_standard and M3_bn_only coverage).
Usage: python -I camelyon_secondary_infer.py <out_dir> <seed> [<results_dir_for_check> ...]
Writes <out_dir>/secondary/camelyon_secondary_seed<seed>.npz and _check.json.
"""
import glob
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d4lib  # noqa
from camelyon_d4s import build_resnet18, ckpt_path, npz_path  # noqa
from d4lib import predict  # noqa
from d4s_methods import bn_reestimate_predict, sets_from_thresholds, weighted_thresholds  # noqa

DEV = "cuda" if torch.cuda.is_available() else "cpu"
if DEV == "cuda":  # same arithmetic as d4lib.predict / d4s_methods.bn_reestimate_predict, run on the GPU (float32)
    import copy
    import torch.nn as nn

    @torch.no_grad()
    def predict(model, imgs, bs=1000):  # noqa: F811
        model = model.to(DEV).eval()
        x = d4lib.to_tensor(imgs)
        return torch.cat([torch.softmax(model(x[i:i + bs].to(DEV)), 1).cpu() for i in range(0, len(x), bs)]).double().numpy()

    @torch.no_grad()
    def bn_reestimate_predict(model, imgs):  # noqa: F811
        m = copy.deepcopy(model).to(DEV).eval()
        x = d4lib.to_tensor(imgs).to(DEV)
        w = torch.full((len(x),), 1.0 / len(x), device=DEV)

        def pre_hook(mod, inp):
            a = inp[0]
            hw = a.shape[2] * a.shape[3]
            mean = (a * w.view(-1, 1, 1, 1)).sum(dim=(0, 2, 3)) / hw
            var = (((a - mean.view(1, -1, 1, 1)) ** 2) * w.view(-1, 1, 1, 1)).sum(dim=(0, 2, 3)) / hw
            mod.running_mean.copy_(mean)
            mod.running_var.copy_(var)

        hooks = [mod.register_forward_pre_hook(pre_hook) for mod in m.modules() if isinstance(mod, nn.BatchNorm2d)]
        probs = torch.softmax(m(x), 1).double().cpu().numpy()
        for h in hooks:
            h.remove()
        return m.eval(), probs

OUT, SEED = sys.argv[1], int(sys.argv[2])
a = SimpleNamespace(out=OUT, res=32, seed=SEED, draws=int(os.environ.get("DRAWS", "10")), n_cal=1000, n_u=1000, n_oracle=500, n_test=1000)
d = np.load(npz_path(a))
ck = torch.load(ckpt_path(a, SEED), weights_only=False)
model = build_resnet18(2); model.load_state_dict(ck["model"]); model.eval()
_feat = {}
model.fc.register_forward_pre_hook(lambda mod, inp: _feat.__setitem__("x", inp[0].detach()))


@torch.no_grad()
def predict_feat(imgs, bs=500):
    model.to(DEV).eval()
    x = d4lib.to_tensor(imgs)
    P, F = [], []
    for i in range(0, len(x), bs):
        P.append(torch.softmax(model(x[i:i + bs].to(DEV)), 1).cpu()); F.append(_feat["x"].cpu())
    return torch.cat(P).double().numpy(), torch.cat(F).float().numpy()
d4lib.MEAN, d4lib.STD = 0.5, 0.5
torch.set_num_threads(max(1, os.cpu_count() or 1))
K, alpha = 2, 0.10
split = d["split"]; X, Y, H = d["images"], d["labels"], d["hospital"]
src_idx = np.where(split == 1)[0]
train_prior = np.bincount(Y[split == 0], minlength=K) / (split == 0).sum()

reg = {}
for f in sum([glob.glob(os.path.join(p, f"camelyon_d4s_res32_seed{SEED}.jsonl")) for p in sys.argv[3:]], []):
    for line in open(f):
        if line.strip():
            r = json.loads(line)
            if "M1_standard" in r:
                reg[(r["target_hospital"], r["tumour_prev"], r["draw"])] = r

store, checks = {"train_prior": train_prior, "K": np.array(K)}, []
rng = np.random.default_rng(1000 + SEED)
t_start = time.time()
f32 = lambda z: z.astype(np.float32)
for target_h in (1, 2):
    tgt_idx = np.where(H == target_h)[0]
    for tumour in (None, 0.2, 0.8):
        for r in range(a.draws):
            ci = rng.choice(src_idx, size=a.n_cal, replace=False)
            n_t = a.n_u + a.n_oracle + a.n_test
            if tumour is None:
                ti_all = rng.choice(tgt_idx, size=n_t, replace=False)
            else:
                n1 = int(round(tumour * n_t))
                ti_all = np.concatenate([rng.choice(tgt_idx[Y[tgt_idx] == 1], n1, replace=False),
                                         rng.choice(tgt_idx[Y[tgt_idx] == 0], n_t - n1, replace=False)])
            ti_all = rng.permutation(ti_all)
            t0 = time.time()
            ui, oi, ti = ti_all[:a.n_u], ti_all[a.n_u:a.n_u + a.n_oracle], ti_all[a.n_u + a.n_oracle:]
            cal_y, yt = Y[ci], Y[ti]
            T = np.concatenate([X[ui], X[ti]]); n_u = len(ui)
            _, Pcal_C = bn_reestimate_predict(model, X[ci])
            Pcal, Fcal = predict_feat(X[ci]); PT, FT = predict_feat(T)
            Z = np.concatenate([Fcal, FT]).astype(np.float64)
            Zs = (Z - Z.mean(0)) / (Z.std(0) + 1e-6)
            _, sv, Vt = np.linalg.svd(Zs, full_matrices=False)
            proj = Zs @ Vt[:32].T
            k = f"h{target_h}_{'nat' if tumour is None else tumour}_r{r}_"
            store[k + "Pcal_C"] = f32(Pcal_C)
            store[k + "Fcal"] = proj[:len(Fcal)].astype(np.float16)
            store[k + "FT"] = proj[len(Fcal):].astype(np.float16)
            store[k + "evr32"] = np.array((sv[:32] ** 2).sum() / (sv ** 2).sum())
            thr = weighted_thresholds(Pcal, cal_y, np.ones(K), alpha)
            c1 = float(sets_from_thresholds(PT[n_u:], thr)[np.arange(len(yt)), yt].mean())
            R = reg.get((target_h, tumour, r))
            checks.append({"key": k, "M1_replay": c1, "M1_reg": R["M1_standard"]["coverage"] if R else None})
            print(SEED, k, round(c1, 4), checks[-1]["M1_reg"], f"{time.time() - t0:.1f}s", flush=True)
os.makedirs(os.path.join(OUT, "secondary2"), exist_ok=True)
np.savez_compressed(os.path.join(OUT, "secondary2", f"camelyon_secondary2_seed{SEED}.npz"), **store)
ok = [c for c in checks if c["M1_reg"] is not None]
json.dump({"checks": checks, "n_checked": len(ok), "device": DEV, "minutes": round((time.time() - t_start) / 60, 1),
           "max_abs_diff_M1": max(abs(c["M1_replay"] - c["M1_reg"]) for c in ok) if ok else None},
          open(os.path.join(OUT, "secondary2", f"camelyon_secondary2_seed{SEED}_check.json"), "w"), indent=1)
print("done", round((time.time() - t_start) / 60, 1), "min")
