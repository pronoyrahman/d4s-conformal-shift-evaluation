"""Camelyon17-WILDS natural hospital-shift study (v2, resumable). Meant for Google Colab or any machine that can reach
Hugging Face (the `wilds` 2.0.1 package downloads camelyon17_v1.0 from a pinned huggingface.co URL). NOT run by the
project: no Camelyon17 result exists until the researcher runs it.

Steps (all write into --out, e.g. a Google Drive folder, and skip work that is already finished):
  prepare  : download Camelyon17-WILDS v1.0 via `wilds`, subsample patches per (hospital, split), resize to RES,
             save camelyon_RES.npz (+ MD5) in --out.
  train    : ResNet-18 (CIFAR stem) on WILDS 'train' patches (hospitals 0, 3, 4); GPU if available.
  evaluate : all conformal methods of the D4-S study, appended draw by draw to a .jsonl file (resumable).
             Source calibration = WILDS 'id_val'; targets = hospital 1 (WILDS 'val') and hospital 2 (WILDS 'test');
             conditions = natural prevalence and simulated tumour prevalence 0.2 / 0.8 (class-stratified resampling).
             Evaluation uses the registered CPU functions of d4lib.py / d4s_methods.py unchanged.
  summary  : per-condition table (seed means) from the .jsonl files.
v1 (never run) is archived as archive/camelyon_d4s_v1_never_run.py; method calls are unchanged in v2.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
METHODS = ["M1_standard", "M2_prevalence_only", "M3_bn_only", "M4_cb_bn", "M5a_ECP", "M5b_EACP",
           "M6_oracle_source", "M9_oracle_adapted", "D4S"]


def log(a, msg):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    with open(os.path.join(a.out, "logs", f"{a.step}.log"), "a") as f:
        f.write(line + "\n")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_resnet18(ncls):
    import torchvision
    m = torchvision.models.resnet18(num_classes=ncls)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m


def npz_path(a):
    return os.path.join(a.out, f"camelyon_{a.res}.npz")


def prepare(a):
    p = npz_path(a)
    if os.path.exists(p):
        log(a, f"prepare: {p} exists (MD5 {md5(p)}); skipping")
        return
    from wilds import get_dataset
    from PIL import Image
    ds = get_dataset(dataset="camelyon17", download=True, root_dir=a.root)
    md = ds.metadata_array.numpy()  # columns: hospital, slide, y
    hosp = md[:, 0]; y = ds.y_array.numpy(); split = ds.split_array
    log(a, f"prepare: dataset loaded, {len(y)} patches, split_dict {ds.split_dict}")
    rng = np.random.default_rng(0)
    keep = []
    for h in range(5):
        for s in np.unique(split[hosp == h]):
            idx = np.where((hosp == h) & (split == s))[0]
            keep.append(rng.choice(idx, size=min(len(idx), a.per_hospital), replace=False))
    keep = np.sort(np.concatenate(keep))
    X = np.empty((len(keep), a.res, a.res, 3), np.uint8)
    t0 = time.time()
    for j, i in enumerate(keep):
        X[j] = np.asarray(ds.get_input(i).convert("RGB").resize((a.res, a.res), Image.BILINEAR))
        if j % 10000 == 0:
            log(a, f"prepare: {j}/{len(keep)} {time.time() - t0:.0f}s")
    tmp = p + ".tmp.npz"
    np.savez_compressed(tmp, images=X, labels=y[keep], hospital=hosp[keep], split=split[keep], index=keep)
    os.replace(tmp, p)
    log(a, f"prepare: saved {X.shape} to {p} MD5 {md5(p)}")


def to_t(x):
    x = x.astype(np.float32) / 255.0
    return torch.from_numpy(((x - 0.5) / 0.5).transpose(0, 3, 1, 2).copy())


def ckpt_path(a, seed):
    return os.path.join(a.out, "checkpoints", f"camelyon_r18_res{a.res}_seed{seed}.pt")


def train(a):
    p = ckpt_path(a, a.seed)
    if os.path.exists(p):
        log(a, f"train seed {a.seed}: {p} exists (MD5 {md5(p)}); skipping")
        return
    d = np.load(npz_path(a))
    tr = d["split"] == 0  # WILDS 'train'
    x, y = to_t(d["images"][tr]), torch.from_numpy(d["labels"][tr].astype(np.int64))
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(a, f"train seed {a.seed}: {len(y)} patches, device {dev}, epochs {a.epochs}")
    m = build_resnet18(2).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
    steps = int(np.ceil(len(y) / 128)); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * steps)
    g = torch.Generator().manual_seed(a.seed)
    for ep in range(a.epochs):
        m.train(); perm = torch.randperm(len(y), generator=g); t0 = time.time(); tot = cor = 0
        for i in range(steps):
            idx = perm[i * 128:(i + 1) * 128]; xb = x[idx].clone()
            fh = torch.rand(len(idx), generator=g) < 0.5; fv = torch.rand(len(idx), generator=g) < 0.5
            xb[fh] = xb[fh].flip(3); xb[fv] = xb[fv].flip(2)
            xb, yb = xb.to(dev), y[idx].to(dev)
            opt.zero_grad(); out = m(xb); loss = nn.functional.cross_entropy(out, yb); loss.backward(); opt.step(); sched.step()
            tot += len(idx); cor += (out.argmax(1) == yb).sum().item()
        log(a, f"train seed {a.seed}: epoch {ep + 1} train acc {cor / tot:.4f} {time.time() - t0:.0f}s")
    tmp = p + ".tmp"
    torch.save({"model": m.cpu().state_dict(), "seed": a.seed, "res": a.res, "epochs": a.epochs}, tmp)
    os.replace(tmp, p)
    log(a, f"train seed {a.seed}: saved {p} MD5 {md5(p)}")


def res_path(a):
    return os.path.join(a.out, "results", f"camelyon_d4s_res{a.res}_seed{a.seed}.jsonl")


def evaluate(a):
    from d4lib import eta_adapt_predict, predict, sets_ecp, summarize_sets, em_prior
    from d4s_methods import bn_reestimate_predict, d4s, null_shift_threshold, sets_from_thresholds, \
        uniform_balancing_weights, weighted_thresholds
    import d4lib
    d = np.load(npz_path(a))
    ck = torch.load(ckpt_path(a, a.seed), weights_only=False)
    model = build_resnet18(2); model.load_state_dict(ck["model"]); model.eval()
    d4lib.MEAN, d4lib.STD = 0.5, 0.5
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    cfg = json.load(open(a.d4s_config))  # configuration chosen in the D4-S development stage
    K, alpha = 2, 0.10
    split = d["split"]; X, Y, H = d["images"], d["labels"], d["hospital"]
    src_idx = np.where(split == 1)[0]  # WILDS 2.0.1 split codes: train=0, id_val=1, test=2, val=3
    done = set()
    rp = res_path(a)
    if os.path.exists(rp):
        for line in open(rp):
            if line.strip():
                r = json.loads(line); done.add((r["target_hospital"], r["tumour_prev"], r["draw"]))
    log(a, f"evaluate seed {a.seed}: {len(done)} draws already in {rp}; threads {torch.get_num_threads()}")
    rng = np.random.default_rng(1000 + a.seed)  # draws are generated in a fixed order and replayed on resume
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
                if (target_h, tumour, r) in done:
                    continue
                t0 = time.time()
                ui, oi, ti = ti_all[:a.n_u], ti_all[a.n_u:a.n_u + a.n_oracle], ti_all[a.n_u + a.n_oracle:]
                cal_y, yt = Y[ci], Y[ti]
                c = np.bincount(cal_y, minlength=K) + 0.5; pi = c / c.sum()
                T = np.concatenate([X[ui], X[ti]]); n_u = len(ui)
                Pcal = predict(model, X[ci]); PT = predict(model, T); Pt = PT[n_u:]
                res = {"seed": a.seed, "target_hospital": target_h, "tumour_prev": tumour, "draw": r,
                       "n_cal": len(ci), "n_u": n_u, "n_test": len(ti), "target_prev_test": float(yt.mean())}

                def rec(name, sets, probs):
                    s = summarize_sets(sets, yt, K); s["acc"] = float((probs.argmax(1) == yt).mean())
                    s["pc_hits"] = s["pc_hits"].tolist(); s["pc_n"] = s["pc_n"].tolist(); res[name] = s
                thr = weighted_thresholds(Pcal, cal_y, np.ones(K), alpha)
                rec("M1_standard", sets_from_thresholds(Pt, thr), Pt)
                q2 = em_prior(PT, pi)
                rec("M2_prevalence_only", sets_from_thresholds(Pt, weighted_thresholds(Pcal, cal_y, q2 / pi, alpha)), Pt)
                mA, PA = bn_reestimate_predict(model, T)
                rec("M3_bn_only", sets_from_thresholds(PA[n_u:], thr), PA[n_u:])
                _, PCB = bn_reestimate_predict(model, T, weights=uniform_balancing_weights(PA))
                rec("M4_cb_bn", sets_from_thresholds(PCB[n_u:], thr), PCB[n_u:])
                s, _ = sets_ecp(Pcal, cal_y, Pt, PT, alpha); rec("M5a_ECP", s, Pt)
                g = np.random.default_rng(r); pu, pt = g.permutation(n_u), g.permutation(len(ti))
                Ps = eta_adapt_predict(model, np.concatenate([X[ui][pu], X[ti][pt]]), K, seed=r)
                P5 = np.empty_like(Ps[n_u:]); P5[pt] = Ps[n_u:]
                s, _ = sets_ecp(Pcal, cal_y, P5, Ps, alpha); rec("M5b_EACP", s, P5)
                rec("M6_oracle_source", sets_from_thresholds(Pt, weighted_thresholds(predict(model, X[oi]), Y[oi], np.ones(K), alpha)), Pt)
                rec("M9_oracle_adapted", sets_from_thresholds(PA[n_u:], weighted_thresholds(predict(mA, X[oi]), Y[oi], np.ones(K), alpha)), PA[n_u:])
                kappa = cfg["kappa_frac"] * len(T)
                t_null = null_shift_threshold(Pcal, pi, len(T), kappa, np.random.default_rng(r), B=200, level=0.95) if cfg["gate"] else None
                o = d4s(model, T, n_u, Pcal, cal_y, pi, alpha, kappa, t_null=t_null, use_gate=cfg["gate"],
                        use_union=cfg["union"], rounds=cfg["rounds"], P_A=PA, model_A=mA)
                rec("D4S", o["sets"], o["probs"]); res["D4S"]["shift_detected"] = o["shift_detected"]
                res["seconds"] = round(time.time() - t0, 1)
                with open(rp, "a") as f:
                    f.write(json.dumps(res) + "\n")
                log(a, f"seed {a.seed} h{target_h} prev {tumour} draw {r} {res['seconds']}s " +
                    str({k: (round(v['coverage'], 3), round(v['size'], 2)) for k, v in res.items() if isinstance(v, dict)}))
    log(a, f"evaluate seed {a.seed}: complete -> {rp} MD5 {md5(rp)}")


def summary(a):
    import glob
    rows = []
    for f in sorted(glob.glob(os.path.join(a.out, "results", f"camelyon_d4s_res{a.res}_seed*.jsonl"))):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    if not rows:
        print("no results yet"); return
    out = ["| target | tumour prev | seeds | draws | " + " | ".join(METHODS) + " |",
           "|---|---|---|---|" + "---|" * len(METHODS)]
    for h in (1, 2):
        for tp in (None, 0.2, 0.8):
            rr = [r for r in rows if r["target_hospital"] == h and r["tumour_prev"] == tp]
            if not rr:
                continue
            seeds = sorted({r["seed"] for r in rr})
            cells = []
            for m in METHODS:  # mean over seeds of per-seed means
                cv = [np.mean([r[m]["coverage"] for r in rr if r["seed"] == s]) for s in seeds]
                sz = [np.mean([r[m]["size"] for r in rr if r["seed"] == s]) for s in seeds]
                cells.append(f"{100 * np.mean(cv):.1f} / {np.mean(sz):.2f}")
            out.append(f"| H{h} | {'natural' if tp is None else tp} | {len(seeds)} | {len(rr)} | " + " | ".join(cells) + " |")
    txt = "Coverage % / mean set size (mean over training seeds; alpha = 0.10)\n\n" + "\n".join(out)
    open(os.path.join(a.out, "results", "camelyon_summary.md"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "evaluate", "summary"])
    ap.add_argument("--out", default="/content/camelyon_out")
    ap.add_argument("--root", default="/content/data"); ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--per_hospital", type=int, default=12000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--n_cal", type=int, default=1000); ap.add_argument("--n_u", type=int, default=1000)
    ap.add_argument("--n_oracle", type=int, default=500); ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--d4s_config", default=os.path.join(HERE, "d4s_chosen_config.json"))
    a = ap.parse_args()
    for sub in ("logs", "checkpoints", "results"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    {"prepare": prepare, "train": train, "evaluate": evaluate, "summary": summary}[a.step](a)
