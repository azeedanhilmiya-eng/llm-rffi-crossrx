"""Unlabelled test-time adaptation (TTA) pilot for plain FAN on the authors' ManyRx protocol (2026-11-11).
Base models: the 12 NE_none FAN checkpoints (3 seeds x 4 folds), not retrained. Adaptation unit = one test receiver on
one day (CR: days 1-2, CRD: days 3-4), unlabelled and transductive: adapt on the unit's packets, score the same packets.
Two test compositions per unit:
  bal   the protocol as is (first 100 packets per tx, i.e. balanced classes)
  imb   class-imbalanced: tx t keeps a random share f_t ~ U(0.1, 1) of its packets (fixed per unit, same for all
        models and methods) -- exposes methods that silently rely on balanced classes
Methods (all labels unused):
  none      the plain model
  tent      TENT on the LayerNorm affine parameters only: Adam, mean softmax entropy, batch 256, model.eval()
            (no dropout); lr in --tent_lrs, scored after each epoch count in --tent_epochs
  t3a       T3A, offline variant: classifier = per-class centroid of L2-normalised features (input of cls_head) of the
            M lowest-entropy packets predicted as that class plus the normalised head weight; M in --t3a_ms
  sinkhorn  REFERENCE ONLY, uses the prior that classes are balanced: Sinkhorn to uniform class marginals on the
            softmax outputs, then argmax
No selection here; tta_summary.py picks configs for fold r on the other folds.
Run from the IB-RFF code directory, PYTHONPATH = the shims.
usage: python tta_pilot.py WEIGHTS_DIR OUT_DIR [--seeds ...] [--rounds ...] [--tent_lrs 1e-4 1e-3]
                           [--tent_epochs 1 3 10] [--t3a_ms 10 50 200 0] [--threads 4]
Writes OUT_DIR/tta_r<r>_s<seed>.json: per unit and composition, n and correct (all, tx 4) per method/config.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

TX, RX = 10, 32
ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("out")
ap.add_argument("--seeds", type=int, nargs="+", default=[2023, 2024, 2025])
ap.add_argument("--rounds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--tent_lrs", type=float, nargs="+", default=[1e-4, 1e-3])
ap.add_argument("--tent_epochs", type=int, nargs="+", default=[1, 3, 10])
ap.add_argument("--t3a_ms", type=int, nargs="+", default=[10, 50, 200, 0], help="0 = keep all")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--bs", type=int, default=256)
a = ap.parse_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

torch.set_num_threads(a.threads)
sys.path.insert(0, os.getcwd())
from utils.load_data import load_single_dataset  # noqa: E402

os.makedirs(a.out, exist_ok=True)
t0 = time.time()


def forward_all(model, xg):
    """softmax probs and cls_head input features, eval mode, no grad"""
    feats, probs = [], []
    h = model.cls_head.register_forward_hook(lambda m, i, o: feats.append(i[0].detach()))
    with torch.no_grad():
        for i in range(0, len(xg), 1024):
            _, o = model(xg[i:i + 1024])
            probs.append(torch.softmax(o.float(), 1))
    h.remove()
    return torch.cat(probs), torch.cat(feats).float()


def score(pred, yg):
    return dict(c=int((pred == yg).sum()), c4=int(((pred == yg) & (yg == 4)).sum()))


def sinkhorn(p, it=50):
    q = p.double().clamp_min(1e-8)
    for _ in range(it):
        q = q / q.sum(0, keepdim=True) / q.shape[1]
        q = q / q.sum(1, keepdim=True)
    return q.argmax(1)


def t3a(model, probs, feats, M):
    W = model.cls_head.weight.detach().float()                      # (10, 128)
    z = feats / feats.norm(dim=1, keepdim=True).clamp_min(1e-12)
    ent = -(probs * probs.clamp_min(1e-12).log()).sum(1)
    pl = probs.argmax(1)
    cents = []
    for t in range(TX):
        idx = torch.nonzero(pl == t).flatten()
        if M > 0 and len(idx) > M:
            idx = idx[torch.argsort(ent[idx])[:M]]
        sup = torch.cat([W[t:t + 1] / W[t].norm().clamp_min(1e-12), z[idx]])
        c = sup.mean(0)
        cents.append(c / c.norm().clamp_min(1e-12))
    return (z @ torch.stack(cents).T).argmax(1)


def tent(base, xg, lr, epochs_list, seed_key):
    m = copy.deepcopy(base).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    params = [p for mod in m.modules() if isinstance(mod, nn.LayerNorm) for p in mod.parameters()]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator(device="cpu").manual_seed(seed_key)
    out = {}
    for ep in range(1, max(epochs_list) + 1):
        perm = torch.randperm(len(xg), generator=g)
        for i in range(0, len(xg), a.bs):
            _, o = m(xg[perm[i:i + a.bs].cuda()])
            p = torch.softmax(o, 1)
            loss = -(p * torch.log(p.clamp_min(1e-12))).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in epochs_list:
            pr, _ = forward_all(m, xg)
            out[ep] = pr.argmax(1)
    return out, len(params)


for rd in a.rounds:
    test = list(range(rd * 8, rd * 8 + 8))
    units = {}
    for r in test:
        for d in (1, 2, 3, 4):
            x, y = load_single_dataset("ManyRx", r, d, TX, "non_equalized")
            rng = np.random.default_rng([20261112, r, d])
            frac = rng.uniform(0.1, 1.0, TX)
            keep = np.concatenate([rng.permutation(np.flatnonzero(y == t))[:int(np.ceil(frac[t] * (y == t).sum()))]
                                   for t in range(TX) if (y == t).any()])
            keep.sort()
            for comp, idx in (("bal", np.arange(len(y))), ("imb", keep)):
                units[(r, d, comp)] = (torch.from_numpy(np.ascontiguousarray(x[idx], dtype=np.float32)).cuda(),
                                       torch.from_numpy(y[idx].astype(np.int64)).cuda())
    print(f"fold {rd}: {len(units)} units loaded, {time.time() - t0:.0f}s", flush=True)
    for seed in a.seeds:
        path = os.path.join(a.weights, f"FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round={rd}_seed={seed}.pth")
        base = torch.load(path, map_location="cuda", weights_only=False).eval()
        res, tr, nln = [], time.time(), None
        for (r, d, comp), (xg, yg) in units.items():
            row = dict(rx=r, day=d, comp=comp, n=int(len(yg)), n4=int((yg == 4).sum()), m={})
            probs, feats = forward_all(base, xg)
            row["m"]["none"] = score(probs.argmax(1), yg)
            row["m"]["sinkhorn"] = score(sinkhorn(probs).to(yg.device), yg)
            for M in a.t3a_ms:
                row["m"][f"t3a_M{M}"] = score(t3a(base, probs, feats, M), yg)
            for lr in a.tent_lrs:
                key = ((((rd * 10007 + seed) * 101 + r) * 7 + d) * 3 + (comp == "imb")) * 1009 + int(round(lr * 1e6))
                preds, nln = tent(base, xg, lr, a.tent_epochs, key % (2 ** 31))
                for ep, pr in preds.items():
                    row["m"][f"tent_lr{lr:g}_ep{ep}"] = score(pr, yg)
            res.append(row)
        def acc(days, comp, meth):
            rs = [x for x in res if x["day"] in days and x["comp"] == comp]
            return 100 * sum(x["m"][meth]["c"] for x in rs) / sum(x["n"] for x in rs)
        out = dict(fold=rd, seed=seed, weights=path, n_layernorm_params=nln, units=res, seconds=time.time() - tr,
                   zero_CR=acc((1, 2), "bal", "none") / 100, zero_CRD=acc((3, 4), "bal", "none") / 100)
        json.dump(out, open(os.path.join(a.out, f"tta_r{rd}_s{seed}.json"), "w"))
        print(f"r{rd} s{seed}: CR none {acc((1, 2), 'bal', 'none'):.2f}  CRD none {acc((3, 4), 'bal', 'none'):.2f}"
              f"  CRD sinkhorn {acc((3, 4), 'bal', 'sinkhorn'):.2f}  CRD t3a_M50 {acc((3, 4), 'bal', 't3a_M50'):.2f}"
              f"  CRD tent_lr0.001_ep3 {acc((3, 4), 'bal', 'tent_lr0.001_ep3'):.2f}  ({time.time() - tr:.0f}s)", flush=True)
print(f"DONE {time.time() - t0:.0f}s", flush=True)
