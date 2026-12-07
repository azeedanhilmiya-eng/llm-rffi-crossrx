"""How much room is there for few-shot new-receiver adaptation on the authors' ManyRx protocol? (2026-11-11)
Protocol: 03_experiments/基准设定_少样本跨接收机.md section 3 (room measurement only, no new method).
- Base models: plain FAN (IB-RFF stage 1, alpha 0) trained exactly as the authors (NE_none weights, 3 seeds x 4 folds),
  loaded with torch.load; nothing is retrained.
- Every test receiver of a fold is adapted on its own. Support: k labelled packets per transmitter drawn from that
  receiver's day 1 (the authors' first 100 per tx, power-normalised by their loader). Query: the receiver's day 2
  (same period) and days 3-4 (cross-day). Zero-shot accuracy is stored per receiver and day for the same sets.
- Support draws depend only on (fold, receiver, k, draw), so all seeds and learning rates see the same packets.
- Full fine-tuning: Adam (wd 0, as the authors), whole support set as one batch, NLL on log-softmax (as the authors),
  model.train() while stepping, model.eval() when measuring; accuracy is measured after each step count in --evals.
- No selection happens here: every (lr, step) is stored; room_summary.py picks lr/step for fold r on the other folds.
Run from the IB-RFF code directory (utils/ and backbones/ import as in main.py), PYTHONPATH = the shims.
usage: python fewshot_room.py WEIGHTS_DIR OUT_DIR [--seeds ...] [--rounds ...] [--ks 1 5 20] [--draws 5]
                              [--lrs 1e-5 3e-5 1e-4 3e-4] [--evals 25 50 100 200] [--threads 4]
Writes OUT_DIR/room_r<r>_s<seed>.json.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

TX, RX, NROUND = 10, 32, 4
ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("out")
ap.add_argument("--seeds", type=int, nargs="+", default=[2023, 2024, 2025])
ap.add_argument("--rounds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 20])
ap.add_argument("--draws", type=int, default=5)
ap.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4, 3e-4])
ap.add_argument("--evals", type=int, nargs="+", default=[25, 50, 100, 200])
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--bs", type=int, default=1024)
a = ap.parse_args()

import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

torch.set_num_threads(a.threads)
sys.path.insert(0, os.getcwd())
from utils.load_data import load_single_dataset  # noqa: E402  (authors' loader)

os.makedirs(a.out, exist_ok=True)
t0 = time.time()


def fold_split(rd):   # same as main.split_receivers(32, 4, rd)
    test = list(range(rd * 8, rd * 8 + 8))
    return [r for r in range(RX) if r not in test], test


def to_gpu(x):
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).cuda()


def correct(model, xg, yg):
    model.eval()
    c = 0
    with torch.no_grad():
        for i in range(0, len(yg), a.bs):
            _, o = model(xg[i:i + a.bs])
            c += int((o.argmax(1) == yg[i:i + a.bs]).sum())
    return c


for rd in a.rounds:
    _, test = fold_split(rd)
    U = {(r, d): load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r in test for d in (1, 2, 3, 4)}
    G = {k: (to_gpu(x), torch.from_numpy(y.astype(np.int64)).cuda()) for k, (x, y) in U.items()}
    Q = {}
    for r in test:
        x34 = np.concatenate([U[(r, 3)][0], U[(r, 4)][0]]); y34 = np.concatenate([U[(r, 3)][1], U[(r, 4)][1]])
        Q[r] = (G[(r, 2)], (to_gpu(x34), torch.from_numpy(y34.astype(np.int64)).cuda()))
    # support draws: fixed per (fold, receiver, k, draw), shared by every seed and lr
    S = {}
    for r in test:
        x1, y1 = U[(r, 1)]
        for k in a.ks:
            for dr in range(a.draws):
                rng = np.random.default_rng([20261111, rd, r, k, dr])
                idx = np.concatenate([rng.choice(np.flatnonzero(y1 == t), min(k, int((y1 == t).sum())), replace=False)
                                      for t in range(TX) if (y1 == t).any()])
                S[(r, k, dr)] = idx
    print(f"fold {rd}: loaded {len(U)} units, {time.time() - t0:.0f}s", flush=True)
    for seed in a.seeds:
        path = os.path.join(a.weights, f"FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round={rd}_seed={seed}.pth")
        base = torch.load(path, map_location="cuda", weights_only=False).eval()
        zero = {}
        for r in test:
            zero[r] = {f"d{d}": dict(n=int(len(U[(r, d)][1])), correct=correct(base, *G[(r, d)])) for d in (1, 2, 3, 4)}
        out = dict(fold=rd, seed=seed, weights=path, test_rx=test, ks=a.ks, draws=a.draws, lrs=a.lrs, evals=a.evals,
                   zero={str(r): v for r, v in zero.items()}, support={}, ft=[])
        tr = time.time()
        for r in test:
            x1, y1 = U[(r, 1)]
            (x2g, y2g), (x34g, y34g) = Q[r]
            n2, n34 = int(len(y2g)), int(len(y34g))
            for k in a.ks:
                for dr in range(a.draws):
                    idx = S[(r, k, dr)]
                    out["support"][f"{r}_{k}_{dr}"] = idx.tolist()
                    xs, ys = to_gpu(x1[idx]), torch.from_numpy(y1[idx].astype(np.int64)).cuda()
                    for lr in a.lrs:
                        torch.manual_seed(hash((rd, seed, r, k, dr, lr)) % (2 ** 31))
                        m = copy.deepcopy(base)
                        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=0.0)
                        for step in range(1, max(a.evals) + 1):
                            m.train()
                            opt.zero_grad()
                            _, o = m(xs)
                            loss = Fn.nll_loss(Fn.log_softmax(o, dim=1), ys)
                            loss.backward()
                            opt.step()
                            if step in a.evals:
                                out["ft"].append(dict(rx=r, k=k, draw=dr, lr=lr, step=step, n_support=int(len(idx)),
                                                      loss=float(loss), n_d2=n2, c_d2=correct(m, x2g, y2g),
                                                      n_d34=n34, c_d34=correct(m, x34g, y34g)))
            print(f"r{rd} s{seed} rx {r} done, {time.time() - tr:.0f}s", flush=True)
        cr = sum(zero[r][f"d{d}"]["correct"] for r in test for d in (1, 2)) / sum(zero[r][f"d{d}"]["n"] for r in test for d in (1, 2))
        crd = sum(zero[r][f"d{d}"]["correct"] for r in test for d in (3, 4)) / sum(zero[r][f"d{d}"]["n"] for r in test for d in (3, 4))
        out["zero_CR"], out["zero_CRD"], out["seconds"] = cr, crd, time.time() - tr
        json.dump(out, open(os.path.join(a.out, f"room_r{rd}_s{seed}.json"), "w"))
        print(f"r{rd} s{seed} zero-shot CR {100 * cr:.2f} CRD {100 * crd:.2f}  ({time.time() - tr:.0f}s)", flush=True)
print(f"DONE {time.time() - t0:.0f}s", flush=True)
