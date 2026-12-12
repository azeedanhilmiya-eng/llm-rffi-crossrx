"""exp90_dmc_offline.py (2026-12-08, experiment 90, registered in 千问实验记录.md before computing; user "可以，去做吧").
Drift-marginalised CFO evidence (DMC) on top of experiment 88's CFO-removed models, offline (no training):
  score(c) = log p_w(c | CFO-removed window) + log[ Phi((w - mu_c + D) / s) - Phi((w - mu_c - D) / s) ]
  w = the window's own CFO (v2: coarse lag-20, fine lag-80 unwrapped), mu_c = mean CFO of device c over the TRAINING split
  of the training receiver, s = pooled within-class sd of the training split; D = 0 uses the Gaussian log-density, D = inf
  is experiment 88 itself. Only the training receiver's training split is used to build mu_c and s.
The test windows are rebuilt in wifirffi_run's order (devices in DEVS order, the authors' split) and their labels are
checked against the y_rx<r> arrays stored with the probabilities.
usage: python3 -E exp90_dmc_offline.py <first500 npz> <exp88 dir with probs_*.npz and *.json> <out md>
"""
import json
import math
import os
import random
import sys

import numpy as np

npz, d88, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
RXS = [1, 2, 3, 4, 5]
PER = 500
FS = 25e6
DELTAS = [0, 2, 5, 10, 15, 20, 30, 40, 60, math.inf]
D_DEFAULT = 30
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
D = np.load(npz)
X, RXa, DEVa, IDX = D["x"], D["rx"].astype(int), D["dev"].astype(int), D["idx"].astype(int)


def cfo_khz(x):   # x (n, 256, 2) -> kHz, v2 estimator
    z = x[..., 0].astype(np.float64) + 1j * x[..., 1].astype(np.float64)
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    k = np.round((80 * np.angle(c20) / 20 - np.angle(c80)) / (2 * np.pi))
    return (np.angle(c80) + 2 * np.pi * k) / 80 * FS / (2 * np.pi) / 1e3


CF = {}
for r in RXS:
    for d in DEVS:
        sel = np.nonzero((RXa == r) & (DEVa == d))[0]
        sel = sel[np.argsort(IDX[sel], kind="stable")]
        assert len(sel) == PER
        CF[r, d] = cfo_khz(X[sel])


def perm(n, seed):
    index = [i for i in range(n)]
    random.seed(seed)
    random.shuffle(index)
    return np.array(index)


def log_ev(w, mu, s, Dk):
    """(n,) CFO, (C,) means -> (n, C) log evidence"""
    u = w[:, None] - mu[None]
    if Dk == 0:
        return -0.5 * (u / s) ** 2
    from math import erf, sqrt
    erfv = np.vectorize(erf)
    a = (u + Dk) / (s * sqrt(2)); b = (u - Dk) / (s * sqrt(2))
    p = 0.5 * (erfv(a) - erfv(b))
    return np.log(np.maximum(p, 1e-300))


ACC = {}   # (arm, D, train, test) -> list over seeds
CM = {}
for arm, pat in (("B0", "wr_T_tr{r}_cfr_s{s}"), ("B2", "wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}")):
    for s in range(5):
        p = perm(PER, s)
        tr_i, te_same, te_x = p[0:300], p[400:500], p[50:500]
        for r in RXS:
            P = np.load(os.path.join(d88, "probs_" + pat.format(r=r, s=s) + ".npz"))
            mu = np.array([CF[r, d][tr_i].mean() for d in DEVS])
            sd = math.sqrt(np.mean([CF[r, d][tr_i].var() for d in DEVS]))
            for t in RXS:
                idx = te_same if t == r else te_x
                w = np.concatenate([CF[t, d][idx] for d in DEVS])
                y = np.concatenate([np.full(len(idx), k) for k in range(10)])
                assert np.array_equal(y, P[f"y_rx{t}"].astype(int)), "test order differs from wifirffi_run: stop"
                lp = np.log(np.maximum(P[f"rx{t}"].astype(np.float64), 1e-12))
                for Dk in DELTAS:
                    sc = lp if Dk == math.inf else lp + log_ev(w, mu, sd, Dk)
                    pred = sc.argmax(1)
                    ACC.setdefault((arm, Dk, r, t), []).append(100 * np.mean(pred == y))
                    if t == 1 and Dk in (math.inf, D_DEFAULT):
                        cm = np.zeros((10, 10), int)
                        np.add.at(cm, (y, pred), 1)
                        CM[arm, Dk, r] = CM.get((arm, Dk, r), 0) + cm
cross = [(r, t) for r in RXS for t in RXS if r != t]
L = ["# 实验 90：DMC 离线检查（WiFi_RFFI 20240517，实验 88 的去频偏模型 + 考虑漂移的频偏证据）", "",
     "Δ = ∞ 即实验 88 本身；默认 Δ = 30 kHz（事先定）。5 个种子平均。", "",
     "| Δ (kHz) | B0 20 格 | B0 图 8 的 8 格 | B0 测 Rx1 四格 | B2 20 格 | B2 图 8 的 8 格 | B2 测 Rx1 四格 |", "|---|---|---|---|---|---|---|"]
for Dk in DELTAS:
    row = []
    for arm in ("B0", "B2"):
        m = lambda cells: np.mean([np.mean(ACC[arm, Dk, r, t]) for r, t in cells])
        row += [m(cross), m(FIG8), m([c for c in FIG8 if c[1] == 1])]
    L.append(f"| {'∞' if Dk == math.inf else Dk} | " + " | ".join(f"{v:.2f}" for v in row) + " |")
for arm in ("B0", "B2"):
    base = {c: np.mean(ACC[arm, math.inf, c[0], c[1]]) for c in cross}
    new = {c: np.mean(ACC[arm, D_DEFAULT, c[0], c[1]]) for c in cross}
    dd = np.array([new[c] - base[c] for c in cross])
    L += ["", f"- {arm}，Δ = {D_DEFAULT}：20 格配对差均值 {dd.mean():+.2f}，升 {int((dd > 0).sum())}、降 {int((dd < 0).sum())}，最小 {dd.min():+.2f}"]
pairs = [(4, 8), (10, 11), (12, 10), (6, 5)]
L += ["", "## Rx1 上几对错分（测 Rx1 的四格、5 个种子合计：真 a 被认成 b 的窗口数）", "", "| 模型 | Δ | " + " | ".join(f"dev{a}→dev{b}" for a, b in pairs) + " | 测 Rx1 总准确率 |", "|---|---|---|---|---|---|---|"]
for arm in ("B0", "B2"):
    for Dk in (math.inf, D_DEFAULT):
        cm = sum(CM[arm, Dk, r] for r in (2, 3, 4, 5))
        L.append(f"| {arm} | {'∞' if Dk == math.inf else Dk} | " + " | ".join(str(int(cm[DEVS.index(a), DEVS.index(b)])) for a, b in pairs)
                 + f" | {100 * np.trace(cm) / cm.sum():.2f} |")
L += ["", "## Δ = 30 时图 8 的 8 格逐格（B2）", "", "| 训练 → 测试 | 实验 88 | DMC Δ=30 | RD（作者） |", "|---|---|---|---|"]
RD = {(2, 1): 83.6, (3, 1): 93.3, (4, 1): 71.2, (5, 1): 83.0, (1, 3): 89.5, (2, 3): 88.9, (4, 3): 98.5, (5, 3): 89.8}
for c in FIG8:
    L.append(f"| Rx{c[0]} → Rx{c[1]} | {np.mean(ACC['B2', math.inf, c[0], c[1]]):.1f} | {np.mean(ACC['B2', D_DEFAULT, c[0], c[1]]):.1f} | {RD[c]:.1f} |")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
