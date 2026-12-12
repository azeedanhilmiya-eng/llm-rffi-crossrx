"""exp91_wifirffi.py (2026-12-08, experiment 91 step 1): heavy-tailed DMC (dmc.py, rules fixed in the registration) on top
of experiment 88's CFO-removed B0 / B2 on WiFi_RFFI, offline. Training statistics from the training receiver's training
split only (one training unit -> D = D_prior = 28.7 kHz). Sensitivity (eps, D) reported separately, defaults unchanged.
usage: python3 -E exp91_wifirffi.py <first500 npz> <exp88 dir> <out md>
"""
import math
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmc  # noqa: E402

npz, d88, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
RXS = [1, 2, 3, 4, 5]
PER = 500
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
D = np.load(npz)
X, RXa, DEVa, IDX = D["x"], D["rx"].astype(int), D["dev"].astype(int), D["idx"].astype(int)
CF = {}
for r in RXS:
    for d in DEVS:
        sel = np.nonzero((RXa == r) & (DEVa == d))[0]
        sel = sel[np.argsort(IDX[sel], kind="stable")]
        x = X[sel].astype(np.float64)
        CF[r, d] = dmc.cfo_khz(x[..., 0] + 1j * x[..., 1])


def perm(n, seed):
    index = [i for i in range(n)]
    random.seed(seed)
    random.shuffle(index)
    return np.array(index)


VARIANTS = [("none", None, None), ("default", dmc.EPS, None)] + [(f"eps{e}", e, None) for e in (0.01, 0.2)] + \
           [(f"D{dd}", dmc.EPS, dd) for dd in (15.0, 60.0)] + [("uniform_D30", 0.0, 30.0)]
ACC = {}
PARAMS = []
for arm, pat in (("B0", "wr_T_tr{r}_cfr_s{s}"), ("B2", "wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}")):
    for s in range(5):
        p = perm(PER, s)
        tr_i, te_same, te_x = p[0:300], p[400:500], p[50:500]
        for r in RXS:
            Pz = np.load(os.path.join(d88, "probs_" + pat.format(r=r, s=s) + ".npz"))
            wtr = np.concatenate([CF[r, d][tr_i] for d in DEVS])
            ytr = np.concatenate([np.full(300, k) for k in range(10)])
            P = dmc.fit(wtr, ytr, np.zeros(len(ytr), int), 10, 5.745e9)
            PARAMS.append((P["s"], P["D"]))
            for t in RXS:
                idx = te_same if t == r else te_x
                w = np.concatenate([CF[t, d][idx] for d in DEVS])
                y = np.concatenate([np.full(len(idx), k) for k in range(10)])
                assert np.array_equal(y, Pz[f"y_rx{t}"].astype(int)), "test order differs: stop"
                lp = np.log(np.maximum(Pz[f"rx{t}"].astype(np.float64), 1e-12))
                for name, eps, dd in VARIANTS:
                    if name == "none":
                        sc = lp
                    elif name == "uniform_D30":   # experiment 90's version (no tail), for reference
                        u = w[:, None] - P["mu"][None]
                        sc = lp + np.log(np.maximum(0.5 * (dmc._erf((u + 30) / (P["s"] * math.sqrt(2))) - dmc._erf((u - 30) / (P["s"] * math.sqrt(2)))), 1e-300))
                    else:
                        sc = lp + dmc.evidence(w, P, eps=eps, D=dd)
                    ACC.setdefault((arm, name, r, t), []).append(100 * np.mean(sc.argmax(1) == y))
cross = [(r, t) for r in RXS for t in RXS if r != t]
ss = np.array(PARAMS)
L = ["# 实验 91 第一步：厚尾 DMC 在 WiFi_RFFI 上复核（实验 88 的去频偏 B0 / B2；5 个种子平均）", "",
     f"- 训练统计量：σ 中位 {np.median(ss[:, 0]):.2f} kHz（范围 {ss[:, 0].min():.2f}–{ss[:, 0].max():.2f}），Δ = {ss[0, 1]:.1f} kHz（= Δ_prior，单个训练单元）；ε = {dmc.EPS}，W = {dmc.W_KHZ} kHz", "",
     "| 变体 | B0 20 格 | B0 8 格 | B0 测 Rx1 | B0 最差一格的变化 | B2 20 格 | B2 8 格 | B2 测 Rx1 | B2 最差一格的变化 |", "|---|---|---|---|---|---|---|---|---|"]
for name, _, _ in VARIANTS:
    row = []
    for arm in ("B0", "B2"):
        m = lambda cells, nm=name: np.mean([np.mean(ACC[arm, nm, r, t]) for r, t in cells])
        worst = min(np.mean(ACC[arm, name, r, t]) - np.mean(ACC[arm, "none", r, t]) for r, t in cross)
        row += [f"{m(cross):.2f}", f"{m(FIG8):.2f}", f"{m([c for c in FIG8 if c[1] == 1]):.2f}", f"{worst:+.2f}"]
    L.append(f"| {name} | " + " | ".join(row) + " |")
L += ["", "（none = 实验 88；default = 事先定的参数；uniform_D30 = 实验 90 的无尾版本；其余是敏感性，只作参考）", "",
      "## 默认参数，图 8 的 8 格逐格（B2）", "", "| 训练 → 测试 | 实验 88 | 实验 90（无尾 Δ30） | 厚尾默认 | RD |", "|---|---|---|---|---|"]
RD = {(2, 1): 83.6, (3, 1): 93.3, (4, 1): 71.2, (5, 1): 83.0, (1, 3): 89.5, (2, 3): 88.9, (4, 3): 98.5, (5, 3): 89.8}
for c in FIG8:
    L.append(f"| Rx{c[0]} → Rx{c[1]} | " + " | ".join(f"{np.mean(ACC['B2', n, c[0], c[1]]):.1f}" for n in ("none", "uniform_D30", "default")) + f" | {RD[c]:.1f} |")
for arm in ("B0", "B2"):
    dd = np.array([np.mean(ACC[arm, "default", r, t]) - np.mean(ACC[arm, "none", r, t]) for r, t in cross])
    L += ["", f"- {arm} 默认参数 vs 实验 88，20 格配对差：均值 {dd.mean():+.2f}，升 {int((dd > 0).sum())}、降 {int((dd < 0).sum())}，最小 {dd.min():+.2f}"]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
