"""exp101_wifirffi.py (2026-12-08, experiment 101, registered before computing). WiFi_RFFI part: the single-training-receiver
rule of experiments 93 / 100 (drift box, D_prior = 5 ppm x 5.745 GHz = 28.725 kHz, train anchors) with the per-window spread
sig'(s) of cfo_cal2.py (no monotone constraint) instead of cfo_shrink's monotone sig(s). Offline, on experiment 88's
CFO-removed B0 / B2 (authors' protocol, 5 seeds), as exp98_wifirffi.py. Variants: none (backbone), A (monotone sig, as
experiment 98), A2 (sig'). Both calibrations on the training split of the training receiver only.
usage: python3 -E exp101_wifirffi.py <first500 npz> <exp88 dir> <out md>
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfo_cal2 as C2  # noqa: E402
import cfo_shrink as CS  # noqa: E402
import em_anchor as EM  # noqa: E402

npz, d88, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
RXS = [1, 2, 3, 4, 5]
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
D_KHZ = 5e-6 * 5.745e9 / 1e3
Z = np.load(npz)
X, RXa, DEVa, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int)
WS = {}
for r in RXS:
    for d in DEVS:
        sel = np.nonzero((RXa == r) & (DEVa == d))[0]
        sel = sel[np.argsort(IDX[sel], kind="stable")]
        x = X[sel].astype(np.float64)
        WS[r, d] = CS.feats(x[..., 0] + 1j * x[..., 1])


def perm(n, seed):
    i = [k for k in range(n)]
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


VAR = ["none", "A", "A2"]
ACC, SIGS = {}, []
for arm, pat in (("B0", "wr_T_tr{r}_cfr_s{s}"), ("B2", "wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}")):
    for s in range(5):
        p = perm(500, s)
        tr, te_same, te_x = p[:300], p[400:], p[50:]
        for r in RXS:
            Pz = np.load(os.path.join(d88, "probs_" + pat.format(r=r, s=s) + ".npz"))
            wtr = np.concatenate([WS[r, d][0][tr] for d in DEVS])
            str_ = np.concatenate([WS[r, d][1][tr] for d in DEVS])
            ytr = np.repeat(np.arange(10), 300)
            mu0 = np.array([np.median(wtr[ytr == k]) for k in range(10)])
            CAL = CS.calibrate(wtr, str_, ytr, np.zeros(len(ytr), int))
            CAL2 = C2.calibrate(wtr, str_, ytr, np.zeros(len(ytr), int))
            if arm == "B2":
                SIGS.append((s, r, CAL["sig_b"], CAL2["sig_b"]))
            for t in RXS:
                idx = te_same if t == r else te_x
                w = np.concatenate([WS[t, d][0][idx] for d in DEVS])
                st = np.concatenate([WS[t, d][1][idx] for d in DEVS])
                y = np.repeat(np.arange(10), len(idx))
                assert np.array_equal(y, Pz[f"y_rx{t}"].astype(int)), "test order differs: stop"
                lp = np.log(np.maximum(Pz[f"rx{t}"].astype(np.float64), 1e-12))
                sc = {"none": lp, "A": EM.box_score(lp, w, np.interp(st, CAL["s_b"], CAL["sig_b"]), mu0, D_KHZ),
                      "A2": EM.box_score(lp, w, C2.sig(st, CAL2), mu0, D_KHZ)}
                for k in VAR:
                    ACC.setdefault((arm, k, r, t), []).append(100 * np.mean(sc[k].argmax(1) == y))
cross = [(r, t) for r in RXS for t in RXS if r != t]
L = ["# 实验 101（WiFi_RFFI 部分）：逐窗口 σ 去掉单调约束后，单台训练接收机规则（漂移框）的结果", "",
     f"实验 88 的去频偏 B0 / B2，5 个种子平均；D = {D_KHZ:.2f} kHz；ε = {EM.EPS}；A = 单调 σ(s)（同实验 98），A2 = 逐档 σ'（cfo_cal2）", "",
     "| 变体 | B0 20 格 | B0 8 格 | B0 测 Rx1 | B0 最差一格对 A | B2 20 格 | B2 8 格 | B2 测 Rx1 | B2 最差一格对 A |", "|---|---|---|---|---|---|---|---|---|"]
for k in VAR:
    row = []
    for arm in ("B0", "B2"):
        m = lambda cells, kk=k: np.mean([np.mean(ACC[arm, kk, r, t]) for r, t in cells])
        worst = min(np.mean(ACC[arm, k, r, t]) - np.mean(ACC[arm, "A", r, t]) for r, t in cross)
        row += [f"{m(cross):.2f}", f"{m(FIG8):.2f}", f"{m([c for c in FIG8 if c[1] == 1]):.2f}", f"{worst:+.2f}"]
    L.append(f"| {k} | " + " | ".join(row) + " |")
sb = np.array([x[2][1:].min() for x in SIGS]), np.array([x[3][1:].min() for x in SIGS]), np.array([np.median(x[3][1:]) for x in SIGS])
L += ["", f"σ 标定（B2 的 25 次运行；最低档除外）：单调 σ 的最小档中位 {np.median(sb[0]):.2f} kHz；σ' 最小档中位 {np.median(sb[1]):.2f}、"
      f"σ' 各档中位数的中位 {np.median(sb[2]):.2f} kHz"]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
