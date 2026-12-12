"""exp99_wifirffi.py (2026-12-08, experiment 99, registered before computing; copy of exp98_wifirffi.py with em_match).
Session-wise CFO anchors by clustering + one-to-one assignment (em_match.py) on WiFi_RFFI, offline, on top of experiment 88's CFO-removed B0 / B2 (authors' protocol, 5 seeds).
Session = the test windows of one test receiver in one (training receiver, seed) run (unlabeled; labels used only to score).
Per run: mu0 = median training-split CFO per class of the training receiver; cfo_shrink calibration (sig(s)) on the same
training windows; D = 5 ppm x 5.745 GHz = 28.725 kHz (one training unit).
Variants: none (backbone); A = drift-box evidence with train anchors (experiment 93-style, sig(s)); EM = em_anchor on all
session windows; EM_n{10,30,100} = anchors estimated from a random 10 n windows of the session (RandomState(9800 + 100 s +
10 r + t)), all windows scored; C = oracle anchors (test-label medians; Gaussian likelihood, reference only).
usage: python3 -E exp98_wifirffi.py <first500 npz> <exp88 dir> <out md>
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfo_shrink as CS  # noqa: E402
import em_anchor as EM  # noqa: E402
import em_match as MT  # noqa: E402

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


VAR = ["none", "A", "MATCH", "MATCH_n30", "C"]
ACC, ANCH, CONF = {}, [], {}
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
            for t in RXS:
                idx = te_same if t == r else te_x
                w = np.concatenate([WS[t, d][0][idx] for d in DEVS])
                sig = np.interp(np.concatenate([WS[t, d][1][idx] for d in DEVS]), CAL["s_b"], CAL["sig_b"])
                y = np.repeat(np.arange(10), len(idx))
                assert np.array_equal(y, Pz[f"y_rx{t}"].astype(int)), "test order differs: stop"
                lp = np.log(np.maximum(Pz[f"rx{t}"].astype(np.float64), 1e-12))
                rs = np.random.RandomState(9800 + 100 * s + 10 * r + t)
                sc = {"none": lp, "A": EM.box_score(lp, w, sig, mu0, D_KHZ)}
                sc["MATCH"], mu_em, nm = MT.match_score(lp, w, sig, mu0, D_KHZ)
                sc["MATCH_n30"] = MT.match_score(lp, w, sig, mu0, D_KHZ, est_idx=rs.choice(len(w), min(300, len(w)), replace=False))[0]
                mu_or = np.array([np.median(w[y == k]) for k in range(10)])
                g = (1 - EM.EPS) * EM._gauss(w, sig, mu_or) + EM.EPS / (2 * EM.W_KHZ)
                sc["C"] = lp + np.log(np.maximum(g, 1e-300))
                ANCH.append(dict(arm=arm, s=s, r=r, t=t, err=np.abs(mu_em - mu_or), drift=np.abs(mu_or - mu0), nm=nm))
                for k in VAR:
                    pred = sc[k].argmax(1)
                    ACC.setdefault((arm, k, r, t), []).append(100 * np.mean(pred == y))
                    if t == 1 and r != 1 and k in ("A", "MATCH"):
                        cm = np.zeros((10, 10), int)
                        np.add.at(cm, (y, pred), 1)
                        CONF[arm, k] = CONF.get((arm, k), 0) + cm
cross = [(r, t) for r in RXS for t in RXS if r != t]
L = ["# 实验 99：按场次聚团 + 一一指派定频偏锚点（WiFi_RFFI，实验 88 的去频偏 B0 / B2，5 个种子平均；本数据已非盲测，只作参考）", "",
     f"D = {D_KHZ:.2f} kHz；ε = {MT.EPS}；可靠窗口 σ ≤ {MT.REL_KHZ} kHz；σ 用 cfo_shrink 在训练窗口上的标定", "",
     "| 变体 | B0 20 格 | B0 8 格 | B0 测 Rx1 | B0 最差一格对 A | B2 20 格 | B2 8 格 | B2 测 Rx1 | B2 最差一格对 A |", "|---|---|---|---|---|---|---|---|---|"]
for k in VAR:
    row = []
    for arm in ("B0", "B2"):
        m = lambda cells, kk=k: np.mean([np.mean(ACC[arm, kk, r, t]) for r, t in cells])
        worst = min(np.mean(ACC[arm, k, r, t]) - np.mean(ACC[arm, "A", r, t]) for r, t in cross)
        row += [f"{m(cross):.2f}", f"{m(FIG8):.2f}", f"{m([c for c in FIG8 if c[1] == 1]):.2f}", f"{worst:+.2f}"]
    L.append(f"| {k} | " + " | ".join(row) + " |")
L += ["", "（none = 骨干；A = 训练锚点 + 漂移框；MATCH = 用全部无标签测试包聚团 + 一一指派；MATCH_n30 = 只用约 30 包 / 设备；C = 神谕锚点，只作上限）", ""]
for arm in ("B0", "B2"):
    e = np.concatenate([a["err"] for a in ANCH if a["arm"] == arm and a["r"] != a["t"]])
    em = e[~np.isnan(e)]
    nms = [a["nm"] for a in ANCH if a["arm"] == arm and a["r"] != a["t"]]
    L.append(f"- {arm}：跨接收机场次里平均匹配到 {np.mean(nms):.2f} / 10 台设备；匹配到的锚点与神谕锚点之差中位 {np.median(em):.2f} kHz，"
             f"90 分位 {np.percentile(em, 90):.2f}，超过 2 kHz 的占 {100 * np.mean(em > 2):.1f} %（被分错聚团）")
RD = {(2, 1): 83.6, (3, 1): 93.3, (4, 1): 71.2, (5, 1): 83.0, (1, 3): 89.5, (2, 3): 88.9, (4, 3): 98.5, (5, 3): 89.8}
L += ["", "## 图 8 的 8 格逐格（B2）", "", "| 训练 → 测试 | 骨干 | A | MATCH | C 上限 | RD |", "|---|---|---|---|---|---|"]
for c in FIG8:
    L.append(f"| Rx{c[0]} → Rx{c[1]} | " + " | ".join(f"{np.mean(ACC['B2', k, c[0], c[1]]):.1f}" for k in ("none", "A", "MATCH", "C")) + f" | {RD[c]:.1f} |")
pairs = [(4, 8), (10, 11), (12, 10), (6, 5)]
L += ["", "## 测 Rx1 的四格里几对错分（5 个种子合计窗口数）", "", "| 模型 | 变体 | " + " | ".join(f"dev{a}→dev{b}" for a, b in pairs) + " |", "|---|---|---|---|---|---|"]
for arm in ("B0", "B2"):
    for k in ("A", "MATCH"):
        cm = CONF[arm, k]
        L.append(f"| {arm} | {k} | " + " | ".join(str(int(cm[DEVS.index(a), DEVS.index(b)])) for a, b in pairs) + " |")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
