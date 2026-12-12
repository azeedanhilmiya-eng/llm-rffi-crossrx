"""diag110_manysig_m6_units.py (2026-12-09, exploratory: no criterion, existing outputs only, nothing is trained).
Where does B2 + M6 lose to B2 on WiSig ManySig? Per test unit (test receiver x day) of every fold and seed:
accuracy of B2 and of B2 + M6 (per-window predictions of experiments 104 / 107), and the unit's CFO shift against the
fold's training data (as diagnostic 106b: device centres mu_c = median CFO of the training windows; delta_cu = unit median -
mu_c; common part o_u = median_c delta_cu; device part = delta_cu - o_u).
Questions: is the loss spread over all units or carried by a few; does it grow with the unit's CFO shift; which devices
lose, and to which devices do their windows go; does the same happen on B0 (seed 2023 only).
usage: python3 -E diag110_manysig_m6_units.py <runs_exp104> <runs_exp107> <ManySig.pkl> <out.md>
"""
import glob
import os
import pickle
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402

d104, d107, pkl, out = sys.argv[1:5]
assert not os.path.exists(out), f"{out} exists: not overwritten"
S_MIN = 3.0
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(pkl, "rb"))
zrx = list(DS["rx_list"])
assert sorted(zrx) == sorted(MS_RX)
EI = list(DS["equalized_list"]).index(0)
MW = {}
for ri, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
    for d in (1, 2, 3, 4):
        ws, ys = [], []
        for t in range(6):
            x = np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64)
            w_, s_ = CS.feats(x[:, 0] + 1j * x[:, 1])
            ws.append(w_[s_ >= S_MIN])
            ys.append(np.full(int((s_ >= S_MIN).sum()), t))
        MW[ri, d] = (np.concatenate(ws), np.concatenate(ys))
del DS

SHIFT = {}   # (fold, unit) -> (|common|, mean |delta|, max |delta|, {device: delta})
MU = {}
for k in range(4):
    test_rx = list(range(3 * k, 3 * k + 3))
    tw = np.concatenate([MW[r, d][0] for r in range(12) if r not in test_rx for d in (1, 2)])
    ty = np.concatenate([MW[r, d][1] for r in range(12) if r not in test_rx for d in (1, 2)])
    mu = {c: float(np.median(tw[ty == c])) for c in range(6)}
    MU[k] = mu
    for r in test_rx:
        for d in (1, 2, 3, 4):
            w, y = MW[r, d]
            dl = {c: float(np.median(w[y == c]) - mu[c]) for c in range(6) if (y == c).sum() >= 5}
            o = float(np.median(list(dl.values())))
            SHIFT[k, r * 10 + d] = (abs(o), float(np.mean(np.abs(list(dl.values())))), float(np.max(np.abs(list(dl.values())))), dl)


def load(folder, arm, seed, k, cfob):
    fs = [f for f in glob.glob(os.path.join(folder, f"probs_small{arm}_ManySig_d64_noaug*_r{k}_s{seed}.npz"))
          if ("_cfob_" in f) == cfob and "_cfobt" not in f and "_cfobc" not in f and "_cfobz" not in f]
    assert len(fs) <= 1, fs
    return np.load(fs[0]) if fs else None


ROWS = []   # seed, fold, unit, cond, acc B2, acc M6, shift stats
CONF = np.zeros((6, 6), int)   # windows right with B2 and wrong with M6: true device -> M6's prediction
CONF_R = np.zeros((6, 6), int)   # the reverse (wrong with B2, right with M6): true device -> B2's prediction
DEV = np.zeros((6, 3))   # per device: n, B2 correct, M6 correct (CR + CRD)
B0R = []
for seed in (2023, 2024, 2025):
    folder = os.path.join(d104, "ManySig_s2023") if seed == 2023 else os.path.join(d107, f"ManySig_s{seed}")
    for k in range(4):
        a, b = load(folder, "P", seed, k, False), load(folder, "P", seed, k, True)
        assert a is not None and b is not None, (seed, k)
        assert np.array_equal(a["label"], b["label"]) and np.array_equal(a["unit"], b["unit"]) and np.array_equal(a["cond"], b["cond"])
        y, u, cnd = a["label"].astype(int), a["unit"].astype(int), a["cond"].astype(int)
        pa, pb = a["probs"].argmax(1), b["probs"].argmax(1)
        names = [str(v) for v in a["cond_names"]]
        for cn in ("CR", "CRD"):
            m = cnd == names.index(cn)
            for uu in np.unique(u[m]):
                mm = m & (u == uu)
                ROWS.append((seed, k, int(uu), cn, 100 * (pa[mm] == y[mm]).mean(), 100 * (pb[mm] == y[mm]).mean()) + SHIFT[k, int(uu)][:3])
            lost = m & (pa == y) & (pb != y)
            won = m & (pa != y) & (pb == y)
            np.add.at(CONF, (y[lost], pb[lost]), 1)
            np.add.at(CONF_R, (y[won], pa[won]), 1)
            for c in range(6):
                mc = m & (y == c)
                DEV[c] += (mc.sum(), (pa[mc] == y[mc]).sum(), (pb[mc] == y[mc]).sum())
        if seed == 2023:
            a0, b0 = load(folder, "T", seed, k, False), load(folder, "T", seed, k, True)
            if a0 is not None and b0 is not None:
                y0, u0, c0 = a0["label"].astype(int), a0["unit"].astype(int), a0["cond"].astype(int)
                for cn in ("CR", "CRD"):
                    m = c0 == names.index(cn)
                    for uu in np.unique(u0[m]):
                        mm = m & (u0 == uu)
                        B0R.append((k, int(uu), cn, 100 * (a0["probs"].argmax(1)[mm] == y0[mm]).mean(), 100 * (b0["probs"].argmax(1)[mm] == y0[mm]).mean()))

R = np.array([(r[4], r[5], r[6], r[7], r[8]) for r in ROWS])
dlt = R[:, 1] - R[:, 0]
L = ["# 诊断 110（探索）：B2 + M6 在 ManySig 上输给 B2，输在哪些测试单元", "",
     f"- 测试单元（测试接收机 × 天）× 种子共 {len(ROWS)} 个；每个单元 600 个窗口。M6 − B2 的平均 {dlt.mean():+.2f}，中位数 {np.median(dlt):+.2f}。",
     f"- 分布：下降超过 5 分的 {int((dlt < -5).sum())} 个，下降 1–5 分的 {int(((dlt >= -5) & (dlt < -1)).sum())} 个，"
     f"±1 分以内的 {int((np.abs(dlt) <= 1).sum())} 个，上升超过 1 分的 {int((dlt > 1).sum())} 个。",
     f"- 下降最多的 10 % 单元（{max(1, len(dlt) // 10)} 个）占了全部净损失的 {100 * np.sort(dlt)[:max(1, len(dlt) // 10)].sum() / dlt.sum():.0f} %。"]
for j, nm in ((2, "共有偏移 |o_u|"), (3, "各设备偏移的平均 |δ|"), (4, "各设备偏移的最大 |δ|")):
    rk = lambda v: np.argsort(np.argsort(v))
    rho = np.corrcoef(rk(R[:, j]), rk(dlt))[0, 1]
    hi = R[:, j] >= np.percentile(R[:, j], 75)
    lo = R[:, j] <= np.percentile(R[:, j], 25)
    L.append(f"- 和{nm}的秩相关 {rho:+.2f}；{nm}最大的四分之一单元 M6 − B2 = {dlt[hi].mean():+.2f}，最小的四分之一 {dlt[lo].mean():+.2f}"
             f"（分界 {np.percentile(R[:, j], 25):.2f} / {np.percentile(R[:, j], 75):.2f} kHz）。")
L += ["", "## 按测试接收机（三个种子、四天平均）", "", "| 折 | 接收机 | B2 | B2 + M6 | 差 | 共有偏移 |o| 的四天平均（kHz） | 各设备偏移最大值的四天平均（kHz） |", "|---|---|---|---|---|---|---|"]
for k in range(4):
    for r in range(3 * k, 3 * k + 3):
        sel = [x for x in ROWS if x[1] == k and x[2] // 10 == r]
        L.append(f"| {k} | {MS_RX[r]} | {np.mean([x[4] for x in sel]):.2f} | {np.mean([x[5] for x in sel]):.2f} | {np.mean([x[5] - x[4] for x in sel]):+.2f} | "
                 f"{np.mean([x[6] for x in sel]):.2f} | {np.mean([x[8] for x in sel]):.2f} |")
L += ["", "## 按设备（CR + CRD，三个种子）", "", "| 设备 | B2 | B2 + M6 | 差 | 训练中心 μ_c（第 0 折，kHz） |", "|---|---|---|---|---|"]
for c in range(6):
    L.append(f"| {c} | {100 * DEV[c, 1] / DEV[c, 0]:.2f} | {100 * DEV[c, 2] / DEV[c, 0]:.2f} | {100 * (DEV[c, 2] - DEV[c, 1]) / DEV[c, 0]:+.2f} | {MU[0][c]:.2f} |")
L += ["", f"## B2 对、M6 错的窗口（{int(CONF.sum())} 个）被 M6 判成了谁；反过来 B2 错、M6 对的有 {int(CONF_R.sum())} 个", "",
      "| 真实设备 \\ M6 判成 | " + " | ".join(str(c) for c in range(6)) + " |", "|---|" + "---|" * 6]
for c in range(6):
    L.append(f"| {c} | " + " | ".join(str(int(v)) for v in CONF[c]) + " |")
mu0 = np.array([MU[0][c] for c in range(6)])
near = sum(int(CONF[c, int(np.argsort(np.abs(mu0 - mu0[c]))[1])]) for c in range(6))
L += ["", f"- 其中判给训练中心最近的那台设备的有 {near} 个（{100 * near / max(1, CONF.sum()):.0f} %；随机时约 20 %）。"]
if B0R:
    b = np.array([(x[3], x[4]) for x in B0R])
    p = np.array([(x[4], x[5]) for x in ROWS if x[0] == 2023])
    L += ["", "## 种子 2023：同样的单元上，B0 加 M6 和 B2 加 M6", "",
          f"- B0 + M6 − B0：平均 {np.mean(b[:, 1] - b[:, 0]):+.2f}（{len(b)} 个单元；下降超过 1 分的 {int((b[:, 1] - b[:, 0] < -1).sum())} 个，上升超过 1 分的 {int((b[:, 1] - b[:, 0] > 1).sum())} 个）。",
          f"- B2 + M6 − B2：平均 {np.mean(p[:, 1] - p[:, 0]):+.2f}（下降超过 1 分的 {int((p[:, 1] - p[:, 0] < -1).sum())} 个，上升超过 1 分的 {int((p[:, 1] - p[:, 0] > 1).sum())} 个）。",
          f"- 各单元的准确率：B0 {b[:, 0].mean():.2f}，B0 + M6 {b[:, 1].mean():.2f}，B2 {p[:, 0].mean():.2f}，B2 + M6 {p[:, 1].mean():.2f}。"]
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
