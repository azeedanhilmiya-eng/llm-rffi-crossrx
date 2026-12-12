"""exp88_compare.py (2026-12-08): experiment 88 (CFO removed) vs experiment 87, as registered in 千问实验记录.md.
  P1: B0 mean over the 8 cross cells with Rx5 as training or test receiver, exp88 - exp87 (support if >= +10 points);
  P2: B0 mean over the 20 cross cells, exp88 - exp87, with the number of cells up / down;
  P3: B0 per-device accuracy by |CFO change| between training and test receiver (bins as in the exp87 follow-up);
  also: the authors' Fig. 8 cells with DV / LSTM / Transformer / RD (read from the PDF) and our B0 / B2; B2 - B0 in exp88.
usage: python3 -E exp88_compare.py <exp87 json dir> <exp88 json dir> <cfo_matrix.npz> <out md>
"""
import glob
import json
import os
import sys

import numpy as np

d87, d88, cfz, out = sys.argv[1:5]
assert not os.path.exists(out), f"{out} exists: not overwritten"
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]


def load(d):
    acc, pc = np.full((2, 5, 5, 5), np.nan), np.full((2, 5, 5, 5, 10), np.nan)
    n = 0
    for f in glob.glob(os.path.join(d, "wr_*.json")):
        j = json.load(open(f))
        a = j["args"]
        if a.get("max_steps"):
            continue
        k = 0 if a["arm"] == "T" else 1
        n += 1
        for t in range(1, 6):
            acc[k, a["train_rx"] - 1, t - 1, a["seed"]] = j["results"][str(t)]["acc"]
            pc[k, a["train_rx"] - 1, t - 1, a["seed"]] = [j["results"][str(t)]["per_class"][f"dev{x}"] for x in DEVS]
    return acc, pc, n


A7, P7, n7 = load(d87)
A8, P8, n8 = load(d88)
M7, M8 = np.nanmean(A7, 3), np.nanmean(A8, 3)
cross = [(r, t) for r in range(5) for t in range(5) if r != t]
rx5 = [(r, t) for r, t in cross if r == 4 or t == 4]
L = ["# 实验 88（去频偏）对实验 87", "", f"- 结果文件：实验 87 {n7} / 50，实验 88 {n8} / 50", ""]
b7 = np.mean([M7[0, r, t] for r, t in rx5]); b8 = np.mean([M8[0, r, t] for r, t in rx5])
L += [f"- P1（Rx5 作训练或测试的 8 格，B0）：实验 87 {b7:.2f} → 实验 88 {b8:.2f}，差 {b8 - b7:+.2f}"
      f"（判据 ≥ +10：{'满足' if b8 - b7 >= 10 else '不满足'}）"]
g7 = np.mean([M7[0, r, t] for r, t in cross]); g8 = np.mean([M8[0, r, t] for r, t in cross])
dd = np.array([M8[0, r, t] - M7[0, r, t] for r, t in cross])
L += [f"- P2（20 格，B0）：{g7:.2f} → {g8:.2f}，差 {g8 - g7:+.2f}；升 {int((dd > 0).sum())} 格、降 {int((dd < 0).sum())} 格，最小 {dd.min():+.2f}"]
for nm, k in (("B2", 1),):
    h7 = np.mean([M7[k, r, t] for r, t in cross]); h8 = np.mean([M8[k, r, t] for r, t in cross])
    L += [f"- {nm}（20 格）：{h7:.2f} → {h8:.2f}，差 {h8 - h7:+.2f}"]
d2 = np.array([M8[1, r, t] - M8[0, r, t] for r, t in cross])
ds = np.array([A8[1, r, t, s] - A8[0, r, t, s] for r, t in cross for s in range(5)])
L += [f"- 实验 88 里 B2 − B0（20 格）：均值 {d2.mean():+.2f}，正 {int((d2 > 0).sum())}、负 {int((d2 < 0).sum())}；逐种子 100 对正 {int((ds > 0).sum())}、负 {int((ds < 0).sum())}", ""]
# P3
M = np.load(cfz)["M"]
L += ["## P3：B0 每台设备准确率按 |频偏变化| 分组", "", "| \\|频偏变化\\| | 格数 | 实验 87 | 实验 88 |", "|---|---|---|---|"]
rows = []
for r, t in cross:
    p7, p8 = np.nanmean(P7[0, r, t], 0), np.nanmean(P8[0, r, t], 0)
    for k in range(10):
        rows.append((abs(M[t, k] - M[r, k]), p7[k], p8[k]))
R = np.array(rows)
for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 40)):
    m = (R[:, 0] >= lo) & (R[:, 0] < hi)
    L.append(f"| {lo}–{hi} kHz | {int(m.sum())} | {R[m, 1].mean():.1f} | {R[m, 2].mean():.1f} |")
# Fig 8
FIG = {(2, 1): (46.1, 50.7, 54.7, 83.6), (3, 1): (37.8, 56.4, 71.5, 93.3), (4, 1): (36.2, 59.3, 54.3, 71.2), (5, 1): (35.3, 54.1, 52.7, 83.0),
       (1, 3): (40.9, 67.3, 83.3, 89.5), (2, 3): (79.2, 72.0, 74.9, 88.9), (4, 3): (83.0, 93.8, 86.4, 98.5), (5, 3): (74.0, 74.1, 67.2, 89.8)}
L += ["", "## 作者图 8 的 8 格（5 个种子平均）", "",
      "| 训练 → 测试 | DV | LSTM* | Transformer* | RD* | B0（87） | B2（87） | B0 去频偏（88） | B2 去频偏（88） |", "|---|---|---|---|---|---|---|---|---|"]
cols = np.zeros((8, 8))
for i, ((r, t), v) in enumerate(FIG.items()):
    ours = (M7[0, r - 1, t - 1], M7[1, r - 1, t - 1], M8[0, r - 1, t - 1], M8[1, r - 1, t - 1])
    cols[i] = list(v) + list(ours)
    L.append(f"| Rx{r} → Rx{t} | " + " | ".join(f"{x:.1f}" for x in cols[i]) + " |")
L.append("| **平均** | " + " | ".join(f"**{x:.1f}**" for x in cols.mean(0)) + " |")
L += ["", "（* = 用参考设备 Dev2 在测试接收机上的包；DV 和我们都不用。作者数从 arXiv v3 PDF 的矢量图读出，误差约 ±0.3。）", ""]
L += ["## 实验 88 全部 5 × 5（5 个种子平均；* = 同接收机）", ""]
for k, nm in ((0, "B0"), (1, "B2")):
    L += [f"### {nm}", "", "| 训练 \\ 测试 | Rx1 | Rx2 | Rx3 | Rx4 | Rx5 | 其他 4 台平均 |", "|---|---|---|---|---|---|---|"]
    for r in range(5):
        oth = np.mean([M8[k, r, t] for t in range(5) if t != r])
        L.append(f"| Rx{r + 1} | " + " | ".join(f"{M8[k, r, t]:.1f}" + ("*" if t == r else "") for t in range(5)) + f" | {oth:.2f} |")
    L.append("")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
