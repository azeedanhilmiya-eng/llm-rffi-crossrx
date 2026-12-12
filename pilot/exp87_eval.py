"""exp87_eval.py (2026-12-08): summary of experiment 87 (WiFi_RFFI 20240517, authors' flat-fading protocol; B0 = arm T,
B2 = arm P) from the run jsons, as registered in 千问实验记录.md:
  main table: test Rx1 and Rx3 x training Rx1..Rx5 (the authors' Fig. 8 cells), train != test: 8 cells, mean of 5 seeds;
  also: per training receiver the mean over its 4 other receivers; the 20 cross-receiver cells' grand mean;
  B2 - B0 paired per (train rx, test rx, seed) on the same split: mean, number of positive / negative cells (cell = mean
  over seeds), and per-seed sign counts.
usage: python3 -E exp87_eval.py <dir with the jsons> <out md>
"""
import glob
import json
import os
import sys

import numpy as np

d, out = sys.argv[1], sys.argv[2]
assert not os.path.exists(out), f"{out} exists: not overwritten"
R = {}
for f in glob.glob(os.path.join(d, "wr_*.json")):
    j = json.load(open(f))
    a = j["args"]
    if a.get("max_steps"):
        continue
    R[(a["arm"], a["train_rx"], a["seed"])] = j
arms, rxs, seeds = ["T", "P"], [1, 2, 3, 4, 5], [0, 1, 2, 3, 4]
miss = [(m, r, s) for m in arms for r in rxs for s in seeds if (m, r, s) not in R]
acc = np.full((2, 5, 5, 5), np.nan)   # arm, train rx, test rx, seed
for (m, r, s), j in R.items():
    for t in rxs:
        acc[arms.index(m), r - 1, t - 1, s] = j["results"][str(t)]["acc"]
L = [f"# 实验 87 汇总（WiFi_RFFI 20240517，作者平坦衰落协议）", "",
     f"- 结果文件 {len(R)} / 50；缺：{miss if miss else '无'}", ""]
mean = np.nanmean(acc, 3)
sd = np.nanstd(acc, 3)
L += ["## 作者图 8 的格子（测试 Rx1、Rx3；5 个种子平均 ± 标准差）", "",
      "| 训练 | 测试 | B0 | B2 | B2 − B0 |", "|---|---|---|---|---|"]
for t in (1, 3):
    for r in rxs:
        tag = "（同接收机）" if r == t else ""
        L.append(f"| Rx{r} | Rx{t}{tag} | {mean[0, r-1, t-1]:.2f} ± {sd[0, r-1, t-1]:.2f} | {mean[1, r-1, t-1]:.2f} ± {sd[1, r-1, t-1]:.2f} | "
                 f"{mean[1, r-1, t-1] - mean[0, r-1, t-1]:+.2f} |")
cells8 = [(r, t) for t in (1, 3) for r in rxs if r != t]
m8 = [np.mean([mean[k, r - 1, t - 1] for r, t in cells8]) for k in (0, 1)]
L += ["", f"8 个跨接收机格子平均：B0 {m8[0]:.2f}，B2 {m8[1]:.2f}，差 {m8[1] - m8[0]:+.2f}", ""]
L += ["## 全部 5 × 5（行 = 训练接收机，列 = 测试接收机；5 个种子平均）", ""]
for k, nm in ((0, "B0"), (1, "B2")):
    L += [f"### {nm}", "", "| 训练 \\ 测试 | Rx1 | Rx2 | Rx3 | Rx4 | Rx5 | 其他 4 台平均 |", "|---|---|---|---|---|---|---|"]
    for r in rxs:
        oth = np.mean([mean[k, r - 1, t - 1] for t in rxs if t != r])
        L.append(f"| Rx{r} | " + " | ".join(f"{mean[k, r-1, t-1]:.1f}" + ("*" if t == r else "") for t in rxs) + f" | {oth:.2f} |")
    L.append("")
L.append("（* = 同接收机测试，即训练接收机上 20 % 的测试包）")
cells20 = [(r, t) for r in rxs for t in rxs if r != t]
diff = np.array([mean[1, r - 1, t - 1] - mean[0, r - 1, t - 1] for r, t in cells20])
g = [np.mean([mean[k, r - 1, t - 1] for r, t in cells20]) for k in (0, 1)]
ds = np.array([acc[1, r - 1, t - 1, s] - acc[0, r - 1, t - 1, s] for r, t in cells20 for s in seeds])
L += ["", "## 20 个跨接收机格子（事先定的判据）", "",
      f"- 总平均：B0 {g[0]:.2f}，B2 {g[1]:.2f}，差 {g[1] - g[0]:+.2f}",
      f"- 格子（种子平均后）配对差：均值 {diff.mean():+.2f}，正 {int((diff > 0).sum())}、负 {int((diff < 0).sum())}、零 {int((diff == 0).sum())}，"
      f"中位数 {np.median(diff):+.2f}，最小 {diff.min():+.2f}，最大 {diff.max():+.2f}",
      f"- 逐种子（100 对）：正 {int((ds > 0).sum())}、负 {int((ds < 0).sum())}；均值 {np.nanmean(ds):+.2f}",
      f"- 按种子的 20 格平均差：" + "、".join(f"s{s} {np.mean([acc[1, r-1, t-1, s] - acc[0, r-1, t-1, s] for r, t in cells20]):+.2f}" for s in seeds),
      f"- 判据（> 0 且多数格子为正）：{'满足' if diff.mean() > 0 and (diff > 0).sum() > (diff < 0).sum() else '不满足'}", ""]
be = {k: [R[key]["best_epoch"] for key in R if key[0] == k] for k in arms}
L += [f"- 最好轮次（中位数）：B0 {np.median(be['T']):.0f}，B2 {np.median(be['P']):.0f}"]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
