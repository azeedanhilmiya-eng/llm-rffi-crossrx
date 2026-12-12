"""exp102w_summary.py (2026-12-08): experiment 102, WiFi_RFFI part (wifirffi_run5.py --cfob; 5 seeds x 5 training receivers),
against the registered criterion: B2 + M6 mean over the authors' 8 Fig. 8 cells >= 86.25 (and >= 86.75 for "improves").
References: experiment 87 (no CFO removal), 88 (full removal), 101 A' (full removal + drift-box evidence), Fig. 8 readings.
usage: python3 -E exp102w_summary.py <exp102w dir>
"""
import glob
import json
import os
import sys

import numpy as np

d = sys.argv[1]
RXS = [1, 2, 3, 4, 5]
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CROSS = [(r, t) for r in RXS for t in RXS if r != t]
ACC = {}
for f in sorted(glob.glob(os.path.join(d, "wr_*_cfob_s*.json"))):
    J = json.load(open(f))
    arm = "B2" if J["args"]["arm"] == "P" else "B0"
    r, s = J["args"]["train_rx"], J["args"]["seed"]
    for t in RXS:
        ACC.setdefault((arm, r, t), {})[s] = J["results"][str(t)]["acc"]
REF = {"B0": {"实验 87（不去频偏）": (61.02, 62.64), "实验 88（去频偏）": (84.78, 77.55), "实验 101 A'（去频偏 + 漂移框证据）": (89.45, 84.09)},
       "B2": {"实验 87（不去频偏）": (61.28, 60.61), "实验 88（去频偏）": (88.96, 80.44), "实验 101 A'（去频偏 + 漂移框证据）": (93.05, 86.74)}}
L = ["# 实验 102 WiFi_RFFI 部分：M6（作者协议，5 个种子平均）", ""]
for arm in ("B0", "B2"):
    n = [len(ACC.get((arm, r, t), {})) for r, t in CROSS]
    if not any(n):
        continue
    m = lambda cells: np.mean([np.mean(list(ACC[arm, r, t].values())) for r, t in cells if (arm, r, t) in ACC])
    L += [f"## {arm}（每格种子数 {min(n)}–{max(n)}）", "", "| 设置 | 20 格 | 图 8 的 8 格 | 测 Rx1 的 4 格 |", "|---|---|---|---|"]
    for k, v in REF[arm].items():
        L.append(f"| {k} | {v[0]:.2f} | {v[1]:.2f} | |")
    L.append(f"| **+ M6（本实验）** | {m(CROSS):.2f} | {m(FIG8):.2f} | {m([c for c in FIG8 if c[1] == 1]):.2f} |")
    if arm == "B2" and min(n) == 5:
        v8 = m(FIG8)
        L += ["", f"判据（8 格 ≥ 86.25）：{'满足' if v8 >= 86.25 else '不满足'}；\"涨\"（≥ 86.75）：{'是' if v8 >= 86.75 else '否'}"]
    L += ["", "| 训练 → 测试 | " + " | ".join(f"s{s}" for s in range(5)) + " | 平均 |", "|---|---|---|---|---|---|---|"]
    for r, t in FIG8:
        v = ACC.get((arm, r, t), {})
        L.append(f"| Rx{r} → Rx{t} | " + " | ".join(f"{v[s]:.1f}" if s in v else "—" for s in range(5)) + f" | {np.mean(list(v.values())):.1f} |" if v else f"| Rx{r} → Rx{t} | — |")
    L.append("")
L += ["图 8 读数（8 格平均）：DV 54.1、LSTM 66.0、Transformer 68.1、RD 87.2（RD、LSTM、Transformer 用了测试接收机上的参考设备 Dev2）。"]
print("\n".join(L))
