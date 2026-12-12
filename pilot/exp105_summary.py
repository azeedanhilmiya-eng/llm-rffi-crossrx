"""exp105_summary.py (2026-12-09): experiment 105, the four external baselines (FAN, IB-RFF, WaveMLP, ASKNet) on WiFi_RFFI
20240517 under the authors' flat-fading protocol (wifirffi_bl.py), 5 seeds x 5 training receivers. Report only (registered):
20 cross-receiver cells / Fig. 8's 8 cells (train Rx2-5 -> test Rx1, train Rx1, 2, 4, 5 -> test Rx3) / the 4 test-Rx1 cells,
mean over the 5 seeds; same-receiver accuracy as a sanity check. IB-RFF: every alpha, and per (receiver, seed) the alpha with
the lowest validation NLL ("val-selected"). Reference rows: our models (experiments 87, 88, 102, 103) and Fig. 8 of the paper.
usage: python3 -E exp105_summary.py <exp105 dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d = sys.argv[1]
RXS = [1, 2, 3, 4, 5]
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CROSS = [(r, t) for r in RXS for t in RXS if r != t]
RX1 = [c for c in FIG8 if c[1] == 1]
J = {}
for f in glob.glob(os.path.join(d, "wrbl_*.json")):
    m = re.match(r"wrbl_(fan|ibrff|wavemlp|asknet)_tr(\d)(?:_a([0-9.]+))?_s(\d)\.json$", os.path.basename(f))
    assert m, f
    J[m.group(1), m.group(3), int(m.group(2)), int(m.group(4))] = json.load(open(f))


def table(get):
    """get(r, s) -> json or None; -> (20 cells, 8 cells, Rx1 cells, same-rx, number of runs)"""
    acc, same, n = {}, [], 0
    for r in RXS:
        for s in range(5):
            j = get(r, s)
            if j is None:
                continue
            n += 1
            for t in RXS:
                if t == r:
                    same.append(j["results"][str(t)]["acc"])
                else:
                    acc.setdefault((r, t), []).append(j["results"][str(t)]["acc"])
    if not acc:
        return None
    m = lambda cells: np.mean([np.mean(acc[c]) for c in cells if c in acc])
    return m(CROSS), m(FIG8), m(RX1), float(np.mean(same)), n, {c: np.mean(v) for c, v in acc.items()}


L = ["# 实验 105：四个外部基线在 WiFi_RFFI 20240517 上（作者协议，5 个种子）", "",
     "| 模型 | 运行数 | 20 格 | 图 8 的 8 格 | 测 Rx1 的 4 格 | 同接收机 |", "|---|---|---|---|---|---|"]
ROWS = []
for name, key in (("FAN", "fan"), ("WaveMLP", "wavemlp"), ("ASKNet", "asknet")):
    ROWS.append((name, table(lambda r, s, k=key: J.get((k, None, r, s)))))
ALPHAS = sorted({k[1] for k in J if k[0] == "ibrff"}, key=float)
for al in ALPHAS:
    ROWS.append((f"IB-RFF α = {al}", table(lambda r, s, al=al: J.get(("ibrff", al, r, s)))))


def val_sel(r, s):
    c = [J[k] for k in J if k[0] == "ibrff" and k[2] == r and k[3] == s]
    return min(c, key=lambda j: j["val_nll"]) if c else None


ROWS.append(("IB-RFF（按验证 NLL 选 α）", table(val_sel)))
for name, t in ROWS:
    if t is None:
        L.append(f"| {name} | 0 | — | — | — | — |")
    else:
        L.append(f"| {name} | {t[4]} | {t[0]:.2f} | {t[1]:.2f} | {t[2]:.2f} | {t[3]:.2f} |")
if any(k[0] == "ibrff" for k in J):
    picks = {}
    for r in RXS:
        for s in range(5):
            j = val_sel(r, s)
            if j is not None:
                picks[str(j["args"]["alpha"])] = picks.get(str(j["args"]["alpha"]), 0) + 1
    L += ["", "按验证 NLL 选出的 α 的次数：" + "，".join(f"{k} × {v}" for k, v in sorted(picks.items(), key=lambda kv: float(kv[0])))]
L += ["", "## 对照（同一协议、同一划分）", "",
      "| 模型 | 20 格 | 8 格 | 测 Rx1 的 4 格 |", "|---|---|---|---|",
      "| 我们的 B0（不去频偏，实验 87） | 61.02 | 62.64 | — |",
      "| 我们的 B2（不去频偏，实验 87） | 61.28 | 60.61 | — |",
      "| 我们的 B0 / B2 只去频偏（实验 88） | 84.78 / 88.96 | 77.55 / 80.44 | 65.38 / 66.00 |",
      "| 我们的 B0 / B2 + M6（实验 102） | 92.37 / 89.89 | 91.90 / 89.04 | 91.14 / 87.06 |",
      "| 我们的 B0 / B2 + M6t（实验 103 补跑） | 91.72 / 92.84 | 87.83 / 91.84 | 81.71 / 86.36 |",
      "| 作者图 8：DV / LSTM / Transformer / RD（RD 等用了测试接收机上的参考设备） | — | 54.1 / 66.0 / 68.1 / 87.2 | — |",
      "", "最差的 3 格（20 格中）："]
for name, t in ROWS:
    if t is not None:
        worst = sorted(t[5].items(), key=lambda kv: kv[1])[:3]
        L.append(f"- {name}：" + "，".join(f"Rx{r}→Rx{c} {v:.1f}" for (r, c), v in worst))
fails = [f for f in glob.glob(os.path.join(d, "wrbl_*.log")) if not os.path.exists(f[:-4] + ".json")]
L += ["", f"没有 json 的运行：{len(fails)}" + ("（" + "，".join(os.path.basename(f) for f in sorted(fails)[:8]) + "）" if fails else "")]
print("\n".join(L))
