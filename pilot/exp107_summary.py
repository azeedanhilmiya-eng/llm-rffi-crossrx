"""exp107_summary.py (2026-12-09): the paper's tables after experiment 107 (written before any experiment 107 result).
Table 1 (stepwise): B0 -> + M2 (B2) -> + M6 (B2 + M6), WiSig 4-fold CR / CRD, three seeds x two subsets.
Table 2 (CFO handling on B2): raw input / CFO removal only / M6, on ManyRx 2023, ManySig 2023, ManyRx 2024.
Sources: ManyRx 2023 raw B0, B2 and CFO-removed B2 per fold from experiment 93's summary (exp93/exp93_summary.md);
B2 + M6 ManyRx 2023 from experiment 102 (runs_exp102/snap1/ManyRx); ManySig 2023 and ManyRx 2024 B0 / B2 / B2 + M6 from
experiment 104 (runs_exp104); everything else from experiment 107 (runs_exp107). Report only (no criterion).
usage: python3 -E exp107_summary.py <runs_exp107> <runs_exp104> <runs_exp102/snap1/ManyRx>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d107, d104, d102 = sys.argv[1:4]
MR23 = {"B0": [(93.42, 91.22), (85.69, 86.22), (93.71, 90.84), (89.68, 84.07)],
        "B2": [(96.10, 95.03), (87.30, 89.94), (97.46, 97.30), (93.60, 89.39)],
        "B2 只去频偏": [(95.27, 88.37), (85.15, 87.75), (94.80, 92.50), (89.97, 83.98)]}


def collect(folder, arm, ds, seed, kind):
    """kind plain | cfob -> {fold: (CR, CRD)}"""
    out = {}
    for f in glob.glob(os.path.join(folder, f"small{arm}_{ds}_d64_noaug*_r*_s{seed}.json")):
        if ("_cfob_" in f) != (kind == "cfob") or "_cfobt" in f:
            continue
        r = int(re.search(r"_r(\d)_s\d+\.json$", f).group(1))
        c = list(json.load(open(f))["res"].values())[0]["cond"]
        out[r] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
    return out


def avg(F):
    return tuple(np.mean([F[r] for r in sorted(F)], 0)) if len(F) == 4 else None


G = {}   # (subset, seed) -> {model: {fold: (CR, CRD)}}
G["ManyRx", 2023] = {"B0": dict(enumerate(MR23["B0"])), "B2": dict(enumerate(MR23["B2"])),
                     "B2 + M6": collect(d102, "P", "ManyRx", 2023, "cfob"), "B2 只去频偏": dict(enumerate(MR23["B2 只去频偏"]))}
for ds, seed, sub in (("ManySig", 2023, "ManySig_s2023"), ("ManyRx", 2024, "ManyRx_s2024")):
    G[ds, seed] = {"B0": collect(os.path.join(d104, sub), "T", ds, seed, "plain"),
                   "B2": collect(os.path.join(d104, sub), "P", ds, seed, "plain"),
                   "B2 + M6": collect(os.path.join(d104, sub), "P", ds, seed, "cfob"),
                   "B2 只去频偏": collect(os.path.join(d107, sub + "_cfr"), "P", ds, seed, "plain")}
for ds, seed in (("ManySig", 2024), ("ManySig", 2025), ("ManyRx", 2025)):
    sub = os.path.join(d107, f"{ds}_s{seed}")
    G[ds, seed] = {"B0": collect(sub, "T", ds, seed, "plain"), "B2": collect(sub, "P", ds, seed, "plain"),
                   "B2 + M6": collect(sub, "P", ds, seed, "cfob")}
f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}" if v is not None else "—"
L = ["# 论文表格（实验 107 补跑后）", "", "## 表 1：逐步加模块（WiSig，4 折平均 CR / CRD）", "",
     "| 子集 | 种子 | B0 | + M2（B2） | + M6（B2 + M6） | B2 + M6 − B0 |", "|---|---|---|---|---|---|"]
for ds in ("ManyRx", "ManySig"):
    rows = []
    for seed in (2023, 2024, 2025):
        m = {k: avg(v) for k, v in G[ds, seed].items()}
        rows.append(m)
        dlt = (m["B2 + M6"][0] - m["B0"][0], m["B2 + M6"][1] - m["B0"][1]) if m["B0"] and m["B2 + M6"] else None
        L.append(f"| {ds} | {seed} | {f2(m['B0'])} | {f2(m['B2'])} | {f2(m['B2 + M6'])} | " + (f"{dlt[0]:+.2f} / {dlt[1]:+.2f}" if dlt else "—") + " |")
    if all(r["B0"] and r["B2"] and r["B2 + M6"] for r in rows):
        mm = {k: tuple(np.mean([r[k] for r in rows], 0)) for k in ("B0", "B2", "B2 + M6")}
        L.append(f"| **{ds}** | **三种子平均** | **{f2(mm['B0'])}** | **{f2(mm['B2'])}** | **{f2(mm['B2 + M6'])}** | "
                 f"**{mm['B2 + M6'][0] - mm['B0'][0]:+.2f} / {mm['B2 + M6'][1] - mm['B0'][1]:+.2f}** |")
L += ["", "## 表 2：B2 骨干上的三种频偏处理（4 折平均 CR / CRD）", "",
      "| 子集 | 种子 | 原始输入 | 只去频偏 | M6 |", "|---|---|---|---|---|"]
for ds, seed in (("ManyRx", 2023), ("ManySig", 2023), ("ManyRx", 2024)):
    m = {k: avg(v) for k, v in G[ds, seed].items()}
    L.append(f"| {ds} | {seed} | {f2(m['B2'])} | {f2(m.get('B2 只去频偏'))} | {f2(m['B2 + M6'])} |")
L += ["", "WiFi_RFFI 图 8 的 8 格（实验 87、88、102）：原始输入 60.61，只去频偏 80.44，M6 89.04；B0 62.64。", "",
      "## 逐折（CR / CRD）", ""]
for (ds, seed), M in G.items():
    for k, F in M.items():
        L.append(f"- {ds} {seed} {k}：" + "；".join(f"{r}: {F[r][0]:.2f} / {F[r][1]:.2f}" for r in sorted(F)) + ("" if len(F) == 4 else f"（只有 {len(F)} 折）"))
print("\n".join(L))
