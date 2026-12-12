"""exp104_summary.py (2026-12-08): experiment 104, held-out check of M6 (no tail) on WiSig ManySig seed 2023 and ManyRx seed
2024, original B0 / B2 vs + M6, 4 folds; registered readings: "does not hurt" if M6's CR and CRD >= original - 0.5,
"improves" if both are above the original.
usage: python3 -E exp104_summary.py <exp104 dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d = sys.argv[1]
L = ["# 实验 104：M6（不加尾）的留出检验", ""]
verdict = {}
for name, folder, ds, seed in (("ManySig 种子 2023", "ManySig_s2023", "ManySig", 2023), ("ManyRx 种子 2024", "ManyRx_s2024", "ManyRx", 2024)):
    L += [f"## {name}", "", "| 模型 | 折 | 原模型 CR / CRD | + M6 CR / CRD | 差 |", "|---|---|---|---|---|"]
    for arm, a in (("B0", "T"), ("B2", "P")):
        R = {}
        for f in glob.glob(os.path.join(d, folder, f"small{a}_{ds}_d64_noaug*_r*_s{seed}.json")):
            kind = "m6" if "_cfob_" in f else "plain"
            r = int(re.search(r"_r(\d)_s\d+\.json$", f).group(1))
            c = list(json.load(open(f))["res"].values())[0]["cond"]
            R[kind, r] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
        folds = sorted(r for (k, r) in R if k == "m6" and ("plain", r) in R)
        for r in folds:
            p, m = R["plain", r], R["m6", r]
            L.append(f"| {arm} | {r} | {p[0]:.2f} / {p[1]:.2f} | {m[0]:.2f} / {m[1]:.2f} | {m[0] - p[0]:+.2f} / {m[1] - p[1]:+.2f} |")
        if folds:
            p = np.mean([R["plain", r] for r in folds], 0)
            m = np.mean([R["m6", r] for r in folds], 0)
            ok = m[0] >= p[0] - 0.5 and m[1] >= p[1] - 0.5
            up = m[0] > p[0] and m[1] > p[1]
            verdict[name, arm] = (len(folds), ok, up)
            L.append(f"| **{arm} 平均（{len(folds)} 折）** | | **{p[0]:.2f} / {p[1]:.2f}** | **{m[0]:.2f} / {m[1]:.2f}** | **{m[0] - p[0]:+.2f} / {m[1] - p[1]:+.2f}**"
                     f"（{'涨' if up else ('不伤' if ok else '伤')}） |")
    L.append("")
L += ["## 判读", ""] + [f"- {n} {a}：{k} 折，{'涨' if up else ('不伤' if ok else '伤（低于原模型 − 0.5）')}" for (n, a), (k, ok, up) in verdict.items()]
print("\n".join(L))
