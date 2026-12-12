"""exp100_summary.py (2026-12-08): summarise experiment 100 (hierarchical drift CFO evidence, dmc_h.py) from the h_*.json
files of exp100_wisig.py, against the registered criterion (千问实验记录.md, 实验 100 事先登记):
  main: CFO-removed B2 + H, 4-fold mean CR >= 93.11 and CRD >= 92.41 (original B2 - 0.5), and H >= A on both.
usage: python3 -E exp100_summary.py <runs_exp100 dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d = sys.argv[1]
CONDS = ("seen_same", "seen_d34", "CR", "CRD")
# original (no CFO removal) per fold, experiment 82 table (B0, B2 = B0 + M2), seed 2023
ORIGF = {"B0": [(93.42, 91.22), (85.69, 86.22), (93.71, 90.84), (89.68, 84.07)],
         "B2": [(96.10, 95.03), (87.30, 89.94), (97.46, 97.30), (93.60, 89.39)]}
L = []
for sub in ("cfr2", "shrink"):
    R = {}
    for f in sorted(glob.glob(os.path.join(d, sub, "h_*.json"))):
        t = os.path.basename(f)
        arm = "B2" if t.startswith("h_smallP") else "B0"
        fold = int(re.search(r"_r(\d)_s2023", t).group(1))
        R[arm, fold] = json.load(open(f))
    if not R:
        continue
    L += [f"## {sub}", "", "| 模型 | 折 | 条件 | 骨干 | A | H | H − A | τ_rx | D |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in ("B0", "B2"):
        folds = sorted(k[1] for k in R if k[0] == arm)
        for fo in folds:
            J = R[arm, fo]
            for c in CONDS:
                x = J["cond"][c]
                L.append(f"| {arm} | {fo} | {c} | {x['backbone']:.2f} | {x['A']:.2f} | {x['H']:.2f} | {x['H'] - x['A']:+.2f} | "
                         f"{J['params']['tau_rx']:.2f} | {J['params']['D']:.2f} |")
    L += ["", "| 模型 | 折数 | 条件 | 骨干 | A | H | 原骨干（不去频偏，同样的折） |", "|---|---|---|---|---|---|---|"]
    for arm in ("B0", "B2"):
        folds = sorted(k[1] for k in R if k[0] == arm)
        if not folds:
            continue
        for c in CONDS:
            m = {v: np.mean([R[arm, fo]["cond"][c][v] for fo in folds]) for v in ("backbone", "A", "H")}
            o = None if c not in ("CR", "CRD") else np.mean([ORIGF[arm][fo][0 if c == "CR" else 1] for fo in folds])
            L.append(f"| {arm} | {len(folds)} | {c} | {m['backbone']:.2f} | {m['A']:.2f} | {m['H']:.2f} | {'' if o is None else f'{o:.2f}'} |")
    if sub == "cfr2" and all(("B2", fo) in R for fo in range(4)):
        h = {c: np.mean([R["B2", fo]["cond"][c]["H"] for fo in range(4)]) for c in ("CR", "CRD")}
        a = {c: np.mean([R["B2", fo]["cond"][c]["A"] for fo in range(4)]) for c in ("CR", "CRD")}
        ok = h["CR"] >= 93.11 and h["CRD"] >= 92.41 and h["CR"] >= a["CR"] and h["CRD"] >= a["CRD"]
        L += ["", f"主判据：B2 + H 4 折平均 CR {h['CR']:.2f}（门槛 93.11，A {a['CR']:.2f}），CRD {h['CRD']:.2f}（门槛 92.41，A {a['CRD']:.2f}）→ "
              + ("满足" if ok else "不满足")]
    L.append("")
print("\n".join(L))
