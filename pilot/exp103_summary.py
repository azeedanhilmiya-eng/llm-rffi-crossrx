"""exp103_summary.py (2026-12-08): experiment 103 (M6t = M6 + heavy tail) against its registered readings.
WiSig parts: A ManyRx seed 2023 (+ M6t; references: original from experiment 82's table, M6 from experiment 102),
C ManySig seed 2023 and D ManyRx seed 2024 (held out: original B0 / B2 and + M6t, all run in experiment 103).
WiFi_RFFI part B: 20 cells / Fig. 8's 8 cells / the 4 test-Rx1 cells, vs M6 (experiment 102) and A' (experiment 101).
usage: python3 -E exp103_summary.py <exp103 dir> [<exp102 ManyRx dir>] [<exp102w dir>]
"""
import glob
import json
import os
import re
import sys

import numpy as np

d = sys.argv[1]
d102 = sys.argv[2] if len(sys.argv) > 2 else None
d102w = sys.argv[3] if len(sys.argv) > 3 else None
ORIG2023 = {"B0": [(93.42, 91.22), (85.69, 86.22), (93.71, 90.84), (89.68, 84.07)],
            "B2": [(96.10, 95.03), (87.30, 89.94), (97.46, 97.30), (93.60, 89.39)]}


def cond(p):
    return list(json.load(open(p))["res"].values())[0]["cond"]


def collect(folder, pat):
    out = {}
    for f in glob.glob(os.path.join(folder, pat)):
        r = int(re.search(r"_r(\d)_s\d+\.json$", f).group(1))
        c = cond(f)
        out[r] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
    return out


L = ["# 实验 103：频偏分支加厚尾（M6t）", ""]
for key, folder, seed, ds in (("A ManyRx 种子 2023（同数据）", "ManyRx_s2023", 2023, "ManyRx"),
                              ("C 留出：ManySig 种子 2023", "ManySig_s2023", 2023, "ManySig"),
                              ("D 留出：ManyRx 种子 2024", "ManyRx_s2024", 2024, "ManyRx")):
    L += [f"## {key}", "", "| 模型 | 折数 | 原模型 CR / CRD | + M6（实验 102） | + M6t | M6t − 原 |", "|---|---|---|---|---|---|"]
    for arm, a in (("B0", "T"), ("B2", "P")):
        m6t = collect(os.path.join(d, folder), f"small{a}_{ds}_d64_noaug*_cfobt5_r*_s{seed}.json")
        if seed == 2023 and ds == "ManyRx":
            orig = {r: ORIG2023[arm][r] for r in range(4)}
            m6 = collect(d102, f"small{a}_{ds}_d64_noaug*_cfob_r*_s{seed}.json") if d102 else {}
        else:
            orig = {r: v for r, v in collect(os.path.join(d, folder), f"small{a}_{ds}_d64_noaug*_r*_s{seed}.json").items()}
            orig = {r: v for r, v in orig.items()}
            m6 = {}
        # keep only the plain runs in orig (the glob above also matches _cfobt5 files)
        if not (seed == 2023 and ds == "ManyRx"):
            orig = {}
            for f in glob.glob(os.path.join(d, folder, f"small{a}_{ds}_d64_noaug*_r*_s{seed}.json")):
                if "_cfob" in f:
                    continue
                r = int(re.search(r"_r(\d)_s\d+\.json$", f).group(1))
                c = cond(f)
                orig[r] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
        folds = sorted(set(m6t) & set(orig))
        if not folds:
            L.append(f"| {arm} | 0 | — | — | — | — |")
            continue
        mo = np.mean([orig[r] for r in folds], 0)
        mt = np.mean([m6t[r] for r in folds], 0)
        m6s = f"{np.mean([m6[r] for r in folds], 0)[0]:.2f} / {np.mean([m6[r] for r in folds], 0)[1]:.2f}" if m6 and all(r in m6 for r in folds) else "—"
        L.append(f"| {arm} | {len(folds)} | {mo[0]:.2f} / {mo[1]:.2f} | {m6s} | {mt[0]:.2f} / {mt[1]:.2f} | {mt[0] - mo[0]:+.2f} / {mt[1] - mo[1]:+.2f} |")
        L.append("|  | 逐折 M6t − 原 | " + "；".join(f"{r}: {m6t[r][0] - orig[r][0]:+.2f} / {m6t[r][1] - orig[r][1]:+.2f}" for r in folds) + " | | | |")
    L.append("")
# WiFi_RFFI
RXS = [1, 2, 3, 4, 5]
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CROSS = [(r, t) for r in RXS for t in RXS if r != t]


def wifi(folder, tagP, tagT):
    acc = {}
    for arm, tg in (("B2", tagP), ("B0", tagT)):
        for r in RXS:
            for s in range(5):
                p = os.path.join(folder, tg.format(r=r, s=s))
                if not os.path.exists(p):
                    continue
                J = json.load(open(p))
                for t in RXS:
                    if t != r:
                        acc.setdefault((arm, r, t), []).append(J["results"][str(t)]["acc"])
    return acc


W = {"M6t": wifi(os.path.join(d, "wifi"), "wr_P_tr{r}_pk9sr3-20_osup_cfobt5_s{s}.json", "wr_T_tr{r}_cfobt5_s{s}.json")}
if d102w:
    W["M6"] = wifi(d102w, "wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.json", "wr_T_tr{r}_cfob_s{s}.json")
REF = {"B0": "A' 89.45 / 84.09 / 75.27；原 B0 61.02 / 62.64", "B2": "A' 93.05 / 86.74 / 76.99；原 B2 61.28 / 60.61"}
L += ["## B WiFi_RFFI（5 个种子平均；20 格 / 8 格 / 测 Rx1 的 4 格）", ""]
for arm in ("B0", "B2"):
    for name, A in W.items():
        n = [len(A.get((arm, r, t), [])) for r, t in CROSS]
        if not any(n):
            continue
        m = lambda cells: np.mean([np.mean(A[arm, r, t]) for r, t in cells if (arm, r, t) in A])
        L.append(f"- {arm} + {name}（每格种子 {min(n)}–{max(n)}）：{m(CROSS):.2f} / {m(FIG8):.2f} / {m([c for c in FIG8 if c[1] == 1]):.2f}；"
                 f"最差的 3 格 " + "，".join(f"Rx{r}→Rx{t} {np.mean(A[arm, r, t]):.1f}" for r, t in sorted(CROSS, key=lambda c: np.mean(A.get((arm,) + c, [100])))[:3]))
    L.append(f"  - 对照：{REF[arm]}")
L += ["", "读法（事先定）：WiFi_RFFI B2 + M6t 20 格 ≥ 92.55、8 格 ≥ 86.25；留出 C、D 上 B2 + M6t 两项都不低于原 B2 − 0.5 算不伤，高于原 B2 算涨。"]
print("\n".join(L))
