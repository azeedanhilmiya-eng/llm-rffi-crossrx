"""exp103c_summary.py (2026-12-09): experiment 103 supplement (user "还差的东西你一起跑了吧"), M6t = M6 + heavy tail, against the
readings registered in 千问实验记录.md before running.
  A  ManyRx seed 2023 (design data): + M6t vs the original (experiment 82's table) and M6 (experiment 102). B2 + M6t had already
     failed experiment 103's fold-0 rule; only B0 + M6t got fold 3.
  C  ManySig seed 2023 and D ManyRx seed 2024 (held out): + M6t vs experiment 104's originals (and experiment 104's M6). Per-backbone
     fold-0 rule: + M6t CRD < original - 2 or CR < original - 1 -> "没过" (folds 1-3 not run). With 4 folds: "不伤" if CR and CRD
     >= original - 0.5, "涨" if both above.
  B  WiFi_RFFI (same-data comparison): 20 cells / Fig. 8's 8 cells / the 4 test-Rx1 cells, + M6t vs M6 (experiment 102); registered
     bar for B2 + M6t: 20 cells >= 92.55 and 8 cells >= 86.25.
usage: python3 -E exp103c_summary.py <exp103 dir> <exp104 dir> <exp102 ManyRx dir> <exp102w dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d103, d104, d102, d102w = sys.argv[1:5]
ORIG2023 = {"B0": [(93.42, 91.22), (85.69, 86.22), (93.71, 90.84), (89.68, 84.07)],
            "B2": [(96.10, 95.03), (87.30, 89.94), (97.46, 97.30), (93.60, 89.39)]}


def cond(p):
    return list(json.load(open(p))["res"].values())[0]["cond"]


def collect(folder, a, ds, seed, kind):
    """kind: 'plain' | 'cfob' | 'cfobt5' -> {fold: (CR, CRD)}"""
    out = {}
    for f in glob.glob(os.path.join(folder, f"small{a}_{ds}_d64_noaug*_r*_s{seed}.json")):
        k = "cfobt5" if "_cfobt5_" in f else ("cfob" if "_cfob_" in f else "plain")
        if k != kind:
            continue
        r = int(re.search(r"_r(\d)_s\d+\.json$", f).group(1))
        c = cond(f)
        out[r] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
    return out


def fmt(v):
    return f"{v[0]:.2f} / {v[1]:.2f}"


L = ["# 实验 103 补跑：厚尾 M6t 剩下的部分", ""]
L += ["## A ManyRx 种子 2023（设计用过的数据）", "", "| 模型 | 折 | 原模型 | + M6（实验 102） | + M6t | M6t − 原 |", "|---|---|---|---|---|---|"]
for arm, a in (("B0", "T"), ("B2", "P")):
    mt = collect(os.path.join(d103, "ManyRx_s2023"), a, "ManyRx", 2023, "cfobt5")
    m6 = collect(d102, a, "ManyRx", 2023, "cfob")
    for r in sorted(mt):
        o = ORIG2023[arm][r]
        L.append(f"| {arm} | {r} | {fmt(o)} | {fmt(m6[r]) if r in m6 else '—'} | {fmt(mt[r])} | {mt[r][0] - o[0]:+.2f} / {mt[r][1] - o[1]:+.2f} |")
    if mt:
        fs = sorted(mt)
        o = np.mean([ORIG2023[arm][r] for r in fs], 0)
        t = np.mean([mt[r] for r in fs], 0)
        m = np.mean([m6[r] for r in fs], 0) if all(r in m6 for r in fs) else None
        L.append(f"| **{arm} 平均（{len(fs)} 折）** | | **{fmt(o)}** | {fmt(m) if m is not None else '—'} | **{fmt(t)}** | **{t[0] - o[0]:+.2f} / {t[1] - o[1]:+.2f}** |")
L += ["", "B2 + M6t 在实验 103 第 0 折已没过停止规则（CRD 89.61 < 93.03）。", ""]
VERDICT = {}
for key, folder, ds, seed in (("C 留出：ManySig 种子 2023", "ManySig_s2023", "ManySig", 2023), ("D 留出：ManyRx 种子 2024", "ManyRx_s2024", "ManyRx", 2024)):
    L += [f"## {key}", "", "| 模型 | 折 | 原模型 | + M6（实验 104） | + M6t | M6t − 原 |", "|---|---|---|---|---|---|"]
    for arm, a in (("B0", "T"), ("B2", "P")):
        orig = collect(os.path.join(d104, folder), a, ds, seed, "plain")
        m6 = collect(os.path.join(d104, folder), a, ds, seed, "cfob")
        mt = collect(os.path.join(d103, folder), a, ds, seed, "cfobt5")
        for r in sorted(mt):
            L.append(f"| {arm} | {r} | {fmt(orig[r])} | {fmt(m6[r]) if r in m6 else '—'} | {fmt(mt[r])} | {mt[r][0] - orig[r][0]:+.2f} / {mt[r][1] - orig[r][1]:+.2f} |")
        if 0 not in mt:
            VERDICT[key, arm] = "第 0 折没跑"
            continue
        bad0 = mt[0][1] < orig[0][1] - 2 or mt[0][0] < orig[0][0] - 1
        if bad0:
            VERDICT[key, arm] = f"第 0 折没过（{mt[0][0] - orig[0][0]:+.2f} / {mt[0][1] - orig[0][1]:+.2f}）"
            continue
        fs = sorted(mt)
        if len(fs) < 4:
            VERDICT[key, arm] = f"第 0 折通过，只有 {len(fs)} 折，没评估"
            continue
        o = np.mean([orig[r] for r in fs], 0)
        t = np.mean([mt[r] for r in fs], 0)
        m = np.mean([m6[r] for r in fs], 0)
        ok = t[0] >= o[0] - 0.5 and t[1] >= o[1] - 0.5
        up = t[0] > o[0] and t[1] > o[1]
        v = "涨" if up else ("不伤" if ok else "伤")
        VERDICT[key, arm] = f"4 折 {t[0] - o[0]:+.2f} / {t[1] - o[1]:+.2f}，{v}"
        L.append(f"| **{arm} 平均（4 折）** | | **{fmt(o)}** | {fmt(m)} | **{fmt(t)}** | **{t[0] - o[0]:+.2f} / {t[1] - o[1]:+.2f}**（{v}） |")
    L.append("")
L += ["## 留出数据的判读", ""] + [f"- {k} {a}：{v}" for (k, a), v in VERDICT.items()] + [""]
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


W = {"M6t": wifi(os.path.join(d103, "wifi"), "wr_P_tr{r}_pk9sr3-20_osup_cfobt5_s{s}.json", "wr_T_tr{r}_cfobt5_s{s}.json"),
     "M6": wifi(d102w, "wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.json", "wr_T_tr{r}_cfob_s{s}.json")}
REF = {"B0": "A' 89.45 / 84.09 / 75.27；原 B0 61.02 / 62.64", "B2": "A' 93.05 / 86.74 / 76.99；原 B2 61.28 / 60.61"}
L += ["## B WiFi_RFFI（5 个种子平均；20 格 / 8 格 / 测 Rx1 的 4 格；同数据对比）", ""]
for arm in ("B0", "B2"):
    for name, A in W.items():
        n = [len(A.get((arm, r, t), [])) for r, t in CROSS]
        if not any(n):
            L.append(f"- {arm} + {name}：没有结果")
            continue
        m = lambda cells: np.mean([np.mean(A[arm, r, t]) for r, t in cells if (arm, r, t) in A])
        worst = sorted([c for c in CROSS if (arm,) + c in A], key=lambda c: np.mean(A[(arm,) + c]))[:3]
        L.append(f"- {arm} + {name}（每格种子 {min(n)}–{max(n)}）：{m(CROSS):.2f} / {m(FIG8):.2f} / {m([c for c in FIG8 if c[1] == 1]):.2f}；"
                 "最差的 3 格 " + "，".join(f"Rx{r}→Rx{t} {np.mean(A[arm, r, t]):.1f}" for r, t in worst))
    L.append(f"  - 对照：{REF[arm]}")
L += ["", "读法（事先定）：B2 + M6t 的 20 格 ≥ 92.55、8 格 ≥ 86.25；留出 C、D 上两组都不伤，才说 M6t 在 WiSig 上能泛化。"]
print("\n".join(L))
