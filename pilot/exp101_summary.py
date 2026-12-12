"""exp101_summary.py (2026-12-08): experiment 101 (sig'(s) without the monotone constraint) against the registered criterion:
CFO-removed B2 + H' 4-fold mean CR >= 93.11 and CRD >= 92.41, and H' >= A' on both. Also checks A / H equal experiment 100's.
usage: python3 -E exp101_summary.py <runs_exp101/exp101> <runs_exp100/exp100>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d, d100 = sys.argv[1:3]
CONDS = ("seen_same", "seen_d34", "CR", "CRD")
ORIGF = {"B0": [(93.42, 91.22), (85.69, 86.22), (93.71, 90.84), (89.68, 84.07)],
         "B2": [(96.10, 95.03), (87.30, 89.94), (97.46, 97.30), (93.60, 89.39)]}
DMC93 = {"B0": dict(CR=90.60, CRD=88.92), "B2": dict(CR=92.45, CRD=89.95)}
L = []
for sub in ("cfr2", "shrink"):
    R = {}
    for f in sorted(glob.glob(os.path.join(d, sub, "h2_*.json"))):
        t = os.path.basename(f)
        arm = "B2" if t.startswith("h2_smallP") else "B0"
        fold = int(re.search(r"_r(\d)_s2023", t).group(1))
        R[arm, fold] = json.load(open(f))
        J0 = json.load(open(os.path.join(d100, sub, t.replace("h2_", "h_"))))
        for c in CONDS:
            for v in ("backbone", "A", "H"):
                assert abs(J0["cond"][c][v] - R[arm, fold]["cond"][c][v]) < 1e-9, f"{t} {c} {v} differs from experiment 100"
    L += [f"## {sub}（A、H 与实验 100 逐位一致，已核对）", "",
          "| 模型 | 折 | 条件 | 骨干 | A | H | A' | H' | H' − H | σ' 中位（kHz） |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ("B0", "B2"):
        for fo in sorted(k[1] for k in R if k[0] == arm):
            J = R[arm, fo]
            for c in CONDS:
                x = J["cond"][c]
                L.append(f"| {arm} | {fo} | {c} | {x['backbone']:.2f} | {x['A']:.2f} | {x['H']:.2f} | {x['A2']:.2f} | {x['H2']:.2f} | "
                         f"{x['H2'] - x['H']:+.2f} | {np.median(J['params']['sig2_b'][1:]):.2f} |")
    L += ["", "| 模型 | 折数 | 条件 | 骨干 | A | H | A' | H' | 原骨干（同样的折） |", "|---|---|---|---|---|---|---|---|---|"]
    for arm in ("B0", "B2"):
        folds = sorted(k[1] for k in R if k[0] == arm)
        if not folds:
            continue
        for c in CONDS:
            m = {v: np.mean([R[arm, fo]["cond"][c][v] for fo in folds]) for v in ("backbone", "A", "H", "A2", "H2")}
            o = "" if c not in ("CR", "CRD") else f"{np.mean([ORIGF[arm][fo][0 if c == 'CR' else 1] for fo in folds]):.2f}"
            L.append(f"| {arm} | {len(folds)} | {c} | {m['backbone']:.2f} | {m['A']:.2f} | {m['H']:.2f} | {m['A2']:.2f} | {m['H2']:.2f} | {o} |")
    if sub == "cfr2" and all(("B2", fo) in R for fo in range(4)):
        h = {c: np.mean([R["B2", fo]["cond"][c]["H2"] for fo in range(4)]) for c in ("CR", "CRD")}
        a = {c: np.mean([R["B2", fo]["cond"][c]["A2"] for fo in range(4)]) for c in ("CR", "CRD")}
        ok = h["CR"] >= 93.11 and h["CRD"] >= 92.41 and h["CR"] >= a["CR"] and h["CRD"] >= a["CRD"]
        L += ["", f"主判据：B2 + H' 4 折平均 CR {h['CR']:.2f}（门槛 93.11，A' {a['CR']:.2f}），CRD {h['CRD']:.2f}（门槛 92.41，A' {a['CRD']:.2f}）→ "
              + ("满足" if ok else "不满足") + f"；实验 93 的 DMC：B2 {DMC93['B2']['CR']} / {DMC93['B2']['CRD']}，B0 {DMC93['B0']['CR']} / {DMC93['B0']['CRD']}"]
        # per-transmitter, B2, CRD, 4-fold mean
        for c in ("CR", "CRD"):
            pb = np.mean([R["B2", fo]["cond"][c]["per_tx_backbone"] for fo in range(4)], 0)
            ph = np.mean([R["B2", fo]["cond"][c]["per_tx_H"] for fo in range(4)], 0)
            p2 = np.mean([R["B2", fo]["cond"][c]["per_tx_H2"] for fo in range(4)], 0)
            L += ["", f"B2 {c} 逐发射机（4 折平均，骨干 / H / H'）：" + "；".join(f"{k}: {pb[k]:.1f} / {ph[k]:.1f} / {p2[k]:.1f}" for k in range(10))]
    L.append("")
print("\n".join(L))
