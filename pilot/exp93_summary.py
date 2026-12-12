"""exp93_summary.py (2026-12-08): experiment 93 on WiSig ManyRx seed 2023, folds 0-3. For B0 and B2: original (CFO kept,
runs/exp80w), CFO-removed backbone, CFO-removed + DMC (D = D_train); per fold and the 4-fold mean, all four conditions,
plus by receiver model. Registered adoption rule: 4-fold mean of B2 + DMC CR and CRD each >= original B2 - 0.5.
usage: python3 -E exp93_summary.py <dir with dmc_*.json> <dir with the original exp80w jsons> <out md>
"""
import glob
import json
import os
import sys

import numpy as np

dd, dp, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
SR = {0: "1-10", 1: "6-40", 2: "3-20", 3: "3-20"}
CONDS = ("seen_same", "seen_d34", "CR", "CRD")
rows, M = [], {}
for arm in ("T", "P"):
    for r in range(4):
        t = f"smallP_ManyRx_d64_noaug_osup_pk9sr{SR[r]}_r{r}_s2023" if arm == "P" else f"smallT_ManyRx_d64_noaug_r{r}_s2023"
        fd, fp = os.path.join(dd, f"dmc_{t}.json"), os.path.join(dp, f"{t}.json")
        if not (os.path.exists(fd) and os.path.exists(fp)):
            rows.append(f"| {'B2' if arm == 'P' else 'B0'} | {r} | missing | | |")
            continue
        d = json.load(open(fd))
        p = list(json.load(open(fp))["res"].values())[0]["cond"]
        for c in CONDS:
            M[arm, r, c] = (p[c]["overall"]["all"], d["cond"][c]["backbone"], d["cond"][c]["dmc"])
        M[arm, r, "D"] = d["params"]["D"]
L = ["# 实验 93 汇总：WiSig ManyRx 种子 2023，原来 / 去频偏 / 去频偏 + DMC（Δ = Δ_train）", ""]
for arm, nm in (("T", "B0"), ("P", "B2")):
    L += [f"## {nm}", "", "| 折 | Δ (kHz) | " + " | ".join(f"{c} 原 / 去 / +DMC" for c in CONDS) + " |", "|---|---|" + "---|" * len(CONDS)]
    have = [r for r in range(4) if (arm, r, "CR") in M]
    for r in have:
        L.append(f"| {r} | {M[arm, r, 'D']:.2f} | " + " | ".join("{:.2f} / {:.2f} / {:.2f}".format(*M[arm, r, c]) for c in CONDS) + " |")
    if have:
        L.append(f"| 平均（{len(have)} 折） | | " + " | ".join("{:.2f} / {:.2f} / {:.2f}".format(*np.mean([M[arm, r, c] for r in have], 0)) for c in CONDS) + " |")
        for c in ("CR", "CRD"):
            diff = [M[arm, r, c][2] - M[arm, r, c][0] for r in have]
            L.append(f"- {nm} {c}：DMC − 原来，逐折 " + "、".join(f"{v:+.2f}" for v in diff) + f"；平均 {np.mean(diff):+.2f}")
    L.append("")
have = [r for r in range(4) if ("P", r, "CR") in M]
if len(have) == 4:
    ok = all(np.mean([M["P", r, c][2] - M["P", r, c][0] for r in have]) >= -0.5 for c in ("CR", "CRD"))
    L.append(f"- 登记的采用判据（B2 + DMC 的 CR、CRD 4 折平均都 ≥ 原 B2 − 0.5）：{'满足' if ok else '不满足'}")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
