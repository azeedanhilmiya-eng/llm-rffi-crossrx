"""exp94_eval.py (2026-12-08, experiment 94, registered before running). 4 folds pooled, WiSig ManyRx seed 2023.
(a) synthetic CFO: accuracy of B0 / B2 (CFO kept, exp80w) at df in {0, 1, 2, 3, 5, 10} kHz; drops and B2 drop - B0 drop.
(b) natural CFO deviation |w - mu_c| bins: M2 gain (B2 - B0 accuracy) for the CFO-kept models (diag94 clean predictions)
    and for the CFO-removed backbones (exp89 ManyRx_cfr2 probs, same windows: label / unit order asserted).
Registered: H1 supported if (i) at 2 or 3 kHz B2's drop is >= 1 point smaller than B0's (CR or CRD), or (ii) the CFO-kept
M2 gain at deviation >= 5 kHz exceeds the gain at < 1 kHz by >= 3 points while the CFO-removed gain shows no such pattern.
usage: python3 -E exp94_eval.py <dir with diag94_r*.npz/json> <dir with the cfr probs_*.npz> <out md>
"""
import json
import os
import sys

import numpy as np

d94, dcfr, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
SR = {0: "1-10", 1: "6-40", 2: "3-20", 3: "3-20"}
CONDS = ["clean", "cfo1", "cfo2", "cfo3", "cfo5", "cfo10"]
BINS = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 1e9)]
ok = {(m, c, k): [] for m in ("B0", "B2") for c in ("CR", "CRD") for k in CONDS}
dev, okc = {c: [] for c in ("CR", "CRD")}, {(m, c): [] for m in ("B0", "B2") for c in ("CR", "CRD")}
for r in range(4):
    Z = np.load(os.path.join(d94, f"diag94_r{r}.npz"))
    J = json.load(open(os.path.join(d94, f"diag94_r{r}.json")))
    for key, v in J["selfcheck"].items():
        if key != "perturb":
            assert v["agree"] >= 0.999 and abs(v["acc"] - v["json"]) <= 0.05, (r, key, v)
    for ci, c in ((2, "CR"), (3, "CRD")):
        y = Z[f"y__{c}"].astype(int)
        for m in ("B0", "B2"):
            for k in CONDS:
                ok[m, c, k].append(Z[f"{m}__{c}__{k}"].astype(int) == y)
        dev[c].append(Z[f"dev__{c}"])
        for m, t in (("B0", f"smallT_ManyRx_d64_noaug_r{r}_s2023"), ("B2", f"smallP_ManyRx_d64_noaug_osup_pk9sr{SR[r]}_r{r}_s2023")):
            P = np.load(os.path.join(dcfr, f"probs_{t}.npz"))
            mm = P["cond"] == ci
            assert np.array_equal(P["label"][mm].astype(int), y) and np.array_equal(P["unit"][mm].astype(int), Z[f"unit__{c}"].astype(int)), (r, m, c)
            okc[m, c].append(P["probs"][mm].astype(np.float32).argmax(1) == y)
acc = {k: 100 * np.concatenate(v).mean() for k, v in ok.items()}
L = ["# 实验 94：M2 和频偏（WiSig ManyRx 种子 2023，4 折合并；只推理）", "", "## (a) 人工频偏下的准确率（不去频偏的 B0 / B2）", "",
     "| 条件 | " + " | ".join(f"{c} B0 | {c} B2 | {c} 掉分差（B2 − B0）" for c in ("CR", "CRD")) + " |", "|---|" + "---|" * 6]
for k in CONDS:
    row = []
    for c in ("CR", "CRD"):
        d0 = acc["B0", c, "clean"] - acc["B0", c, k]
        d2 = acc["B2", c, "clean"] - acc["B2", c, k]
        row += [f"{acc['B0', c, k]:.2f}", f"{acc['B2', c, k]:.2f}", f"{d2 - d0:+.2f}"]
    L.append(f"| {k} | " + " | ".join(row) + " |")
L += ["", "（掉分差 < 0 表示 B2 掉得比 B0 少）", "", "## (b) 按自然频偏偏离分组的 M2 增益（B2 − B0）", "",
      "| 偏离 (kHz) | " + " | ".join(f"{c} 窗口数 | {c} 不去频偏 | {c} 去频偏骨干" for c in ("CR", "CRD")) + " |", "|---|" + "---|" * 6]
G = {}
for lo, hi in BINS:
    row = []
    for c in ("CR", "CRD"):
        dv = np.concatenate(dev[c])
        m = (dv >= lo) & (dv < hi)
        g_keep = 100 * (np.concatenate(ok["B2", c, "clean"])[m].mean() - np.concatenate(ok["B0", c, "clean"])[m].mean())
        g_cfr = 100 * (np.concatenate(okc["B2", c])[m].mean() - np.concatenate(okc["B0", c])[m].mean())
        G[c, lo] = (g_keep, g_cfr)
        row += [str(int(m.sum())), f"{g_keep:+.2f}", f"{g_cfr:+.2f}"]
    L.append(f"| {lo}–{'∞' if hi > 1e8 else hi} | " + " | ".join(row) + " |")
i_ok = any((acc["B2", c, "clean"] - acc["B2", c, k]) - (acc["B0", c, "clean"] - acc["B0", c, k]) <= -1 for c in ("CR", "CRD") for k in ("cfo2", "cfo3"))
ii = {}
for c in ("CR", "CRD"):
    dv = np.concatenate(dev[c])
    hi_m, lo_m = dv >= 5, dv < 1
    gk_hi = 100 * (np.concatenate(ok["B2", c, "clean"])[hi_m].mean() - np.concatenate(ok["B0", c, "clean"])[hi_m].mean())
    gk_lo = 100 * (np.concatenate(ok["B2", c, "clean"])[lo_m].mean() - np.concatenate(ok["B0", c, "clean"])[lo_m].mean())
    gc_hi = 100 * (np.concatenate(okc["B2", c])[hi_m].mean() - np.concatenate(okc["B0", c])[hi_m].mean())
    gc_lo = 100 * (np.concatenate(okc["B2", c])[lo_m].mean() - np.concatenate(okc["B0", c])[lo_m].mean())
    ii[c] = (gk_hi - gk_lo, gc_hi - gc_lo)
ii_ok = any(v[0] >= 3 and v[1] < 3 for v in ii.values())
L += ["", f"- 判据 (i)（人工频偏 2 或 3 kHz 时 B2 掉分少 ≥ 1）：{'满足' if i_ok else '不满足'}",
      f"- 判据 (ii)（偏离 ≥ 5 与 < 1 kHz 的 M2 增益差：不去频偏 ≥ 3 且去频偏 < 3）：" + "；".join(f"{c} 不去 {v[0]:+.2f} / 去 {v[1]:+.2f}" for c, v in ii.items())
      + f" → {'满足' if ii_ok else '不满足'}",
      f"- H1：{'得到支持' if (i_ok or ii_ok) else '不成立'}"]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
