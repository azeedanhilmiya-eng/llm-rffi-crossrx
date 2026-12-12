"""diag112b_fusion_checks.py (2026-12-10, exploratory: existing per-window predictions only, nothing is trained, no
criterion; the numbers were first looked at in an inline run, this file keeps the computation). Follow-up of diagnostic
112: instead of a threshold, combine the two readers' outputs.
  avg      mean of the two probability vectors;      log-avg  sum of the two log-probability vectors (+ 1e-6);
  maxconf  the decision of whichever reader has the larger top probability.
Tables: (A) the fusions on WiSig (first reader = raw B2) and WiFi_RFFI wired (first reader = B2 with CFO removal only);
(B) on WiSig, the pair "CFO removal only" + "B2 + M6", "raw" + "B2 + M6" and all three (seeds where the CFO-removal runs
exist); (C) controls on WiSig: two models of the SAME kind from two seeds against the pair B2 + (B2 + M6).
CR and CRD are averaged. usage: python3 -E diag112b_fusion_checks.py <out.md>   (run from pilot/baselines_run)
"""
import glob
import os
import sys

import numpy as np

out = sys.argv[1]
assert not os.path.exists(out), f"{out} exists: not overwritten"
D = {("ManySig", 2023): "runs_exp104/ManySig_s2023", ("ManyRx", 2024): "runs_exp104/ManyRx_s2024", ("ManySig", 2024): "runs_exp107/ManySig_s2024",
     ("ManySig", 2025): "runs_exp107/ManySig_s2025", ("ManyRx", 2025): "runs_exp107/ManyRx_s2025"}
CFR = {("ManySig", 2023): "runs_exp107/ManySig_s2023_cfr", ("ManyRx", 2024): "runs_exp107/ManyRx_s2024_cfr"}
D88, D102W = "runs_exp88/runs/exp88", "runs_exp102/exp102w"
lg = lambda p: np.log(p + 1e-6)
L = ["# 诊断 112b（探索）：把两个读法的输出合起来（用已有预测模拟；CR、CRD 平均）", ""]


def load(folder, ds, seed, k, kind):
    fs = [f for f in glob.glob(os.path.join(folder, f"probs_smallP_{ds}_d64_noaug*_r{k}_s{seed}.npz")) if "_cfobt" not in f]
    fs = [f for f in fs if ("_cfob_" in f) == (kind == "m6")]
    assert len(fs) == 1, (folder, k, kind, fs)
    z = np.load(fs[0])
    names = [str(v) for v in z["cond_names"]]
    m = np.isin(z["cond"], [names.index("CR"), names.index("CRD")])
    return z["probs"][m].astype(float), z["label"][m].astype(int), z["cond"][m], names


def acc2(P, y, cnd, names):
    p = P.argmax(1)
    return float(np.mean([100 * (p[cnd == names.index(c)] == y[cnd == names.index(c)]).mean() for c in ("CR", "CRD")]))


def fus(pw, pm, score):
    return [score(pw), score(pm), score(pw + pm), score(lg(pw) + lg(pm)),
            score(np.where((pw.max(1) >= pm.max(1))[:, None], pw, pm))]


L += ["## (A) 两个读法合起来", "", "| 数据 | 第一个读法 | B2 + M6 | 概率平均 | 对数平均 | 谁更有把握听谁的 |", "|---|---|---|---|---|---|"]
for ds, seeds in (("ManySig", (2023, 2024, 2025)), ("ManyRx", (2024, 2025))):
    rows = []
    for seed in seeds:
        for k in range(4):
            pb, y, cnd, nm = load(D[ds, seed], ds, seed, k, "b2")
            pm = load(D[ds, seed], ds, seed, k, "m6")[0]
            rows.append(fus(pb, pm, lambda P: acc2(P, y, cnd, nm)))
    L.append(f"| WiSig {ds}（第一个读法 = 原始输入的 B2；种子 {'、'.join(map(str, seeds))}） | " + " | ".join(f"{v:.2f}" for v in np.mean(rows, 0)) + " |")
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
cells = {}
for r in range(1, 6):
    for s in range(5):
        A = np.load(os.path.join(D88, f"probs_wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}.npz"))
        B = np.load(os.path.join(D102W, f"probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz"))
        for t in range(1, 6):
            if t != r:
                y = A[f"y_rx{t}"].astype(int)
                assert np.array_equal(y, B[f"y_rx{t}"].astype(int))
                cells.setdefault((r, t), []).append(fus(A[f"rx{t}"].astype(float), B[f"rx{t}"].astype(float), lambda P: float(100 * (P.argmax(1) == y).mean())))
L.append("| WiFi_RFFI 有线 20 格（第一个读法 = 只去频偏的 B2，实验 88；M6 = 实验 102） | " + " | ".join(f"{v:.2f}" for v in np.mean([np.mean(v, 0) for v in cells.values()], 0)) + " |")
L.append("| WiFi_RFFI 有线，图 8 的 8 格（同上） | " + " | ".join(f"{v:.2f}" for v in np.mean([np.mean(cells[c], 0) for c in FIG8], 0)) + " |")
L += ["", "## (B) WiSig 上换第一个读法（对数平均）", "", "| 子集，种子 | 原始输入的 B2 | 只去频偏的 B2 | B2 + M6 | 只去频偏 ⊕ M6 | 原始 ⊕ M6 | 三个一起 |", "|---|---|---|---|---|---|---|"]
for (ds, seed), cf in CFR.items():
    rows = []
    for k in range(4):
        pb, y, cnd, nm = load(D[ds, seed], ds, seed, k, "b2")
        pm = load(D[ds, seed], ds, seed, k, "m6")[0]
        pc, yc, _, _ = load(cf, ds, seed, k, "b2")
        assert np.array_equal(y, yc)
        a = lambda P: acc2(P, y, cnd, nm)
        rows.append([a(pb), a(pc), a(pm), a(lg(pc) + lg(pm)), a(lg(pb) + lg(pm)), a(lg(pb) + lg(pc) + lg(pm))])
    L.append(f"| {ds} {seed} | " + " | ".join(f"{v:.2f}" for v in np.mean(rows, 0)) + " |")
L += ["", "## (C) 对照：同一种模型、两个种子合起来（普通的两模型集成），和 B2 ⊕ (B2 + M6) 比（对数平均）", "",
      "| 子集，种子 | B2（两个种子各自的平均） | B2 + M6（同上） | B2 ⊕ B2 | M6 ⊕ M6 | B2 ⊕ M6（同一种子） | B2 ⊕ M6（不同种子） |", "|---|---|---|---|---|---|---|"]
for ds, (s1, s2) in (("ManySig", (2024, 2025)), ("ManySig", (2023, 2024)), ("ManyRx", (2024, 2025))):
    rows = []
    for k in range(4):
        b1, y, cnd, nm = load(D[ds, s1], ds, s1, k, "b2")
        b2 = load(D[ds, s2], ds, s2, k, "b2")[0]
        m1, m2 = load(D[ds, s1], ds, s1, k, "m6")[0], load(D[ds, s2], ds, s2, k, "m6")[0]
        a = lambda P: acc2(P, y, cnd, nm)
        rows.append([(a(b1) + a(b2)) / 2, (a(m1) + a(m2)) / 2, a(lg(b1) + lg(b2)), a(lg(m1) + lg(m2)),
                     (a(lg(b1) + lg(m1)) + a(lg(b2) + lg(m2))) / 2, (a(lg(b1) + lg(m2)) + a(lg(b2) + lg(m1))) / 2])
    L.append(f"| {ds}，{s1}、{s2} | " + " | ".join(f"{v:.2f}" for v in np.mean(rows, 0)) + " |")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
