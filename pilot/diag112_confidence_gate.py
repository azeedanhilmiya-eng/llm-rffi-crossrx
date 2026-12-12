"""diag112_confidence_gate.py (2026-12-10, exploratory planning: existing per-window predictions only, nothing is trained,
no criterion). Could a switch inside the model be keyed on the waveform reader's own confidence? Emulation with two
existing models per window: a first reader W and the CFO-aware model M (B2 + M6). Rule(theta): where W's largest
probability is >= theta, W's decision stands; elsewhere M decides. theta = 1.01: always M; theta = 0: always W.
  WiSig ManySig (seeds 2023-2025) and ManyRx (seeds 2024, 2025): W = raw B2, M = B2 + M6; CR and CRD pooled per fold.
  WiFi_RFFI wired (5 receivers x 5 seeds, cross-receiver cells): W = raw B2 (experiment 87) or B2 with CFO removal only
  (experiment 88); M = B2 + M6 (experiment 102).
Also reported: how often W is confident (>= 0.9) and wrong: the part no confidence switch can repair.
usage: python3 -E diag112_confidence_gate.py <runs_exp104> <runs_exp107> <runs_exp87/runs/exp87> <runs_exp88/runs/exp88> <runs_exp102/exp102w> <out.md>
"""
import glob
import os
import sys

import numpy as np

d104, d107, d87, d88, d102w, out = sys.argv[1:7]
assert not os.path.exists(out), f"{out} exists: not overwritten"
TH = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01]
L = ["# 诊断 112（探索）：按波形读法自己的把握来开关频偏分支，会怎样（用已有预测模拟）", "",
     "规则：第一个读法的最大概率 ≥ θ 时用它的判决，否则用 B2 + M6 的判决。θ = 0 就是只用第一个读法，θ = 1.01 就是只用 B2 + M6。", ""]


def rule(pw, pm, y):
    cw = pw.max(1)
    return [float(100 * (np.where(cw >= t, pw.argmax(1), pm.argmax(1)) == y).mean()) for t in TH]


def wisig(ds, seeds):
    rows, cwrong, n = [], 0, 0
    for seed in seeds:
        folder = os.path.join(d104, f"{ds}_s{seed}") if (ds, seed) in (("ManySig", 2023), ("ManyRx", 2024)) else os.path.join(d107, f"{ds}_s{seed}")
        for k in range(4):
            fs = [f for f in glob.glob(os.path.join(folder, f"probs_smallP_{ds}_d64_noaug*_r{k}_s{seed}.npz")) if "_cfobt" not in f]
            a = [f for f in fs if "_cfob_" not in f]
            b = [f for f in fs if "_cfob_" in f]
            assert len(a) == 1 and len(b) == 1, (ds, seed, k, fs)
            A, B = np.load(a[0]), np.load(b[0])
            assert np.array_equal(A["label"], B["label"]) and np.array_equal(A["unit"], B["unit"])
            names = [str(v) for v in A["cond_names"]]
            for cn in ("CR", "CRD"):
                m = A["cond"] == names.index(cn)
                pw, pm, y = A["probs"][m].astype(np.float64), B["probs"][m].astype(np.float64), A["label"][m].astype(int)
                rows.append(rule(pw, pm, y))
                cwrong += int(((pw.max(1) >= 0.9) & (pw.argmax(1) != y)).sum())
                n += len(y)
    return np.mean(rows, 0), 100 * cwrong / n


def wifi(first_dir, first_suffix):
    FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
    cells, cwrong, n = {}, 0, 0
    for r in range(1, 6):
        for s in range(5):
            A = np.load(os.path.join(first_dir, f"probs_wr_P_tr{r}_pk9sr3-20_osup{first_suffix}_s{s}.npz"))
            B = np.load(os.path.join(d102w, f"probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz"))
            for t in range(1, 6):
                if t == r:
                    continue
                assert np.array_equal(A[f"y_rx{t}"], B[f"y_rx{t}"]), (r, s, t)
                pw, pm, y = A[f"rx{t}"].astype(np.float64), B[f"rx{t}"].astype(np.float64), A[f"y_rx{t}"].astype(int)
                cells.setdefault((r, t), []).append(rule(pw, pm, y))
                cwrong += int(((pw.max(1) >= 0.9) & (pw.argmax(1) != y)).sum())
                n += len(y)
    c20 = np.mean([np.mean(v, 0) for v in cells.values()], 0)
    c8 = np.mean([np.mean(cells[c], 0) for c in FIG8], 0)
    return c20, c8, 100 * cwrong / n


hdr = "| 数据 | 第一个读法 | " + " | ".join("只用第一个" if t == 0 else "只用 B2 + M6" if t > 1 else f"θ = {t}" for t in TH) + " | 第一个读法有把握（≥ 0.9）却判错的占比 |"
L += [hdr, "|---|---|" + "---|" * (len(TH) + 1)]
for ds, seeds in (("ManySig", (2023, 2024, 2025)), ("ManyRx", (2024, 2025))):
    v, cw = wisig(ds, seeds)
    L.append(f"| WiSig {ds}（CR、CRD 平均，种子 {'、'.join(str(s) for s in seeds)}） | 原始输入的 B2 | " + " | ".join(f"{x:.2f}" for x in v) + f" | {cw:.2f} % |")
for nm, dd, suf in (("原始输入的 B2（实验 87）", d87, ""), ("只去频偏的 B2（实验 88）", d88, "_cfr")):
    if not os.path.exists(os.path.join(dd, f"probs_wr_P_tr1_pk9sr3-20_osup{suf}_s0.npz")):
        L.append(f"| WiFi_RFFI 有线 | {nm} | 本地没有逐窗口预测，没算 |" + " |" * (len(TH)))
        continue
    c20, c8, cw = wifi(dd, suf)
    L.append(f"| WiFi_RFFI 有线，20 格 | {nm} | " + " | ".join(f"{x:.2f}" for x in c20) + f" | {cw:.2f} % |")
    L.append(f"| WiFi_RFFI 有线，图 8 的 8 格 | {nm} | " + " | ".join(f"{x:.2f}" for x in c8) + " | |")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
