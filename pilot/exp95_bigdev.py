"""exp95_bigdev.py (2026-12-08, experiment 95, registered before computing). Why does M2 hurt on the large-CFO-deviation
windows after CFO removal? Existing files only (WiSig ManyRx seed 2023, 4 folds): window states fsrB (cls 0 aligned /
1 shifted / 2 no L-STF, snr0, D), experiment 94 (deviation |w - mu_c|, CFO-kept B0 / B2 predictions), CFO-kept probs
(exp80w), CFO-removed backbone probs (exp89 ManyRx_cfr2). Window order asserted equal across all files.
usage: python3 -E exp95_bigdev.py <baselines_run dir> <out md>
"""
import os
import sys

import numpy as np

B, out = sys.argv[1:3]
assert not os.path.exists(out), f"{out} exists: not overwritten"
sys.path.insert(0, B)
import diag_fan_errors as dfe  # noqa: E402  (RX_MODEL for ManyRx)

SR = {0: "1-10", 1: "6-40", 2: "3-20", 3: "3-20"}
BINS = [(0, 1), (1, 2), (2, 5), (5, 10), (10, 1e9)]
D = {c: {k: [] for k in ("dev", "cls", "snr0", "model", "y", "pk0", "pk2", "pc0", "pc2")} for c in ("CR", "CRD")}
for r in range(4):
    F = np.load(os.path.join(B, f"results/4090/fsrB/fresh_B_r{r}.npz"))
    Z = np.load(os.path.join(B, f"runs_exp94/runs/exp94/diag94_r{r}.npz"))
    probs = {}
    for m, t in (("0", f"smallT_ManyRx_d64_noaug_r{r}_s2023"), ("2", f"smallP_ManyRx_d64_noaug_osup_pk9sr{SR[r]}_r{r}_s2023")):
        probs["k" + m] = np.load(os.path.join(B, f"results/4090/night_1205/exp80w/ManyRx/probs_{t}.npz"))
        probs["c" + m] = np.load(os.path.join(B, f"runs_exp94/runs/exp89/ManyRx_cfr2/probs_{t}.npz"))
    for ci, c in ((2, "CR"), (3, "CRD")):
        y = Z[f"y__{c}"].astype(int)
        u = Z[f"unit__{c}"].astype(int)
        assert np.array_equal(F[c + "_y"].astype(int), y) and np.array_equal(F[c + "_unit"].astype(int), u)
        D[c]["dev"].append(Z[f"dev__{c}"])
        D[c]["cls"].append(F[c + "_cls"].astype(int))
        D[c]["snr0"].append(F[c + "_snr0"].astype(float))
        D[c]["model"].append(np.array([dfe.RX_MODEL[x // 10] for x in u]))
        D[c]["y"].append(y)
        for key, P in probs.items():
            m = P["cond"] == ci
            assert np.array_equal(P["label"][m].astype(int), y) and np.array_equal(P["unit"][m].astype(int), u), (r, key, c)
            D[c]["p" + key].append(P["probs"][m].astype(np.float32))
        # the CFO-kept predictions of experiment 94 must equal the argmax of the stored probs (>= 99.9 %)
        for mm in ("0", "2"):
            agree = np.mean(Z[f"B{mm}__{c}__clean"].astype(int) == D[c]["pk" + mm][-1].argmax(1))
            assert agree >= 0.999, (r, c, mm, agree)
for c in D:
    for k in D[c]:
        D[c][k] = np.concatenate(D[c][k])
L = ["# 实验 95：大偏离窗口上去频偏后 M2 为什么变差（WiSig ManyRx 种子 2023，4 折合并；只用已有文件）", ""]
acc = lambda p, y, m: 100 * np.mean(p[m].argmax(1) == y[m]) if m.sum() else float("nan")
for c in ("CR", "CRD"):
    d, cls, snr, mdl, y = D[c]["dev"], D[c]["cls"], D[c]["snr0"], D[c]["model"], D[c]["y"]
    L += [f"## {c}", "", "### 表 1：各偏离组的构成", "",
          "| 偏离 (kHz) | 窗口数 | 对齐 | 错位 | 无 L-STF | snr0 中位 (dB) | snr0 < 10 dB | N210 | B210 | X310 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for lo, hi in BINS:
        m = (d >= lo) & (d < hi)
        n = m.sum()
        L.append(f"| {lo}–{'∞' if hi > 1e8 else hi} | {n} | " + " | ".join(f"{100 * np.mean(cls[m] == k):.1f} %" for k in (0, 1, 2))
                 + f" | {np.median(snr[m]):.1f} | {100 * np.mean(snr[m] < 10):.1f} % | "
                 + " | ".join(f"{100 * np.mean(mdl[m] == x):.1f} %" for x in ("N210", "B210", "X310")) + " |")
    big = d >= 10
    unrel = big & ((cls == 2) | (snr < 10))
    L += ["", f"- R1：偏离 ≥ 10 kHz 的窗口中，cls = 2 或 snr0 < 10 dB 的占 {100 * unrel.sum() / big.sum():.1f} %"
          f"（判据 ≥ 60 %：{'满足' if unrel.sum() / big.sum() >= 0.6 else '不满足'}）", "",
          "### 表 2：准确率（不去频偏 B0 / B2；去频偏 B0 / B2）和 M2 增益", "",
          "| 组 | 窗口数 | 不去 B0 | 不去 B2 | 不去增益 | 去 B0 | 去 B2 | 去增益 |", "|---|---|---|---|---|---|---|---|"]
    contrib = []
    for gname, gm in (("偏离 < 10", ~big), ("偏离 ≥ 10", big)):
        for k, kn in ((0, "对齐"), (1, "错位"), (2, "无 L-STF")):
            m = gm & (cls == k)
            a = [acc(D[c][p], y, m) for p in ("pk0", "pk2", "pc0", "pc2")]
            L.append(f"| {gname} · {kn} | {m.sum()} | {a[0]:.1f} | {a[1]:.1f} | {a[1] - a[0]:+.1f} | {a[2]:.1f} | {a[3]:.1f} | {a[3] - a[2]:+.1f} |")
    L += ["", "### 表 3：偏离 ≥ 10 kHz，按接收机型号 × 窗口状态", "",
          "| 型号 · 状态 | 窗口数 | 不去 B0 | 不去 B2 | 去 B0 | 去 B2 | 去增益 | 对负值的贡献（窗口数 × 增益 / 大偏离窗口总数） |", "|---|---|---|---|---|---|---|---|"]
    for x in ("N210", "B210", "X310"):
        for k, kn in ((0, "对齐"), (1, "错位"), (2, "无 L-STF")):
            m = big & (mdl == x) & (cls == k)
            if m.sum() == 0:
                continue
            a = [acc(D[c][p], y, m) for p in ("pk0", "pk2", "pc0", "pc2")]
            g = a[3] - a[2]
            contrib.append((m.sum() * g / big.sum(), f"{x} · {kn}"))
            L.append(f"| {x} · {kn} | {m.sum()} | {a[0]:.1f} | {a[1]:.1f} | {a[2]:.1f} | {a[3]:.1f} | {g:+.1f} | {m.sum() * g / big.sum():+.2f} |")
    contrib.sort()
    L += ["", f"- R2：对去频偏后 M2 负增益贡献最大的组：{contrib[0][1]}（{contrib[0][0]:+.2f}），其次 {contrib[1][1]}（{contrib[1][0]:+.2f}）；"
          f"大偏离窗口上去频偏 M2 增益合计 {acc(D[c]['pc2'], y, big) - acc(D[c]['pc0'], y, big):+.2f}", "",
          "### 表 4：偏离 ≥ 10 kHz 窗口上的预测行为", "",
          "| 模型 | 准确率 | 平均最大概率 | 最常预测那一类的占比 | 预测类别分布（10 类，%） |", "|---|---|---|---|---|"]
    col = {}
    for p, nm in (("pk0", "不去 B0"), ("pk2", "不去 B2"), ("pc0", "去 B0"), ("pc2", "去 B2")):
        pr = D[c][p][big]
        pred = pr.argmax(1)
        h = np.bincount(pred, minlength=10) / len(pred)
        col[nm] = 100 * h.max()
        L.append(f"| {nm} | {acc(D[c][p], y, big):.1f} | {pr.max(1).mean():.3f} | {100 * h.max():.1f} % | " + " ".join(f"{100 * v:.0f}" for v in h) + " |")
    ht = np.bincount(y[big], minlength=10) / big.sum()
    L += [f"| 真实类别分布 | | | {100 * ht.max():.1f} % | " + " ".join(f"{100 * v:.0f}" for v in ht) + " |",
          "", f"- 两个去频偏模型在大偏离窗口上的预测一致率 {100 * np.mean(D[c]['pc0'][big].argmax(1) == D[c]['pc2'][big].argmax(1)):.1f} %；"
          f"两个不去频偏模型 {100 * np.mean(D[c]['pk0'][big].argmax(1) == D[c]['pk2'][big].argmax(1)):.1f} %",
          f"- R3：去 B2 的塌缩指标 − 去 B0 = {col['去 B2'] - col['去 B0']:+.1f} 个点（判据 ≥ 10：{'满足' if col['去 B2'] - col['去 B0'] >= 10 else '不满足'}）", ""]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
