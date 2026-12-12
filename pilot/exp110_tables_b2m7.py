"""exp110_tables_b2m7.py (2026-12-10; user: "定 B2 + M7"). The paper tables with B2 + M7 as the main model (M6 dropped):
table 1 = WiSig, modules added step by step (B0 -> + M2 -> + M7), three seeds; table 2 = WiFi_RFFI (authors' protocol,
5 seeds), the plain backbone and the main model, each cell list as in experiment 110.
Everything is computed from finished runs' saved predictions with the frozen M7 (m7_inv.py); nothing is tuned and no
criterion is evaluated here (reported only). WiFi_RFFI: all scenarios were used before for M7 (wired = design data).
Inputs: runs_exp110/exp110_m7.json (WiSig, experiment 110 part A), runs_exp110/exp110_manyrx2023.json (ManyRx seed 2023),
raw-input predictions: B2 wired = runs_exp108/wifi (x8w, single receiver), B0 / B2 corridor and office = runs_exp106;
the wired raw-input B0 predictions are not local (accuracy only: experiment 107's summary, 62.64 on the 8 cells).
usage: python3 -E exp110_tables_b2m7.py <wifi npz dir> <out.json> <out.md>   (run from pilot/baselines_run)
"""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402
N, outj, outm = sys.argv[1:4]
assert not os.path.exists(outj) and not os.path.exists(outm), "output exists: not overwritten"
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CROSS = [(r, t) for r in range(1, 6) for t in range(1, 6) if r != t]


def perm(n, s):
    i = list(range(n)); random.seed(s); random.shuffle(i); return np.array(i)


def cells(path, devs):
    Z = np.load(path); X, RX, DEV, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int); C = {}
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]; sel = sel[np.argsort(IDX[sel], kind="stable")]
            C[r, ci] = M7.band_features(X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64))
    return C


def part(C, r, nd, s, train):
    F = []
    for ci in range(nd):
        n = len(C[r, ci]); p = perm(n, s)
        F.append(C[r, ci][p[:round(n * 0.6)] if train else p[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]])
    return np.concatenate(F), np.concatenate([np.full(len(f), ci) for ci, f in enumerate(F)])


def ev(Ctr, Cte, nd, pats, key, same):
    """-> {net: {(r, t): [(acc alone, acc with M7) per seed]}}"""
    out = {k: {} for k in pats}
    for s in range(5):
        for r in range(1, 6):
            m = M7.fit(*part(Ctr, r, nd, s, True), nd)
            Z = {k: np.load(p.format(r=r, s=s)) for k, p in pats.items()}
            for t in range(1, 6):
                if same and t == r:
                    continue
                F, y = part(Cte, t, nd, s, False); e = M7.evidence(F, m)
                for k, z in Z.items():
                    assert np.array_equal(z[f"y_{key}{t}"].astype(int), y), ("labels differ", k, r, s, t)
                    p = z[f"{key}{t}"].astype(np.float64)
                    out[k].setdefault((r, t), []).append((100 * (p.argmax(1) == y).mean(), 100 * (M7.fuse(p, e).argmax(1) == y).mean()))
    return out


cm = lambda o, cl: [float(v) for v in np.mean([np.mean(o[c], 0) for c in cl], 0)]
D8, D10w, D10o = [1, 6, 7, 8, 9, 12, 13, 14], [4, 5, 6, 7, 8, 10, 11, 12, 13, 14], [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]
WF = {}
W = cells(f"{N}/wifirffi_20240517_w256_first500.npz", D10w)
o = ev(W, W, 10, {"B2": "runs_exp108/wifi/probs_x8w_P_tr{r}_pk9sr3-20_osup_s{s}.npz"}, "rx", True)
WF["有线，8 格"] = {k: cm(v, FIG8) for k, v in o.items()}
del W
WC = cells(f"{N}/wifirffi_20251109_w256_first500.npz", D8); WO8 = cells(f"{N}/wifirffi_20240609_w256_first500.npz", D8)
PC = {"B0": "runs_exp106/corridor/probs_wc_T_tr{r}_s{s}.npz", "B2": "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_s{s}.npz"}
o = ev(WC, WC, 8, PC, "rx", True)
WF["走廊，8 格"] = {k: cm(v, FIG8) for k, v in o.items()}
o = ev(WC, WO8, 8, PC, "x_rx", False)
WF["走廊 → 办公室，20 格"] = {k: cm(v, CROSS) for k, v in o.items()}
del WC, WO8
WO = cells(f"{N}/wifirffi_20240609_w256_first500.npz", D10o)
o = ev(WO, WO, 10, {"B0": "runs_exp106/office/probs_wo_T_tr{r}_s{s}.npz", "B2": "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_s{s}.npz"}, "rx", True)
WF["办公室，8 格"] = {k: cm(v, FIG8) for k, v in o.items()}
del WO

R = json.load(open("runs_exp110/exp110_m7.json"))["wisig"]
R23 = json.load(open("runs_exp110/exp110_manyrx2023.json"))["mean"]
KS = ("B0", "B0+M7", "B2", "B2+M7")
WS = {}
for ds in ("ManyRx", "ManySig"):
    for seed in (2023, 2024, 2025):
        src = R23 if (ds, seed) == ("ManyRx", 2023) else {cn: R[f"{ds}_{seed}"][cn] for cn in ("CR", "CRD")}
        WS[f"{ds}_{seed}"] = {k: [src["CR"][k], src["CRD"][k]] for k in KS}
    WS[f"{ds}_mean"] = {k: [float(np.mean([WS[f"{ds}_{s}"][k][i] for s in (2023, 2024, 2025)])) for i in (0, 1)] for k in KS}
json.dump({"wisig": WS, "wifi": WF}, open(outj, "w"), indent=1, ensure_ascii=False)

f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}"
fd = lambda a, b: f"{a[0] - b[0]:+.2f} / {a[1] - b[1]:+.2f}"
L = ["# 论文表格（主模型改为 B2 + M7 后；2026-12-10）", "",
     "- 主模型：TinyB 骨干 + M2（相位轨道）+ M7（按频带的不变证据通路）。网络读原始窗口，不处理频偏；M7 读去掉频偏后的窗口；两边的证据在输出层相加。",
     "- 全部由已完成运行保存的逐窗口预测加上冻结的 M7 算出，没有新训练，没有调任何东西。", "",
     "## 表 1：逐步加模块（WiSig，4 折平均 CR / CRD）", "", "| 子集 | 种子 | B0 | + M2（B2） | + M7（B2 + M7） | B2 + M7 − B0 | + M7 这一步 |", "|---|---|---|---|---|---|---|"]
for ds in ("ManyRx", "ManySig"):
    for seed in (2023, 2024, 2025, "mean"):
        w = WS[f"{ds}_{seed}"]
        b = "**" if seed == "mean" else ""
        L.append(f"| {b}{ds}{b} | {b}{'三种子平均' if seed == 'mean' else seed}{b} | {b}{f2(w['B0'])}{b} | {b}{f2(w['B2'])}{b} | {b}{f2(w['B2+M7'])}{b} | {b}{fd(w['B2+M7'], w['B0'])}{b} | {b}{fd(w['B2+M7'], w['B2'])}{b} |")
L += ["", "- 素骨干直接加 M7（三种子平均）：" + "；".join(f"{ds} {f2(WS[ds + '_mean']['B0+M7'])}（比 B0 {fd(WS[ds + '_mean']['B0+M7'], WS[ds + '_mean']['B0'])}）" for ds in ("ManyRx", "ManySig")) + "。", "",
      "## 表 2：WiFi_RFFI（作者协议，训练一台接收机，5 个种子平均）", "",
      "| 检验 | B0（原始输入） | B2（原始输入） | B0 + M7 | B2 + M7（主模型） | B2 只去频偏 | 作者的方法（原文读数） |", "|---|---|---|---|---|---|---|"]
REF = {"有线，8 格": ("80.06", "RD 87.2（要参考设备），DV 54.1"), "走廊，8 格": ("88.86", "HL 83.8，DV 50.5"), "办公室，8 格": ("83.92", "HL 73.2，DV 47.2"), "走廊 → 办公室，20 格": ("—", "HL 75.8，DV 52.0")}
for nm in ("有线，8 格", "走廊，8 格", "办公室，8 格", "走廊 → 办公室，20 格"):
    w = WF[nm]
    b0 = f"{w['B0'][0]:.2f}" if "B0" in w else "62.64"
    b0m = f"{w['B0'][1]:.2f}" if "B0" in w else "—"
    L.append(f"| {nm} | {b0} | {w['B2'][0]:.2f} | {b0m} | **{w['B2'][1]:.2f}** | {REF[nm][0]} | {REF[nm][1]} |")
L += ["", "- 有线的 B0（原始输入）62.64 取自实验 107 的汇总；它的逐窗口预测在服务器上，所以有线的 B0 + M7 还没有。",
      "- B2 只去频偏：实验 108 的结果文件（单接收机训练）。作者的读数：有线图 8，走廊图 19 / 25，办公室图 16。",
      "- 这些 WiFi_RFFI 数是事后算的：有线是 M7 的设计数据，走廊、办公室、走廊 → 办公室在诊断 115 里用过一次。"]
open(outm, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
