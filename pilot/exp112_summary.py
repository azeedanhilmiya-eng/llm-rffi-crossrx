"""exp112_summary.py (2026-12-10, experiment 112, registered in 千问实验记录.md before the data were opened; this script is
written before any result exists). Blind test of the frozen main model (B2 raw input + M7) on the two untouched WiFi_RFFI
scenarios, office NLOS 20240611 and office moving 20240617; 5 seeds x 5 training receivers.
  X1  corridor 20251109 trained -> 20240611, different receivers, 20 cells (8 devices; authors' Fig. 25 (b), HL 71.5)
  X2  corridor trained -> 20240617, different receivers, 20 cells (HL 69.0)
  S1  20240611 same scenario, the 8 cells testing Rx1 and Rx3 (10 devices)
  S2  20240617 same scenario, the same 8 cells
Registered criteria:
  K1  in X1 and X2 the main model is >= 10 points above B2 (raw input)
  K2  in X1 and X2 the main model is >= 1 point above the authors' HL reading (71.5, 69.0; reading error about 0.5)
  K3  in all four tests the main model is above each of the four external baselines
  three hold -> "holds on untouched scenarios"; two -> "partly"; one or none -> "does not hold"
The main model's number is the runner's own "m7_acc" (wifirffi_run10.py --m7); it is recomputed here from the saved
probabilities with m7_inv.py as a check (the two must agree within 0.05 on every test), together with M7 alone.
usage: python3 -E exp112_summary.py <exp112 results dir> <wifi npz dir> <out.md> [--dry]
       --dry: code check on experiment 106's finished runs (corridor -> office 20240609 as "cn", office as "wn");
              those numbers are old and known, nothing of experiment 112 is read
"""
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402

DRY = "--dry" in sys.argv
D, N, out = [a for a in sys.argv[1:] if not a.startswith("--")][:3]
assert not os.path.exists(out), f"{out} exists: not overwritten"
D8, D10 = [1, 6, 7, 8, 9, 12, 13, 14], [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]
RXS = [1, 2, 3, 4, 5]
CROSS = [(r, t) for r in RXS for t in RXS if r != t]
FIG = [c for c in CROSS if c[1] in (1, 3)]
SAME = [(r, r) for r in RXS]
BLS = [("FAN", "fan", ""), ("WaveMLP", "wavemlp", ""), ("ASKNet", "asknet", ""), ("IB-RFF", "ibrff", "_a0.01")]
if DRY:
    BLOCKS = [("cn", dict(kind="cross", folder="corridor", pre="wc", train="20251109", test="20240609", devs=D8, name="（试算）走廊 → 20240609", hl=75.8)),
              ("wn", dict(kind="same", folder="office", pre="wo", train="20240609", devs=D10, name="（试算）20240609 同场景", hl=None))]
else:
    BLOCKS = [("cn", dict(kind="cross", folder="cn", pre="cn", train="20251109", test="20240611", devs=D8, name="X1 走廊 → 20240611（非视距），不同接收机 20 格", hl=71.5)),
              ("cm", dict(kind="cross", folder="cm", pre="cm", train="20251109", test="20240617", devs=D8, name="X2 走廊 → 20240617（移动），不同接收机 20 格", hl=69.0)),
              ("wn", dict(kind="same", folder="wn", pre="wn", train="20240611", devs=D10, name="S1 20240611 同场景，8 格", hl=None)),
              ("wm", dict(kind="same", folder="wm", pre="wm", train="20240617", devs=D10, name="S2 20240617 同场景，8 格", hl=None))]


def perm(n, s):
    i = list(range(n))
    random.seed(s)
    random.shuffle(i)
    return np.array(i)


def cells(day, devs):
    Z = np.load(os.path.join(N, f"wifirffi_{day}_w256_first500.npz"))
    X, RX, DEV, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int)
    C = {}
    for r in RXS:
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            C[r, ci] = M7.band_features(X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64))
    return C


def part(C, r, nd, s, train):
    F = []
    for ci in range(nd):
        n = len(C[r, ci])
        p = perm(n, s)
        F.append(C[r, ci][p[:round(n * 0.6)] if train else p[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]])
    return np.concatenate(F), np.concatenate([np.full(len(f), ci) for ci, f in enumerate(F)])


def jload(folder, tag):
    f = os.path.join(D, folder, tag + ".json")
    return json.load(open(f)) if os.path.exists(f) else None


def block(b, B):
    """-> {model: {(r, t): [per seed]}}, number of runs per model"""
    pre, cross, nd = B["pre"], B["kind"] == "cross", len(B["devs"])
    key = (lambda t: f"x{t}") if cross else (lambda t: str(t))
    A, runs = {}, {}

    def add(model, j, field="acc"):
        if j is None:
            return
        ok = False
        for t in RXS:
            k = key(t)
            if k in j["results"] and field in j["results"][k]:
                A.setdefault(model, {}).setdefault((j["_r"], t), []).append(j["results"][k][field])
                ok = True
        if ok:
            runs[model] = runs.get(model, 0) + 1

    for s in range(5):
        for r in RXS:
            for model, tag, field in (("B2（原始输入）", f"{pre}_P_tr{r}_pk9sr3-20_osup_s{s}", "acc"), ("主模型 B2 + M7", f"{pre}_P_tr{r}_pk9sr3-20_osup_s{s}", "m7_acc"),
                                      ("B0（原始输入）", f"{pre}_T_tr{r}_s{s}", "acc"), ("B0 + M7", f"{pre}_T_tr{r}_s{s}", "m7_acc"),
                                      ("B2 只去频偏", f"{pre}_P_tr{r}_pk9sr3-20_osup_cfr_s{s}", "acc")):
                j = jload(B["folder"], tag)
                if j is not None:
                    j["_r"] = r
                add(model, j, field)
            for name, m, suf in BLS:
                j = jload(B["folder"], f"{pre}bl_{m}_tr{r}{suf}_s{s}")
                if j is not None:
                    j["_r"] = r
                add(name, j)
    # offline: M7 alone and the fused numbers recomputed from the saved probabilities
    Ctr = cells(B["train"], B["devs"])
    Cte = cells(B["test"], B["devs"]) if cross else Ctr
    pk = "x_rx" if cross else "rx"
    for s in range(5):
        for r in RXS:
            m = M7.fit(*part(Ctr, r, nd, s, True), nd)
            Z = {}
            for model, tag in (("B2 + M7（离线复算）", f"probs_{pre}_P_tr{r}_pk9sr3-20_osup_s{s}.npz"), ("B0 + M7（离线复算）", f"probs_{pre}_T_tr{r}_s{s}.npz")):
                f = os.path.join(D, B["folder"], tag)
                if os.path.exists(f):
                    Z[model] = np.load(f)
                    runs[model] = runs.get(model, 0) + 1
            runs["M7 单独"] = runs.get("M7 单独", 0) + 1
            for t in RXS:
                if not cross and t == r:
                    continue
                F, y = part(Cte, t, nd, s, False)
                e = M7.evidence(F, m)
                A.setdefault("M7 单独", {}).setdefault((r, t), []).append(float(100 * (e.argmax(1) == y).mean()))
                for model, z in Z.items():
                    assert np.array_equal(z[f"y_{pk}{t}"].astype(int), y), ("labels differ", b, model, r, s, t)
                    A.setdefault(model, {}).setdefault((r, t), []).append(float(100 * (M7.fuse(z[f"{pk}{t}"].astype(np.float64), e).argmax(1) == y).mean()))
    return A, runs


def mean(A, model, cl):
    if model not in A:
        return None
    v = [np.mean(A[model][c]) for c in cl if c in A[model]]
    return float(np.mean(v)) if len(v) == len(cl) else None


f2 = lambda v: "—" if v is None else f"{v:.2f}"
MODELS = ["主模型 B2 + M7", "B2（原始输入）", "B2 只去频偏", "B0（原始输入）", "B0 + M7", "M7 单独"] + [n for n, _, _ in BLS]
L = ["# 实验 112：主模型在两个没碰过的 WiFi_RFFI 场景上的盲测（模型冻结；5 个种子平均）" if not DRY else "# 试算（实验 106 的旧数据，只检查代码）", ""]
T, RUNS, CHK = {}, {}, []
for b, B in BLOCKS:
    A, runs = block(b, B)
    cl = CROSS if B["kind"] == "cross" else FIG
    T[b] = {m: mean(A, m, cl) for m in MODELS + ["B2 + M7（离线复算）", "B0 + M7（离线复算）"]}
    RUNS[b] = runs
    L += [f"## {B['name']}", "", "| 模型 | 运行数 | 准确率 | " + ("同一接收机 5 格 |" if B["kind"] == "cross" else "20 格 |"), "|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {runs.get(m, 0)} | {f2(T[b][m])} | {f2(mean(A, m, SAME if B['kind'] == 'cross' else CROSS))} |")
    if B["hl"] is not None:
        L.append(f"| 作者 HL（论文图 25 读数） | — | {B['hl']:.1f} | — |")
    for a, o in (("主模型 B2 + M7", "B2 + M7（离线复算）"), ("B0 + M7", "B0 + M7（离线复算）")):
        if T[b][a] is not None and T[b][o] is not None:
            CHK.append(abs(T[b][a] - T[b][o]))
            L.append(f"- 核对：{a} 训练脚本的数 {T[b][a]:.2f}，离线复算 {T[b][o]:.2f}。")
        elif T[b][o] is not None:
            L.append(f"- {a}：结果文件里没有训练脚本算的数，离线复算是 {T[b][o]:.2f}。")
    L.append("")
if DRY:
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0)
assert not CHK or max(CHK) < 0.05, ("the runner's M7 numbers and the offline ones differ: stop", CHK)
MAIN, need = "主模型 B2 + M7", lambda b, ms: all(RUNS[b].get(m, 0) == 25 for m in ms)
k1 = k2 = k3 = None
if all(need(b, [MAIN, "B2（原始输入）"]) for b in ("cn", "cm")):
    d1 = [T[b][MAIN] - T[b]["B2（原始输入）"] for b in ("cn", "cm")]
    k1 = all(d >= 10 for d in d1)
    d2 = [T[b][MAIN] - dict(BLOCKS)[b]["hl"] for b in ("cn", "cm")]
    k2 = all(d >= 1 for d in d2)
blnames = [n for n, _, _ in BLS]
if all(need(b, [MAIN] + blnames) for b, _ in BLOCKS):
    d3 = {b: min(T[b][MAIN] - T[b][n] for n in blnames) for b, _ in BLOCKS}
    k3 = all(v > 0 for v in d3.values())
vd = lambda k: "未评估（运行不全）" if k is None else ("**成立**" if k else "**不成立**")
L += ["## 按登记判读", ""]
L.append(f"- K1（X1、X2 上主模型比 B2 原始输入高 10 分以上）：{vd(k1)}" + ("" if k1 is None else f"（{d1[0]:+.2f}，{d1[1]:+.2f}）"))
L.append(f"- K2（X1、X2 上主模型比作者 HL 高 1 分以上）：{vd(k2)}" + ("" if k2 is None else f"（{d2[0]:+.2f}，{d2[1]:+.2f}）"))
L.append(f"- K3（四个检验上主模型高于全部四个外部基线）：{vd(k3)}" + ("" if k3 is None else "（主模型减最高的基线：" + "，".join(f"{b} {v:+.2f}" for b, v in d3.items()) + "）"))
if None in (k1, k2, k3):
    L.append("- 总判读：**待定**（还有判据没法评估）。")
else:
    n = sum((k1, k2, k3))
    L.append("- 总判读：" + {3: "**主模型在没碰过的场景上成立**。", 2: "**部分成立**（见上，哪条不成立）。"}.get(n, "**不成立**：WiFi_RFFI 上的结论只限于已用的三个场景。"))
L += ["", "## 只报告", ""]
for b in ("wn", "wm"):
    if T[b][MAIN] is not None and T[b]["B2 只去频偏"] is not None:
        L.append(f"- {dict(BLOCKS)[b]['name']}：主模型 − B2 只去频偏 = {T[b][MAIN] - T[b]['B2 只去频偏']:+.2f}")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
