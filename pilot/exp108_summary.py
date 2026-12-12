"""exp108_summary.py (2026-12-09, written before any experiment 108 result): does the sign of (CFO removal - raw input)
follow the training coverage of the CFO drift? Same data; only the training receivers change. B2 everywhere.
WiFi_RFFI (<runs_exp108>/wifi, wifirffi_run8.py), mean over the 5 seeds per cell:
  one  (authors' protocol, one training receiver): G1 = mean over the 20 cross-receiver cells of CFO removal - raw
  four (four training receivers, 1/4 of each one's parts): G4 = mean over the 5 held-out cells of CFO removal - raw
WiSig ManySig seed 2023, CR and CRD:
  nine (9 training receivers; raw = experiment 104, CFO removal = experiment 107): G9 = 4-fold mean of CFO removal - raw
  one  (<runs_exp108>/wisig, wisig_one_run.py): G1w = 4-fold mean of (mean over the fold's 9 single training receivers of
       CFO removal - raw)
Registered verdicts:
  V1 (WiFi_RFFI; a scenario counts only if G1 >= 5): coverage supported if G4 <= G1 / 2 in at least 2 counted scenarios;
     not supported if G4 >= 0.8 G1 in at least 2 counted scenarios; otherwise undecided.
  V2 (WiSig): coverage supported if G1w - G9 >= 2 on both CR and CRD; not supported if |G1w - G9| < 1 on both; otherwise
     undecided.
Report only: every accuracy; the one-receiver raw runs against experiments 87 (wired) and 106 (corridor, office), which used
the same code path (wifirffi_run8.py without --train_rxs is wifirffi_run7.py): the difference should be 0.
usage: python3 -E exp108_summary.py <runs_exp108> <runs_exp104> <runs_exp107> <runs_exp87/runs/exp87> <runs_exp106>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d108, d104, d107, d87, d106 = sys.argv[1:6]
RXS = [1, 2, 3, 4, 5]
SC = {"x8w": "有线 20240517", "x8c": "走廊 20251109", "x8o": "办公室 20240609"}
L = ["# 实验 108：改训练覆盖后，\"只去频偏 − 原始输入\"怎样变（B2；登记的判读在最后）", ""]

# ---------------------------------------------------------------- WiFi_RFFI
W = {}   # (scenario, mode, kind) -> {(train key, test rx): [acc per seed]}
for f in sorted(glob.glob(os.path.join(d108, "wifi", "x8*.json"))):
    m = re.match(r"^(x8[wco])_P_(?:trs(\d+)|tr(\d))_pk9sr3-20_osup(_cfr)?_s(\d)\.json$", os.path.basename(f))
    assert m, f
    j = json.load(open(f))
    kind = "cfr" if m.group(4) else "raw"
    if m.group(2):
        trs = [int(c) for c in m.group(2)]
        assert sorted(j["train_rxs"]) == trs and len(trs) == 4, f
        held = [r for r in RXS if r not in trs][0]
        W.setdefault((m.group(1), "four", kind), {}).setdefault((m.group(2), held), []).append(j["results"][str(held)]["acc"])
    else:
        r = int(m.group(3))
        for t in RXS:
            if t != r:
                W.setdefault((m.group(1), "one", kind), {}).setdefault((r, t), []).append(j["results"][str(t)]["acc"])


def wmean(sc, mode, kind):
    C = W.get((sc, mode, kind), {})
    want = 20 if mode == "one" else 5
    if len(C) != want or any(len(v) != 5 for v in C.values()):
        return None, sum(len(v) for v in C.values())
    return float(np.mean([np.mean(v) for v in C.values()])), sum(len(v) for v in C.values())


L += ["## WiFi_RFFI（5 个种子平均；一台训练：20 个跨接收机格子；四台训练：5 个留出格子）", "",
      "| 场景 | 训练接收机 | 原始输入 | 只去频偏 | 差（只去频偏 − 原始） | 运行数（原始 / 去频偏） |", "|---|---|---|---|---|---|"]
G = {}
for sc, name in SC.items():
    for mode, mname in (("one", "一台（作者协议）"), ("four", "四台，各取 1/4")):
        r_, nr = wmean(sc, mode, "raw")
        c_, nc = wmean(sc, mode, "cfr")
        g = (c_ - r_) if (r_ is not None and c_ is not None) else None
        G[sc, mode] = g
        f2 = lambda v: f"{v:.2f}" if v is not None else "—"
        L.append(f"| {name} | {mname} | {f2(r_)} | {f2(c_)} | {f'{g:+.2f}' if g is not None else '—'} | {nr} / {nc} |")
L.append("")
counted = [sc for sc in SC if G[sc, "one"] is not None and G[sc, "four"] is not None and G[sc, "one"] >= 5]
sup = [sc for sc in counted if G[sc, "four"] <= G[sc, "one"] / 2]
rej = [sc for sc in counted if G[sc, "four"] >= 0.8 * G[sc, "one"]]
done_w = all(G[sc, m] is not None for sc in SC for m in ("one", "four"))
v1 = ("覆盖成立" if len(sup) >= 2 else "覆盖不成立" if len(rej) >= 2 else "说不清") if done_w else "还没跑完"
L += [f"- V1：计入的场景（一台训练时差 ≥ 5）{[SC[s] for s in counted]}；四台训练时差 ≤ 一半的 {[SC[s] for s in sup]}；"
      f"≥ 0.8 倍的 {[SC[s] for s in rej]} → **{v1}**", ""]
# one-receiver raw against experiments 87 / 106 (same code path)
dif = []
for sc, ref_dir, pre in (("x8w", d87, "wr"), ("x8c", os.path.join(d106, "corridor"), "wc"), ("x8o", os.path.join(d106, "office"), "wo")):
    for r in RXS:
        for s in range(5):
            a = os.path.join(d108, "wifi", f"{sc}_P_tr{r}_pk9sr3-20_osup_s{s}.json")
            b = os.path.join(ref_dir, f"{pre}_P_tr{r}_pk9sr3-20_osup_s{s}.json")
            if os.path.exists(a) and os.path.exists(b):
                ja, jb = json.load(open(a)), json.load(open(b))
                dif += [abs(ja["results"][str(t)]["acc"] - jb["results"][str(t)]["acc"]) for t in RXS]
L += [f"- 对照（只报告）：一台训练、原始输入的 {len(dif) // 5} 次运行和实验 87 / 106 的同名运行比，各接收机准确率最大差 "
      + (f"{max(dif):.4f}" if dif else "—") + "（同一条代码路径，应为 0）", ""]

# ---------------------------------------------------------------- WiSig ManySig 2023
def acc(path):
    c = list(json.load(open(path))["res"].values())[0]["cond"]
    return c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]


def nine(folder, k):
    fs = [f for f in glob.glob(os.path.join(folder, f"smallP_ManySig_d64_noaug_osup_pk9sr*_r{k}_s2023.json")) if "_cfob" not in f]
    assert len(fs) <= 1, fs
    return acc(fs[0]) if fs else None


L += ["## WiSig ManySig 种子 2023（CR / CRD）", "",
      "| 折 | 九台训练：原始 | 九台：只去频偏 | 九台：差 | 一台训练：原始（9 台平均） | 一台：只去频偏 | 一台：差 | 一台训练的运行数（原始 / 去频偏） |",
      "|---|---|---|---|---|---|---|---|"]
G9, G1w, KEPT = [], [], []
for k in range(4):
    r9, c9 = nine(os.path.join(d104, "ManySig_s2023"), k), nine(os.path.join(d107, "ManySig_s2023_cfr"), k)
    one = {}
    for kind in ("raw", "cfr"):
        v = []
        for i in range(9):
            fs = glob.glob(os.path.join(d108, "wisig", f"ManySig_s2023_one{i}_{kind}", f"smallP_ManySig_d64_noaug_osup_pk9sr*_r{k}_s2023.json"))
            if fs:
                v.append(acc(fs[0]))
                sc_ = glob.glob(os.path.join(d108, "wisig", f"ManySig_s2023_one{i}_{kind}", f"one_hook_{k}_2023_P.json"))
                if sc_:
                    h = json.load(open(sc_[0]))
                    KEPT.append((k, i, kind, h["keep_rx"], sum(u.get("kept", 0) for u in h["units"])))
        one[kind] = v
    g9 = (c9[0] - r9[0], c9[1] - r9[1]) if (r9 and c9) else None
    full = len(one["raw"]) == 9 and len(one["cfr"]) == 9
    mr = tuple(np.mean(one["raw"], 0)) if one["raw"] else None
    mc = tuple(np.mean(one["cfr"], 0)) if one["cfr"] else None
    g1 = (mc[0] - mr[0], mc[1] - mr[1]) if (full and mr and mc) else None
    if g9:
        G9.append(g9)
    if g1:
        G1w.append(g1)
    f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}" if v else "—"
    fd = lambda v: f"{v[0]:+.2f} / {v[1]:+.2f}" if v else "—"
    L.append(f"| {k} | {f2(r9)} | {f2(c9)} | {fd(g9)} | {f2(mr)} | {f2(mc)} | {fd(g1)} | {len(one['raw'])} / {len(one['cfr'])} |")
if len(G9) == 4 and len(G1w) == 4:
    g9, g1 = np.mean(G9, 0), np.mean(G1w, 0)
    dd = g1 - g9
    v2 = ("覆盖成立" if (dd[0] >= 2 and dd[1] >= 2) else "覆盖不成立" if (abs(dd[0]) < 1 and abs(dd[1]) < 1) else "说不清")
    L += [f"| **4 折平均** | | | **{g9[0]:+.2f} / {g9[1]:+.2f}** | | | **{g1[0]:+.2f} / {g1[1]:+.2f}** | |", "",
          f"- V2：一台训练的差 − 九台训练的差 = {dd[0]:+.2f} / {dd[1]:+.2f}（CR / CRD）→ **{v2}**"]
else:
    L += ["", f"- V2：还没跑完（九台 {len(G9)} 折，一台 {len(G1w)} 折齐全）"]
if KEPT:
    L.append(f"- 一台训练的旁路记录：{len(KEPT)} 个；每次保留的窗口数（按加载次数累计）最少 {min(x[4] for x in KEPT)}，最多 {max(x[4] for x in KEPT)}")
fails = [f for f in glob.glob(os.path.join(d108, "*", "*.log")) + glob.glob(os.path.join(d108, "wisig", "*", "*.log"))
         if not os.path.exists(f[:-4] + ".json")]
L += ["", f"没有 json 的运行：{len(fails)}" + ("（" + "，".join(os.path.basename(f) for f in sorted(fails)[:10]) + "）" if fails else "")]
print("\n".join(L))
