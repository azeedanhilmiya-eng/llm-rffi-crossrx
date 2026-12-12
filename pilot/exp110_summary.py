"""exp110_summary.py (2026-12-10, experiment 110; written before the results of exp110_m7.py were seen).
Tables from exp110_m7.json. A: official numbers of M7 next to the finished runs. B: ablations (reported only).
Consistency check (registered): on WiSig, B2 + M6 + M7 with M7 fitted on the network's own training split against the
numbers of diagnostics 114b / 115 (ManySig three-seed mean 96.56 / 96.22; ManyRx seeds 2024, 2025 mean 93.77 / 92.61):
a difference above 0.3 is flagged.
usage: python3 -E exp110_summary.py <exp110_m7.json>
"""
import json
import sys

import numpy as np

R = json.load(open(sys.argv[1]))
FIG8 = ["21", "31", "41", "51", "13", "23", "43", "53"]
CROSS = [f"{r}{t}" for r in range(1, 6) for t in range(1, 6) if r != t]
SAME = [f"{r}{r}" for r in range(1, 6)]
L = ["# 实验 110：模块 M7（按频带的不变证据通路）的正式结果和消融", "",
     f"- 参数量：6 类 {R['parameters']['6 classes']}，8 类 {R['parameters']['8 classes']}，10 类 {R['parameters']['10 classes']}（闭式拟合，不参加网络训练）。",
     f"- WiSig 的训练划分复现核对：{sum(v == 'split reproduced' for v in R['checks'].values())} / {len(R['checks'])} 个（子集，种子，折）逐窗口一致。", ""]
W = R["wisig"]
g = lambda grp, key: (W[grp]["CR"][key], W[grp]["CRD"][key]) if (grp in W and key in W[grp]["CR"]) else None
f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}" if v else "—"
fd = lambda a, b: f"{a[0] - b[0]:+.2f} / {a[1] - b[1]:+.2f}" if (a and b) else "—"
L += ["## A1：WiSig（4 折平均，CR / CRD）", "", "| 子集 | 种子 | B0 | B0 + M7 | B2 | B2 + M7 | B2 + M6 | B2 + M6 + M7 | M7 单独 |", "|---|---|---|---|---|---|---|---|---|"]
MEAN = {}
for ds in ("ManyRx", "ManySig"):
    seeds = [s for s in (2023, 2024, 2025) if f"{ds}_{s}" in W]
    for s in seeds:
        grp = f"{ds}_{s}"
        L.append(f"| {ds} | {s} | " + " | ".join(f2(g(grp, k)) for k in ("B0", "B0+M7", "B2", "B2+M7", "B2+M6", "B2+M6+M7", "M7_alone")) + " |")
    row = []
    for k in ("B0", "B0+M7", "B2", "B2+M7", "B2+M6", "B2+M6+M7", "M7_alone"):
        vs = [g(f"{ds}_{s}", k) for s in seeds if g(f"{ds}_{s}", k)]
        MEAN[ds, k] = (tuple(np.mean(vs, 0)), len(vs)) if vs else None
        row.append(f"{f2(MEAN[ds, k][0])}（{MEAN[ds, k][1]} 个种子）" if MEAN[ds, k] else "—")
    L.append(f"| **{ds}** | **平均** | " + " | ".join(row) + " |")
L.append("")
for ds in ("ManyRx", "ManySig"):
    seeds = [s for s in (2023, 2024, 2025) if g(f"{ds}_{s}", "B2")]
    pair = lambda a, b: fd(tuple(np.mean([g(f"{ds}_{s}", a) for s in seeds], 0)), tuple(np.mean([g(f"{ds}_{s}", b) for s in seeds], 0)))
    L.append(f"- {ds}（有 B2 预测的种子 {'、'.join(map(str, seeds))}）：B2 + M6 + M7 − B2 = {pair('B2+M6+M7', 'B2')}；− (B2 + M6) = {pair('B2+M6+M7', 'B2+M6')}；"
             f"B2 + M7 − B2 = {pair('B2+M7', 'B2')}" + (f"；B0 + M7 − B0 = {pair('B0+M7', 'B0')}" if all(g(f'{ds}_{s}', 'B0') for s in seeds) else ""))
ms = tuple(np.mean([g(f"ManySig_{s}", "B2+M6+M7") for s in (2023, 2024, 2025)], 0))
mr = tuple(np.mean([g(f"ManyRx_{s}", "B2+M6+M7") for s in (2024, 2025)], 0))
flag = lambda a, b: "一致（差 ≤ 0.3）" if max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 0.3 else "**差超过 0.3**"
L += [f"- 一致性：ManySig 三种子 B2 + M6 + M7 = {f2(ms)}（诊断 114b：96.56 / 96.22）→ {flag(ms, (96.56, 96.22))}；"
      f"ManyRx 种子 2024、2025 = {f2(mr)}（诊断 115：93.77 / 92.61）→ {flag(mr, (93.77, 92.61))}", ""]
F = R["wifi"]
cm = lambda sc, key, cl: float(np.mean([F[sc][c][key] for c in cl]))
SETS = [("wired", "有线，图 8 的 8 格", FIG8), ("wired", "有线，20 格", CROSS), ("corridor", "走廊，8 格", FIG8), ("corridor", "走廊，20 格", CROSS),
        ("office", "办公室，8 格", FIG8), ("office", "办公室，20 格", CROSS), ("corridor_to_office", "走廊 → 办公室，不同接收机 20 格", CROSS),
        ("corridor_to_office", "走廊 → 办公室，同一接收机 5 格", SAME)]
L += ["## A2：WiFi_RFFI（5 个种子平均）", "", "| 检验 | M7 单独 | B2 + M6 | B2 + M6 + M7 | 差 |", "|---|---|---|---|---|"]
for sc, nm, cl in SETS:
    a, b = cm(sc, "net", cl), cm(sc, "net+M7", cl)
    L.append(f"| {nm} | {cm(sc, 'M7_alone', cl):.2f} | {a:.2f} | {b:.2f} | {b - a:+.2f} |")
VN = [("M7", "M7（全部特征，各频带各自判别，先去频偏）"), ("mag", "只用幅度"), ("ph2", "只用相位二阶差分"), ("mag_ph1", "幅度 + 相位一阶差分"), ("joint", "所有频带合在一起"),
      ("raw", "读原始窗口"), ("second", "换成第二个网络")]
L += ["", "## B：消融（都加在 B2 + M6 旁边，a = 1；只报告）", "", "| 数据 | B2 + M6 | " + " | ".join(n for _, n in VN) + " |", "|---|---|" + "---|" * len(VN)]
for ds, seeds in (("ManySig", (2023, 2024, 2025)), ("ManyRx", (2024, 2025))):
    row = []
    for v, _ in VN:
        key = "B2+M6+M7" if v == "M7" else f"B2+M6+{v}"
        vs = [g(f"{ds}_{s}", key) for s in seeds]
        row.append(f2(tuple(np.mean(vs, 0))) if all(vs) else "—")
    L.append(f"| WiSig {ds}（CR / CRD；种子 {'、'.join(map(str, seeds))}） | {f2(tuple(np.mean([g(f'{ds}_{s}', 'B2+M6') for s in seeds], 0)))} | " + " | ".join(row) + " |")
for sc, nm, cl in SETS:
    if "20 格" in nm and sc != "corridor_to_office":
        continue
    row = [f"{cm(sc, 'net+' + v, cl):.2f}" if f"net+{v}" in F[sc][cl[0]] else "—" for v, _ in VN]
    L.append(f"| WiFi_RFFI {nm} | {cm(sc, 'net', cl):.2f} | " + " | ".join(row) + " |")
print("\n".join(L))
