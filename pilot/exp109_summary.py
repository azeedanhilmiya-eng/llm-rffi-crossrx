"""exp109_summary.py (2026-12-09, written before any experiment 109 result): B2 + M6c (M6 with the coverage-matched removal
strength) and the diagnostic B2 + M6z (M6's branch, the window not derotated), next to the original B2 and B2 + M6.
Sources. B2, B2 + M6: ManyRx 2023 from experiment 93's summary (B2) and experiment 102 (runs_exp102/snap1/ManyRx); ManySig
2023 and ManyRx 2024 from experiment 104; ManySig 2024, 2025 and ManyRx 2025 from experiment 107. M6c, M6z:
<runs_exp109>/<subset>_s<seed>. WiFi_RFFI wired: <runs_exp109>/wifi (M6c); B2 + M6 = 89.04 (Fig. 8's 8 cells) / 89.89 (20
cells) from experiment 102.
Registered verdicts (CR / CRD are 4-fold means; "three-seed mean" = mean over the seeds 2023, 2024, 2025):
  P1 (ManySig): M6c passed fold 0 on the three seeds and the three-seed mean of M6c - B2 is >= -0.5 on CR and on CRD.
  P2 (ManyRx):  the same on ManyRx.
  P3 (WiFi_RFFI wired, Fig. 8's 8 cells, 5 seeds): M6c >= 88.04 (M6's 89.04 - 1).
  M6c replaces M6 as the CFO module only if P1, P2 and P3 all hold.
Report only: M6z (is M6's loss on ManySig in the removal or in the branch?), the removal ratios used, per-fold values.
usage: python3 -E exp109_summary.py <runs_exp109> <runs_exp107> <runs_exp104> <runs_exp102/snap1/ManyRx>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d109, d107, d104, d102 = sys.argv[1:5]
MR23_B2 = [(96.10, 95.03), (87.30, 89.94), (97.46, 97.30), (93.60, 89.39)]   # experiment 93's summary
KINDS = {"plain": "B2", "cfob": "B2 + M6", "cfobz": "B2 + M6z（不去频偏）", "cfobc": "B2 + M6c（按覆盖去）"}
RM = {}   # (subset, kind) -> list of the runs' experiment 109 self-check dicts


def kind_of(name):
    if "_cfobt" in name:
        return None
    for k in ("cfobc", "cfobz", "cfob"):
        if f"_{k}_" in name:
            return k
    return "plain"


def collect(folder, ds, seed, kind):
    """-> {fold: (CR, CRD)} of arm P"""
    out = {}
    for f in glob.glob(os.path.join(folder, f"smallP_{ds}_d64_noaug*_r*_s{seed}.json")):
        if kind_of(os.path.basename(f)) != kind:
            continue
        r = int(re.search(r"_r(\d)_s\d+\.json$", f).group(1))
        j = json.load(open(f))
        c = list(j["res"].values())[0]["cond"]
        out[r] = (c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"])
        e = j.get("selfcheck", {}).get("exp102", {}).get("exp109")
        if e:
            RM.setdefault((ds, kind), []).append(e)
    return out


def src(ds, seed):
    if (ds, seed) == ("ManyRx", 2023):
        return dict(plain=dict(enumerate(MR23_B2)), cfob=collect(d102, ds, seed, "cfob"))
    folder = os.path.join(d104, f"{ds}_s{seed}") if (ds, seed) in (("ManySig", 2023), ("ManyRx", 2024)) else os.path.join(d107, f"{ds}_s{seed}")
    return dict(plain=collect(folder, ds, seed, "plain"), cfob=collect(folder, ds, seed, "cfob"))


avg = lambda F: tuple(np.mean([F[r] for r in sorted(F)], 0)) if len(F) == 4 else None
f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}" if v is not None else "—"
fd = lambda v: f"{v[0]:+.2f} / {v[1]:+.2f}" if v is not None else "—"
sub = lambda a, b: (a[0] - b[0], a[1] - b[1]) if (a is not None and b is not None) else None
L = ["# 实验 109：按训练覆盖定去除比例的 M6c，和不去频偏的 M6z（B2 骨干；CR / CRD）", ""]
VER = {}
ALL = {}
for ds in ("ManySig", "ManyRx"):
    L += [f"## WiSig {ds}（4 折平均）", "", "| 种子 | B2 | B2 + M6 | B2 + M6z | B2 + M6c | M6c − B2 | M6c 的第 0 折（对 B2） |", "|---|---|---|---|---|---|---|"]
    rows = []
    for seed in (2023, 2024, 2025):
        G = src(ds, seed)
        G["cfobz"] = collect(os.path.join(d109, f"{ds}_s{seed}"), ds, seed, "cfobz")
        G["cfobc"] = collect(os.path.join(d109, f"{ds}_s{seed}"), ds, seed, "cfobc")
        ALL[ds, seed] = G
        m = {k: avg(v) for k, v in G.items()}
        if 0 in G["cfobc"] and 0 in G["plain"]:
            c0, p0 = G["cfobc"][0], G["plain"][0]
            f0 = "没过" if (c0[1] < p0[1] - 2 or c0[0] < p0[0] - 1) else "过"
            f0s = f"{f0}（{c0[0]:.2f} / {c0[1]:.2f} 对 {p0[0]:.2f} / {p0[1]:.2f}）"
        else:
            f0, f0s = None, "还没跑"
        rows.append((m, f0))
        zs = f2(m["cfobz"]) if m["cfobz"] is not None else (f"只有第 0 折 {f2(G['cfobz'][0])}" if 0 in G["cfobz"] else "—")
        L.append(f"| {seed} | {f2(m['plain'])} | {f2(m['cfob'])} | {zs} | {f2(m['cfobc'])} | {fd(sub(m['cfobc'], m['plain']))} | {f0s} |")
    done = all(f0 is not None for _, f0 in rows)
    passed = all(f0 == "过" and m["cfobc"] is not None and m["plain"] is not None for m, f0 in rows)
    if passed:
        mm = {k: tuple(np.mean([m[k] for m, _ in rows], 0)) for k in ("plain", "cfobc")}
        dd = sub(mm["cfobc"], mm["plain"])
        ok = dd[0] >= -0.5 and dd[1] >= -0.5
        L.append(f"| **三种子平均** | **{f2(mm['plain'])}** | | | **{f2(mm['cfobc'])}** | **{fd(dd)}** | |")
        VER[ds] = ("成立" if ok else "不成立", f"三种子平均 M6c − B2 = {fd(dd)}")
    elif done:
        VER[ds] = ("不成立", "有种子第 0 折没过：" + "，".join(str(s) for s, (_, f0) in zip((2023, 2024, 2025), rows) if f0 == "没过")
                   if any(f0 == "没过" for _, f0 in rows) else "第 0 折过了但后面的折不全")
    else:
        VER[ds] = ("还没跑完", "")
    # attribution (report only): the diagnostic arm against B2 and against M6, seeds where all three have 4 folds
    att = [(m["cfobz"], m["plain"], m["cfob"]) for m, _ in rows if m["cfobz"] is not None and m["plain"] is not None and m["cfob"] is not None]
    if att:
        z, p, c = (tuple(np.mean([a[i] for a in att], 0)) for i in range(3))
        L += ["", f"- 归因（只报告，{len(att)} 个种子平均）：M6z − B2 = {fd(sub(z, p))}；M6 − B2 = {fd(sub(c, p))}；M6z − M6 = {fd(sub(z, c))}"]
    for kind in ("cfobc", "cfobz"):
        e = RM.get((ds, kind), [])
        if e:
            L.append(f"- {KINDS[kind]}：{len(e)} 次运行；G {min(x['G'] for x in e):.3f}–{max(x['G'] for x in e):.3f} kHz²；"
                     f"去除比例中位数 {np.median([x['lam_rm_pct_1_10_50_90'][2] for x in e]):.3f}"
                     f"（各运行 10 % 分位的中位数 {np.median([x['lam_rm_pct_1_10_50_90'][1] for x in e]):.3f}）")
    L.append("")

# ---------------------------------------------------------------- WiFi_RFFI wired
RXS = [1, 2, 3, 4, 5]
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CROSS = [(r, t) for r in RXS for t in RXS if r != t]
acc, same, lam = {}, [], []
nw = 0
for f in glob.glob(os.path.join(d109, "wifi", "x9w_P_tr*_pk9sr3-20_osup_cfobc_s*.json")):
    j = json.load(open(f))
    r = int(re.search(r"_tr(\d)_", os.path.basename(f)).group(1))
    nw += 1
    for t in RXS:
        (same if t == r else acc.setdefault((r, t), [])).append(j["results"][str(t)]["acc"])
    e = j.get("checks", {}).get("exp102", {}).get("exp109")
    if e:
        lam.append(e["lam_rm_pct_1_10_50_90"][2])
L += ["## WiFi_RFFI 有线（作者协议，5 个种子）", ""]
if nw == 25 and all(len(acc.get(c, [])) == 5 for c in CROSS):
    cm = lambda cells: float(np.mean([np.mean(acc[c]) for c in cells]))
    a8, a20 = cm(FIG8), cm(CROSS)
    L += ["| 模型 | 图 8 的 8 格 | 20 格 | 同接收机 |", "|---|---|---|---|",
          f"| B2 + M6c | {a8:.2f} | {a20:.2f} | {np.mean(same):.2f} |", "| B2 + M6（实验 102） | 89.04 | 89.89 | — |", "",
          f"- 去除比例中位数（各运行的中位数再取中位数）：{np.median(lam):.4f}" if lam else "- 去除比例：json 里没有记录"]
    VER["WiFi"] = ("成立" if a8 >= 88.04 else "不成立", f"8 格 {a8:.2f}（门槛 88.04）")
else:
    L.append(f"- 还没跑完：{nw} / 25 次")
    VER["WiFi"] = ("还没跑完", "")
L += ["", "## 按登记的判读", "",
      f"- P1（ManySig）：{VER['ManySig'][0]}。{VER['ManySig'][1]}",
      f"- P2（ManyRx）：{VER['ManyRx'][0]}。{VER['ManyRx'][1]}",
      f"- P3（WiFi_RFFI 有线）：{VER['WiFi'][0]}。{VER['WiFi'][1]}"]
st = [VER[k][0] for k in ("ManySig", "ManyRx", "WiFi")]
L.append("- 结论：" + ("M6c 取代 M6" if all(s == "成立" for s in st) else "还没跑完" if "还没跑完" in st and "不成立" not in st else "M6c 没过，保留 M6"))
L += ["", "## 逐折（CR / CRD）", ""]
for (ds, seed), G in ALL.items():
    for k in ("plain", "cfob", "cfobz", "cfobc"):
        F = G[k]
        if F:
            L.append(f"- {ds} {seed} {KINDS[k]}：" + "；".join(f"{r}: {F[r][0]:.2f} / {F[r][1]:.2f}" for r in sorted(F)) + ("" if len(F) == 4 else f"（只有 {len(F)} 折）"))
fails = [f for f in glob.glob(os.path.join(d109, "*", "*.log")) if not os.path.exists(f[:-4] + ".json")]
L += ["", f"没有 json 的运行：{len(fails)}" + ("（" + "，".join(os.path.basename(f) for f in sorted(fails)[:10]) + "）" if fails else "")]
print("\n".join(L))
