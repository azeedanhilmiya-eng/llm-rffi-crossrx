"""exp106_summary.py (2026-12-09): experiment 106, held-out over-the-air scenarios of WiFi_RFFI, frozen models, 5 seeds x
5 training receivers. Written before any result was seen.
  T1  office 20240609 (10 devices), same scenario: 20 cross-receiver cells (+ Fig. 16's 8 cells: test Rx1 and Rx3)
  T2  corridor 20251109 (8 devices), same scenario: 20 cross-receiver cells (+ Fig. 19's 8 cells)
  T3  corridor -> office 20240609 (8 devices, cross-scenario and cross-date): "different receivers" 20 cells; "same receiver"
      (train Rx r -> office Rx r) 5 cells (Fig. 25 (a) / (b), office part)
Registered readings:
  R1  B2 + M6t is >= 10 points above B2 (raw) in at least 2 of T1, T2, T3 -> the CFO handling still gives a large gain
  R2  B2 + M6t >= B2 + M6 - 0.5 in all of T1, T2, T3 and higher in T3 -> the tail is the better CFO variant on held-out data
  R3  B2 + M6t above every external baseline in all of T1, T2, T3
usage: python3 -E exp106_summary.py <exp106 dir>
"""
import glob
import json
import os
import re
import sys

import numpy as np

d = sys.argv[1]
RXS = [1, 2, 3, 4, 5]
CROSS = [(r, t) for r in RXS for t in RXS if r != t]
FIG = [c for c in CROSS if c[1] in (1, 3)]
OURS = [("B2 + M6t", "P", "_cfobt5"), ("B2 + M6", "P", "_cfob"), ("B0 + M6", "T", "_cfob"), ("B0 + M6t", "T", "_cfobt5"),
        ("B2", "P", ""), ("B0", "T", "")]
BLS = [("FAN", "fan"), ("WaveMLP", "wavemlp"), ("ASKNet", "asknet"), ("IB-RFF (α 0.01)", "ibrff")]


def load(folder, pre, name_of):
    """-> {model name: {(r, s): json}}"""
    out = {}
    for f in glob.glob(os.path.join(d, folder, f"{pre}*.json")):
        b = os.path.basename(f)[:-5]
        m = re.search(r"_tr(\d)_.*?s(\d)$", b) or re.search(r"_tr(\d)_s(\d)$", b)
        r, s = int(re.search(r"_tr(\d)", b).group(1)), int(re.search(r"_s(\d)$", b).group(1))
        name = name_of(b)
        if name:
            out.setdefault(name, {})[r, s] = json.load(open(f))
    return out


def ours_name(b):
    for name, arm, suf in OURS:
        pat = rf"^w[co]_{arm}_tr\d" + (r"_pk9sr3-20_osup" if arm == "P" else "") + re.escape(suf) + r"_s\d$"
        if re.match(pat, b):
            return name
    return None


def bl_name(b):
    for name, key in BLS:
        if re.match(rf"^w[co]bl_{key}_tr\d(_a0\.01)?_s\d$", b):
            return name
    return None


def cells(J, key):
    """J {(r, s): json}; key(r, t) -> results key or None -> {(r, t): mean over seeds}"""
    acc = {}
    for (r, s), j in J.items():
        for t in RXS:
            k = key(r, t)
            if k is not None and k in j["results"]:
                acc.setdefault((r, t), []).append(j["results"][k]["acc"])
    return {c: (float(np.mean(v)), len(v)) for c, v in acc.items()}


def mean(C, cl):
    v = [C[c][0] for c in cl if c in C]
    return (float(np.mean(v)) if v else float("nan")), len(v)


L = ["# 实验 106：WiFi_RFFI 空口场景的留出检验（模型冻结；5 个种子平均）", ""]
TESTS = {}
for tname, folder, pre, key, cl, fig in (
        ("T1 办公室 20240609，同场景（10 台设备）", "office", "wo", lambda r, t: str(t) if t != r else None, CROSS, FIG),
        ("T2 走廊 20251109，同场景（8 台设备）", "corridor", "wc", lambda r, t: str(t) if t != r else None, CROSS, FIG),
        ("T3 走廊 → 办公室，不同接收机（8 台设备，跨日期）", "corridor", "wc", lambda r, t: f"x{t}" if t != r else None, CROSS, FIG),
        ("T3b 走廊 → 办公室，同一接收机", "corridor", "wc", lambda r, t: f"x{t}" if t == r else None, [(r, r) for r in RXS], [(1, 1), (3, 3)])):
    M = load(folder, pre, ours_name)
    M.update(load(folder, pre + "bl", bl_name))
    L += [f"## {tname}", "", "| 模型 | 运行数 | 全部格子 | 测 Rx1、Rx3 的格子 |", "|---|---|---|---|"]
    res = {}
    for name in [n for n, _, _ in OURS] + [n for n, _ in BLS]:
        if name not in M:
            L.append(f"| {name} | 0 | — | — |")
            continue
        C = cells(M[name], key)
        a_all, n_all = mean(C, cl)
        a_fig, _ = mean(C, fig)
        res[name] = a_all
        L.append(f"| {name} | {len(M[name])} | {a_all:.2f}（{n_all} 格） | {a_fig:.2f} |")
    TESTS[tname[:3].strip()] = res
    L.append("")
T = {k: TESTS[k] for k in ("T1", "T2", "T3")}
ok = lambda v: v == v
L += ["## 按登记的判读", ""]
g1 = [k for k, r in T.items() if ok(r.get("B2 + M6t", np.nan)) and ok(r.get("B2", np.nan)) and r["B2 + M6t"] - r["B2"] >= 10]
L.append(f"- R1（B2 + M6t 比 B2 高 ≥ 10 分，至少 2 个检验）：满足的检验 {g1} → {'成立' if len(g1) >= 2 else '不成立'}；"
         + "；".join(f"{k} {r.get('B2 + M6t', np.nan) - r.get('B2', np.nan):+.2f}" for k, r in T.items()))
c2 = all(ok(r.get("B2 + M6t", np.nan)) and ok(r.get("B2 + M6", np.nan)) and r["B2 + M6t"] >= r["B2 + M6"] - 0.5 for r in T.values())
c2b = ok(T["T3"].get("B2 + M6t", np.nan)) and ok(T["T3"].get("B2 + M6", np.nan)) and T["T3"]["B2 + M6t"] > T["T3"]["B2 + M6"]
L.append(f"- R2（M6t ≥ M6 − 0.5 在 3 个检验，且 T3 更高）：{'成立' if c2 and c2b else '不成立'}；"
         + "；".join(f"{k} {r.get('B2 + M6t', np.nan) - r.get('B2 + M6', np.nan):+.2f}" for k, r in T.items()))
c3 = all(ok(r.get("B2 + M6t", np.nan)) and all(ok(r.get(n, np.nan)) and r["B2 + M6t"] > r[n] for n, _ in BLS) for r in T.values())
L.append(f"- R3（B2 + M6t 在 3 个检验都高于所有外部基线）：{'成立' if c3 else '不成立'}；"
         + "；".join(f"{k} 最好的基线 {max((r.get(n, np.nan) for n, _ in BLS), default=np.nan):.2f}" for k, r in T.items()))
fails = [f for f in glob.glob(os.path.join(d, "*", "*.log")) if not os.path.exists(f[:-4] + ".json")]
L += ["", f"没有 json 的运行：{len(fails)}" + ("（" + "，".join(os.path.basename(f) for f in sorted(fails)[:10]) + "）" if fails else "")]
print("\n".join(L))
