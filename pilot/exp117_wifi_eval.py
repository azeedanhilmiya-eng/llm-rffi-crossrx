"""exp117_wifi_eval.py (2026-12-11, experiment 117, WiFi_RFFI part; registered in 千问实验记录.md before any output existed).
Reads the wifirffi_run13.py jsons (blocks W, O, N, M, CL, CN, CM; 5 training receivers x 5 seeds each) and compares, per
registered test, the 9-copy model + M7 (res[..]['m7_acc']) with the single pass + M7 (res[..]['c0_m7_acc']).
  V1  the retrained 9-copy + M7 reproduces the paper's numbers (FACTS F5) within 0.05 on all 11 tests
  S2  (K1 + M7) - (K9 + M7) >= -1.0 on each of the 11 tests
usage: python3 -B exp117_wifi_eval.py <runs_exp117 dir> <out.md>
"""
import glob
import json
import os
import re
import sys

import numpy as np

D, out = sys.argv[1:3]
assert not os.path.exists(out), f"{out} exists: not overwritten"
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
PAPER = {"有线 8 格": 93.53, "走廊 8 格": 93.07, "办公室视距 8 格": 89.32, "办公室非视距 8 格（盲测）": 81.30, "办公室移动 8 格（盲测）": 81.47,
         "走廊→视距 不同接收机 20 格": 82.57, "走廊→视距 同一接收机 5 格": 85.64, "走廊→非视距 不同 20 格（盲测）": 81.57,
         "走廊→非视距 同一 5 格（盲测）": 84.98, "走廊→移动 不同 20 格（盲测）": 82.47, "走廊→移动 同一 5 格（盲测）": 82.61}


def load(block):
    R = {}
    for f in glob.glob(os.path.join(D, block, f"{block}_P_tr*_s*.json")):
        m = re.search(r"_tr(\d)_.*_s(\d)\.json$", f)
        R[int(m.group(1)), int(m.group(2))] = json.load(open(f))["results"]
    assert len(R) == 25, f"block {block}: {len(R)} of 25 runs"
    return R


def same8(R, key):
    return float(np.mean([R[tr, s][str(te)][key] for s in range(5) for tr, te in FIG8]))


def cross(R, key, same):
    return float(np.mean([R[tr, s][f"x{te}"][key] for s in range(5) for tr in range(1, 6) for te in range(1, 6) if (tr == te) == same]))


B = {b: load(b) for b in ("W", "O", "N", "M", "CL", "CN", "CM")}
T = {}
for name, b in (("有线 8 格", "W"), ("走廊 8 格", "CL"), ("办公室视距 8 格", "O"), ("办公室非视距 8 格（盲测）", "N"), ("办公室移动 8 格（盲测）", "M")):
    T[name] = {k: same8(B[b], k) for k in ("acc", "c0_acc", "m7_acc", "c0_m7_acc")}
for nm, b in (("视距", "CL"), ("非视距", "CN"), ("移动", "CM")):
    for same, lab in ((False, "不同接收机 20 格" if nm == "视距" else "不同 20 格"), (True, "同一接收机 5 格" if nm == "视距" else "同一 5 格")):
        name = f"走廊→{nm} {lab}" + ("" if nm == "视距" else "（盲测）")
        T[name] = {k: cross(B[b], k, same) for k in ("acc", "c0_acc", "m7_acc", "c0_m7_acc")}
# corridor same-scenario must not depend on which extra scenario was attached (same training)
cs = [same8(B[b], "m7_acc") for b in ("CL", "CN", "CM")]
assert max(cs) - min(cs) < 1e-9, f"corridor same-scenario differs between CL / CN / CM: {cs}"
assert set(T) == set(PAPER)
v1 = {n: T[n]["m7_acc"] - PAPER[n] for n in T}
v1_ok = all(abs(x) <= 0.05 for x in v1.values())
s2 = {n: T[n]["c0_m7_acc"] - T[n]["m7_acc"] for n in T}
s2_ok = {n: x >= -1.0 for n, x in s2.items()}
json.dump({"tests": T, "V1_diff": v1, "V1_ok": v1_ok, "S2_diff": s2, "S2_ok": s2_ok}, open(out.replace(".md", ".json"), "w"), indent=1, ensure_ascii=False)
L = ["# 实验 117（WiFi_RFFI）：主模型网络只跑一遍", "",
     f"- V1（重训后 9 份副本 + M7 复现论文的数，差 ≤ 0.05）：{'全部通过' if v1_ok else '没过：' + str({n: round(x, 3) for n, x in v1.items() if abs(x) > 0.05})}；最大差 {max(abs(x) for x in v1.values()):.3f}", "",
     "| 检验 | 论文（9 份 + M7） | 重训 9 份 + M7 | 只跑一遍 + M7 | 差 | S2 | 9 份 | 只跑一遍 |", "|---|---|---|---|---|---|---|---|"]
for n in PAPER:
    t = T[n]
    L.append(f"| {n} | {PAPER[n]:.2f} | {t['m7_acc']:.2f} | {t['c0_m7_acc']:.2f} | {s2[n]:+.2f} | {'成立' if s2_ok[n] else '不成立'} | {t['acc']:.2f} | {t['c0_acc']:.2f} |")
L += ["", f"- 判据 S2：{sum(s2_ok.values())} / 11 个检验成立。"]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
