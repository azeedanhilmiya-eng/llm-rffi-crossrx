"""exp116_merge.py (2026-12-11, experiment 116): merge runs_exp116/exp116_part1.json (ManyRx 2023, 2024; run stopped when
the session ended) and runs_exp116/exp116.json (ManyRx 2025, ManySig 2023-2025), aggregate exactly as exp116_k1_numpy.py
does, and judge the registered criterion S1. Writes runs_exp116/exp116_all.json and exp116_summary_all.md (new files only).
usage: python3 -B exp116_merge.py
"""
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_exp116")
OUT_J, OUT_M = os.path.join(D, "exp116_all.json"), os.path.join(D, "exp116_summary_all.md")
assert not os.path.exists(OUT_J) and not os.path.exists(OUT_M), "outputs exist: not overwritten"
P1, P2 = (json.load(open(os.path.join(D, f))) for f in ("exp116_part1.json", "exp116.json"))
assert P1["script_md5"] == P2["script_md5"], "the two parts were run with different scripts: stop"
F = dict(P1["folds"])
for k, v in P2["folds"].items():
    assert k not in F, f"fold {k} in both parts: stop"
    F[k] = v
assert len(F) == 24, f"{len(F)} folds, expected 24"
for k, v in F.items():
    for cn in ("CR", "CRD"):
        v1 = v[cn]["V1"]
        assert v1["agree"] >= 99.9 and abs(v1["acc_saved"] - v1["acc_numpy"]) <= 0.05, f"V1 not met in {k} {cn}"
        assert all(x in v[cn] for x in ("K1", "K1+M7", "K9", "K9_saved+M7", "B0+M7")), f"missing values in {k} {cn}"
VARS = ("K9", "K9_saved+M7", "K1", "K1+M7", "B0+M7")
SUM = {}
for ds in ("ManyRx", "ManySig"):
    for seed in (2023, 2024, 2025):
        ks = [f"{ds}_{seed}_r{k}" for k in range(4)]
        SUM[f"{ds}_{seed}"] = {v: [float(np.mean([F[x][cn][v] for x in ks])) for cn in ("CR", "CRD")] for v in VARS}
    seeds = [f"{ds}_{s}" for s in (2023, 2024, 2025)]
    SUM[f"{ds}_mean"] = {v: [float(np.mean([SUM[x][v][i] for x in seeds])) for i in (0, 1)] for v in VARS}
# V2: saved K9 + cached evidence reproduces paper table 1 (3-seed means)
PAPER = {"ManyRx": (93.81, 93.01), "ManySig": (96.75, 96.12)}
v2 = {ds: [round(SUM[f"{ds}_mean"]["K9_saved+M7"][i] - PAPER[ds][i], 3) for i in (0, 1)] for ds in PAPER}
assert all(abs(x) <= 0.01 for d in v2.values() for x in d), f"V2 not met: {v2}"
# S1 and the reported share of the orbit gain kept
S1 = {ds: [SUM[f"{ds}_mean"]["K1+M7"][i] - SUM[f"{ds}_mean"]["K9_saved+M7"][i] for i in (0, 1)] for ds in PAPER}
s1_ok = all(x >= -1.0 for d in S1.values() for x in d)
share = {ds: [(SUM[f"{ds}_mean"]["K1+M7"][i] - SUM[f"{ds}_mean"]["B0+M7"][i]) /
              (SUM[f"{ds}_mean"]["K9_saved+M7"][i] - SUM[f"{ds}_mean"]["B0+M7"][i]) for i in (0, 1)] for ds in PAPER}
pd = {cn: [F[k][cn]["V1"]["p999_dp"] for k in F] for cn in ("CR", "CRD")}
json.dump({"folds": F, "summary": SUM, "V2_diff": v2, "S1_diff": S1, "S1_holds": s1_ok, "orbit_gain_share_kept": share},
          open(OUT_J, "w"), indent=1)
f2 = lambda a: f"{a[0]:.2f} / {a[1]:.2f}"
L = ["# 实验 116：原主模型推理时网络只跑一遍（K = 1），24 折合并", "",
     f"- V1（判决一致率 ≥ 99.9 %、准确率差 ≤ 0.05）：48 个测试集全部满足；概率差的 99.9 % 分位 {min(pd['CR'] + pd['CRD']):.1e}–{max(pd['CR'] + pd['CRD']):.1e}（只报告）。",
     f"- V2（已存预测 + 缓存证据复现论文表 1）：差 {v2}，满足。", "",
     "| 子集 / 种子 | K9 + M7（论文主模型） | K1 + M7 | 差 | K9 | K1 | B0 + M7 |", "|---|---|---|---|---|---|---|"]
for key, v in SUM.items():
    d = [v["K1+M7"][i] - v["K9_saved+M7"][i] for i in (0, 1)]
    L.append(f"| {key} | {f2(v['K9_saved+M7'])} | {f2(v['K1+M7'])} | {d[0]:+.2f} / {d[1]:+.2f} | {f2(v['K9'])} | {f2(v['K1'])} | {f2(v['B0+M7'])} |")
L += ["", f"- 判据 S1（三种子平均，四个数都 ≥ −1.0）：ManyRx {S1['ManyRx'][0]:+.2f} / {S1['ManyRx'][1]:+.2f}，ManySig {S1['ManySig'][0]:+.2f} / {S1['ManySig'][1]:+.2f} → **{'成立' if s1_ok else '不成立'}**",
      f"- 只报告：K1 + M7 保住了相位轨道增益（相对 B0 + M7）的比例 ManyRx {share['ManyRx'][0]:.2f} / {share['ManyRx'][1]:.2f}，ManySig {share['ManySig'][0]:.2f} / {share['ManySig'][1]:.2f}；网络乘加 6.65 M（K = 1）对 59.89 M（K = 9）。"]
open(OUT_M, "w").write("\n".join(L) + "\n")
print("\n".join(L))
