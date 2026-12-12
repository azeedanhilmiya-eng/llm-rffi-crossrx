"""exp114_eval.py (2026-12-11, experiment 114; registered in 千问实验记录.md; written before any Exp 114 GPU output existed).

Evaluates the pre-registered criteria H1, H2, H3 and reported summaries for Experiment 114 (B2' + M7'):
  - H1: On 20240611 (Office NLOS, 8 cells) and 20240617 (Office Moving, 8 cells),
        B2' + M7' improves by >= +3.0 over B2 + M7 (81.30, 81.47) AND is within 1.5 of M7' alone.
  - H2: On WiSig ManyRx & ManySig (seed 2023, 4-fold mean),
        M7' alone improves CR & CRD by >= +3.0 over M7 alone (74.34/65.13, 83.60/80.06).
  - H3: On WiSig ManyRx & ManySig (seed 2023, 4-fold mean),
        B2' + M7' CR & CRD are all >= (B2 + M7) - 0.3 (reference B2 + M7 seed 2023:
        ManyRx 94.64/93.02, ManySig 92.26/88.88).
  - Reported: K=1 single-pass (copy-0), u=1 vs counterfactual u(x), B2e ablation on ManyRx,
              all 5 WiFi_RFFI same-scene (8-cell) + 3 cross-scene (20-cell diff-Rx & 5-cell same-Rx),
              and 10-environment mean & worst-case summary (vs Diag 117: 87.5 / 81.3).

usage:
  python3 -E exp114_eval.py <exp114_dir> <out.md>
"""
import glob
import json
import os
import sys

import numpy as np

# Pre-registered reference numbers (from 千问实验记录.md & runs_exp111/runs_exp112/diag117)
REF_M7_WISIG = {
    "ManyRx": {"CR": 74.34, "CRD": 65.13},
    "ManySig": {"CR": 83.60, "CRD": 80.06},
}
# Seed 2023 4-fold B2 + M7 (from runs_exp112/paper_tables_v2.md Table 1)
REF_B2M7_WISIG_S2023 = {
    "ManyRx": {"CR": 93.84, "CRD": 93.03},
    "ManySig": {"CR": 96.32, "CRD": 96.05},
}
REF_B2M7_WIFI8 = {
    "wired": 93.53,
    "corr": 93.07,
    "los": 89.32,
    "wn": 81.30,
    "wm": 81.47,
}
REF_B2M7_CROSS20 = {
    "los": 82.57,
    "nlos": 81.57,
    "mov": 82.47,
}
REF_M7_WIFI8 = {
    "wired": 88.82,
    "corr": 91.77,
    "los": 85.35,
    "wn": 88.62,
    "wm": 86.37,
}

SCENE_NAMES = {
    "wired": "有线 (20240517)",
    "corr": "走廊 (20251109)",
    "los": "办公室视距 (20240609)",
    "wn": "办公室非视距 (20240611)",
    "wm": "办公室移动 (20240617)",
}
CROSS_NAMES = {
    "los": "走廊 → 办公室视距",
    "nlos": "走廊 → 办公室非视距",
    "mov": "走廊 → 办公室移动",
}


def load_wisig_arm(base_dir, ds, pattern_sub):
    files = sorted(glob.glob(os.path.join(base_dir, ds, f"smallP_{ds}_*{pattern_sub}_r*_s2023.json")))
    by_fold = {}
    for fp in files:
        j = json.load(open(fp))
        r = int(j["args"]["round"])
        entry = list(j["res"].values())[0]
        by_fold[r] = (fp, j, entry)
    return by_fold


def wisig_metric(by_fold, cond_key, split):
    vals = [by_fold[r][2][cond_key][split]["overall"]["all"] for r in sorted(by_fold)]
    return float(np.mean(vals)), vals


def load_wifi_scene(base_dir, blk):
    files = sorted(glob.glob(os.path.join(base_dir, blk, f"{blk}_P_tr*_ef5_oct8_sd5_s*.json")))
    runs = []
    for fp in files:
        j = json.load(open(fp))
        tr = int(str(j["args"]["train_rx"]).split(",")[0])
        sd = int(j["args"]["seed"])
        runs.append((tr, sd, j))
    return runs


def wifi_cells(runs, key_prefix="", metric="m7v2_acc", mode="8cell"):
    """Compute mean over 8-cell (test_rx in {1,3}, != train_rx), 20-cell (test_rx != train_rx), or 5-cell (same rx)."""
    vals = []
    for tr, sd, j in runs:
        res = j["results"]
        for r in (1, 2, 3, 4, 5):
            if mode == "8cell" and (r not in (1, 3) or r == tr):
                continue
            if mode == "20cell" and r == tr:
                continue
            if mode == "5cell" and r != tr:
                continue
            k = f"{key_prefix}{r}"
            if k in res and metric in res[k]:
                vals.append(float(res[k][metric]))
    return (float(np.mean(vals)) if vals else None), len(vals)


def main():
    D, out = sys.argv[1:3]
    assert not os.path.exists(out), f"{out} exists: not overwritten"

    L = ["# 实验 114 汇总：B2' + M7'（按事先登记判据 H1–H3 评估）", ""]

    # ---------------------------------------------------------------- 1. WiSig
    L += ["## 1. WiSig（种子 2023，4 折平均）", ""]
    wisig_summary = {}
    for ds in ("ManyRx", "ManySig"):
        arms = [("B2'", "_ef5_oct8_sd5")]
        if ds == "ManyRx":
            arms.insert(0, ("B2e (仅 efloor)", "_ef5"))
        L += [f"### {ds}", "",
              "| 臂 | 折数 | 网络单独 CR / CRD | M7' 单独 CR / CRD | 融合 (B2'+M7') CR / CRD | 单次前向 K=1 单独 | 单次前向 K=1 + M7' |",
              "|---|---|---|---|---|---|---|"]
        for label, pat in arms:
            # avoid matching _ef5_oct8_sd5 when looking for _ef5
            by_f = load_wisig_arm(D, ds, pat)
            if pat == "_ef5":
                by_f = {r: v for r, v in by_f.items() if "_oct8_" not in os.path.basename(v[0])}
            if not by_f:
                L.append(f"| {label} | 0 | — | — | — | — | — |")
                continue
            n_f = len(by_f)
            net_cr, _ = wisig_metric(by_f, "cond", "CR")
            net_crd, _ = wisig_metric(by_f, "cond", "CRD")
            m7_cr, _ = wisig_metric(by_f, "cond_m7v2_alone", "CR")
            m7_crd, _ = wisig_metric(by_f, "cond_m7v2_alone", "CRD")
            fus_cr, _ = wisig_metric(by_f, "cond_m7v2", "CR")
            fus_crd, _ = wisig_metric(by_f, "cond_m7v2", "CRD")
            c0_cr, _ = wisig_metric(by_f, "cond_c0", "CR")
            c0_crd, _ = wisig_metric(by_f, "cond_c0", "CRD")
            c0f_cr, _ = wisig_metric(by_f, "cond_c0_m7v2", "CR")
            c0f_crd, _ = wisig_metric(by_f, "cond_c0_m7v2", "CRD")
            L.append(f"| {label} | {n_f} | {net_cr:.2f} / {net_crd:.2f} | {m7_cr:.2f} / {m7_crd:.2f} | "
                     f"**{fus_cr:.2f} / {fus_crd:.2f}** | {c0_cr:.2f} / {c0_crd:.2f} | {c0f_cr:.2f} / {c0f_crd:.2f} |")
            if label == "B2'" and n_f == 4:
                wisig_summary[ds] = dict(net=(net_cr, net_crd), m7=(m7_cr, m7_crd), fus=(fus_cr, fus_crd),
                                         c0=(c0_cr, c0_crd), c0f=(c0f_cr, c0f_crd))
        L.append("")

    # ---------------------------------------------------------------- 2. WiFi_RFFI same-scene
    L += ["## 2. WiFi_RFFI 同场景（5 台训练接收机 × 5 种子，8 格平均）", "",
          "| 场景 | 运行数 | B2' 单独 | M7' 单独 | B2'+M7' (u=1) | B2'+M7' (反事实 u(x)) | K=1 + M7' | 原 B2+M7 | 差值 |",
          "|---|---|---|---|---|---|---|---|---|"]
    wifi8_fus = {}
    wifi8_m7 = {}
    wifi8_net = {}
    for blk in ("wired", "corr", "los", "wn", "wm"):
        runs = load_wifi_scene(D, blk)
        if not runs:
            L.append(f"| {SCENE_NAMES[blk]} | 0 | — | — | — | — | — | {REF_B2M7_WIFI8[blk]:.2f} | — |")
            continue
        v_net, _ = wifi_cells(runs, "", "acc", "8cell")
        v_m7, _ = wifi_cells(runs, "", "m7v2_alone_acc", "8cell")
        v_u1, _ = wifi_cells(runs, "", "m7v2_u1_acc", "8cell")
        v_fus, n8 = wifi_cells(runs, "", "m7v2_acc", "8cell")
        v_c0f, _ = wifi_cells(runs, "", "c0_m7v2_acc", "8cell")
        diff = v_fus - REF_B2M7_WIFI8[blk]
        L.append(f"| {SCENE_NAMES[blk]} | {len(runs)} | {v_net:.2f} | {v_m7:.2f} | {v_u1:.2f} | "
                 f"**{v_fus:.2f}** | {v_c0f:.2f} | {REF_B2M7_WIFI8[blk]:.2f} | {diff:+.2f} |")
        if len(runs) == 25:
            wifi8_fus[blk], wifi8_m7[blk], wifi8_net[blk] = v_fus, v_m7, v_net
    L.append("")

    # ---------------------------------------------------------------- 3. WiFi_RFFI cross-scene (from corr runs)
    L += ["## 3. WiFi_RFFI 跨场景（走廊训练，不同接收机 20 格 / 同一接收机 5 格）", "",
          "| 跨场景 | 运行数 | B2' 单独 (20格) | M7' 单独 (20格) | B2'+M7' (u=1, 20格) | B2'+M7' (u(x), 20格) | 同一接收机 5 格 | 原 B2+M7 (20格) | 差值 |",
          "|---|---|---|---|---|---|---|---|---|"]
    corr_runs = load_wifi_scene(D, "corr")
    cross20_fus, cross20_m7, cross20_net = {}, {}, {}
    for ek in ("los", "nlos", "mov"):
        if not corr_runs:
            L.append(f"| {CROSS_NAMES[ek]} | 0 | — | — | — | — | — | {REF_B2M7_CROSS20[ek]:.2f} | — |")
            continue
        pref = f"{ek}_"
        v_net, _ = wifi_cells(corr_runs, pref, "acc", "20cell")
        v_m7, _ = wifi_cells(corr_runs, pref, "m7v2_alone_acc", "20cell")
        v_u1, _ = wifi_cells(corr_runs, pref, "m7v2_u1_acc", "20cell")
        v_fus, _ = wifi_cells(corr_runs, pref, "m7v2_acc", "20cell")
        v_s5, _ = wifi_cells(corr_runs, pref, "m7v2_acc", "5cell")
        if v_fus is None:
            L.append(f"| {CROSS_NAMES[ek]} | {len(corr_runs)} | — | — | — | — | — | {REF_B2M7_CROSS20[ek]:.2f} | — |")
            continue
        diff = v_fus - REF_B2M7_CROSS20[ek]
        L.append(f"| {CROSS_NAMES[ek]} | {len(corr_runs)} | {v_net:.2f} | {v_m7:.2f} | {v_u1:.2f} | "
                 f"**{v_fus:.2f}** | {v_s5:.2f} | {REF_B2M7_CROSS20[ek]:.2f} | {diff:+.2f} |")
        if len(corr_runs) == 25:
            cross20_fus[ek], cross20_m7[ek], cross20_net[ek] = v_fus, v_m7, v_net
    L.append("")

    # ---------------------------------------------------------------- 4. Pre-registered Verdicts H1-H3
    L += ["## 4. 按登记判读（H1–H3）", ""]
    if "wn" in wifi8_fus and "wm" in wifi8_fus:
        d_wn = wifi8_fus["wn"] - REF_B2M7_WIFI8["wn"]
        d_wm = wifi8_fus["wm"] - REF_B2M7_WIFI8["wm"]
        g_wn = wifi8_fus["wn"] - wifi8_m7["wn"]
        g_wm = wifi8_fus["wm"] - wifi8_m7["wm"]
        h1 = (d_wn >= 3.0) and (d_wm >= 3.0) and (g_wn >= -1.5) and (g_wm >= -1.5)
        L.append(f"- **H1（修复同场景盲测拖累）**：NLOS {wifi8_fus['wn']:.2f} ({d_wn:+.2f}, 相对 M7' {g_wn:+.2f})，"
                 f"Moving {wifi8_fus['wm']:.2f} ({d_wm:+.2f}, 相对 M7' {g_wm:+.2f}) → **{'成立' if h1 else '不成立'}**")
    else:
        L.append("- **H1**：数据未齐（需 wn、wm 各 25 次运行）")

    if "ManyRx" in wisig_summary and "ManySig" in wisig_summary:
        diffs_h2 = [
            wisig_summary["ManyRx"]["m7"][0] - REF_M7_WISIG["ManyRx"]["CR"],
            wisig_summary["ManyRx"]["m7"][1] - REF_M7_WISIG["ManyRx"]["CRD"],
            wisig_summary["ManySig"]["m7"][0] - REF_M7_WISIG["ManySig"]["CR"],
            wisig_summary["ManySig"]["m7"][1] - REF_M7_WISIG["ManySig"]["CRD"],
        ]
        h2 = all(d >= 3.0 for d in diffs_h2)
        L.append(f"- **H2（修复 M7 在 WiSig 上的短板）**：ManyRx CR/CRD 差 {diffs_h2[0]:+.2f} / {diffs_h2[1]:+.2f}，"
                 f"ManySig CR/CRD 差 {diffs_h2[2]:+.2f} / {diffs_h2[3]:+.2f} → **{'成立' if h2 else '不成立'}**")

        diffs_h3 = [
            wisig_summary["ManyRx"]["fus"][0] - REF_B2M7_WISIG_S2023["ManyRx"]["CR"],
            wisig_summary["ManyRx"]["fus"][1] - REF_B2M7_WISIG_S2023["ManyRx"]["CRD"],
            wisig_summary["ManySig"]["fus"][0] - REF_B2M7_WISIG_S2023["ManySig"]["CR"],
            wisig_summary["ManySig"]["fus"][1] - REF_B2M7_WISIG_S2023["ManySig"]["CRD"],
        ]
        h3 = all(d >= -0.3 for d in diffs_h3)
        L.append(f"- **H3（WiSig 总体不退化 / 提升）**：ManyRx CR/CRD 差 {diffs_h3[0]:+.2f} / {diffs_h3[1]:+.2f}，"
                 f"ManySig CR/CRD 差 {diffs_h3[2]:+.2f} / {diffs_h3[3]:+.2f} → **{'成立' if h3 else '不成立'}**")
    else:
        L.append("- **H2 / H3**：WiSig 4 折数据未齐")

    # ---------------------------------------------------------------- 5. 10-Environment Summary
    if len(wisig_summary) == 2 and len(wifi8_fus) == 5 and len(cross20_fus) == 3:
        envs_fus = {
            "WiSig ManyRx": float(np.mean(wisig_summary["ManyRx"]["fus"])),
            "WiSig ManySig": float(np.mean(wisig_summary["ManySig"]["fus"])),
            **{f"同场景-{k}": wifi8_fus[k] for k in ("wired", "corr", "los", "wn", "wm")},
            **{f"跨场景-{k}": cross20_fus[k] for k in ("los", "nlos", "mov")},
        }
        envs_m7 = {
            "WiSig ManyRx": float(np.mean(wisig_summary["ManyRx"]["m7"])),
            "WiSig ManySig": float(np.mean(wisig_summary["ManySig"]["m7"])),
            **{f"同场景-{k}": wifi8_m7[k] for k in ("wired", "corr", "los", "wn", "wm")},
            **{f"跨场景-{k}": cross20_m7[k] for k in ("los", "nlos", "mov")},
        }
        envs_net = {
            "WiSig ManyRx": float(np.mean(wisig_summary["ManyRx"]["net"])),
            "WiSig ManySig": float(np.mean(wisig_summary["ManySig"]["net"])),
            **{f"同场景-{k}": wifi8_net[k] for k in ("wired", "corr", "los", "wn", "wm")},
            **{f"跨场景-{k}": cross20_net[k] for k in ("los", "nlos", "mov")},
        }
        L += ["", "## 5. 十环境总览（对比诊断 117：均值 87.5 / 最差 81.3）", ""]
        for name, d in (("B2' 单独", envs_net), ("M7' 单独", envs_m7), ("B2' + M7' 融合", envs_fus)):
            worst_k = min(d, key=d.get)
            L.append(f"- **{name}**：均值 **{np.mean(list(d.values())):.2f}**，最差 **{d[worst_k]:.2f}**（{worst_k}）")

    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
