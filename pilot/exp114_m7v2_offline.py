"""exp114_m7v2_offline.py (2026-12-11, experiment 114 pre-registered offline report).
Evaluates M7' (m7_inv2.py) and its internal stepwise ablation (M7 -> +shrink -> +snr_w -> +wccn)
on existing saved raw-input B2 predictions across:
  - WiSig ManyRx & ManySig (3 seeds x 4 folds, CR / CRD)
  - WiFi_RFFI 5 same-scene (8-cell) + 3 cross-scene (20-cell diff-Rx & 5-cell same-Rx)
Uses u(x)=1, eps=0.05 (since saved B2 runs do not have probs_cfr) and also compares eps=0 (old log(p+1e-6)) vs eps=0.05.
"""
import json
import os
import pickle
import random
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m7_inv as M7  # noqa: E402
import m7_inv2 as M72  # noqa: E402
import resync_eval as RSE  # noqa: E402

OUT_DIR = os.path.join(HERE, "runs_exp114")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_JSON = os.path.join(OUT_DIR, "m7v2_offline.json")
OUT_MD = os.path.join(OUT_DIR, "m7v2_offline.md")
assert not os.path.exists(OUT_JSON), f"{OUT_JSON} exists"

acc = lambda s, y: float(100.0 * (s.argmax(1) == y).mean())
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CROSS20 = [(r, t) for r in range(1, 6) for t in range(1, 6) if r != t]
SAME5 = [(r, r) for r in range(1, 6)]

# Stepwise M7' ablation configs
CFGS = [
    ("M7_orig", dict(derot_mode="raw",    soft_phase=False, snr_weight=False, gamma=1.0, ridge=1e-2)),
    ("+shrink", dict(derot_mode="shrink", soft_phase=False, snr_weight=False, gamma=1.0, ridge=1e-2)),
    ("+snr_w",  dict(derot_mode="shrink", soft_phase=True,  snr_weight=True,  gamma=1.0, ridge=1e-2)),
    ("M7p_full", dict(derot_mode="shrink", soft_phase=True, snr_weight=True,  gamma=4.0, ridge=1e-2)),
]

RES = {"wisig": {}, "wifi": {}}

# ---------------------------------------------------------------- WiSig (3 seeds x 4 folds)
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
SRC = {
    ("ManySig", 2023): "runs_exp104/ManySig_s2023",
    ("ManySig", 2024): "runs_exp107/ManySig_s2024",
    ("ManySig", 2025): "runs_exp107/ManySig_s2025",
    ("ManyRx", 2023): "results/4090/night_1205/exp80w/ManyRx",
    ("ManyRx", 2024): "runs_exp104/ManyRx_s2024",
    ("ManyRx", 2025): "runs_exp107/ManyRx_s2025",
}


def b2_file(ds, seed, k):
    pat = re.compile(rf"^probs_smallP_{ds}_d64_noaug_osup_pk9sr\d+-\d+_r{k}_s{seed}\.npz$")
    fs = [f for f in os.listdir(SRC[ds, seed]) if pat.match(f)]
    assert len(fs) == 1, (ds, seed, k, fs)
    return np.load(os.path.join(SRC[ds, seed], fs[0]))


def eval_wisig(ds, DS, names, n_tx, n_rx, per):
    zrx = list(DS["rx_list"])
    assert sorted(zrx) == sorted(names)
    EI = list(DS["equalized_list"]).index(0)
    Z_map, Y_map = {}, {}
    for r, nm in enumerate(names):
        zi = zrx.index(nm)
        for d in (1, 2, 3, 4):
            xs = [np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64) for t in range(n_tx)]
            Z_map[r, d] = np.concatenate([x[:, 0] + 1j * x[:, 1] for x in xs])
            Y_map[r, d] = np.concatenate([np.full(len(x), t) for t, x in enumerate(xs)]).astype(int)

    for seed in (2023, 2024, 2025):
        out_s = {}
        for k in range(4):
            te = list(range(per * k, per * k + per))
            tr = [(r, d) for r in range(n_rx) if r not in te for d in (1, 2)]
            z_all = np.concatenate([Z_map[u] for u in tr])
            y_all = np.concatenate([Y_map[u] for u in tr])
            u_all = np.concatenate([np.full(len(Y_map[u]), u[0] * 10 + u[1]) for u in tr])
            p = np.random.RandomState(seed).permutation(len(y_all))
            n_va = int(np.ceil(0.3 * len(y_all)))
            vidx, tidx = p[:n_va], p[n_va:]

            zf = b2_file(ds, seed, k)
            nc = [str(v) for v in zf["cond_names"]]
            ms = zf["cond"] == nc.index("seen_same")
            assert np.array_equal(zf["label"][ms].astype(int), y_all[vidx])
            assert np.array_equal(zf["unit"][ms].astype(int), u_all[vidx])

            z_tr, y_tr, u_tr = z_all[tidx], y_all[tidx], u_all[tidx]
            mdls = {nm: M72.fit(z_tr, y_tr, n_tx, u_tr=u_tr, **kw) for nm, kw in CFGS}

            for cn, days in (("CR", (1, 2)), ("CRD", (3, 4))):
                order = [(r, d) for r in te for d in days]
                zt = np.concatenate([Z_map[u] for u in order])
                yt = np.concatenate([Y_map[u] for u in order])
                m = zf["cond"] == nc.index(cn)
                assert np.array_equal(zf["label"][m].astype(int), yt)
                pr = zf["probs"][m].astype(np.float64)
                oc = out_s.setdefault(cn, {})
                oc.setdefault("B2", []).append(acc(pr, yt))
                for nm, mdl in mdls.items():
                    ev = M72.evidence(zt, mdl)
                    oc.setdefault(f"{nm}_alone", []).append(acc(ev, yt))
                    oc.setdefault(f"B2+{nm}_eps0", []).append(acc(M7.fuse(pr, ev), yt))
                    oc.setdefault(f"B2+{nm}_eps5", []).append(acc(M72.fuse(pr, ev, eps=0.05), yt))
        RES["wisig"][f"{ds}_{seed}"] = {cn: {k: float(np.mean(v)) for k, v in d.items()} for cn, d in out_s.items()}
        print(f"wisig {ds} {seed} done", flush=True)


DS = pickle.load(open(os.path.expanduser("~") + "/rffi_data/wisig/ManySig.pkl", "rb"))
eval_wisig("ManySig", DS, MS_RX, 6, 12, 3)
del DS
DS = pickle.load(zipfile.ZipFile(os.path.expanduser("~") + "/rffi_data/wisig/ManyRx.pkl.zip").open("ManyRx.pkl"))
eval_wisig("ManyRx", DS, list(RSE.RX_NAMES), 10, 32, 8)
del DS

# ---------------------------------------------------------------- WiFi_RFFI (5 scenes + 3 cross-scenes)
NPZ_DIR = os.path.expanduser("~") + "/rffi_data/wifi_rffi/npz"
D8 = [1, 6, 7, 8, 9, 12, 13, 14]
D10w = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
D10o = [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]


def perm(n, s):
    i = list(range(n))
    random.seed(s)
    random.shuffle(i)
    return np.array(i)


def load_wifi_z(fname, devs):
    Z = np.load(os.path.join(NPZ_DIR, fname))
    X, RX, DEV, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int)
    C = {}
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            C[r, ci] = X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64)
    return C


def split_wifi(C, r, nd, s, train):
    Zs, Ys = [], []
    for ci in range(nd):
        z = C[r, ci]
        n = len(z)
        p = perm(n, s)
        idx = p[:round(n * 0.6)] if train else p[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]
        Zs.append(z[idx])
        Ys.append(np.full(len(idx), ci, dtype=int))
    return np.concatenate(Zs), np.concatenate(Ys)


def eval_wifi(name, Ctr, Cte, nd, pat, key, same, cell_sets):
    cells = {}
    for s in range(5):
        for r in range(1, 6):
            z_tr, y_tr = split_wifi(Ctr, r, nd, s, True)
            # Single-Rx: WCCN is identical to gamma=1; run 3 distinct configs
            mdls = {nm: M72.fit(z_tr, y_tr, nd, u_tr=None, **kw) for nm, kw in CFGS[:3]}
            mdls["M7p_full"] = mdls["+snr_w"]
            B = np.load(pat.format(r=r, s=s))
            for t in range(1, 6):
                if same and t == r:
                    continue
                zt, yt = split_wifi(Cte, t, nd, s, False)
                assert np.array_equal(B[f"y_{key}{t}"].astype(int), yt), (name, r, s, t)
                pr = B[f"{key}{t}"].astype(np.float64)
                o = cells.setdefault((r, t), {})
                o.setdefault("B2", []).append(acc(pr, yt))
                for nm in ("M7_orig", "+shrink", "M7p_full"):
                    ev = M72.evidence(zt, mdls[nm])
                    o.setdefault(f"{nm}_alone", []).append(acc(ev, yt))
                    o.setdefault(f"B2+{nm}_eps0", []).append(acc(M7.fuse(pr, ev), yt))
                    o.setdefault(f"B2+{nm}_eps5", []).append(acc(M72.fuse(pr, ev, eps=0.05), yt))
    for label, clist in cell_sets.items():
        agg = {}
        for k in next(iter(cells.values())).keys():
            agg[k] = float(np.mean([np.mean(cells[c][k]) for c in clist]))
        RES["wifi"][f"{name}_{label}"] = agg
    print(f"wifi {name} done", flush=True)


W_w = load_wifi_z("wifirffi_20240517_w256_first500.npz", D10w)
eval_wifi("wired", W_w, W_w, 10, "runs_exp108/wifi/probs_x8w_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True, {"8cell": FIG8})
del W_w

W_c = load_wifi_z("wifirffi_20251109_w256_first500.npz", D8)
W_l8 = load_wifi_z("wifirffi_20240609_w256_first500.npz", D8)
W_n8 = load_wifi_z("wifirffi_20240611_w256_first500.npz", D8)
W_m8 = load_wifi_z("wifirffi_20240617_w256_first500.npz", D8)
eval_wifi("corr", W_c, W_c, 8, "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True, {"8cell": FIG8})
eval_wifi("cross_los", W_c, W_l8, 8, "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "x_rx", False, {"20cell": CROSS20, "5cell": SAME5})
eval_wifi("cross_nlos", W_c, W_n8, 8, "runs_exp112/raw/cn/probs_cn_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "x_rx", False, {"20cell": CROSS20, "5cell": SAME5})
eval_wifi("cross_mov", W_c, W_m8, 8, "runs_exp112/raw/cm/probs_cm_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "x_rx", False, {"20cell": CROSS20, "5cell": SAME5})
del W_c, W_l8, W_n8, W_m8

W_l = load_wifi_z("wifirffi_20240609_w256_first500.npz", D10o)
eval_wifi("los", W_l, W_l, 10, "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True, {"8cell": FIG8})
del W_l
W_n = load_wifi_z("wifirffi_20240611_w256_first500.npz", D10o)
eval_wifi("wn", W_n, W_n, 10, "runs_exp112/raw/wn/probs_wn_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True, {"8cell": FIG8})
del W_n
W_m = load_wifi_z("wifirffi_20240617_w256_first500.npz", D10o)
eval_wifi("wm", W_m, W_m, 10, "runs_exp112/raw/wm/probs_wm_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True, {"8cell": FIG8})
del W_m

json.dump(RES, open(OUT_JSON, "w"), indent=1)

# Render concise Markdown report
L = ["# 实验 114 离线消融：已有 B2 预测 + M7'（u=1, eps=0.05）及 M7' 内部逐步消融", ""]
L += ["## 1. WiSig（3 种子均值，CR / CRD）", "",
      "| 子集 | 变体 | M7 家族单独 | B2 + 证据 (eps=0) | B2 + 证据 (eps=0.05) |",
      "|---|---|---|---|---|"]
for ds in ("ManyRx", "ManySig"):
    b2_cr = np.mean([RES["wisig"][f"{ds}_{s}"]["CR"]["B2"] for s in (2023, 2024, 2025)])
    b2_crd = np.mean([RES["wisig"][f"{ds}_{s}"]["CRD"]["B2"] for s in (2023, 2024, 2025)])
    L.append(f"| {ds} | B2 单独 | — | {b2_cr:.2f} / {b2_crd:.2f} | — |")
    for nm, _ in CFGS:
        a_cr = np.mean([RES["wisig"][f"{ds}_{s}"]["CR"][f"{nm}_alone"] for s in (2023, 2024, 2025)])
        a_crd = np.mean([RES["wisig"][f"{ds}_{s}"]["CRD"][f"{nm}_alone"] for s in (2023, 2024, 2025)])
        f0_cr = np.mean([RES["wisig"][f"{ds}_{s}"]["CR"][f"B2+{nm}_eps0"] for s in (2023, 2024, 2025)])
        f0_crd = np.mean([RES["wisig"][f"{ds}_{s}"]["CRD"][f"B2+{nm}_eps0"] for s in (2023, 2024, 2025)])
        f5_cr = np.mean([RES["wisig"][f"{ds}_{s}"]["CR"][f"B2+{nm}_eps5"] for s in (2023, 2024, 2025)])
        f5_crd = np.mean([RES["wisig"][f"{ds}_{s}"]["CRD"][f"B2+{nm}_eps5"] for s in (2023, 2024, 2025)])
        L.append(f"| {ds} | {nm} | {a_cr:.2f} / {a_crd:.2f} | {f0_cr:.2f} / {f0_crd:.2f} | {f5_cr:.2f} / {f5_crd:.2f} |")

L += ["", "## 2. WiFi_RFFI（5 种子平均，u=1）", "",
      "| 环境 | B2 单独 | M7 原版单独 | M7' 单独 | B2+M7 (原) | B2+M7 (eps=0.05) | B2+M7' (eps=0) | B2+M7' (eps=0.05) |",
      "|---|---|---|---|---|---|---|---|"]
for k in ("wired_8cell", "corr_8cell", "los_8cell", "wn_8cell", "wm_8cell",
          "cross_los_20cell", "cross_nlos_20cell", "cross_mov_20cell",
          "cross_los_5cell", "cross_nlos_5cell", "cross_mov_5cell"):
    d = RES["wifi"][k]
    L.append(f"| {k} | {d['B2']:.2f} | {d['M7_orig_alone']:.2f} | {d['M7p_full_alone']:.2f} | "
             f"{d['B2+M7_orig_eps0']:.2f} | {d['B2+M7_orig_eps5']:.2f} | "
             f"{d['B2+M7p_full_eps0']:.2f} | **{d['B2+M7p_full_eps5']:.2f}** |")

# 10-environment summary
envs_old, envs_new = {}, {}
for ds in ("ManyRx", "ManySig"):
    envs_old[ds] = float(np.mean([RES["wisig"][f"{ds}_{s}"][c]["B2+M7_orig_eps0"] for s in (2023, 2024, 2025) for c in ("CR", "CRD")]))
    envs_new[ds] = float(np.mean([RES["wisig"][f"{ds}_{s}"][c]["B2+M7p_full_eps5"] for s in (2023, 2024, 2025) for c in ("CR", "CRD")]))
for k in ("wired_8cell", "corr_8cell", "los_8cell", "wn_8cell", "wm_8cell", "cross_los_20cell", "cross_nlos_20cell", "cross_mov_20cell"):
    envs_old[k] = RES["wifi"][k]["B2+M7_orig_eps0"]
    envs_new[k] = RES["wifi"][k]["B2+M7p_full_eps5"]
L += ["", "## 3. 十环境汇总（B2 + M7 原版 vs B2 + M7' 仅换 M7' + eps=0.05, u=1）", "",
      f"- 原版 B2 + M7：均值 **{np.mean(list(envs_old.values())):.2f}**，最差 **{min(envs_old.values()):.2f}**（{min(envs_old, key=envs_old.get)}）",
      f"- B2 + M7'（不重训网络，u=1）：均值 **{np.mean(list(envs_new.values())):.2f}**，最差 **{min(envs_new.values()):.2f}**（{min(envs_new, key=envs_new.get)}）"]

open(OUT_MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
