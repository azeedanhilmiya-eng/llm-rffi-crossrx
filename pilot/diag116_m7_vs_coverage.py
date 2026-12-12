"""diag116_m7_vs_coverage.py (2026-12-10, registered in 千问实验记录.md before computing).
Does M7's usefulness follow the number of training receivers K rather than the data set? M7 alone (m7_inv.py, frozen),
fitted on K training receivers with the amount of training windows held fixed, next to the raw-input B2 network's
accuracies that experiment 108 already has (single-receiver and multi-receiver training). No network is trained here.
ManySig seed 2023: K = 1 (each of the fold's 9 training receivers; its 840 training windows = the single-receiver run's:
70 % of the receiver's days 1-2 by the runs' split rule), K = 3 (three groups, 280 windows per receiver), K = 9 (93 per
receiver) and K = 9 with all 7,560 windows (must reproduce experiment 110's 83.60 / 80.06).
WiFi_RFFI: K = 1 authors' protocol (20 cells); K = 4 as experiment 108 (each of four receivers gives the first quarter
of its training part; the fifth is tested; 5 cells). 5 seeds.
usage: python3 -E diag116_m7_vs_coverage.py <ManySig.pkl> <wifi npz dir> <out.md>   (run from pilot/baselines_run)
"""
import glob, json, os, pickle, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402
pkl, N, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
acc = lambda s, y: float(100 * (s.argmax(1) == y).mean())
L = ["# 诊断 116：M7 单独的准确率随训练接收机台数怎样变（和网络已有的数对照）", ""]

# ---------------------------------------------------------------- ManySig, seed 2023
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
SEED = 2023
DS = pickle.load(open(pkl, "rb"))
zrx = list(DS["rx_list"]); EI = list(DS["equalized_list"]).index(0)
U, YL = {}, {}
for r, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
    for d in (1, 2, 3, 4):
        xs = [np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64) for t in range(6)]
        U[r, d] = M7.band_features(np.concatenate([x[:, 0] + 1j * x[:, 1] for x in xs]))
        YL[r, d] = np.repeat(np.arange(6), 100)
del DS
R = {"K1": [], "K3": [], "K9": [], "K9full": []}
for k in range(4):
    te = [3 * k, 3 * k + 1, 3 * k + 2]
    trr = [r for r in range(12) if r not in te]
    own = {}
    for r in trr:
        F = np.concatenate([U[r, 1], U[r, 2]]); y = np.concatenate([YL[r, 1], YL[r, 2]])
        p = np.random.RandomState(SEED).permutation(len(y))
        tidx = p[int(np.ceil(0.3 * len(y))):]
        assert len(tidx) == 840
        own[r] = (F[tidx], y[tidx])
    T = {cn: (np.concatenate([U[r, d] for r in te for d in days]), np.concatenate([YL[r, d] for r in te for d in days])) for cn, days in (("CR", (1, 2)), ("CRD", (3, 4)))}

    def run(F, y):
        m = M7.fit(F, y, 6)
        return [acc(M7.evidence(T[cn][0], m), T[cn][1]) for cn in ("CR", "CRD")]

    sub = lambda rs, per: (np.concatenate([own[r][0][:per] for r in rs]), np.concatenate([own[r][1][:per] for r in rs]))
    R["K1"].append(np.mean([run(*sub([r], 840)) for r in trr], 0))
    R["K3"].append(np.mean([run(*sub(trr[i:i + 3], 280)) for i in (0, 3, 6)], 0))
    R["K9"].append(run(*sub(trr, 93)))
    tr = [(r, d) for r in trr for d in (1, 2)]
    y_all = np.concatenate([YL[u] for u in tr])
    p = np.random.RandomState(SEED).permutation(len(y_all))
    tidx = p[int(np.ceil(0.3 * len(y_all))):]
    R["K9full"].append(run(np.concatenate([U[u] for u in tr])[tidx], y_all[tidx]))
MS = {k: np.mean(v, 0) for k, v in R.items()}
assert abs(MS["K9full"][0] - 83.60) < 0.01 and abs(MS["K9full"][1] - 80.06) < 0.01, ("K = 9 with all windows does not reproduce experiment 110", MS["K9full"])
net1 = {}
for f in glob.glob("runs_exp108/wisig/ManySig_s2023_one*_raw/smallP_ManySig_d64_noaug_osup_pk9sr*_r*_s2023.json"):
    j = json.load(open(f)); e = list(j["res"].values())[0]
    net1.setdefault(j["args"]["round"], []).append([e["cond"]["CR"]["overall"]["all"], e["cond"]["CRD"]["overall"]["all"]])
assert sorted(net1) == [0, 1, 2, 3] and all(len(v) == 9 for v in net1.values()), "the 36 single-receiver runs are not all there"
NET1 = np.mean([np.mean(v, 0) for v in net1.values()], 0)
NET9 = np.array([96.18, 95.85])   # experiment 104 / 110: B2, seed 2023, all nine training receivers, 7,560 windows
f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}"
L += ["## WiSig ManySig，种子 2023（4 折平均，CR / CRD）", "", "| 训练接收机 | 训练窗口 | M7 单独 | 网络（B2 原始输入） | M7 − 网络 |", "|---|---|---|---|---|",
      f"| 1 台（9 台各一次的平均） | 840 | {f2(MS['K1'])} | {f2(NET1)} | {MS['K1'][0] - NET1[0]:+.2f} / {MS['K1'][1] - NET1[1]:+.2f} |",
      f"| 3 台（三组平均） | 840 | {f2(MS['K3'])} | — | — |", f"| 9 台 | 837 | {f2(MS['K9'])} | — | — |",
      f"| 9 台 | 7,560 | {f2(MS['K9full'])} | {f2(NET9)} | {MS['K9full'][0] - NET9[0]:+.2f} / {MS['K9full'][1] - NET9[1]:+.2f} |", ""]
q1 = bool(MS["K1"][0] - NET1[0] >= 5 and MS["K1"][1] - NET1[1] >= 5)


# ---------------------------------------------------------------- WiFi_RFFI
def perm(n, s):
    i = list(range(n)); random.seed(s); random.shuffle(i); return np.array(i)


def cells(path, devs):
    Z = np.load(path); X, RX, DEV, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int); C = {}
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]; sel = sel[np.argsort(IDX[sel], kind="stable")]
            C[r, ci] = M7.band_features(X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64))
    return C


def jnet(pre, tag, key):
    v = []
    for f in glob.glob(f"runs_exp108/wifi/{pre}_P_{tag}_pk9sr3-20_osup_s*.json"):
        j = json.load(open(f)); v.append(key(j))
    return v


SC = [("有线", "wifirffi_20240517_w256_first500.npz", [4, 5, 6, 7, 8, 10, 11, 12, 13, 14], "x8w"), ("走廊", "wifirffi_20251109_w256_first500.npz", [1, 6, 7, 8, 9, 12, 13, 14], "x8c"),
      ("办公室", "wifirffi_20240609_w256_first500.npz", [1, 2, 3, 6, 7, 8, 9, 12, 13, 14], "x8o")]
L += ["## WiFi_RFFI（5 个种子平均；一台训练：20 格；四台训练：5 个留出格）", "", "| 场景 | 训练接收机 | M7 单独 | 网络（B2 原始输入） | M7 − 网络 |", "|---|---|---|---|---|"]
q2 = []
for nm, fn, devs, pre in SC:
    C = cells(os.path.join(N, fn), devs); nd = len(devs)
    a1, a4 = {}, {}
    for s in range(5):
        P = {(r, ci): perm(len(C[r, ci]), s) for r in range(1, 6) for ci in range(nd)}
        tr = {(r, ci): P[r, ci][:round(len(C[r, ci]) * 0.6)] for r in range(1, 6) for ci in range(nd)}
        te = {(r, ci): P[r, ci][round(len(C[r, ci]) * 0.1):round(len(C[r, ci]) * 0.1) + round(len(C[r, ci]) * 0.9)] for r in range(1, 6) for ci in range(nd)}
        TE = {t: (np.concatenate([C[t, ci][te[t, ci]] for ci in range(nd)]), np.concatenate([np.full(len(te[t, ci]), ci) for ci in range(nd)])) for t in range(1, 6)}
        for r in range(1, 6):
            m = M7.fit(np.concatenate([C[r, ci][tr[r, ci]] for ci in range(nd)]), np.concatenate([np.full(len(tr[r, ci]), ci) for ci in range(nd)]), nd)
            for t in range(1, 6):
                if t != r:
                    a1.setdefault((r, t), []).append(acc(M7.evidence(TE[t][0], m), TE[t][1]))
        for t in range(1, 6):
            rs = [r for r in range(1, 6) if r != t]
            q = {(r, ci): tr[r, ci][:round(len(tr[r, ci]) / 4)] for r in rs for ci in range(nd)}
            m = M7.fit(np.concatenate([C[r, ci][q[r, ci]] for r in rs for ci in range(nd)]), np.concatenate([np.full(len(q[r, ci]), ci) for r in rs for ci in range(nd)]), nd)
            a4.setdefault(t, []).append(acc(M7.evidence(TE[t][0], m), TE[t][1]))
    m1, m4 = float(np.mean([np.mean(v) for v in a1.values()])), float(np.mean([np.mean(v) for v in a4.values()]))
    n1 = {}
    for r in range(1, 6):
        for j in jnet(pre, f"tr{r}", lambda j: j):
            for t in range(1, 6):
                if t != r:
                    n1.setdefault((r, t), []).append(j["results"][str(t)]["acc"])
    n4 = {}
    for t in range(1, 6):
        tag = "trs" + "".join(str(r) for r in range(1, 6) if r != t)
        for j in jnet(pre, tag, lambda j: j):
            n4.setdefault(t, []).append(j["results"][str(t)]["acc"])
    assert len(n1) == 20 and all(len(v) == 5 for v in n1.values()) and len(n4) == 5 and all(len(v) == 5 for v in n4.values()), ("network runs missing", nm)
    N1, N4 = float(np.mean([np.mean(v) for v in n1.values()])), float(np.mean([np.mean(v) for v in n4.values()]))
    L += [f"| {nm} | 1 台 | {m1:.2f} | {N1:.2f} | {m1 - N1:+.2f} |", f"| {nm} | 4 台，各取 1/4 | {m4:.2f} | {N4:.2f} | {m4 - N4:+.2f} |"]
    q2.append((m4 - N4) < 0.5 * (m1 - N1))
    del C
L += ["", "## 按登记判读", "", f"- Q1（ManySig 上 K = 1 时 M7 单独比网络高 5 分以上，CR、CRD 都是）：**{'成立' if q1 else '不成立'}**（差 {MS['K1'][0] - NET1[0]:+.2f} / {MS['K1'][1] - NET1[1]:+.2f}）",
      f"- Q2（WiFi_RFFI 上 K = 4 时 M7 相对网络的优势不到 K = 1 时的一半；只报告）：{sum(q2)} / 3 个场景成立"]
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
