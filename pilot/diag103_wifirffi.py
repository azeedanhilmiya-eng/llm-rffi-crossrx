"""diag103_wifirffi.py (2026-12-08, diagnostic 103, WiFi_RFFI part; written down before computing). Splits the cross-receiver errors
of the authors' protocol (5 seeds x 5 training receivers x 4 test receivers; all windows aligned by the authors) by
  test receiver (Rx1 = USRP N210, Rx2-Rx5 = B2xx family),
  window SNR (snr0: L-STF periodicity SNR on samples 20..199, as fresh_data2.snr0; terciles over all cross-receiver test
  windows; lag-20 s of the whole window saturates near 5.5 dB on these aligned windows),
  device CFO drift |w - mu0_c| (mu0_c = training-split median CFO of the true class on the training receiver; kHz bins).
Reference (registered): windows with drift < 5 kHz, s >= median, test receiver in Rx2-Rx5; excess errors of a group =
n x (its error rate - the reference error rate).
Predictions: "B2+A'" = experiment 88's CFO-removed B2 plus the drift-box evidence with sig' (experiment 101's WiFi_RFFI arm);
"B2+M6" = experiment 102's wifirffi_run5.py probs, when that directory is given.
usage: python3 -E diag103_wifirffi.py <first500 npz> <exp88 dir> <out md> [<exp102w dir>]
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfo_cal2 as C2  # noqa: E402
import cfo_shrink as CS  # noqa: E402
import em_anchor as EM  # noqa: E402

npz, d88, out = sys.argv[1:4]
d102 = sys.argv[4] if len(sys.argv) > 4 else None
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
RXS = [1, 2, 3, 4, 5]
D_KHZ = 5e-6 * 5.745e9 / 1e3
Z = np.load(npz)
X, RXa, DEVa, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int)
WS = {}
for r in RXS:
    for d in DEVS:
        sel = np.nonzero((RXa == r) & (DEVa == d))[0]
        sel = sel[np.argsort(IDX[sel], kind="stable")]
        x = X[sel].astype(np.float64)
        z = x[..., 0] + 1j * x[..., 1]
        w_, s_ = CS.feats(z)
        ph = np.angle((z[:, 40:200] * np.conj(z[:, 20:180])).sum(1))   # fresh_data2.snr0 (L-STF periodicity SNR)
        nz = (np.abs(z[:, 40:200] - np.exp(1j * ph)[:, None] * z[:, 20:180]) ** 2).mean(1) / 2
        pw = (np.abs(z[:, 20:200]) ** 2).mean(1)
        WS[r, d] = (w_, s_, 10 * np.log10(np.maximum(pw - nz, 1e-12) / np.maximum(nz, 1e-12)))   # w, s (evidence), snr0 (groups)


def perm(n, seed):
    i = [k for k in range(n)]
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


MODELS = ["B2+A'"] + (["B2+M6"] if d102 else [])
REC = {m: {k: [] for k in ("t", "s", "drift", "ok", "dev")} for m in MODELS}
for s in range(5):
    p = perm(500, s)
    tr, te_x = p[:300], p[50:]
    for r in RXS:
        P88 = np.load(os.path.join(d88, f"probs_wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}.npz"))
        P102 = np.load(os.path.join(d102, f"probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz")) if d102 else None
        wtr = np.concatenate([WS[r, d][0][tr] for d in DEVS])
        str_ = np.concatenate([WS[r, d][1][tr] for d in DEVS])
        ytr = np.repeat(np.arange(10), 300)
        mu0 = np.array([np.median(wtr[ytr == k]) for k in range(10)])
        CAL2 = C2.calibrate(wtr, str_, ytr, np.zeros(len(ytr), int))
        for t in RXS:
            if t == r:
                continue
            w = np.concatenate([WS[t, d][0][te_x] for d in DEVS])
            st = np.concatenate([WS[t, d][1][te_x] for d in DEVS])
            sn = np.concatenate([WS[t, d][2][te_x] for d in DEVS])
            y = np.repeat(np.arange(10), len(te_x))
            assert np.array_equal(y, P88[f"y_rx{t}"].astype(int)), "test order differs: stop"
            lp = np.log(np.maximum(P88[f"rx{t}"].astype(np.float64), 1e-12))
            preds = {"B2+A'": EM.box_score(lp, w, C2.sig(st, CAL2), mu0, D_KHZ).argmax(1)}
            if P102 is not None:
                assert np.array_equal(y, P102[f"y_rx{t}"].astype(int)), "M6 test order differs: stop"
                preds["B2+M6"] = P102[f"rx{t}"].astype(np.float32).argmax(1)
            for m in MODELS:
                R = REC[m]
                R["t"].append(np.full(len(y), t)), R["s"].append(sn), R["drift"].append(np.abs(w - mu0[y]))
                R["ok"].append(preds[m] == y), R["dev"].append(np.array(DEVS)[y])
REC = {m: {k: np.concatenate(v) for k, v in R.items()} for m, R in REC.items()}
L = ["# 诊断 103（WiFi_RFFI 部分）：跨接收机错误按测试接收机、信噪比、设备频偏漂移拆分", "",
     "作者协议，5 个种子 × 5 台训练接收机 × 4 台测试接收机；窗口都已对齐。参照 = 漂移 < 5 kHz、snr0 ≥ 中位数、测试接收机为 Rx2–Rx5。", ""]
q = np.quantile(REC[MODELS[0]]["s"], [1 / 3, 2 / 3])
med = np.median(REC[MODELS[0]]["s"])
L += [f"snr0 三分位点：{q[0]:.2f} / {q[1]:.2f} dB；中位数 {med:.2f} dB", ""]
DB = [(0, 2), (2, 5), (5, 10), (10, 20), (20, 40), (40, 1e9)]
for m in MODELS:
    R = REC[m]
    E = (~R["ok"]).sum()
    ref = (R["drift"] < 5) & (R["s"] >= med) & (R["t"] != 1)
    er = 1 - R["ok"][ref].mean()
    L += [f"## {m}：总准确率 {100 * R['ok'].mean():.2f}；参照错误率 {100 * er:.2f} %", "",
          "| 测试接收机 | 窗口数 | 准确率 | 占错误 | " + " | ".join(f"漂移 {a}–{b if b < 1e8 else '∞'} kHz" for a, b in DB) + " |",
          "|---" * (4 + len(DB)) + "|"]
    for t in RXS:
        k = R["t"] == t
        cells = []
        for a, b in DB:
            g = k & (R["drift"] >= a) & (R["drift"] < b)
            cells.append(f"{100 * R['ok'][g].mean():.1f}（{g.sum()}）" if g.sum() else "—")
        L.append(f"| Rx{t} | {k.sum()} | {100 * R['ok'][k].mean():.1f} | {100 * (~R['ok'][k]).sum() / E:.0f} % | " + " | ".join(cells) + " |")
    L += ["", "| 测试接收机 | snr0 低三分之一 | 中 | 高 |", "|---|---|---|---|"]
    for t in RXS:
        k = R["t"] == t
        cells = []
        for lo, hi in ((-1e9, q[0]), (q[0], q[1]), (q[1], 1e9)):
            g = k & (R["s"] >= lo) & (R["s"] < hi)
            cells.append(f"{100 * R['ok'][g].mean():.1f}（{g.sum()}）" if g.sum() else "—")
        L.append(f"| Rx{t} | " + " | ".join(cells) + " |")
    G = [("测 Rx1", R["t"] == 1), ("测 Rx2–5，漂移 ≥ 5 kHz", (R["t"] != 1) & (R["drift"] >= 5)),
         ("测 Rx2–5，漂移 < 5，snr0 < 中位数", (R["t"] != 1) & (R["drift"] < 5) & (R["s"] < med)), ("参照组", ref)]
    L += ["", "| 组 | 窗口占比 | 准确率 | 占错误 | 超额占错误 |", "|---|---|---|---|---|"]
    for gname, g in G:
        n, e = g.sum(), (~R["ok"][g]).sum()
        L.append(f"| {gname} | {100 * g.mean():.1f} % | {100 * (1 - e / n):.1f} | {100 * e / E:.0f} % | {100 * n * (e / n - er) / E:+.0f} % |")
    k1 = R["t"] == 1
    L += ["", "测 Rx1 时各设备的准确率：" + "，".join(f"dev{d_} {100 * R['ok'][k1 & (R['dev'] == d_)].mean():.1f}" for d_ in DEVS), ""]
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
