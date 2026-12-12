"""diag106_drift_coverage.py (2026-12-09, diagnostic 106, registered in 千问实验记录.md before computing). Model-free indicator
"does the test-time CFO drift exceed what the training data covers?", per environment (numpy only, no model).
Per window: CFO w (kHz) and lag-20 SNR s from cfo_shrink.feats; only windows with s >= 3 dB.
  mu_c   = median of the training windows' w of device c
  C_c    = 99th percentile of |w - mu_c| over the training windows of c (training coverage)
  D_cu   = |median of w of device c in test unit u - mu_c| (test drift)
  rho    = median(D) / median(C);  q = share of (c, u) with D_cu > C_c;  phi_D = 2 pi median(D) T, T = 256 / 25 MHz
Environments: WiSig ManyRx (seed-independent folds: 8 test receivers per fold; train = other 24 receivers x days 1-2;
CR = test receivers x days 1-2, CRD = x days 3-4), ManySig (3 test receivers per fold), WiFi_RFFI 20240517 / 20251109 /
20240609 (single training receiver r = 1..5, authors' split with seed 0: train = first 60 % of the shuffled cell, test =
[10 %, 100 %) of each other receiver), corridor 20251109 -> office 20240609 (8 common devices, every office receiver).
usage: python3 -E diag106_drift_coverage.py <conditions_local.npz> <ManySig.pkl> <npz dir> <out.json> [exclude_foreign]
"""
import json
import os
import pickle
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402

cond_npz, manysig_pkl, npz_dir, out = sys.argv[1:5]
assert not os.path.exists(out), f"{out} exists: not overwritten"
K2R = 2 * np.pi * 1e3 * 256 / 25e6
S_MIN = 3.0


def stats(D, C):
    D, C = np.asarray(D), np.asarray(C)
    return dict(n=int(len(D)), D_med=float(np.median(D)), D_p90=float(np.percentile(D, 90)), C_med=float(np.median(C)),
                rho=float(np.median(D) / np.median(C)), q=float(np.mean(D > C)), phi_D=float(np.median(D) * K2R),
                big20=float(np.mean(D > 20)))


def collect(train, tests):
    """train: (w, y) reliable training windows; tests: list of (w, y) per test unit -> lists D, C"""
    w, y = train
    D, C = [], []
    for c in np.unique(y):
        wc = w[y == c]
        if len(wc) < 10:
            continue
        mu, cov = np.median(wc), np.percentile(np.abs(wc - np.median(wc)), 99)
        for wt, yt in tests:
            m = yt == c
            if m.sum() >= 5:
                D.append(abs(np.median(wt[m]) - mu))
                C.append(cov)
    return D, C


RES = {}
# ---------------------------------------------------------------- WiSig ManyRx (diagnostic 103's per-window conditions)
Z = np.load(cond_npz)
U, Y, W, S = Z["unit"].astype(int), Z["label"].astype(int), Z["w"].astype(float), Z["s"].astype(float)
ok = S >= S_MIN
if len(sys.argv) > 5 and sys.argv[5] == "exclude_foreign":   # amendment: diagnostic 103's foreign packets are other transmitters
    ok &= ~Z["foreign"].astype(bool)
for cond, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    D, C = [], []
    for k in range(4):
        test_rx = list(range(8 * k, 8 * k + 8))
        tr = ok & np.isin(U // 10, [r for r in range(32) if r not in test_rx]) & np.isin(U % 10, (1, 2))
        tests = [(W[ok & (U == r * 10 + d)], Y[ok & (U == r * 10 + d)]) for r in test_rx for d in days]
        d_, c_ = collect((W[tr], Y[tr]), tests)
        D += d_
        C += c_
    RES[f"WiSig ManyRx {cond}"] = stats(D, C)
    print(f"WiSig ManyRx {cond}", RES[f"WiSig ManyRx {cond}"], flush=True)
# ---------------------------------------------------------------- WiSig ManySig (authors' receiver order of IB-RFF's loader)
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(manysig_pkl, "rb"))
zrx = list(DS["rx_list"])
assert sorted(zrx) == sorted(MS_RX), "ManySig receiver names differ: stop"
EI = list(DS["equalized_list"]).index(0)
MW = {}
for ri, name in enumerate(MS_RX):
    zi = zrx.index(name)
    for d in (1, 2, 3, 4):
        ws, ys = [], []
        for t in range(6):
            x = np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64)
            w_, s_ = CS.feats(x[:, 0] + 1j * x[:, 1])
            keep = s_ >= S_MIN
            ws.append(w_[keep])
            ys.append(np.full(keep.sum(), t))
        MW[ri, d] = (np.concatenate(ws), np.concatenate(ys))
del DS
for cond, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    D, C = [], []
    for k in range(4):
        test_rx = list(range(3 * k, 3 * k + 3))
        trw = [MW[r, d] for r in range(12) if r not in test_rx for d in (1, 2)]
        train = (np.concatenate([a for a, _ in trw]), np.concatenate([b for _, b in trw]))
        d_, c_ = collect(train, [MW[r, d] for r in test_rx for d in days])
        D += d_
        C += c_
    RES[f"WiSig ManySig {cond}"] = stats(D, C)
    print(f"WiSig ManySig {cond}", RES[f"WiSig ManySig {cond}"], flush=True)


# ---------------------------------------------------------------- WiFi_RFFI (single training receiver, authors' split, seed 0)
def perm(n, seed=0):
    i = list(range(n))
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


def wifi_cells(path, devs):
    Zf = np.load(path)
    X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
    cells = {}
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            x = X[sel].astype(np.float64)
            w_, s_ = CS.feats(x[..., 0] + 1j * x[..., 1])
            n = len(sel)
            p = perm(n)
            cells[r, ci] = dict(train=p[:round(n * 0.6)], test=p[round(n * 0.1):round(n * 0.1) + round(n * 0.9)], w=w_, s=s_)
    return cells


def wifi_env(cells_tr, cells_te, ndev, same_scenario):
    D, C = [], []
    for r in range(1, 6):
        tw, ty = [], []
        for ci in range(ndev):
            c = cells_tr[r, ci]
            m = c["s"][c["train"]] >= S_MIN
            tw.append(c["w"][c["train"]][m])
            ty.append(np.full(m.sum(), ci))
        tests = []
        for t in range(1, 6):
            if same_scenario and t == r:
                continue
            ww, yy = [], []
            for ci in range(ndev):
                c = cells_te[t, ci]
                m = c["s"][c["test"]] >= S_MIN
                ww.append(c["w"][c["test"]][m])
                yy.append(np.full(m.sum(), ci))
            tests.append((np.concatenate(ww), np.concatenate(yy)))
        d_, c_ = collect((np.concatenate(tw), np.concatenate(ty)), tests)
        D += d_
        C += c_
    return stats(D, C)


W17 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240517_w256_first500.npz"), [4, 5, 6, 7, 8, 10, 11, 12, 13, 14])
RES["WiFi_RFFI wired 20240517"] = wifi_env(W17, W17, 10, True)
D8 = [1, 6, 7, 8, 9, 12, 13, 14]
WC = wifi_cells(os.path.join(npz_dir, "wifirffi_20251109_w256_first500.npz"), D8)
RES["WiFi_RFFI corridor 20251109 (T2)"] = wifi_env(WC, WC, 8, True)
WO10 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), [1, 2, 3, 6, 7, 8, 9, 12, 13, 14])
RES["WiFi_RFFI office 20240609 (T1)"] = wifi_env(WO10, WO10, 10, True)
WO8 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D8)
RES["WiFi_RFFI corridor -> office, all receivers (T3 + T3b)"] = wifi_env(WC, WO8, 8, False)
for k in list(RES)[4:]:
    print(k, RES[k], flush=True)
json.dump(RES, open(out, "w"), indent=1)
print("DIAG106_DONE")
