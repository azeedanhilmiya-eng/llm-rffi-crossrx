"""diag106b_coverage_decomp.py (2026-12-09, exploratory: written after diagnostic 106's results, not a registered test).
What diagnostic 106's quantities contain (numpy only; same windows, split and reliability rule s >= 3 dB):
  1. Training coverage split. Session k = receiver x day (WiSig) or the single training receiver (WiFi_RFFI).
     m_ck = median w of device c in session k; mu_c = median over all training windows of c (as diagnostic 106).
     Cw_c = 99th pct of |w - m_ck| over c's training windows (within sessions: estimator noise and jitter, which does not
     move the input's phase ramp between recordings); Cs_c = max_k |m_ck - mu_c| (between sessions: receiver LO and drift
     between recordings; 0 with one session); Cs90_c = 90th pct of the same.
  2. Inter-device spacing S_c = min over other devices |mu_c - mu_c'| (the scale Givehchian et al. compare drift with).
  3. Test shift split. delta_cu = median w of c in test unit u - mu_c; common mode m_u = median over devices of delta_cu
     (shared by every device of the unit: receiver LO); residual r_cu = delta_cu - m_u (device-specific drift).
ManyRx excludes diagnostic 103's foreign packets (as diagnostic 106's amended ManyRx numbers).
usage: python3 -E diag106b_coverage_decomp.py <conditions_local.npz> <ManySig.pkl> <npz dir> <out.json>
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
S_MIN = 3.0
KEYS = ("D", "Cw", "Cs", "Cs90", "S", "M", "R", "exCs", "exS", "nsess")


def new():
    return {k: [] for k in KEYS}


def env(sessions, tests, acc):
    """sessions, tests: lists of (w, y) -> appends per-device and per-(device, unit) values to acc"""
    w = np.concatenate([a for a, _ in sessions])
    y = np.concatenate([b for _, b in sessions])
    per = {}
    for c in np.unique(y):
        if (y == c).sum() < 10:
            continue
        meds, spread = [], []
        for ws, ys in sessions:
            m = ys == c
            if m.sum() >= 5:
                mk = float(np.median(ws[m]))
                meds.append(mk)
                spread.append(np.abs(ws[m] - mk))
        if meds:
            per[c] = (float(np.median(w[y == c])), np.array(meds), np.concatenate(spread))
    devs = sorted(per)
    cs, sp = {}, {}
    for c in devs:
        mu, meds, spread = per[c]
        dk = np.abs(meds - mu)
        cs[c] = float(dk.max())
        sp[c] = min(abs(mu - per[o][0]) for o in devs if o != c)
        acc["Cw"].append(float(np.percentile(spread, 99)))
        acc["Cs"].append(cs[c])
        acc["Cs90"].append(float(np.percentile(dk, 90)))
        acc["S"].append(sp[c])
        acc["nsess"].append(len(meds))
    for wt, yt in tests:
        delta = {c: float(np.median(wt[yt == c]) - per[c][0]) for c in devs if (yt == c).sum() >= 5}
        if len(delta) < 2:
            continue
        m_u = float(np.median(list(delta.values())))
        acc["M"].append(abs(m_u))
        for c, dl in delta.items():
            acc["D"].append(abs(dl))
            acc["R"].append(abs(dl - m_u))
            acc["exCs"].append(abs(dl) > cs[c])
            acc["exS"].append(abs(dl) > sp[c] / 2)


def summ(name, acc):
    md = lambda k: float(np.median(acc[k]))
    RES[name] = dict(n_pairs=len(acc["D"]), D=md("D"), Cw=md("Cw"), Cs=md("Cs"), Cs90=md("Cs90"), S=md("S"),
                     common=md("M"), residual=md("R"), q_D_gt_Cs=float(np.mean(acc["exCs"])),
                     q_D_gt_halfS=float(np.mean(acc["exS"])), sessions_per_device=md("nsess"))
    print(name, {k: round(v, 3) if isinstance(v, float) else v for k, v in RES[name].items()}, flush=True)


RES = {}
# ---------------------------------------------------------------- WiSig ManyRx (diagnostic 103's per-window conditions)
Z = np.load(cond_npz)
U, Y, W, SS = Z["unit"].astype(int), Z["label"].astype(int), Z["w"].astype(float), Z["s"].astype(float)
ok = (SS >= S_MIN) & ~Z["foreign"].astype(bool)


def sess(r, d):
    m = ok & (U == r * 10 + d)
    return W[m], Y[m]


for cond, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    acc = new()
    for k in range(4):
        test_rx = list(range(8 * k, 8 * k + 8))
        env([sess(r, d) for r in range(32) if r not in test_rx for d in (1, 2)], [sess(r, d) for r in test_rx for d in days], acc)
    summ(f"WiSig ManyRx {cond}", acc)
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
    acc = new()
    for k in range(4):
        test_rx = list(range(3 * k, 3 * k + 3))
        env([MW[r, d] for r in range(12) if r not in test_rx for d in (1, 2)], [MW[r, d] for r in test_rx for d in days], acc)
    summ(f"WiSig ManySig {cond}", acc)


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


def split(cell, part):
    m = cell["s"][cell[part]] >= S_MIN
    return cell["w"][cell[part]][m], int(m.sum())


def wifi_env(name, cells_tr, cells_te, ndev, same_scenario):
    acc = new()
    for r in range(1, 6):
        tw, ty = [], []
        for ci in range(ndev):
            w_, n_ = split(cells_tr[r, ci], "train")
            tw.append(w_)
            ty.append(np.full(n_, ci))
        tests = []
        for t in range(1, 6):
            if same_scenario and t == r:
                continue
            ww, yy = [], []
            for ci in range(ndev):
                w_, n_ = split(cells_te[t, ci], "test")
                ww.append(w_)
                yy.append(np.full(n_, ci))
            tests.append((np.concatenate(ww), np.concatenate(yy)))
        env([(np.concatenate(tw), np.concatenate(ty))], tests, acc)
    summ(name, acc)


W17 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240517_w256_first500.npz"), [4, 5, 6, 7, 8, 10, 11, 12, 13, 14])
wifi_env("WiFi_RFFI wired 20240517", W17, W17, 10, True)
D8 = [1, 6, 7, 8, 9, 12, 13, 14]
WC = wifi_cells(os.path.join(npz_dir, "wifirffi_20251109_w256_first500.npz"), D8)
wifi_env("WiFi_RFFI corridor 20251109 (T2)", WC, WC, 8, True)
WO10 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), [1, 2, 3, 6, 7, 8, 9, 12, 13, 14])
wifi_env("WiFi_RFFI office 20240609 (T1)", WO10, WO10, 10, True)
WO8 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D8)
wifi_env("WiFi_RFFI corridor -> office, all receivers (T3 + T3b)", WC, WO8, 8, False)
json.dump(RES, open(out, "w"), indent=1)
print("DIAG106B_DONE")
