"""diag106c_manipulation_plan.py (2026-12-09, planning only: model-free numbers for a proposed coverage-manipulation
experiment, computed before any such run). Same quantities as diag106b (D, Cw, Cs, S, common / residual) with the
training set changed, everything else (windows, split, s >= 3 dB) as diagnostic 106:
  WiFi_RFFI (wired / corridor / office): 4 training receivers (each its own session, authors' 60 % training part), the
      5th receiver's test part -> between-session coverage Cs > 0 where the authors' single-receiver protocol has Cs = 0
  WiSig ManySig: 1 training receiver x days 1-2 (2 sessions), tested on the other 11 receivers (days 1-2 / 3-4) -> Cs
      close to 0 where the 9-receiver folds have Cs ~ 3.6 kHz
usage: python3 -E diag106c_manipulation_plan.py <ManySig.pkl> <npz dir> <out.json>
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

manysig_pkl, npz_dir, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
S_MIN = 3.0
KEYS = ("D", "Cw", "Cs", "Cs90", "S", "M", "R", "exCs", "exS", "nsess")
RES = {}


def new():
    return {k: [] for k in KEYS}


def env(sessions, tests, acc):
    """as diag106b_coverage_decomp.env"""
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


def part(cells, r, ndev, which):
    ww, yy = [], []
    for ci in range(ndev):
        c = cells[r, ci]
        m = c["s"][c[which]] >= S_MIN
        ww.append(c["w"][c[which]][m])
        yy.append(np.full(int(m.sum()), ci))
    return np.concatenate(ww), np.concatenate(yy)


for name, fn, devs in (("wired 20240517", "wifirffi_20240517_w256_first500.npz", [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]),
                       ("corridor 20251109", "wifirffi_20251109_w256_first500.npz", [1, 6, 7, 8, 9, 12, 13, 14]),
                       ("office 20240609", "wifirffi_20240609_w256_first500.npz", [1, 2, 3, 6, 7, 8, 9, 12, 13, 14])):
    cells = wifi_cells(os.path.join(npz_dir, fn), devs)
    acc = new()
    for t in range(1, 6):
        env([part(cells, r, len(devs), "train") for r in range(1, 6) if r != t], [part(cells, t, len(devs), "test")], acc)
    summ(f"WiFi_RFFI {name}, 4 training receivers -> 5th", acc)

MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(manysig_pkl, "rb"))
zrx = list(DS["rx_list"])
assert sorted(zrx) == sorted(MS_RX), "ManySig receiver names differ: stop"
EI = list(DS["equalized_list"]).index(0)
MW = {}
for ri, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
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
    for r in range(12):
        env([MW[r, 1], MW[r, 2]], [MW[t, d] for t in range(12) if t != r for d in days], acc)
    summ(f"WiSig ManySig {cond}, 1 training receiver x days 1-2", acc)
json.dump(RES, open(out, "w"), indent=1)
print("DIAG106C_DONE")
