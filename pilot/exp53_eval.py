"""Experiment 53 analysis, written before any experiment-53 output existed (pre-registered in 千问实验记录.md,
2026-12-03 ~22:10). Inputs: cfo53_<ds>_r{0-3}.npz (per-window CFO in kHz) and the B files (window states).
Aligned windows only (cls 0, snr0 >= 10 dB). Cell value m[tx, rx, day] = median CFO (cells with < 20 windows unused).
Per day: m = a[tx] + c[rx] + residual with sum(c) = 0 (alternating least squares); c = relative receiver LO offset.
Readings (ManyRx):
  R1 "receiver LO offsets are small": median over days of std(c) <= 1 kHz and max over days of max|c| <= 2.5 kHz.
  R2 "LO offsets as large as TA's sensitive range": median over days of std(c) >= 2.5 kHz.
  otherwise: report only.
Report only: c and a statistics per day, day-to-day stability of c and a, residual std, the CFO-only nearest-centroid
classifier (centroids from the training receivers' days 1-2 aligned windows) on CR / CRD, ManySig the same.
usage (in results/4090): python3 ../../exp53_eval.py --dir day_1203/exp53 --out day_1203/exp53/exp53_eval.json
"""
import argparse
import json
import os

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="Mean of empty slice")

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
DS = {"ManyRx": dict(tx=10, rx=32, B="fsrB/fresh_B_r{r}.npz"), "ManySig": dict(tx=6, rx=12, B="fair_1123/manysig/fresh_B_r{r}.npz")}


def decompose(m):
    """m (tx, rx) with NaN -> a (tx), c (rx, sum 0 over observed), residual"""
    a_ = np.nanmean(m, 1)
    c_ = np.zeros(m.shape[1])
    for _ in range(200):
        c_ = np.nanmean(m - a_[:, None], 0)
        c_ = c_ - np.nanmean(c_)
        a_ = np.nanmean(m - c_[None, :], 1)
    return a_, c_, m - a_[:, None] - c_[None, :]


O, L = {}, []
for ds, P in DS.items():
    W = {k: [] for k in ("fold", "set", "rx", "day", "tx", "cfo", "aligned", "state")}
    for r in range(4):
        Z = np.load(os.path.join(a.dir, f"cfo53_{ds}_r{r}.npz"))
        B = np.load(P["B"].format(r=r))
        for st in ("CR", "CRD"):
            y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
            assert np.array_equal(Z[f"{st}_y"].astype(int), y) and np.array_equal(Z[f"{st}_unit"].astype(int), unit), (ds, r, st)
            cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
            state = np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2))))
            for k, v in (("fold", np.full(len(y), r)), ("set", np.full(len(y), st)), ("rx", unit // 10), ("day", unit % 10),
                         ("tx", y), ("cfo", Z[f"{st}_cfo"]), ("aligned", state == 0), ("state", state)):
                W[k].append(v)
    W = {k: np.concatenate(v) for k, v in W.items()}
    o = O.setdefault(ds, dict(day={}, cls={}))
    L.append(f"=== {ds}: {len(W['cfo'])} windows, {int(W['aligned'].sum())} aligned; CFO over aligned windows: median {np.median(W['cfo'][W['aligned']]):+.2f} kHz, "
             f"5-95 % {np.percentile(W['cfo'][W['aligned']], 5):+.2f} .. {np.percentile(W['cfo'][W['aligned']], 95):+.2f}")
    A, C = {}, {}
    for d in (1, 2, 3, 4):
        m = np.full((P["tx"], P["rx"]), np.nan)
        for t in range(P["tx"]):
            for rx in range(P["rx"]):
                sel = W["aligned"] & (W["day"] == d) & (W["tx"] == t) & (W["rx"] == rx)
                if sel.sum() >= 20:
                    m[t, rx] = np.median(W["cfo"][sel])
        a_, c_, res = decompose(m)
        A[d], C[d] = a_, c_
        sa = np.sort(a_[np.isfinite(a_)])
        o["day"][d] = dict(cells=int(np.isfinite(m).sum()), c_std=float(np.nanstd(c_)), c_range=float(np.nanmax(c_) - np.nanmin(c_)),
                           c_maxabs=float(np.nanmax(np.abs(c_))), a_std=float(np.nanstd(a_)), a_min_gap=float(np.min(np.diff(sa))), a_missing=int((~np.isfinite(a_)).sum()),
                           res_std=float(np.nanstd(res)), a=a_.tolist(), c=c_.tolist())
        q = o["day"][d]
        L.append(f"   day {d}: {q['cells']} cells | receiver LO c: std {q['c_std']:.2f}, range {q['c_range']:.2f}, max|c| {q['c_maxabs']:.2f} kHz"
                 f" | transmitter a: std {q['a_std']:.2f}, min gap {q['a_min_gap']:.2f} kHz ({q['a_missing']} missing) | residual std {q['res_std']:.2f} kHz")
    L.append("   transmitter CFO a by day (kHz): " + "; ".join(f"tx{t} " + "/".join(f"{A[d][t]:+.1f}" for d in (1, 2, 3, 4)) for t in range(P["tx"])))
    cc = [float(np.corrcoef(C[1][np.isfinite(C[1]) & np.isfinite(C[d])], C[d][np.isfinite(C[1]) & np.isfinite(C[d])])[0, 1]) for d in (2, 3, 4)]
    def drift(d):   # relative drift vs day 1, centred over the transmitters present on both days
        k = np.isfinite(A[1]) & np.isfinite(A[d])
        return float(np.max(np.abs((A[d][k] - A[d][k].mean()) - (A[1][k] - A[1][k].mean()))))
    dr = [drift(d) for d in (2, 3, 4)]
    o["stability"] = dict(c_corr_day1_vs=cc, a_max_rel_drift_vs_day1=dr)
    L.append(f"   receiver c: correlation of day 1 with days 2/3/4 {cc[0]:.2f}/{cc[1]:.2f}/{cc[2]:.2f}; "
             f"transmitter a: largest relative drift vs day 1 {dr[0]:.2f}/{dr[1]:.2f}/{dr[2]:.2f} kHz")
    # CFO-only nearest-centroid classifier
    acc = {}
    for r in range(4):
        test_rx = np.unique(W["rx"][(W["fold"] == r)])
        tr = W["aligned"] & ~np.isin(W["rx"], test_rx) & np.isin(W["day"], (1, 2))
        cen = np.array([np.median(W["cfo"][tr & (W["tx"] == t)]) for t in range(P["tx"])])
        for st in ("CR", "CRD"):
            te = (W["fold"] == r) & (W["set"] == st)
            pred = np.argmin(np.abs(W["cfo"][te][:, None] - cen[None, :]), 1)
            ok = pred == W["tx"][te]
            acc.setdefault(st, []).append(ok)
            acc.setdefault(st + "_aligned", []).append(ok[W["aligned"][te]])
    o["cls"] = {k: float(100 * np.concatenate(v).mean()) for k, v in acc.items()}
    L.append("   CFO-only nearest-centroid accuracy (4 folds pooled): " + ", ".join(f"{k} {v:.2f}" for k, v in o["cls"].items()))
    sd = float(np.median([o["day"][d]["c_std"] for d in (1, 2, 3, 4)]))
    mx = float(max(o["day"][d]["c_maxabs"] for d in (1, 2, 3, 4)))
    o["summary"] = dict(c_std_median=sd, c_maxabs_max=mx)
    L.append(f"   summary: receiver LO std (median over days) {sd:.2f} kHz, largest |c| {mx:.2f} kHz")
s = O["ManyRx"]["summary"]
r1 = s["c_std_median"] <= 1.0 and s["c_maxabs_max"] <= 2.5
r2 = s["c_std_median"] >= 2.5
O["verdict"] = dict(R1=r1, R2=r2, reading="R1: LO offsets small" if r1 else "R2: LO offsets as large as TA's sensitive range" if r2 else "in between: report only")
L.append("=== readings (registered, ManyRx)")
L.append(f"   R1 (std(c) median <= 1 kHz and max|c| <= 2.5 kHz): {r1}")
L.append(f"   R2 (std(c) median >= 2.5 kHz): {r2}")
L.append(f"   -> {O['verdict']['reading']}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
