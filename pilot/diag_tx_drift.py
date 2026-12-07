"""Do the TRANSMITTERS' CFOs move between days 1-2 and 3-4 on the authors' ManyRx protocol? (2026-11-08)
Motivation: with alignment, seed 2023, FAN / IB-RFF gained on CR (same days) but lost on CRD (days 3-4), round 3 by
4-6 points, while the blind test offsets of every test receiver moved < 0.4 kHz between days. If a transmitter's own
CFO drifts between days by an amount comparable to the CFO gaps between transmitters, a model that relies on the
fine CFO (as aligned models do, overnight m18) is misled across days, and the unaligned model, trained with
~1.3 kHz of receiver spread, is not.
Per (rx, day) unit: offset from aligning all 128 units jointly (as diag_fan_shift.py); per (tx, rx, day): median CFO
minus the unit offset. CPU only. Run from the IB-RFF code directory.
usage: python diag_tx_drift.py OUT.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from utils.load_data import load_single_dataset  # noqa: E402

FS, STEP = 25e6, 0.05
GRID = np.arange(-60, 60, STEP)


def to_c(x):
    return x[:, 0, :].astype(np.float64) + 1j * x[:, 1, :]


def cfo_fine(z, P=100):
    s = z[:, :160]
    c = np.angle((s[:, 20:] * np.conj(s[:, :-20])).sum(1)) / (2 * np.pi * 20) * FS / 1e3
    ph = np.angle((z[:, P:200] * np.conj(z[:, :200 - P])).sum(1))
    k = np.round((2 * np.pi * P * c * 1e3 / FS - ph) / (2 * np.pi))
    return (ph + 2 * np.pi * k) / (2 * np.pi * P) * FS / 1e3


def density(f, bw=0.3):
    f = f[np.abs(f) < 60]
    h = np.histogram(f, bins=np.append(GRID, GRID[-1] + STEP))[0].astype(float)
    k = np.exp(-0.5 * (np.arange(-60, 61) * STEP / bw) ** 2)
    return np.convolve(h, k / k.sum(), mode="same") / max(len(f), 1)


def align_to(f, ref, span=5.0):
    d, best = density(f), None
    for o in np.arange(-span, span + 1e-3, STEP):
        sc = float((np.roll(d, -int(round(o / STEP))) * ref).sum())
        best = (sc, o) if best is None or sc > best[0] else best
    return float(best[1])


def group(fl, iters=3):
    offs = np.zeros(len(fl))
    for _ in range(iters):
        ref = np.mean([density(f - o) for f, o in zip(fl, offs)], 0)
        offs = np.array([align_to(f, ref) for f in fl])
    return offs


keys = [(r, d) for r in range(32) for d in (1, 2, 3, 4)]
U = {k: load_single_dataset("ManyRx", k[0], k[1], 10, "non_equalized") for k in keys}
F = {k: cfo_fine(to_c(U[k][0])) for k in keys}
offs = dict(zip(keys, group([F[k] for k in keys])))
C = np.zeros((10, 32, 4))          # tx, rx, day: median CFO after removing the unit offset
S = np.zeros((10, 32, 4))          # within-unit SD of the per-packet CFO (estimator noise + packet jitter)
for (r, d) in keys:
    f, y = F[(r, d)] - offs[(r, d)], U[(r, d)][1]
    for t in range(10):
        ft = f[y == t]
        C[t, r, d - 1] = np.median(ft) if len(ft) else np.nan    # some (tx, rx, day) have no signals
        S[t, r, d - 1] = np.std(ft) if len(ft) else np.nan
day = np.nanmean(C, 1)                     # tx x day, averaged over receivers
drift = np.nanmean(C[:, :, 2:], 2) - np.nanmean(C[:, :, :2], 2)   # tx x rx: days 3-4 minus days 1-2
d12 = np.nanmean(day[:, :2], 1)
order = np.argsort(d12)
gaps = np.diff(np.sort(d12))
out = dict(tx_cfo_by_day_khz=day.round(3).tolist(),
           missing_tx_rx_day=int(np.isnan(C).sum()), missing_per_tx=np.isnan(C).sum((1, 2)).tolist(),
           drift_34_minus_12_mean_over_rx=np.nanmean(drift, 1).round(3).tolist(),
           drift_sd_over_rx=np.nanstd(drift, 1).round(3).tolist(),
           drift_by_round_mean_abs=[float(np.nanmean(np.abs(drift[:, rd * 8:rd * 8 + 8]))) for rd in range(4)],
           drift_by_round_per_tx=[np.nanmean(drift[:, rd * 8:rd * 8 + 8], 1).round(3).tolist() for rd in range(4)],
           tx_order_by_cfo=order.tolist(), adjacent_gap_khz=gaps.round(3).tolist(),
           within_unit_pkt_sd_khz=float(np.nanmean(S)), across_rx_sd_same_day_khz=float(np.nanmean(np.nanstd(C, 1))),
           tx_cfo_d12=d12.round(3).tolist())
for k, v in out.items():
    print(k, v, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("DONE")
