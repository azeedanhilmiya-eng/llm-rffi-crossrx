"""cfo_cal2.py (2026-12-08, experiment 101). Per-window CFO spread sig'(s) WITHOUT the monotone constraint of
cfo_shrink.calibrate (which, on the server's non-equalized WiSig windows, lifted all 19 non-lowest bins to the top bin's
2.84 kHz in experiment 100).
sig'(s): training windows in 20 quantile bins of s (lag-20 periodicity SNR); in each bin 1.4826 x median |w - median of its
(unit, class) group|; floor 0.2 kHz; linear interpolation in s, constant beyond the end bins. Training windows only.
"""
import numpy as np

FLOOR = 0.2


def calibrate(w, s, y, unit, nbin=20, floor=FLOOR):
    keys = unit.astype(np.int64) * 1000 + y.astype(np.int64)
    gm = {k: np.median(w[keys == k]) for k in np.unique(keys)}
    resid = w - np.array([gm[k] for k in keys])
    edges = np.unique(np.quantile(s, np.linspace(0, 1, nbin + 1)))
    sb, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s <= hi)
        if m.sum() < 20:
            continue
        sb.append(float(np.median(s[m])))
        sig.append(float(1.4826 * np.median(np.abs(resid[m]))))
    return dict(s_b=np.array(sb), sig_b=np.maximum(np.array(sig), floor))


def sig(s, C):
    return np.interp(s, C["s_b"], C["sig_b"])
