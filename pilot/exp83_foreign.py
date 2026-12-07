"""exp83_foreign.py (2026-12-07 17:0x; experiment 83, report-only follow-up; user "登记并开跑" for the CFO-decoupling module,
held back because the local check on 13-14 showed that the +520 kHz windows do not carry their labels' fingerprints).
numpy only, no model. For every window of the IB-RFF non_equalized ManyRx files (same reading as exp83_measure.py), days 1-2,
all 32 receivers:
  f20   lag-20 CFO (Hz; unambiguous to +-625 kHz) and its coherence r20
  f80r  lag-80 CFO with its 312.5 kHz ambiguity resolved by f20 (Hz), coherence r80
  nc    nearest-centroid label on CFO-free spectra: every window is derotated by f80r (origin at the window centre), the log
        magnitude of its 256-point spectrum on |k| <= 83 is taken (minus its mean); the centroids of the receiver-day's
        "normal" windows (|f80r| < 60 kHz, r20 >= 0.5) per label; normal windows are classified leave-one-out
  d_own distance to the own label's centroid (leave-one-out for normal windows); d_nc distance to the nearest centroid
Output exp83_foreign_day{d}.npz: rx, day, y, idx, f20, r20, f80r, r80, nc, d_own, d_nc, normal.
usage: python exp83_foreign.py --data <.../dataset/ManyRx/non_equalized> --days 1 2 --out <dir>
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp83_measure as E  # noqa: E402

FS = 25e6
K = np.fft.fftshift(np.fft.fftfreq(256) * 256).round().astype(int)
BAND = np.abs(K) <= 83
NN = np.arange(256) - 127.5


def lagc(z, L):
    c = (z[:, L:] * np.conj(z[:, :-L])).sum(1)
    r = np.abs(c) / np.sqrt((np.abs(z[:, :-L]) ** 2).sum(1) * (np.abs(z[:, L:]) ** 2).sum(1) + 1e-300)
    return np.angle(c) / (2 * np.pi * L) * FS, r


def analyse(x, y):
    z = x[:, 0] + 1j * x[:, 1]
    f20, r20 = lagc(z, 20)
    f80, r80 = lagc(z, 80)
    amb = FS / 80
    f80r = f80 + np.round((f20 - f80) / amb) * amb
    zd = z * np.exp(-2j * np.pi * f80r[:, None] * NN[None] / FS)
    S = np.log(np.abs(np.fft.fftshift(np.fft.fft(zd, axis=1), axes=1))[:, BAND] + 1e-6)
    S = S - S.mean(1, keepdims=True)
    normal = (np.abs(f80r) < 60e3) & (r20 >= 0.5)
    labs = np.arange(10)
    cnt = np.array([(normal & (y == t)).sum() for t in labs])
    C = np.stack([S[normal & (y == t)].mean(0) if cnt[t] else np.full(S.shape[1], np.nan) for t in labs])
    D = ((S[:, None, :] - C[None]) ** 2).sum(2)                                   # (n, 10)
    for i in np.nonzero(normal)[0]:                                               # leave-one-out for normal windows
        t = y[i]
        if cnt[t] > 1:
            Ct = (C[t] * cnt[t] - S[i]) / (cnt[t] - 1)
            D[i, t] = ((S[i] - Ct) ** 2).sum()
        else:
            D[i, t] = np.inf
    D = np.where(np.isfinite(D), D, np.inf)
    nc = D.argmin(1)
    return dict(f20=f20.astype(np.float32), r20=r20.astype(np.float32), f80r=f80r.astype(np.float32), r80=r80.astype(np.float32),
                nc=nc.astype(np.int8), d_own=D[np.arange(len(y)), y].astype(np.float32), d_nc=D.min(1).astype(np.float32),
                normal=normal)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--days", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rx", type=int, nargs="*", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for d in a.days:
        op = os.path.join(a.out, f"exp83_foreign_day{d}.npz")
        assert not os.path.exists(op), f"{op} exists: not overwritten"
        R = {}
        for r in (a.rx if a.rx is not None else range(len(E.RX_NAMES))):
            p = os.path.join(a.data, f"date{d}", f"rx_{E.RX_NAMES[r]}_data.pkl")
            if not os.path.exists(p):
                print(f"missing {p}", flush=True)
                continue
            x, y, ix = E.load(p)
            m = analyse(x, y)
            m.update(rx=np.full(len(y), r, np.int16), day=np.full(len(y), d, np.int8), y=y.astype(np.int8), idx=ix.astype(np.int16))
            for k, v in m.items():
                R.setdefault(k, []).append(v)
        np.savez_compressed(op, **{k: np.concatenate(v) for k, v in R.items()})
        print(f"saved {op}", flush=True)
    print("EXP83_FOREIGN_DONE", flush=True)
