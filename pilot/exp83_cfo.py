"""exp83_cfo.py (2026-12-07 16:5x; experiment 83, report-only addition after the registered reading D4; user "先量 B210 畸变").
numpy only. Per-window carrier frequency offset of every window of the IB-RFF non_equalized ManyRx files (same reading as
exp83_measure.py), with the training front end's estimator (small_run23.frontend / np_reference: lag-20 and lag-80
autocorrelation phases weighted by their coherences r20, r80). Output exp83_cfo_day{d}.npz: rx, day, y, idx, fk (kHz), r20, r80.
usage: python exp83_cfo.py --data <.../dataset/ManyRx/non_equalized> --days 1 2 --out <dir>
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp83_measure as E  # noqa: E402

FS = 25e6


def cfo(x):
    z = x[:, 0] + 1j * x[:, 1]
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    r20 = np.abs(c20) / np.sqrt((np.abs(z[:, :-20]) ** 2).sum(1) * (np.abs(z[:, 20:]) ** 2).sum(1) + 1e-300)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    r80 = np.abs(c80) / np.sqrt((np.abs(z[:, :-80]) ** 2).sum(1) * (np.abs(z[:, 80:]) ** 2).sum(1) + 1e-300)
    om = (r20 * np.angle(c20) / 20 + r80 * np.angle(c80) / 80) / (r20 + r80 + 1e-12)
    return om * FS / (2 * np.pi) / 1e3, r20, r80


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--days", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for d in a.days:
        op = os.path.join(a.out, f"exp83_cfo_day{d}.npz")
        assert not os.path.exists(op), f"{op} exists: not overwritten"
        R = {}
        for r, name in enumerate(E.RX_NAMES):
            p = os.path.join(a.data, f"date{d}", f"rx_{name}_data.pkl")
            if not os.path.exists(p):
                print(f"missing {p}", flush=True)
                continue
            x, y, ix = E.load(p)
            fk, r20, r80 = cfo(x)
            for k, v in dict(rx=np.full(len(y), r, np.int16), day=np.full(len(y), d, np.int8), y=y.astype(np.int8),
                             idx=ix.astype(np.int16), fk=fk.astype(np.float32), r20=r20.astype(np.float32),
                             r80=r80.astype(np.float32)).items():
                R.setdefault(k, []).append(v)
        np.savez_compressed(op, **{k: np.concatenate(v) for k, v in R.items()})
        print(f"saved {op}", flush=True)
    print("EXP83_CFO_DONE", flush=True)
