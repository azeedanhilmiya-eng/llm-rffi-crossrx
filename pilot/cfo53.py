"""Experiment 53 (pre-registered in 千问实验记录.md, 2026-12-03 ~22:10; user "先查频偏"): per-window carrier frequency
offset (CFO) of the WiSig test sets, to measure how far the receivers' local oscillators differ. No training.
Estimator: the numpy reference of small_run4.py's front end (np_reference, executed verbatim): lag-20 and lag-80
autocorrelation phases weighted by their magnitudes, in kHz (fs = 25 MHz); r20, r80 (correlation magnitudes) are kept.
Sets: for each fold, CR (test receivers, days 1-2) and CRD (days 3-4), built in the same order as small_run4.py, so they
line up with the B files. ManyRx (10 transmitters, 32 receivers) and ManySig (6, 12).
Self-checks (stop if one fails): the estimate equals np_reference's (<= 1e-9 kHz); adding +10 kHz to real windows moves
the median estimate by 10 +- 0.2 kHz.
Output (never overwritten): <out>/cfo53_<dataset>_r<round>.npz with, per set, cfo (kHz, float64), r20, r80, y, unit.
usage (in R, PYTHONPATH=$R/baselines/_shims): python cfo53.py --code IBRFF_DIR --out runs/exp53
"""
import argparse
import ast
import json
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--code", required=True)
p.add_argument("--out", required=True)
p.add_argument("--src", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_run4.py"))
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()


def log(msg):
    print(f"[cfo53 {time.time() - t0:6.0f}s] {msg}", flush=True)


FS = 25e6
src = open(a.src, encoding="utf-8").read()
defs = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "np_reference"]
assert len(defs) == 1
exec(compile(ast.Module(defs, []), a.src, "exec"), globals())   # np_reference(x, arm) -> (features, f_hat kHz)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, a.code)
sys.argv = ["main.py"]
import main  # noqa: E402  (authors' main.py; only definitions run at import)
from utils.load_data import load_single_dataset  # noqa: E402


def cfo_est(x):
    """x (B, 2, 256) -> cfo kHz, r20, r80 (same formula as np_reference)"""
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    r20 = np.abs(c20) / np.sqrt((np.abs(z[:, :-20]) ** 2).sum(1) * (np.abs(z[:, 20:]) ** 2).sum(1) + 1e-300)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    r80 = np.abs(c80) / np.sqrt((np.abs(z[:, :-80]) ** 2).sum(1) * (np.abs(z[:, 80:]) ** 2).sum(1) + 1e-300)
    om = (r20 * np.angle(c20) / 20 + r80 * np.angle(c80) / 80) / (r20 + r80 + 1e-12)
    return om * FS / (2 * np.pi) / 1e3, r20, r80


def shift(x, khz):
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    z = z * np.exp(2j * np.pi * khz * 1e3 * np.arange(z.shape[1])[None, :] / FS)
    return np.stack([z.real, z.imag], 1)


summary = {}
for ds, TX, RXN in (("ManyRx", 10, 32), ("ManySig", 6, 12)):
    for r in range(4):
        out = os.path.join(a.out, f"cfo53_{ds}_r{r}.npz")
        assert not os.path.exists(out), f"{out} exists: not overwritten"
        rx_test = main.split_receivers(RXN, 4, r)[1]
        res = {}
        for c, days in (("CR", (1, 2)), ("CRD", (3, 4))):
            us = [(rx, d) for rx in rx_test for d in days]
            U = [load_single_dataset(ds, rx, d, TX, "non_equalized") for rx, d in us]
            x = np.concatenate([u[0] for u in U])
            y = np.concatenate([u[1] for u in U]).astype(int)
            unit = np.concatenate([np.full(len(u[1]), rx * 10 + d) for u, (rx, d) in zip(U, us)])
            f, r20, r80 = cfo_est(x)
            if ds == "ManyRx" and r == 0 and c == "CR":   # self-checks on real windows
                _, fref = np_reference(x[:3000], "B")
                ck = dict(vs_reference=float(np.abs(f[:3000] - fref).max()))
                f10, _, _ = cfo_est(shift(x[:3000], 10.0))
                ck["shift10_median"] = float(np.median(f10 - f[:3000]))
                log(f"self-check (reference <= 1e-9 kHz, +10 kHz moves the median by 10 +- 0.2): {ck}")
                assert ck["vs_reference"] <= 1e-9 and abs(ck["shift10_median"] - 10) <= 0.2, "CFO self-check failed: stop"
                summary["selfcheck"] = ck
            res.update({f"{c}_cfo": f, f"{c}_r20": r20, f"{c}_r80": r80, f"{c}_y": y.astype(np.int8), f"{c}_unit": unit.astype(np.int16)})
            summary[f"{ds}|r{r}|{c}"] = dict(n=int(len(y)), rx=list(map(int, rx_test)), median_khz=float(np.median(f)))
            log(f"{ds} r{r} {c}: {len(y)} windows, rx {rx_test}, median CFO {np.median(f):+.2f} kHz")
        np.savez_compressed(out, **res)
json.dump(summary, open(os.path.join(a.out, "cfo53_summary.json"), "x"), indent=1)
log("DONE")
