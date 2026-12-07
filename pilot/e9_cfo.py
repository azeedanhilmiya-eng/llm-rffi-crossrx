"""Experiment 35 E9 (pre-registered in 千问实验记录.md, 2026-11-26): per-packet carrier frequency offset (CFO) and simple
signal statistics for every ManyRx unit (32 receivers x 4 days, the authors' loader, non-equalized: the same packets
and labels the models see). CPU only.
CFO: coarse from the L-STF autocorrelation at lag 20 (0.8 us at 25 MHz; unambiguous to +/- 625 kHz), refined with the
lag-80 autocorrelation (+/- 156 kHz ambiguity resolved by the coarse value). Both over the whole 256-sample window
(lag 80 is a multiple of the L-STF period too). rho20 = |sum z[n+20] z*[n]| / sum |z|^2 (periodicity quality).
Also: snr0 (fresh_data2), resync class / offset (resync_eval.estimate), mean power.
Output --out (.npz): y, unit (rx * 10 + day), cfo_hz, cfo20_hz, rho20, snr0, cls, D, power.
usage (in R, PYTHONPATH=$R/baselines/_shims): python e9_cfo.py --code IB-RFF --out OUT.npz
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fs", type=float, default=25e6)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


IBLD, m_ld = load_file("ib_load_data", os.path.join(a.code, "utils", "load_data.py"))
fdat, m_fd = load_file("fresh_data2", os.path.join(HERE, "fresh_data2.py"))
rse, m_rs = load_file("resync_eval", os.path.join(HERE, "resync_eval.py"))
fdat._ld = lambda: IBLD
TX, RX = 10, 32


def cfo(z):
    e = (np.abs(z) ** 2).sum(1)
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    f20 = np.angle(c20) / (2 * np.pi * 20) * a.fs
    f80 = np.angle(c80) / (2 * np.pi * 80) * a.fs
    amb = a.fs / 80
    k = np.round((f20 - f80) / amb)
    return f80 + k * amb, f20, np.abs(c20) / np.maximum(e, 1e-12)


OUT = {k: [] for k in ("y", "unit", "cfo_hz", "cfo20_hz", "rho20", "snr0", "cls", "D", "power")}
for r in range(RX):
    for d in (1, 2, 3, 4):
        x, y = IBLD.load_single_dataset("ManyRx", r, d, TX, "non_equalized")
        x = np.asarray(x, np.float32)
        z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
        f, f20, rho = cfo(z)
        est = rse.estimate(z.astype(np.complex128))
        OUT["y"].append(np.asarray(y, np.int8)); OUT["unit"].append(np.full(len(y), r * 10 + d, np.int16))
        OUT["cfo_hz"].append(f.astype(np.float32)); OUT["cfo20_hz"].append(f20.astype(np.float32)); OUT["rho20"].append(rho.astype(np.float32))
        OUT["snr0"].append(fdat.snr0(x).astype(np.float32)); OUT["cls"].append(est["cls"].astype(np.int8))
        OUT["D"].append(np.asarray(est["D"], np.int16)); OUT["power"].append((np.abs(z) ** 2).mean(1).astype(np.float32))
    print(f"[e9 {time.time() - t0:5.0f}s] rx {r} done", flush=True)
OUT = {k: np.concatenate(v) for k, v in OUT.items()}
info = dict(args=vars(a), modules=dict(ib_load_data=m_ld, fresh_data2=m_fd, resync_eval=m_rs), n=int(len(OUT["y"])))
np.savez_compressed(a.out, info=np.array(json.dumps(info)), **OUT)
print(f"[e9] -> {a.out} ({len(OUT['y'])} packets)")
print("[e9] DONE")
