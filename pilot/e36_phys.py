"""Experiment 36 (pre-registered in 千问实验记录.md, 2026-11-26): physical quantities per packet and per cell for every
ManyRx unit (32 receivers x 4 days; the authors' loader, non-equalized: the same packets and labels the models see).
CPU only.
Per packet: cfo_hz (lag-20 / lag-80 autocorrelation, as e9_cfo.py), improper = |mean(zd^2)| / mean(|zd|^2) of the
  CFO-derotated window zd (IQ-imbalance proxy, invariant to the carrier phase), tilt_db (slope of the in-band dB
  magnitude over the bin index, per 100 bins), ripple_db (std of the in-band dB magnitude after removing the tilt),
  snr0, cls, power.
Per cell (receiver, day, transmitter): mean in-band dB magnitude profile (per-packet mean removed) and mean of
  exp(j d(k)), d(k) = arg(Z(k+1) Z*(k)) over the in-band bins with the per-packet circular mean of d removed
  (relative-phase profile). In-band = |k| <= 84 of the 256 fftshifted bins.
Output --out (.npz).
usage (in R, PYTHONPATH=$R/baselines/_shims): python e36_phys.py --code IB-RFF --out OUT.npz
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


NS = 256
KF = np.rint(np.fft.fftshift(np.fft.fftfreq(NS)) * NS).astype(int)
INB = np.nonzero(np.abs(KF) <= 84)[0]


def features(z, fs):
    """z (n, NS) complex -> dict of per-packet scalars and per-packet profiles"""
    e = (np.abs(z) ** 2).sum(1)
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    f20 = np.angle(c20) / (2 * np.pi * 20) * fs
    f80 = np.angle(c80) / (2 * np.pi * 80) * fs
    amb = fs / 80
    cfo = f80 + np.round((f20 - f80) / amb) * amb
    n = np.arange(z.shape[1])
    zd = z * np.exp(-2j * np.pi * cfo[:, None] * n[None] / fs)
    improper = np.abs((zd ** 2).mean(1)) / np.maximum((np.abs(zd) ** 2).mean(1), 1e-12)
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)[:, INB]
    mag = 20 * np.log10(np.abs(Z) + 1e-9)
    mag = mag - mag.mean(1, keepdims=True)
    xb = (np.arange(len(INB)) - (len(INB) - 1) / 2) / 100
    tilt = (mag * xb).sum(1) / (xb ** 2).sum()
    ripple = (mag - tilt[:, None] * xb[None]).std(1)
    d = np.angle(Z[:, 1:] * np.conj(Z[:, :-1]))
    m = np.angle(np.exp(1j * d).mean(1))
    rel = np.exp(1j * (d - m[:, None]))
    return dict(cfo=cfo, improper=improper, tilt=tilt, ripple=ripple, mag=mag, rel=rel, energy=e)


if __name__ == "__main__":
    IBLD, m_ld = load_file("ib_load_data", os.path.join(a.code, "utils", "load_data.py"))
    fdat, m_fd = load_file("fresh_data2", os.path.join(HERE, "fresh_data2.py"))
    rse, m_rs = load_file("resync_eval", os.path.join(HERE, "resync_eval.py"))
    fdat._ld = lambda: IBLD
    TX, RX = 10, 32
    P = {k: [] for k in ("y", "unit", "cfo_hz", "improper", "tilt_db", "ripple_db", "snr0", "cls", "power")}
    CELL_KEY, CELL_MAG, CELL_REL, CELL_N = [], [], [], []
    for r in range(RX):
        for dd in (1, 2, 3, 4):
            x, y = IBLD.load_single_dataset("ManyRx", r, dd, TX, "non_equalized")
            x = np.asarray(x, np.float32)
            y = np.asarray(y, np.int64)
            z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
            F = features(z, a.fs)
            P["y"].append(y.astype(np.int8)); P["unit"].append(np.full(len(y), r * 10 + dd, np.int16))
            P["cfo_hz"].append(F["cfo"].astype(np.float32)); P["improper"].append(F["improper"].astype(np.float32))
            P["tilt_db"].append(F["tilt"].astype(np.float32)); P["ripple_db"].append(F["ripple"].astype(np.float32))
            P["snr0"].append(fdat.snr0(x).astype(np.float32))
            P["cls"].append(rse.estimate(z.astype(np.complex128))["cls"].astype(np.int8))
            P["power"].append((np.abs(z) ** 2).mean(1).astype(np.float32))
            for t in range(TX):
                mk = y == t
                if mk.sum() == 0:
                    continue
                CELL_KEY.append((r, dd, t)); CELL_N.append(int(mk.sum()))
                CELL_MAG.append(F["mag"][mk].mean(0).astype(np.float32)); CELL_REL.append(F["rel"][mk].mean(0).astype(np.complex64))
        print(f"[e36 {time.time() - t0:5.0f}s] rx {r} done", flush=True)
    P = {k: np.concatenate(v) for k, v in P.items()}
    info = dict(args=vars(a), modules=dict(ib_load_data=m_ld, fresh_data2=m_fd, resync_eval=m_rs), n=int(len(P["y"])),
                inband_bins=int(len(INB)))
    np.savez_compressed(a.out, info=np.array(json.dumps(info)), cell_key=np.array(CELL_KEY, np.int16), cell_n=np.array(CELL_N),
                        cell_mag=np.stack(CELL_MAG), cell_rel=np.stack(CELL_REL), **P)
    print(f"[e36] -> {a.out} ({len(P['y'])} packets, {len(CELL_KEY)} cells)")
    print("[e36] DONE")
