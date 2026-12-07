"""Experiment 37 A (pre-registered in 千问实验记录.md, 2026-11-26): per-packet physical quantities for every ManyRx
unit (32 receivers x 4 days; the authors' loader, non-equalized), in loader order inside each unit (pos = index within
the unit), plus per-packet spectral profiles for transmitters 1, 2 and 4. CPU only.
Per packet: cfo_hz, improper, tilt_db, ripple_db (as e36_phys.py), dc_leak = |Z(0)|^2 / mean over the in-band bins of
|Z(k)|^2 (carrier / LO leakage at the DC bin), snr0, cls, D.
Profiles (tx 1, 2, 4 only): in-band dB magnitude (per-packet mean removed) and the relative-phase profile
exp(j (d(k) - circular mean)), d(k) = arg(Z(k+1) Z*(k)); stored as float16 (magnitude, real, imaginary).
usage (in R, PYTHONPATH=$R/baselines/_shims): python e37_phys.py --code IB-RFF --out OUT.npz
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
NS = 256
KF = np.rint(np.fft.fftshift(np.fft.fftfreq(NS)) * NS).astype(int)
INB = np.nonzero(np.abs(KF) <= 84)[0]
DC = int(np.nonzero(KF == 0)[0][0])
PROF_TX = (1, 2, 4)


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, [path, hashlib.md5(open(path, "rb").read()).hexdigest()]


def features(z, fs):
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    f20 = np.angle(c20) / (2 * np.pi * 20) * fs
    f80 = np.angle(c80) / (2 * np.pi * 80) * fs
    amb = fs / 80
    cfo = f80 + np.round((f20 - f80) / amb) * amb
    n = np.arange(z.shape[1])
    zd = z * np.exp(-2j * np.pi * cfo[:, None] * n[None] / fs)
    improper = np.abs((zd ** 2).mean(1)) / np.maximum((np.abs(zd) ** 2).mean(1), 1e-12)
    Zf = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
    dc_leak = np.abs(Zf[:, DC]) ** 2 / np.maximum((np.abs(Zf[:, INB]) ** 2).mean(1), 1e-12)
    Z = Zf[:, INB]
    mag = 20 * np.log10(np.abs(Z) + 1e-9)
    mag = mag - mag.mean(1, keepdims=True)
    xb = (np.arange(len(INB)) - (len(INB) - 1) / 2) / 100
    tilt = (mag * xb).sum(1) / (xb ** 2).sum()
    ripple = (mag - tilt[:, None] * xb[None]).std(1)
    d = np.angle(Z[:, 1:] * np.conj(Z[:, :-1]))
    m = np.angle(np.exp(1j * d).mean(1))
    rel = np.exp(1j * (d - m[:, None]))
    return dict(cfo=cfo, improper=improper, dc_leak=dc_leak, tilt=tilt, ripple=ripple, mag=mag, rel=rel)


if __name__ == "__main__":
    IBLD, m_ld = load_file("ib_load_data", os.path.join(a.code, "utils", "load_data.py"))
    fdat, m_fd = load_file("fresh_data2", os.path.join(HERE, "fresh_data2.py"))
    rse, m_rs = load_file("resync_eval", os.path.join(HERE, "resync_eval.py"))
    fdat._ld = lambda: IBLD
    TX, RX = 10, 32
    P = {k: [] for k in ("y", "unit", "pos", "cfo_hz", "improper", "dc_leak", "tilt_db", "ripple_db", "snr0", "cls", "D")}
    PR = {k: [] for k in ("p_unit", "p_pos", "p_y", "p_mag", "p_rel_re", "p_rel_im")}
    for r in range(RX):
        for dd in (1, 2, 3, 4):
            x, y = IBLD.load_single_dataset("ManyRx", r, dd, TX, "non_equalized")
            x = np.asarray(x, np.float32)
            y = np.asarray(y, np.int64)
            z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
            F = features(z, a.fs)
            est = rse.estimate(z.astype(np.complex128))
            n = len(y)
            P["y"].append(y.astype(np.int8)); P["unit"].append(np.full(n, r * 10 + dd, np.int16)); P["pos"].append(np.arange(n, dtype=np.int16))
            P["cfo_hz"].append(F["cfo"].astype(np.float32)); P["improper"].append(F["improper"].astype(np.float32))
            P["dc_leak"].append(F["dc_leak"].astype(np.float32)); P["tilt_db"].append(F["tilt"].astype(np.float32))
            P["ripple_db"].append(F["ripple"].astype(np.float32)); P["snr0"].append(fdat.snr0(x).astype(np.float32))
            P["cls"].append(est["cls"].astype(np.int8)); P["D"].append(np.asarray(est["D"], np.int16))
            mk = np.isin(y, PROF_TX)
            PR["p_unit"].append(np.full(int(mk.sum()), r * 10 + dd, np.int16)); PR["p_pos"].append(np.nonzero(mk)[0].astype(np.int16))
            PR["p_y"].append(y[mk].astype(np.int8)); PR["p_mag"].append(F["mag"][mk].astype(np.float16))
            PR["p_rel_re"].append(F["rel"][mk].real.astype(np.float16)); PR["p_rel_im"].append(F["rel"][mk].imag.astype(np.float16))
        print(f"[e37 {time.time() - t0:5.0f}s] rx {r} done", flush=True)
    P = {k: np.concatenate(v) for k, v in P.items()}
    PR = {k: np.concatenate(v) for k, v in PR.items()}
    info = dict(args=vars(a), modules=dict(ib_load_data=m_ld, fresh_data2=m_fd, resync_eval=m_rs), n=int(len(P["y"])),
                n_profiles=int(len(PR["p_y"])), inband_bins=int(len(INB)), dc_index=DC)
    np.savez_compressed(a.out, info=np.array(json.dumps(info)), **P, **PR)
    print(f"[e37] -> {a.out} ({len(P['y'])} packets, {len(PR['p_y'])} profiles)")
    print("[e37] DONE")
