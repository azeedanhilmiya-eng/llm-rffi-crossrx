"""Experiment 65 preprocessing (12-04; user "去lora上测一下"): lora_npy arrays (lora_pack.py, 8192 complex samples per
packet) -> the front end of tl_lora.py (experiment 56) computed in float64 and stored as float16:
RMS normalisation per packet; 8192-point FFT; fftshift; the central 2048 bins (index 3072..5119, signed bins -1024..1023,
+-125 kHz); / sqrt(8192); stacked re / im -> (n, 2, 2048). Labels copied (int8).
Only the files of Shen's heterogeneous protocol (5 train files, 20 test files). Never overwrites.
usage: python3 lora_spec_pack.py SRC OUT
"""
import json
import math
import os
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
N, K0, K = 8192, 3072, 2048
TRAIN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]
os.makedirs(out, exist_ok=True)
rep = {}
for stem in [f"{r}_train" for r in TRAIN] + [f"{r}_test" for r in TEST]:
    dst = os.path.join(out, stem + ".npy")
    assert not os.path.exists(dst), f"{dst} exists: not overwritten"
    x = np.load(os.path.join(src, stem + ".npy"), mmap_mode="r")
    y = np.load(os.path.join(src, stem + "_y.npy")).astype(np.int8)
    S = np.empty((len(x), 2, K), np.float16)
    err, pw = 0.0, []
    for i in range(0, len(x), 500):
        z = np.asarray(x[i:i + 500]).astype(np.complex128)
        z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
        F = np.fft.fft(z, axis=1)
        X = np.fft.fftshift(F, axes=1)[:, K0:K0 + K] / math.sqrt(N)
        S[i:i + 500, 0], S[i:i + 500, 1] = X.real, X.imag
        err = max(err, float(np.abs(S[i:i + 500].astype(np.float64) - np.stack([X.real, X.imag], 1)).max() / np.abs(X).max()))
        pw.append((np.abs(X) ** 2).sum(1) / ((np.abs(F) ** 2).sum(1) / N))
    np.save(dst, S)
    np.save(os.path.join(out, stem + "_y.npy"), y)
    rep[stem] = dict(n=int(len(x)), per_device=np.bincount(y, minlength=10).tolist(), f16_rel_err=err,
                     kept_power_min=float(np.concatenate(pw).min()), kept_power_mean=float(np.concatenate(pw).mean()))
    print(stem, rep[stem], flush=True)
json.dump(rep, open(os.path.join(out, "pack_report.json"), "w"), indent=1)
print("PACK_DONE")
