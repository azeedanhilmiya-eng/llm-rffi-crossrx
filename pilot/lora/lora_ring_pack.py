"""Experiment 80 preprocessing (2026-12-05; user "Register steps 1 and 2"): the outer ring of the LoRa spectrum, so that the
server (which holds only lora_spec_pack.py's central 2048 bins, +-125 kHz) can rebuild the 1 MHz packets that Shen's CIS
reads (rows 38..89 = +-203 kHz). Same definition as lora_spec_pack.py: RMS normalisation per packet; 8192-point FFT; fftshift;
/ sqrt(8192); here the bins at fftshift index 2048..3071 (signed k -2048..-1025) and 5120..6143 (k 1024..2047), concatenated
(low ring, then high ring) and stacked re / im -> (n, 2, 2048) float16. With lora_spec this covers k = -2048..2047 (+-250 kHz).
Checked before (scratchpad/cis_band_check.py): the CIS of the +-250 kHz rebuild differs from the CIS of the raw packet by
0.004-0.009 on average (CIS std about 0.65). Only the files of Shen's heterogeneous protocol (5 train, 20 test). Never overwrites.
usage: python3 lora_ring_pack.py SRC OUT
"""
import json
import math
import os
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
N = 8192
LO, HI = (2048, 3072), (5120, 6144)
TRAIN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]
os.makedirs(out, exist_ok=True)
rep = {}
for stem in [f"{r}_train" for r in TRAIN] + [f"{r}_test" for r in TEST]:
    dst = os.path.join(out, stem + "_ring.npy")
    assert not os.path.exists(dst), f"{dst} exists: not overwritten"
    x = np.load(os.path.join(src, stem + ".npy"), mmap_mode="r")
    S = np.empty((len(x), 2, 2048), np.float16)
    err, pw = 0.0, []
    for i in range(0, len(x), 500):
        z = np.asarray(x[i:i + 500]).astype(np.complex128)
        z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
        F = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / math.sqrt(N)
        X = np.concatenate([F[:, LO[0]:LO[1]], F[:, HI[0]:HI[1]]], 1)
        S[i:i + 500, 0], S[i:i + 500, 1] = X.real, X.imag
        err = max(err, float(np.abs(S[i:i + 500].astype(np.float64) - np.stack([X.real, X.imag], 1)).max() / max(np.abs(X).max(), 1e-30)))
        pw.append((np.abs(X) ** 2).sum(1))
    np.save(dst, S)
    rep[stem] = dict(n=int(len(x)), f16_rel_err=err, ring_power_mean=float(np.concatenate(pw).mean()))
    print(stem, rep[stem], flush=True)
json.dump(rep, open(os.path.join(out, "ring_pack_report.json"), "w"), indent=1)
print("RING_PACK_DONE")
