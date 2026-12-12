"""wifirffi_pack.py (2026-12-08; user "开始转换"). Packs one WiFi_RFFI scenario (Yang et al., IEEE TVT 2026; IEEE DataPort
10.21227/ewes-2b39) into one npz of 256-sample windows in the same layout as IB-RFF's WiSig pickles (window, 256, 2 = I/Q,
float, raw scale; the training loader applies its own per-window power normalisation).

Source: <scenario>/rx<r>/dev<d>/my_signal_arr_0727.mat, variable my_signal_arr_0727, 400 x n complex128 = L-STF (200) +
L-LTF (200) at 25 Msps (measured 12-08: L-STF period 20, L-LTF period 80; README says 20 Msps), aligned to the L-STF start.
Window = samples 0..255 (10 L-STF periods + 56 samples of the L-LTF), the same span as a WiSig window.

Packets: per (rx, dev) cell, --per evenly spaced packets over the whole capture (np.linspace(0, n-1, per).round(),
unique); a cell with n <= per keeps all n. Their index inside the cell is stored (idx), so any later protocol can tell
which packets were used.

Output arrays: x float32 (N, 256, 2); rx int8 (1..5); dev int8 (1..14); idx int32; n_cell int32 (5, 14) = packets in
the source file; plus meta (json string). Nothing is overwritten (asserted).
Self-check: for 3 random windows per cell, x equals the source samples cast to float32 (exact), and the source file
of every cell has shape (400, n).
usage: python3 -E wifirffi_pack.py --src <scenario dir> --out <npz> [--per 2000] [--select even|first]
"""
import argparse
import hashlib
import json
import os

import numpy as np
import scipy.io as sio

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per", type=int, default=2000)
ap.add_argument("--win", type=int, default=256)
ap.add_argument("--select", default="even", choices=["even", "first"], help="even = spread over the capture; first = packets 0..per-1 (12-08 protocol file: the authors' feature files hold 500 packets per cell)")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
VAR = "my_signal_arr_0727"
RXS, DEVS = range(1, 6), range(1, 15)
xs, rxl, devl, idxl = [], [], [], []
n_cell = np.zeros((5, 14), np.int32)
rng = np.random.RandomState(0)
for r in RXS:
    for d in DEVS:
        f = os.path.join(a.src, f"rx{r}", f"dev{d}", f"{VAR}.mat")
        m = sio.loadmat(f, variable_names=[VAR])[VAR]
        assert m.ndim == 2 and m.shape[0] == 400 and np.iscomplexobj(m), (f, m.shape, m.dtype)
        n = m.shape[1]
        n_cell[r - 1, d - 1] = n
        sel = np.arange(n) if n <= a.per else (np.arange(a.per) if a.select == "first" else np.unique(np.linspace(0, n - 1, a.per).round().astype(np.int64)))
        w = m[:a.win, sel].T                                    # (k, 256) complex
        x = np.stack([w.real, w.imag], -1).astype(np.float32)  # (k, 256, 2)
        for j in rng.choice(len(sel), 3, replace=False):       # self-check against the source
            src = m[:a.win, sel[j]]
            assert np.array_equal(x[j, :, 0], src.real.astype(np.float32)) and np.array_equal(x[j, :, 1], src.imag.astype(np.float32))
        assert np.isfinite(x).all(), f
        xs.append(x); rxl.append(np.full(len(sel), r, np.int8)); devl.append(np.full(len(sel), d, np.int8))
        idxl.append(sel.astype(np.int32))
        print(f"rx{r} dev{d}: {n} packets in file, kept {len(sel)}", flush=True)
X = np.concatenate(xs)
meta = dict(source="WiFi_RFFI (IEEE DataPort 10.21227/ewes-2b39)", scenario=os.path.basename(os.path.normpath(a.src)),
            variable=VAR, fs_hz=25e6, window=[0, a.win], per_cell=a.per, layout="x[i] = (256, 2) I/Q, raw scale",
            selection=("evenly spaced over the capture, np.linspace(0, n-1, per).round()" if a.select == "even" else "first per packets of the file"), made="2026-12-08 wifirffi_pack.py")
np.savez(a.out, x=X, rx=np.concatenate(rxl), dev=np.concatenate(devl), idx=np.concatenate(idxl), n_cell=n_cell,
         meta=np.array(json.dumps(meta)))
h = hashlib.md5(open(a.out, "rb").read()).hexdigest()
print(f"wrote {a.out}: x {X.shape} {X.dtype}, {os.path.getsize(a.out) / 1e6:.1f} MB, md5 {h}")
print("PACK_DONE")
