"""diag103_conditions.py (2026-12-08, diagnostic 103, written down in 千问实验记录.md before computing; user "先做诊断").
numpy only, no model. Per-window measurement conditions of every WiSig ManyRx window (32 receivers x days 1-4), in the order
small_run25 evaluates them (the authors' load_single_dataset, non_equalized):
  state       0 aligned, 1 late, 2 truncated, 3 weak (snr0 < 10 dB), 4 no L-STF (= small_run25's window_states:
              resync_eval.estimate + fresh_data2.snr0); cls and D of resync_eval
  snr0        L-STF periodicity SNR (dB), fresh_data2.snr0
  s, w        lag-20 periodicity SNR (dB) and v2 CFO (kHz), cfo_shrink.feats
  f80r, nc    experiment 83's resolved CFO (Hz) and CFO-free nearest-centroid label (exp83_foreign.analyse, per receiver-day)
  foreign     |f80r| >= 100 kHz and nc != label (experiment 83's "CFO abnormal, shape inconsistent")
Output: npz with per-window arrays unit (r * 10 + d), label, state, cls, D, snr0, s, w, f80r, nc, foreign; refuses to overwrite.
usage (server): python diag103_conditions.py --code <IB-RFF dir> --out runs/diag103/conditions.npz
      (local test): python3 -E diag103_conditions.py --cache <manyrx_cache.npz> --out <file> [--rx 0 8 23]
      (local, full): python3 -E diag103_conditions.py --zip <ManyRx.pkl.zip> --out <file>   (validated against experiment 83's server f80r)
"""
import argparse
import os
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--code", default="")
ap.add_argument("--cache", default="")
ap.add_argument("--zip", default="", help="local: WiSig ManyRx.pkl.zip, read as resync_eval.local / load_single_dataset")
ap.add_argument("--out", required=True)
ap.add_argument("--rx", type=int, nargs="*", default=None)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402
import exp83_foreign as F83  # noqa: E402
import fresh_data2 as FD  # noqa: E402
import resync_eval as RSE  # noqa: E402

TX, RX = 10, 32
if a.code:
    sys.path.insert(0, a.code)
    _saved = sys.argv
    sys.argv = ["main.py"]
    import main  # noqa: E402,F401  (as exp100_wisig.py: the authors' module, definitions only)
    sys.argv = _saved
    from utils.load_data import load_single_dataset  # noqa: E402

    def load(r, d):
        x, y = load_single_dataset("ManyRx", r, d, TX, "non_equalized")[:2]
        return np.asarray(x), np.asarray(y).astype(int)
elif a.zip:   # local replica of load_single_dataset (resync_eval.local's reading: tx-major, first 100 per tx, authors' preprocessing)
    import pickle
    import zipfile
    DS = pickle.load(zipfile.ZipFile(a.zip).open("ManyRx.pkl"))
    ZRX = list(DS["rx_list"])   # alphabetical in the zip; the authors' index r is RSE.RX_NAMES[r]
    assert sorted(ZRX) == sorted(RSE.RX_NAMES), "receiver names differ: stop"
    EI = list(DS["equalized_list"]).index(0)

    def load(r, d):
        ri = ZRX.index(RSE.RX_NAMES[r])
        xs = [np.transpose(DS["data"][t][ri][d - 1][EI], (0, 2, 1))[:100] for t in range(TX)]
        x = RSE.preprocessing(np.concatenate(xs, 0).astype(np.float64)).astype(np.float32)
        return x, np.concatenate([np.full(len(v), t) for t, v in enumerate(xs)]).astype(int)
else:
    Z = np.load(a.cache)

    def load(r, d):
        z = Z[f"x_{RSE.RX_NAMES[r]}_d{d - 1}"]
        return np.stack([z.real, z.imag], 1).astype(np.float32), Z[f"y_{RSE.RX_NAMES[r]}_d{d - 1}"].astype(int)

t0 = time.time()
R = {}
for r in (a.rx if a.rx is not None else range(RX)):
    for d in (1, 2, 3, 4):
        x, y = load(r, d)
        assert x.ndim == 3 and x.shape[1] == 2, f"unexpected window shape {x.shape}"
        z = RSE.to_complex(x).astype(np.complex128)
        info = RSE.estimate(z, RSE.T_REF)
        s0 = FD.snr0(x)
        cls, D = info["cls"].astype(int), info["D"].astype(int)
        state = np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2))))
        w, s = CS.feats(z)
        m = F83.analyse(x.astype(np.float64), y)
        foreign = (np.abs(m["f80r"]) >= 100e3) & (m["nc"] != y)
        for k, v in dict(unit=np.full(len(y), r * 10 + d, np.int16), label=y.astype(np.int8), state=state.astype(np.int8),
                         cls=cls.astype(np.int8), D=D.astype(np.int16), snr0=s0.astype(np.float32), s=s.astype(np.float32),
                         w=w.astype(np.float32), f80r=m["f80r"].astype(np.float32), nc=m["nc"].astype(np.int8),
                         foreign=foreign).items():
            R.setdefault(k, []).append(v)
    print(f"rx {r} ({RSE.RX_MODEL[r]}) done, {time.time() - t0:.0f} s", flush=True)
R = {k: np.concatenate(v) for k, v in R.items()}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez_compressed(a.out, **R)
model = np.array(RSE.RX_MODEL)[R["unit"] // 10]
d12 = np.isin(R["unit"] % 10, (1, 2))
for mname in ("N210", "B210", "X310"):
    k = model == mname
    print(f"{mname}: windows {k.sum()}; foreign share days 1-2 {100 * R['foreign'][k & d12].mean():.2f} %, days 3-4 "
          f"{100 * R['foreign'][k & ~d12].mean():.2f} %; state shares (aligned, late, truncated, weak, no L-STF) "
          f"{np.round(100 * np.bincount(R['state'][k], minlength=5) / k.sum(), 1).tolist()}", flush=True)
print("DIAG103_DONE", flush=True)
