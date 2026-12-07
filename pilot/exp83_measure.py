"""exp83_measure.py (2026-12-07 16:4x; experiment 83, pre-registered in 千问实验记录.md at 16:30; user "先量 B210 畸变").
numpy only, no model. Per-window measurements on the IB-RFF non_equalized ManyRx files (the training data), every receiver,
the given days, read exactly as IB-RFF's load_single_dataset: first 100 packets of every transmitter, (N, 256, 2) -> (N, 2, 256),
power normalised to 1 per window. Pickles are read with a restricted unpickler (numpy arrays and plain containers only).

Per window: y, rx, day, index in the file; cls, D (resync_eval.estimate with T_REF) and snr0 (fresh_data2.snr0), as fsrB;
on samples 20..179 (8 whole L-STF periods), 160-point DFT, signed bins k = fftfreq(160) * 160 (tones at +-8, +-16 .. +-48):
  c (6, complex64)   u(+8m) u(-8m), m = 1..6 (u = unit phasors): timing cancels; 2 x carrier phase + a per-link constant
  t (6, complex64)   u(+8m) conj u(-8m): carrier phase cancels; 2 x timing phase + a per-link constant
  p_grid             mean energy of the 12 tones
  p_in               mean energy of in-band non-grid bins (|k| <= 48, k not a multiple of 8, |k| > 1)
  p_out              mean energy of out-of-band non-grid bins (57 <= |k| <= 71, k not a multiple of 8; 8.9-11.1 MHz)
  p_reg56, p_reg64   mean energy of the grid bins +-56 and +-64 (8.75 and 10 MHz)
  p_dc               energy of bin 0
  tone_share         tone energy / total energy (160 points)
  crest              max(|I|, |Q|) / rms(I, Q) over the whole 256-sample window
usage: python exp83_measure.py --data <.../dataset/ManyRx/non_equalized> --days 1 2 --out <dir>
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fresh_data2 as fdat  # noqa: E402
import resync_eval as rse  # noqa: E402

RX_NAMES = ['1-1', '1-19', '1-20', '2-1', '2-19', '3-19', '7-7', '7-14', '8-7', '8-8', '8-14', '13-7', '13-14', '14-7',
            '18-2', '18-19', '19-1', '19-2', '19-19', '19-20', '20-1', '20-19', '20-20', '23-1', '23-3', '23-5', '23-6',
            '23-7', '24-5', '24-6', '24-13', '24-16']   # IB-RFF's rx_indexes_of_manyrx
TX = 10
KS = (np.fft.fftfreq(160) * 160).round().astype(int)
M6 = np.arange(1, 7)
KP, KN = (8 * M6) % 160, (-8 * M6) % 160
TONES = np.r_[KP, KN]
IN_NG = np.nonzero((np.abs(KS) <= 48) & (KS % 8 != 0) & (np.abs(KS) > 1))[0]
OUT_NG = np.nonzero((np.abs(KS) >= 57) & (np.abs(KS) <= 71) & (KS % 8 != 0))[0]
REG56, REG64 = np.nonzero(np.abs(KS) == 56)[0], np.nonzero(np.abs(KS) == 64)[0]


class SafeUnpickler(pickle.Unpickler):
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
          ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
          ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("collections", "OrderedDict")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked class {module}.{name}")


def load(path):
    """IB-RFF load_single_dataset for one file: (x (N, 2, 256) float64 normalised, y, index within the transmitter)"""
    with open(path, "rb") as f:
        data = SafeUnpickler(f).load()
    assert data.get("equalized", 0) == 0, "not the non_equalized version"
    xs, ys, ix = [], [], []
    for t in range(TX):
        a = np.transpose(np.asarray(data["data"][t]), (0, 2, 1))[:100]
        xs.append(a)
        ys += [t] * len(a)
        ix += list(range(len(a)))
    x = np.concatenate(xs, 0).astype(np.float64)
    p = (x[:, 0] ** 2 + x[:, 1] ** 2).sum(1) / x.shape[2]
    return x / np.sqrt(p)[:, None, None], np.array(ys), np.array(ix)


def metrics(x):
    z = x[:, 0] + 1j * x[:, 1]
    Y = np.fft.fft(z[:, 20:180], axis=1)
    P = np.abs(Y) ** 2
    u = Y / np.maximum(np.abs(Y), 1e-300)
    iq = np.concatenate([x[:, 0], x[:, 1]], 1)
    return dict(c=(u[:, KP] * u[:, KN]).astype(np.complex64), t=(u[:, KP] * np.conj(u[:, KN])).astype(np.complex64),
                p_grid=P[:, TONES].mean(1), p_in=P[:, IN_NG].mean(1), p_out=P[:, OUT_NG].mean(1),
                p_reg56=P[:, REG56].mean(1), p_reg64=P[:, REG64].mean(1), p_dc=P[:, 0],
                tone_share=P[:, TONES].sum(1) / P.sum(1), crest=np.abs(iq).max(1) / np.sqrt((iq ** 2).mean(1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--days", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rx", type=int, nargs="*", default=None, help="receiver indices (default: all 32)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    for d in a.days:
        op = os.path.join(a.out, f"exp83_day{d}.npz")
        assert not os.path.exists(op), f"{op} exists: not overwritten"
        R = {}
        for r in (a.rx if a.rx is not None else range(len(RX_NAMES))):
            p = os.path.join(a.data, f"date{d}", f"rx_{RX_NAMES[r]}_data.pkl")
            if not os.path.exists(p):
                print(f"missing {p}", flush=True)
                continue
            x, y, ix = load(p)
            info = rse.estimate(rse.to_complex(x).astype(np.complex128), rse.T_REF)
            m = metrics(x)
            m.update(y=y.astype(np.int8), rx=np.full(len(y), r, np.int16), day=np.full(len(y), d, np.int8),
                     idx=ix.astype(np.int16), cls=info["cls"].astype(np.int8), D=info["D"].astype(np.int16),
                     snr0=fdat.snr0(x.astype(np.float32)).astype(np.float32))
            for k, v in m.items():
                R.setdefault(k, []).append(v)
            print(f"day {d} rx {r} {RX_NAMES[r]}: {len(y)} windows, {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(op, **{k: np.concatenate(v) for k, v in R.items()})
        print(f"saved {op}", flush=True)
    print("EXP83_MEASURE_DONE", flush=True)
