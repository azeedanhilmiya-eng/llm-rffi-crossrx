"""wisig_cfr_run3.py (2026-12-08, experiment 96; user "试收缩去频偏"). Runs small_run25.py (md5 90f80274, unchanged) with
the WiSig loader hooked as wisig_cfr_run2.py, but every window is derotated by the SHRUNK CFO of cfo_shrink.py:
    w_used = mu_p + lam (w - mu_p),  lam = sig_p^2 / (sig_p^2 + sig(s)^2)
The calibration (sig(s), mu_p, sig_p) is computed once, before small_run25 starts, from the TRAINING units only (training
receivers of --round x days 1-2, loaded with the authors' original loader; labels = transmitter index, units = (rx, day)).
Both loader entry points are hooked (utils.load_data and main), so training, validation and evaluation all see the same
transformation. No random numbers are drawn.
Self-check per loaded unit: for windows with s >= 3 dB, the CFO re-estimated after derotation must equal w - w_used within
0.2 kHz for >= 99 % of them (the derotation does what it should). Sidecar <workdir>/shrink_hook_<round>_<seed>_<arm>.json
records the calibration and, per unit, the lambda distribution.
usage: python wisig_cfr_run3.py <small_run25 arguments, including --code, --workdir, --dataset, --round>
"""
import atexit
import json
import os
import runpy
import sys

import numpy as np

argv = list(sys.argv[1:])
HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.join(HERE, "small_run25.py")
code = argv[argv.index("--code") + 1]
workdir = argv[argv.index("--workdir") + 1]
dataset = argv[argv.index("--dataset") + 1] if "--dataset" in argv else "ManyRx"
rnd = int(argv[argv.index("--round") + 1]) if "--round" in argv else 0
tag = "_".join(argv[argv.index(k) + 1] for k in ("--round", "--seed", "--arm") if k in argv)
STATS = []

sys.path.insert(0, HERE)
sys.path.insert(0, code)
import cfo_shrink as CS  # noqa: E402
_saved = sys.argv
sys.argv = ["main.py"]
import utils.load_data as LD  # noqa: E402
import main as MAIN  # noqa: E402
sys.argv = _saved
TX, RX = (10, 32) if dataset == "ManyRx" else (6, 12)
rx_train, _ = MAIN.split_receivers(RX, 4, rnd)
_orig = LD.load_single_dataset
W, S, Y, U = [], [], [], []
for r in rx_train:
    for d in (1, 2):
        x, y = _orig(dataset, r, d, TX, "non_equalized")[:2]
        w, s = CS.feats(x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64))
        W.append(w), S.append(s), Y.append(np.asarray(y)), U.append(np.full(len(w), r * 10 + d))
CAL = CS.calibrate(np.concatenate(W), np.concatenate(S), np.concatenate(Y), np.concatenate(U))
del W, S, Y, U
print(f"[wisig_cfr_run3] calibration from {len(rx_train)} training receivers x days 1-2: mu_p {CAL['mu_p']:.2f} kHz, "
      f"sig_p {CAL['sig_p']:.2f} kHz, sig(s) {np.round(CAL['sig_b'], 2).tolist()} at s {np.round(CAL['s_b'], 1).tolist()}", flush=True)


def transform(x):
    assert x.ndim == 3 and x.shape[1] == 2, f"unexpected window shape {x.shape}"
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    w, s = CS.feats(z)
    lam, wu = CS.lam_and_w(w, s, CAL)
    z2 = CS.derotate(z, wu)
    w2, _ = CS.feats(z2)
    ok = s >= 3
    err = np.abs(w2 - (w - wu))[ok]
    st = dict(n=int(len(x)), lam_median=float(np.median(lam)), share_lam_lt_0p5=float(np.mean(lam < 0.5)),
              share_s_lt_0=float(np.mean(s < 0)), check_share=float(np.mean(err <= 0.2)) if ok.any() else 1.0)
    STATS.append(st)
    assert st["check_share"] >= 0.99, f"derotation self-check failed: {st}: stop"
    return np.stack([z2.real, z2.imag], 1).astype(x.dtype)


def hooked(*args, **kw):
    out = _orig(*args, **kw)
    return (transform(out[0]),) + tuple(out[1:])


LD.load_single_dataset = hooked
assert hasattr(MAIN, "load_single_dataset"), "main.py does not import load_single_dataset by name: stop"
MAIN.load_single_dataset = hooked


def _dump():
    os.makedirs(workdir, exist_ok=True)
    p = os.path.join(workdir, f"shrink_hook_{tag}.json")
    if not os.path.exists(p):
        json.dump(dict(calibration={k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in CAL.items()},
                       units=len(STATS), stats=STATS), open(p, "w"), indent=1)


atexit.register(_dump)
print(f"[wisig_cfr_run3] shrinkage CFO removal; running {SR}", flush=True)
sys.argv = [SR] + argv
runpy.run_path(SR, run_name="__main__")
