"""wisig_cfr_run2.py (2026-12-08, experiment 89 amendment: wisig_cfr_run.py 1feb40e8 with the CFO estimator v2; user "先在 WiSig 上验证"). Runs small_run25.py (md5 90f80274, unchanged)
with the WiSig loader hooked: with --cfo_remove every window returned by IB-RFF's utils.load_data.load_single_dataset is
derotated by its OWN CFO estimate (small_run25 frontend's lag-20 / lag-80 weighted phase, the same estimator as
wifirffi_run2.py --cfo_remove, experiment 88). Both entry points are hooked: the name in utils.load_data (small_run25
imports it from there) and the name in the authors' main.py (main.prepare_dataset calls it), so training, validation
and every evaluation set see derotated windows. Without --cfo_remove the hook is not installed (guard run: must
reproduce the existing small_run25 json exactly). No random numbers are drawn by the hook.
Self-check per loaded unit: >= 99 % of the windows must have a residual CFO <= 0.5 kHz after derotation (else stop).
A sidecar <workdir>/cfr_hook_<round>_<seed>_<arm>.json records the per-unit CFO before / after (written at exit).
usage: python wisig_cfr_run.py [--cfo_remove] <small_run25 arguments, including --code and --workdir>
"""
import atexit
import json
import os
import runpy
import sys

import numpy as np

argv = list(sys.argv[1:])
CFR = "--cfo_remove" in argv
argv = [x for x in argv if x != "--cfo_remove"]
HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.join(HERE, "small_run25.py")
code = argv[argv.index("--code") + 1]
workdir = argv[argv.index("--workdir") + 1]
tag = "_".join(argv[argv.index(k) + 1] for k in ("--round", "--seed", "--arm") if k in argv)
FS = 25e6
STATS = []


def cfo_om(z):
    """v2: coarse CFO from the lag-20 L-STF correlation (unambiguous to +-625 kHz), fine from the lag-80 correlation
    with its 2 pi ambiguity resolved by the coarse value (the weighted v1 wrapped for |CFO| > 156 kHz on WiSig)"""
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    k = np.round((80 * np.angle(c20) / 20 - np.angle(c80)) / (2 * np.pi))
    return (np.angle(c80) + 2 * np.pi * k) / 80


def derotate(x):
    assert x.ndim == 3 and x.shape[1] == 2, f"unexpected window shape {x.shape}"
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
    om = cfo_om(z)
    z2 = z * np.exp(-1j * om[:, None] * np.arange(z.shape[1])[None])
    y = np.stack([z2.real, z2.imag], 1).astype(x.dtype)
    res = np.abs(cfo_om(y[:, 0].astype(np.float64) + 1j * y[:, 1].astype(np.float64))) * FS / (2 * np.pi) / 1e3
    st = dict(n=int(len(x)), before_med_khz=float(np.median(np.abs(om)) * FS / (2 * np.pi) / 1e3),
              after_p99_khz=float(np.percentile(res, 99)) if len(res) else 0.0,
              share_le_0p5khz=float(np.mean(res <= 0.5)) if len(res) else 1.0)
    STATS.append(st)
    assert st["share_le_0p5khz"] >= 0.99, f"CFO removal left a residual CFO in > 1 % of the windows: {st}: stop"
    return y


sys.path.insert(0, HERE)
sys.path.insert(0, code)
_saved = sys.argv
sys.argv = ["main.py"]
import utils.load_data as LD  # noqa: E402  (the authors' loader)
import main as MAIN  # noqa: E402  (the authors' main.py; only definitions run at import)
sys.argv = _saved
if CFR:
    _orig = LD.load_single_dataset

    def hooked(*args, **kw):
        out = _orig(*args, **kw)
        return (derotate(out[0]),) + tuple(out[1:])

    LD.load_single_dataset = hooked
    assert hasattr(MAIN, "load_single_dataset"), "main.py does not import load_single_dataset by name: stop"
    MAIN.load_single_dataset = hooked

    def _dump():
        os.makedirs(workdir, exist_ok=True)
        p = os.path.join(workdir, f"cfr_hook_{tag}.json")
        if not os.path.exists(p):
            json.dump(dict(units=len(STATS), stats=STATS), open(p, "w"), indent=1)

    atexit.register(_dump)
print(f"[wisig_cfr_run] cfo_remove={CFR}; running {SR}", flush=True)
sys.argv = [SR] + argv
runpy.run_path(SR, run_name="__main__")
