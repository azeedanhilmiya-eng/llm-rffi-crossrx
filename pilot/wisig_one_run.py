"""wisig_one_run.py (2026-12-09, experiment 108, registered in 千问实验记录.md before running; user "去做吧").
wisig_cfr_run2.py (dc425ffb) plus --one_rx i: small_run25.py (md5 90f80274, unchanged) is trained on ONE receiver of the
fold, the i-th of the fold's training receivers (authors' main.split_receivers order), days 1-2. The other training
receivers' day-1 / day-2 windows are dropped at the loader: utils.load_data.load_single_dataset (both names, as
wisig_cfr_run2.py hooks them) returns empty arrays for those units, so main.prepare_dataset's training / validation split
and small_run25.py's own reconstruction of it both come from the chosen receiver only. CR / CRD (the fold's test
receivers, days 1-2 / 3-4) are unchanged; seen_d34 still covers every training receiver (days 3-4 are not dropped; not
used). With --cfo_remove every kept window is derotated by its own CFO estimate exactly as wisig_cfr_run2.py (v2
estimator, self-check >= 99 % of a unit's windows with residual <= 0.5 kHz). No random numbers are drawn by the hooks.
The json keeps small_run25.py's name, so every chosen receiver needs its own --workdir. A sidecar
<workdir>/one_hook_<round>_<seed>_<arm>.json records the fold, the chosen receiver, the dropped and kept units with their
window counts (and the derotation statistics), written at exit; after small_run25.py returns it is asserted that windows
were kept and every other training receiver's days 1-2 were dropped (exit code 1 otherwise).
usage: python wisig_one_run.py --one_rx i [--cfo_remove] <small_run25 arguments, including --code, --workdir, --dataset, --round>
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
assert "--one_rx" in argv, "--one_rx is required: stop"
_i = argv.index("--one_rx")
ONE = int(argv[_i + 1])
del argv[_i:_i + 2]
HERE = os.path.dirname(os.path.abspath(__file__))
SR = os.path.join(HERE, "small_run25.py")
code = argv[argv.index("--code") + 1]
workdir = argv[argv.index("--workdir") + 1]
DATASET = argv[argv.index("--dataset") + 1] if "--dataset" in argv else "ManyRx"
ROUND = int(argv[argv.index("--round") + 1]) if "--round" in argv else 0
tag = "_".join(argv[argv.index(k) + 1] for k in ("--round", "--seed", "--arm") if k in argv)
FS = 25e6
STATS = []
UNITS = []


def cfo_om(z):
    """v2 (as wisig_cfr_run2.py): coarse CFO from the lag-20 L-STF correlation, fine from the lag-80 correlation"""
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
RXN = 32 if DATASET == "ManyRx" else 12
TRAIN_RX, TEST_RX = MAIN.split_receivers(RXN, 4, ROUND)   # the call small_run25.py makes
TRAIN_RX, TEST_RX = list(TRAIN_RX), list(TEST_RX)
assert 0 <= ONE < len(TRAIN_RX), f"--one_rx {ONE} outside the fold's {len(TRAIN_RX)} training receivers: stop"
KEEP = int(TRAIN_RX[ONE])
DROP = set(int(r) for r in TRAIN_RX) - {KEEP}
_orig = LD.load_single_dataset


def hooked(*args, **kw):
    assert len(args) >= 3 and not kw, "load_single_dataset not called as (dataset, rx, day, ...): stop"
    out = _orig(*args, **kw)
    rx, day = int(args[1]), int(args[2])
    if rx in DROP and day in (1, 2):
        UNITS.append(dict(rx=rx, day=day, dropped=int(len(out[0]))))
        return tuple(o[:0] for o in out)
    if rx == KEEP and day in (1, 2):
        UNITS.append(dict(rx=rx, day=day, kept=int(len(out[0]))))
    if CFR:
        out = (derotate(out[0]),) + tuple(out[1:])
    return out


LD.load_single_dataset = hooked
assert hasattr(MAIN, "load_single_dataset"), "main.py does not import load_single_dataset by name: stop"
MAIN.load_single_dataset = hooked


def _dump():
    os.makedirs(workdir, exist_ok=True)
    p = os.path.join(workdir, f"one_hook_{tag}.json")
    if not os.path.exists(p):
        json.dump(dict(dataset=DATASET, round=ROUND, one_rx=ONE, keep_rx=KEEP, dropped_rx=sorted(DROP), test_rx=TEST_RX,
                       cfo_remove=CFR, units=UNITS, cfr_units=len(STATS), cfr_stats=STATS), open(p, "w"), indent=1)


atexit.register(_dump)
print(f"[wisig_one_run] {DATASET} round {ROUND}: training receiver {KEEP} only (index {ONE} of {TRAIN_RX}), dropped "
      f"{sorted(DROP)} days 1-2; test {TEST_RX}; cfo_remove={CFR}; running {SR}", flush=True)
sys.argv = [SR] + argv
runpy.run_path(SR, run_name="__main__")
_kept = sum(u.get("kept", 0) for u in UNITS)
_seen = {(u["rx"], u["day"]) for u in UNITS if "dropped" in u}
assert _kept > 0, "experiment 108: no window of the chosen receiver was kept: stop"
assert _seen == {(r, d) for r in DROP for d in (1, 2)}, "experiment 108: not every other training unit was dropped: stop"
print(f"[wisig_one_run] check: kept {_kept} windows of receiver {KEEP} (days 1-2, counted per load), dropped {len(_seen)} units", flush=True)
