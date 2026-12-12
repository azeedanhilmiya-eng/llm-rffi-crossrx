"""wifirffi_run12.py = wifirffi_run11.py (9c87930f) plus experiment 114 switches (registered 2026-12-10 before code):
  --efloor F, --orb_eval rand|oct8, --orbit_sd W, --wd, --label_smooth (same architecture & loss upgrades as small_run30.py);
  --m7v2       evaluate M7' (m7_inv2.py) with counterfactual CFO-stability u(x) (K_rx = len(TRS)) and single-pass copy-0;
  --extra_list comma-separated NAME:PATH:MD5 entries so one corridor training evaluates all cross-scenarios at once.
Without the new switches, every code path and tag is wifirffi_run11.py's unchanged. wifirffi_run11.py's docstring follows.

wifirffi_run11.py = wifirffi_run10.py (025a24e4) with one change (experiment 112, 2026-12-10): in the training receiver's split, the packet that the
authors' expressions put into both the validation and the test part (cells with n % 5 == 3, e.g. 458 packets) is dropped
from the test part. Training and validation parts and the other receivers' test parts are unchanged; where there is no
overlap the split is identical. wifirffi_run10.py's docstring follows.
wifirffi_run10.py = wifirffi_run9.py (266c0427) plus --m7 (experiment 110, 2026-12-10): the module M7 of m7_inv.py (the
invariant band-evidence path). After training, M7 is fitted in closed form on the training windows (x_tr, y_tr); for every
test set the fused decision argmax[log(p_net + 1e-6) + M7 evidence] is evaluated next to the network's own: results[..]
gets "m7_acc", "m7_per_class", "m7_confusion", the npz gets "m7_<set>" (softmax of the fused scores). The network and all
existing outputs are unchanged; the tag is unchanged. Without --m7: wifirffi_run9.py. wifirffi_run9.py's docstring follows.

wifirffi_run9.py = wifirffi_run8.py (b29125ff) plus --cfob_cov auto | zero (experiment 109, 2026-12-09; with --cfob): the
coverage-matched removal strength of cfob3.py (definitions from small_run28.py). One training receiver: the drift is not
identifiable, so "auto" uses G = D^2 / 3 of M6's drift box (lam_rm = G / (G + sig(s)^2)); "zero": G = 0, no removal
(diagnostic). Tag "_cfobc" / "_cfobz". Without --cfob_cov the removal is M6's (cfob3.py with rm_G = None is cfob2.py).
wifirffi_run8.py's docstring follows.

wifirffi_run8.py = wifirffi_run7.py (937f3108) plus --train_rxs (experiment 108, 2026-12-09): several training receivers,
each contributing round(1/k) of its authors' training and validation parts (k receivers: the same total as one receiver),
every other receiver tested on its [10 %, 100 %) part; only with raw input or --cfo_remove. Without --train_rxs it is
wifirffi_run7.py. wifirffi_run7.py's docstring follows.

wifirffi_run7.py = wifirffi_run6.py (337200a9) for the over-the-air scenarios of WiFi_RFFI (experiment 106, 2026-12-09):
--devs (device list; the class order is this list), cells with fewer than 500 packets (the authors' ratios applied to the
packets the cell has), --extra_data / --extra_md5 (a second scenario, tested on all five receivers with the authors'
[10 %, 100 %) "vld" split; results "x<r>", probs "x_rx<r>"), --tag_prefix. With the defaults it is wifirffi_run6.py
(the 20240517 split asserts are kept for that case). wifirffi_run6.py's docstring follows.

wifirffi_run6.py = wifirffi_run5.py plus --cfob_tail eps (experiment 103; cfob2.py's heavy tail of the CFO branch; definitions
from small_run27.py). eps = 0: wifirffi_run5.py exactly. wifirffi_run5.py's docstring follows.

wifirffi_run5.py = wifirffi_run4.py (d261a0e2) plus --cfob (experiment 102, registered 2026-12-08 before running; user
"做频偏分支"): M6 of small_run26.py / cfob.py. The model reads the raw (unit-power) windows; its front end removes the CFO by
shrinkage (cfo_shrink calibration from the training receiver's TRAINING split, as --cfo_shrink) and the drift-marginalised
CFO branch modulates the input tokens (FiLM). One training receiver: the drift cannot be identified, so U(-D, D),
D = 5 ppm x 5.745 GHz = 28.725 kHz. TinyB, TinyP, TinyBF, TinyPF are taken from small_run26.py (md5 ebe46e89; TinyB and TinyP
are small_run25.py's code unchanged). Self-checks as small_run26.py's (registered). Without --cfob: wifirffi_run4.py.
wifirffi_run4.py's docstring follows.

wifirffi_run.py (2026-12-08; user "写脚本并上传", protocol: "为了方便比较，我们和他们用一样的协议").
Trains and evaluates our small models on WiFi_RFFI (Yang et al., IEEE TVT 2026) under the authors' flat-fading protocol,
read from their public code (Experiments/*/main_flat_fading_channel_*.py, github.com/eexuanyang/WiFi_RFFI):
  - scenario 20240517 (wired, flat fading); classes dev4, 5, 6, 7, 8, 10, 11, 12, 13, 14 (10); Dev2 (their reference
    device) is not used by our models;
  - ONE training receiver (--train_rx 1..5); per (receiver, device) cell 500 packets (the authors' feature files hold
    500 per cell; we take the first 500 of the raw file: wifirffi_20240517_w256_first500.npz);
  - every cell is shuffled with Python's random.seed(seed); random.shuffle(list(range(n))), exactly as the authors do;
    on the training receiver: [0, 60 %) train, [60 %, 80 %) validation, [80 %, 100 %) same-receiver test;
    on any other receiver: [0, 10 %) unused, [10 %, 100 %) cross-receiver test (the authors' "Diff Rx" set);
  - seeds 0..4 (the authors' exp_seed), reported as the mean over the 5 seeds; the authors' figures test Rx1 and Rx3,
    we evaluate every receiver (the json keeps all five).
Our models and training rule are those of small_run25.py (md5 90f80274), whose definitions of rawspec, TinyB, spec80,
TinyP, K80 and CAND80 are taken from that file's source (ast) and executed unchanged, so the architecture is identical:
  --arm T: B0 = TinyB (204,811 parameters with 10 classes; asserted);
  --arm P: B2 = TinyB + M2 (TPh all-pass phase orbit, 9 copies, per-copy cross-entropy "sup", lambda 1), |s| range
           --phs_min..--phs_max (default 3..20, fixed in advance: no inner selection is possible with one receiver).
  Adam lr 1e-3, linear warm-up 200 steps, ReduceLROnPlateau(0.1, patience 5, min 1e-6) on validation loss, batch 128,
  at most 200 epochs, early stop after 10 epochs without a better validation loss, best-validation-loss weights.
  Input: the first 256 samples (25 Msps), each window scaled to unit mean power, (B, 2, 256).
Writes <workdir>/<tag>.json (accuracies per receiver, per class, confusion matrices, history, checks) and
<workdir>/probs_<tag>.npz (float16 softmax per test window); nothing is overwritten (asserted).
usage: python wifirffi_run.py --data <npz> --workdir <dir> --arm T|P --train_rx 1..5 --seed 0..4 [--cfo_remove] [--split_only]
(wifirffi_run4.py = wifirffi_run3.py c06f39d0 plus --cfo_shrink, experiment 96; wifirffi_run3.py = wifirffi_run2.py fa7fb0e4 with the v2 CFO estimator, experiment 89 amendment; wifirffi_run2.py, 2026-12-08, experiment 88: wifirffi_run.py df89d363 plus --cfo_remove; without the flag it behaves exactly as df89d363.)
"""
import argparse
import ast
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--data_md5", default="129ec7edd54ad38bd1dd64ad39a749bb")
ap.add_argument("--workdir", default="")
ap.add_argument("--arm", default="T", choices=["T", "P"])
ap.add_argument("--train_rx", type=int, default=1, choices=[1, 2, 3, 4, 5])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--phs_min", type=int, default=3)
ap.add_argument("--phs_max", type=int, default=20)
ap.add_argument("--phs_k", type=int, default=9)
ap.add_argument("--orbit_loss", default="sup", choices=["none", "sup"])
ap.add_argument("--orbit_lambda", type=float, default=1.0)
ap.add_argument("--d_model", type=int, default=64)
ap.add_argument("--layers", type=int, default=4)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--ff", type=int, default=256)
ap.add_argument("--dropout", type=float, default=0.1)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--eval_bs", type=int, default=1024)
ap.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many steps")
ap.add_argument("--split_only", action="store_true", help="check the split and exit (no torch needed)")
ap.add_argument("--cfo_shrink", action="store_true", help="experiment 96: shrinkage CFO removal (cfo_shrink.py), calibrated on the "
                "training receiver's training split")
ap.add_argument("--cfo_remove", action="store_true", help="experiment 88: derotate every window by its own CFO estimate "
                "(small_run25 frontend's lag-20 / lag-80 weighted phase), before the unit-power scaling; uses only that window")
ap.add_argument("--sr25", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_run25.py"))
ap.add_argument("--cfob", action="store_true", help="experiment 102: M6 (in-model shrinkage CFO removal + drift-marginalised CFO FiLM)")
ap.add_argument("--sr26", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "small_run28.py"))
ap.add_argument("--cfob_tail", type=float, default=0.0, help="experiment 103: heavy tail of the CFO branch")
ap.add_argument("--devs", default="4,5,6,7,8,10,11,12,13,14", help="experiment 106: devices (classes, in this order)")
ap.add_argument("--extra_data", default="", help="experiment 106: a second scenario tested on all receivers")
ap.add_argument("--extra_md5", default="")
ap.add_argument("--tag_prefix", default="wr")
ap.add_argument("--train_rxs", default="", help="experiment 108: several training receivers (comma list); --train_rx unused")
ap.add_argument("--cfob_cov", default="", choices=["", "auto", "zero"], help="experiment 109: coverage-matched CFO removal (with --cfob)")
ap.add_argument("--m7", action="store_true", help="experiment 110: also evaluate the network + M7 (m7_inv.py)")
ap.add_argument("--efloor", type=float, default=0.0, help="experiment 114: energy-floored token gate alpha (0 = off)")
ap.add_argument("--orb_eval", default="rand", choices=["rand", "oct8"], help="experiment 114: deterministic oct8 evaluation orbit")
ap.add_argument("--orbit_sd", type=float, default=0.0, help="experiment 114: KL(stopgrad(p_avg) || p_copy0) weight")
ap.add_argument("--wd", type=float, default=0.0, help="experiment 114: Adam weight decay")
ap.add_argument("--label_smooth", type=float, default=0.0, help="experiment 114: label smoothing")
ap.add_argument("--m7v2", action="store_true", help="experiment 114: evaluate M7' (m7_inv2.py) + counterfactual stability u(x)")
ap.add_argument("--extra_list", default="", help="experiment 114: comma list of name:path:md5 extra test scenarios")
a = ap.parse_args()

DEVS = [int(v) for v in a.devs.split(",")]
DEFAULT_DEVS = DEVS == [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
RXS = [1, 2, 3, 4, 5]
PER = 500
TRS = sorted(int(v) for v in a.train_rxs.split(",")) if a.train_rxs else [a.train_rx]   # experiment 108
K_TR = len(TRS)
assert len(set(TRS)) == K_TR and all(r in RXS for r in TRS) and K_TR < len(RXS), f"--train_rxs {a.train_rxs}: stop"
assert not a.train_rxs or (K_TR >= 2 and not (a.cfo_shrink or a.cfob or a.extra_data)), \
    "experiment 108: --train_rxs needs >= 2 receivers and only raw input or --cfo_remove: stop"
TAG = (f"{a.tag_prefix}_{a.arm}_" + (f"trs{''.join(map(str, TRS))}" if a.train_rxs else f"tr{a.train_rx}") + (f"_pk{a.phs_k}sr{a.phs_min}-{a.phs_max}_o{a.orbit_loss}" if a.arm == "P" else "")
       + ("_cfr" if a.cfo_remove else "") + ("_cfs" if a.cfo_shrink else "") + (((f"_cfobt{round(100 * a.cfob_tail)}" if a.cfob_tail else "_cfob") + {"": "", "auto": "c", "zero": "z"}[a.cfob_cov]) if a.cfob else "") + ("_reg" if (a.wd or a.label_smooth) else "") + (f"_ef{round(100 * a.efloor)}" if a.efloor else "") + ("_oct8" if a.orb_eval == "oct8" else "") + (f"_sd{round(10 * a.orbit_sd)}" if a.orbit_sd else "") + (f"_ms{a.max_steps}" if a.max_steps else "") + f"_s{a.seed}")
t0 = time.time()


def log(msg):
    print(f"[wifirffi {TAG} {time.time() - t0:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- data and the authors' split
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


dmd5 = md5(a.data)
assert dmd5 == a.data_md5, f"data md5 {dmd5} != {a.data_md5}: stop"
D = np.load(a.data, allow_pickle=False)
X_all, RX_all, DEV_all, IDX_all = D["x"], D["rx"].astype(int), D["dev"].astype(int), D["idx"].astype(int)
MAIN = (X_all, RX_all, DEV_all, IDX_all)
EXTRA = None
if a.extra_data:
    _emd5 = md5(a.extra_data)
    assert _emd5 == a.extra_md5, f"extra data md5 {_emd5} != {a.extra_md5}: stop"
    _E = np.load(a.extra_data, allow_pickle=False)
    EXTRA = (_E["x"], _E["rx"].astype(int), _E["dev"].astype(int), _E["idx"].astype(int))
EXTRAS = {}
if a.extra_list:
    for _item in a.extra_list.split(","):
        _enm, _epath, _em = _item.split(":")
        _got_m = md5(_epath)
        assert _got_m.startswith(_em), f"extra_list {_enm} md5 {_got_m} != {_em}: stop"
        _E2 = np.load(_epath, allow_pickle=False)
        EXTRAS[_enm] = (_E2["x"], _E2["rx"].astype(int), _E2["dev"].astype(int), _E2["idx"].astype(int))


def cfo_om(x):
    """v2 (wifirffi_run3.py, experiment 89 amendment): coarse CFO from the lag-20 L-STF correlation (+-625 kHz), fine
    from the lag-80 correlation unwrapped by the coarse value; rad / sample of windows x (n, 2, 256)"""
    z = x[:, 0] + 1j * x[:, 1]
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    k = np.round((80 * np.angle(c20) / 20 - np.angle(c80)) / (2 * np.pi))
    return (np.angle(c80) + 2 * np.pi * k) / 80


CFR = {"before_khz": [], "after_khz": []}


def derotate(x):
    """experiment 88: z * exp(-j om n) with om estimated from the same window"""
    om = cfo_om(x)
    z = (x[:, 0] + 1j * x[:, 1]) * np.exp(-1j * om[:, None] * np.arange(x.shape[2])[None])
    y = np.stack([z.real, z.imag], 1)
    CFR["before_khz"].append(np.abs(om) * 25e6 / (2 * np.pi) / 1e3)
    CFR["after_khz"].append(np.abs(cfo_om(y)) * 25e6 / (2 * np.pi) / 1e3)
    return y


SHR = {"lam": [], "check": []}
CAL = None


def shrink(x):
    """experiment 96: derotate by the shrunk CFO mu_p + lam (w - mu_p) (cfo_shrink.py; CAL from the training split)"""
    z = x[:, 0] + 1j * x[:, 1]
    w, s_ = CS.feats(z)
    lam, wu = CS.lam_and_w(w, s_, CAL)
    z2 = CS.derotate(z, wu)
    w2, _ = CS.feats(z2)
    ok = s_ >= 3
    SHR["lam"].append(lam)
    SHR["check"].append(np.abs(w2 - (w - wu))[ok] <= 0.2)
    return np.stack([z2.real, z2.imag], 1)


def raw_cell(r, d, A=None):
    X_, RX_, DEV_, IDX_ = A or MAIN
    sel = np.nonzero((RX_ == r) & (DEV_ == d))[0]
    sel = sel[np.argsort(IDX_[sel], kind="stable")]
    return np.transpose(X_[sel], (0, 2, 1)).astype(np.float64)


def cell(r, d, A=None):
    """the windows of (receiver r, device d) in file order (idx 0..n-1, n <= PER), as (n, 2, 256) float32, unit power"""
    X_, RX_, DEV_, IDX_ = A or MAIN
    sel = np.nonzero((RX_ == r) & (DEV_ == d))[0]
    sel = sel[np.argsort(IDX_[sel], kind="stable")]
    assert 100 <= len(sel) <= PER and np.array_equal(IDX_[sel], np.arange(len(sel))), (r, d, len(sel))
    assert A is not None or not DEFAULT_DEVS or len(sel) == PER, (r, d, len(sel))
    x = np.transpose(X_[sel], (0, 2, 1)).astype(np.float64)
    if a.cfo_remove:
        x = derotate(x)
    if a.cfo_shrink:
        x = shrink(x)
    x = x / np.sqrt((x ** 2).sum(1, keepdims=True).mean(2, keepdims=True))
    return x.astype(np.float32)


def authors_perm(n, seed):
    """the authors' per-cell shuffle: random.seed(exp_seed); random.shuffle(index)"""
    index = [i for i in range(n)]
    random.seed(seed)
    random.shuffle(index)
    return np.array(index)


def split_train_rx(n, seed):
    """the authors' expressions (train_ratio 0.6, vld_ratio 0.2, test_ratio 0.2)"""
    p = authors_perm(n, seed)
    tr = p[0:round(n * 0.6)]
    va = p[round(n * 0.6):round(n * 0.6) + round(n * 0.2)]
    te = p[round(n * 0.6 + n * 0.2):round(n * 0.6 + n * 0.2 + n * 0.2)]
    te = te[~np.isin(te, va)]   # experiment 112 amendment: when n % 5 == 3 the authors' validation and test parts share one packet; it is dropped from the training receiver's own test part (no-op otherwise)
    return tr, va, te


def split_test_rx(n, seed):
    """the authors' expressions (train_ratio_vld 0.1 unused, test_ratio_vld 0.9)"""
    p = authors_perm(n, seed)
    return p[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]


assert not (a.cfo_shrink and a.cfo_remove), "--cfo_shrink and --cfo_remove together: not defined"
assert not (a.cfob and (a.cfo_shrink or a.cfo_remove)), "--cfob removes the CFO inside the model: not with --cfo_shrink / --cfo_remove"
assert not a.cfob_cov or a.cfob, "--cfob_cov needs --cfob"
if a.cfo_shrink or a.cfob:   # experiment 96 / 102: calibration from the training receiver's TRAINING split only
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cfo_shrink as CS  # noqa: E402
    _w, _s, _y = [], [], []
    for _ci, _d in enumerate(DEVS):
        _x = raw_cell(a.train_rx, _d)
        _x = _x[split_train_rx(len(_x), a.seed)[0]]
        _ww, _ss = CS.feats(_x[:, 0] + 1j * _x[:, 1])
        _w.append(_ww), _s.append(_ss), _y.append(np.full(len(_ww), _ci))
    CAL = CS.calibrate(np.concatenate(_w), np.concatenate(_s), np.concatenate(_y), np.zeros(sum(len(v) for v in _w), int))
SETS = {"train": [], "val": [], "test": {r: [] for r in RXS}}
for ci, d in enumerate(DEVS):
    for r in RXS:
        x = cell(r, d)
        if r in TRS:
            tr, va, te = split_train_rx(len(x), a.seed)
            assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "split overlap: stop"
            if K_TR > 1:   # experiment 108: 1/k of each training receiver's training and validation parts
                tr, va = tr[:round(len(tr) / K_TR)], va[:round(len(va) / K_TR)]
            SETS["train"].append((x[tr], np.full(len(tr), ci), np.full(len(tr), r)))
            SETS["val"].append((x[va], np.full(len(va), ci)))
            SETS["test"][r].append((x[te], np.full(len(te), ci)))
        else:
            te = split_test_rx(len(x), a.seed)
            SETS["test"][r].append((x[te], np.full(len(te), ci)))


def cat(lst):
    return np.concatenate([u[0] for u in lst]), np.concatenate([u[1] for u in lst]).astype(np.int64)


x_tr, y_tr = cat(SETS["train"])
u_tr = np.concatenate([u[2] for u in SETS["train"]]).astype(np.int64)
x_va, y_va = cat(SETS["val"])
TEST = {r: cat(SETS["test"][r]) for r in RXS}
TESTX = {}
if EXTRA is not None:
    for r in RXS:
        TESTX[r] = cat([(lambda x_: (x_[split_test_rx(len(x_), a.seed)], np.full(len(split_test_rx(len(x_), a.seed)), ci)))(cell(r, d, EXTRA))
                        for ci, d in enumerate(DEVS)])
TESTXS = {}
for _enm, _EA in EXTRAS.items():
    TESTXS[_enm] = {r: cat([(lambda x_: (x_[split_test_rx(len(x_), a.seed)], np.full(len(split_test_rx(len(x_), a.seed)), ci)))(cell(r, d, _EA))
                            for ci, d in enumerate(DEVS)]) for r in RXS}
chk = dict(data_md5=dmd5, train_rxs=TRS, n_train=len(y_tr), n_val=len(y_va), n_test={str(r): len(TEST[r][1]) for r in RXS},
           per_class_train=np.bincount(y_tr, minlength=len(DEVS)).tolist(), devs=DEVS,
           n_test_extra={str(r): len(TESTX[r][1]) for r in TESTX}, extra_md5=a.extra_md5 or None,
           perm_head=authors_perm(PER, a.seed)[:5].tolist(), python=sys.version.split()[0])
if a.cfo_shrink:   # experiment 96 self-check: the derotation does what it should; lambda distribution reported
    _lam, _chk = np.concatenate(SHR["lam"]), np.concatenate(SHR["check"])
    chk["cfo_shrink"] = dict(mu_p=CAL["mu_p"], sig_p=CAL["sig_p"], lam_min=float(_lam.min()), lam_median=float(np.median(_lam)),
                             share_lam_lt_0p99=float(np.mean(_lam < 0.99)), check_share=float(_chk.mean()) if len(_chk) else 1.0)
    assert chk["cfo_shrink"]["check_share"] >= 0.99, "shrinkage derotation self-check failed: stop"
if a.cfo_remove:   # experiment 88 self-check: the residual CFO after derotation is ~0
    _b, _f = np.concatenate(CFR["before_khz"]), np.concatenate(CFR["after_khz"])
    chk["cfo_remove"] = dict(before_median_khz=float(np.median(_b)), after_median_khz=float(np.median(_f)),
                             after_p99_khz=float(np.percentile(_f, 99)))
    assert chk["cfo_remove"]["after_p99_khz"] <= 0.5, "CFO removal left a residual CFO: stop"
log(f"split: {chk}")
if DEFAULT_DEVS and dmd5 == "129ec7edd54ad38bd1dd64ad39a749bb":   # 20240517: wifirffi_run6.py's checks, unchanged
    assert chk["per_class_train"] == [300] * 10 and len(y_va) == 1000, "split sizes differ from the protocol: stop"
    assert all(len(TEST[r][1]) == (1000 if r in TRS else 4500) for r in RXS), "test sizes differ: stop"
else:   # the authors' expressions on n packets per cell: train round(0.6 n), validation round(0.2 n)
    _n = {(r, d): len(raw_cell(r, d)) for r in TRS for d in DEVS}   # experiment 108: every training receiver, 1/k of each
    _k = (lambda m: round(m / K_TR) if K_TR > 1 else m)
    assert chk["per_class_train"] == [sum(_k(round(0.6 * _n[r, d])) for r in TRS) for d in DEVS], "train sizes differ from the protocol: stop"
    assert len(y_va) == sum(_k(round(0.6 * _n[r, d]) + round(0.2 * _n[r, d]) - round(0.6 * _n[r, d])) for r in TRS for d in DEVS), "validation size differs: stop"
if a.split_only:
    log("split only: done")
    sys.exit(0)

# ---------------------------------------------------------------- model definitions from small_run25.py (unchanged)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(a.sr25)))
import exp80_modules2 as E80  # noqa: E402

if a.cfob:   # experiment 102: definitions from small_run26.py (TinyB, TinyP unchanged; TinyBF, TinyPF = + M6)
    import cfob3 as CFOB  # noqa: E402
    assert md5(a.sr26)[:8] == "0dd2fadf", "small_run28.py differs from the registered version: stop"
    WANT = {"rawspec", "TinyB", "spec80", "TinyP", "K80", "CAND80", "_cuda_devices", "TinyBF", "TinyPF"}
    NS = dict(torch=torch, nn=nn, F=F, np=np, math=math, E80=E80, CFOB=CFOB, CFOB_TAIL=float(a.cfob_tail), __name__="sr27_defs")
    _src = open(a.sr26).read()
else:
    assert md5(a.sr25)[:8] == "90f80274", "small_run25.py is not 90f80274: stop"
    WANT = {"rawspec", "TinyB", "spec80", "TinyP", "K80", "CAND80"}
    NS = dict(torch=torch, nn=nn, F=F, np=np, math=math, E80=E80, __name__="sr25_defs")
    _src = open(a.sr26 if a.cfob else a.sr25).read()
_got = []
for node in ast.parse(_src).body:
    name = node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else (
        node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None)
    if name in WANT:
        exec(compile(ast.Module(body=[node], type_ignores=[]), a.sr25, "exec"), NS)
        _got.append(name)
assert sorted(_got) == sorted(WANT), f"definitions found: {_got}: stop"
TinyB, TinyP = NS["TinyB"], NS["TinyP"]

DEV = "cuda" if torch.cuda.is_available() else "cpu"
random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)
torch.cuda.manual_seed_all(a.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
if a.workdir:
    os.makedirs(a.workdir, exist_ok=True)
    jpath = os.path.join(a.workdir, f"{TAG}.json")
    assert not os.path.exists(jpath), f"{jpath} exists: not overwritten"

NC = len(DEVS)
chk["params_T"] = sum(q.numel() for q in TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, NC).parameters())
assert NC != 10 or chk["params_T"] == 204811, f"TinyB has {chk['params_T']} parameters, expected 204,811: stop"
torch.manual_seed(a.seed)   # the count above drew random numbers; restart the stream
DRIFT = dict(kind="box", D=5e-6 * 5.745e9 / 1e3)   # experiment 102: one training receiver, drift not identifiable
CFOB_G = None if not a.cfob_cov else 0.0 if a.cfob_cov == "zero" else DRIFT["D"] ** 2 / 3   # experiment 109 (None: M6's removal)
NS["CFOB_G"] = CFOB_G
if a.cfob:
    model = (NS["TinyBF"](a.d_model, a.layers, a.heads, a.ff, a.dropout, NC, CAL, DRIFT, a.seed) if a.arm == "T" else
             NS["TinyPF"](a.d_model, a.layers, a.heads, a.ff, a.dropout, NC, a.phs_min, a.phs_max, a.phs_k, a.seed, CAL, DRIFT)).to(DEV)
else:
    model = (TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, NC) if a.arm == "T" else
             TinyP(a.d_model, a.layers, a.heads, a.ff, a.dropout, NC, None, a.phs_min, a.phs_max, a.phs_k, a.seed)).to(DEV)
chk["params"] = sum(q.numel() for q in model.parameters())
assert chk["params"] == chk["params_T"] + (4320 if a.cfob else 0), "parameter count differs from arm T (+ M6): stop"
rawspec_fn, spec80_fn = NS["rawspec"], NS["spec80"]
if a.efloor:
    assert a.arm in ("T", "P") and not a.cfob, "--efloor is for plain arms T and P"
    _ef = float(a.efloor)
    def _ebody(mod, S):
        t0_ = mod.in_norm(mod.patch(S).transpose(1, 2)) * mod.gain
        pj_ = (S[:, 0] ** 2 + S[:, 1] ** 2).unfold(1, 16, 8).mean(-1).unsqueeze(-1)
        g_ = pj_ / (pj_ + _ef)
        u_ = mod.out_norm(mod.enc(g_ * t0_ + mod.pos))
        return (u_ * g_).sum(1) / (g_.sum(1) + 1e-6)
    if a.arm == "T":
        model.forward = lambda x_, _m=model: (lambda h_: (h_, _m.head(_m.drop(h_))))(_ebody(_m, rawspec_fn(x_)))
    else:
        model.body = lambda S_, _m=model: _ebody(_m, S_)
if a.orb_eval == "oct8":
    assert a.arm == "P" and model.orb.kc == 8, "--orb_eval oct8 requires arm P with phs_k == 9"
    _s3 = 1.0 / math.sqrt(3.0)
    model.orb.eval_g = np.array([
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [_s3, _s3, _s3], [-_s3, -_s3, -_s3],
    ], dtype=np.float64)
    model.orb.eval_s = (np.linspace(a.phs_min, a.phs_max, 8).round().astype(int) if a.phs_max > 0 else np.zeros(8, int))
if a.arm == "P":
    model.keep_branches = (a.orbit_loss != "none") or (a.orbit_sd > 0)
    model.eval()
    with torch.no_grad():   # the fixed evaluation copies give the same output twice
        _xb = torch.from_numpy(x_va[:64]).to(DEV)
        chk["p_eval_repeat_maxdiff"] = float((model(_xb)[1] - model(_xb)[1]).abs().max())
    assert chk["p_eval_repeat_maxdiff"] <= 1e-5, "arm P evaluation is not deterministic: stop"
if a.cfob:   # experiment 102: M6 self-checks (as small_run26.py's; registered)
    _c = dict(calibration=dict(mu_p=CAL["mu_p"], sig_p=CAL["sig_p"], s_b=CAL["s_b"].tolist(), sig_b=CAL["sig_b"].tolist()),
              drift=DRIFT, eval_drifts=model.cfob.eval_d.cpu().numpy().tolist(), extra=int(chk["params"] - chk["params_T"]))
    _xs = np.ascontiguousarray(x_va[:1000])
    _zv = _xs[:, 0].astype(np.float64) + 1j * _xs[:, 1].astype(np.float64)
    _wn, _sn = CS.feats(_zv)
    _ln, _wun = CS.lam_and_w(_wn, _sn, CAL)
    _lrn = _ln if CFOB_G is None else CFOB_G / (CFOB_G + np.interp(_sn, CAL["s_b"], CAL["sig_b"]) ** 2)   # experiment 109
    _wrn = CAL["mu_p"] + _lrn * (_wn - CAL["mu_p"])   # the CFO the window is derotated by (= _wun without --cfob_cov)
    assert CFOB_G is not None or np.array_equal(_wrn, _wun), "experiment 109: removal differs from M6's without --cfob_cov: stop"
    _c["exp109"] = dict(mode=a.cfob_cov, G=CFOB_G, lam_rm_pct_1_10_50_90=[float(np.percentile(_lrn, q_)) for q_ in (1, 10, 50, 90)])
    _zdn = CS.derotate(_zv, _wrn)
    model.eval()
    with torch.no_grad():
        _xdt, _ut, _lt, _wt, _stt = model.cfob.front(torch.from_numpy(_xs).to(DEV))
    _c["w_vs_numpy"] = float(np.abs(_wt.cpu().numpy() - _wn).max())
    _c["s_vs_numpy"] = float(np.abs(_stt.cpu().numpy() - _sn).max())
    _c["lam_vs_numpy"] = float(np.abs(_lt.cpu().numpy() - _ln).max())
    _c["u_vs_numpy"] = float(np.abs(_ut.cpu().numpy() - (_wun - CAL["mu_p"]) / CAL["sig_p"]).max())
    _c["derot_vs_numpy"] = float(np.abs(_xdt.double().cpu().numpy() - np.stack([_zdn.real, _zdn.imag], 1)).max() / np.abs(_zdn).max())
    _w2n, _ = CS.feats(_zdn)
    _okn = _sn >= 3
    _c["derot_check_share"] = float(np.mean(np.abs(_w2n - (_wn - _wrn))[_okn] <= 0.2)) if _okn.any() else 1.0
    _c["lam_pct_1_10_50_90"] = [float(np.percentile(_ln, q_)) for q_ in (1, 10, 50, 90)]
    _st_cpu = torch.get_rng_state()
    torch.manual_seed(a.seed)
    _ref = (TinyB(a.d_model, a.layers, a.heads, a.ff, a.dropout, NC) if a.arm == "T" else
            TinyP(a.d_model, a.layers, a.heads, a.ff, a.dropout, NC, None, a.phs_min, a.phs_max, a.phs_k, a.seed)).to(DEV).eval()
    torch.set_rng_state(_st_cpu)
    _xd32 = torch.from_numpy(np.stack([_zdn.real, _zdn.imag], 1).astype(np.float32)[:512]).to(DEV)
    with torch.no_grad():
        _c["init_vs_backbone"] = float((model(torch.from_numpy(_xs[:512]).to(DEV))[1] - _ref(_xd32)[1]).abs().max())
    del _ref, _xd32
    model.train()
    _g0 = torch.get_rng_state()
    _g0c = torch.cuda.get_rng_state_all() if DEV == "cuda" else None
    with torch.no_grad():
        _fa, _fb = model.cfob(_ut[:64], _lt[:64])
    _c["global_rng_untouched"] = bool(torch.equal(_g0, torch.get_rng_state()) and (
        _g0c is None or all(torch.equal(p_, q_) for p_, q_ in zip(_g0c, torch.cuda.get_rng_state_all()))))
    _c["film_init_maxabs"] = float(max(float(_fa.abs().max()), float(_fb.abs().max())))
    model.cfob.gen = None
    _c["tail_eps"] = float(a.cfob_tail)
    chk["exp102"] = _c
    log(f"exp102 M6 self-check: {_c}")
    assert _c["w_vs_numpy"] <= 1e-6 and _c["s_vs_numpy"] <= 1e-6, "exp102: front-end CFO / SNR differ from numpy: stop"
    assert _c["lam_vs_numpy"] <= 1e-9 and _c["u_vs_numpy"] <= 1e-9, "exp102: shrinkage differs from numpy: stop"
    assert _c["derot_vs_numpy"] <= 1e-6, "exp102: derotation differs from numpy: stop"
    assert _c["derot_check_share"] >= 0.99, "exp102: derotation does not remove w_used: stop"
    assert _c["init_vs_backbone"] <= 1e-4, "exp102: M6 not neutral at initialisation: stop"
    assert _c["film_init_maxabs"] == 0.0 and _c["global_rng_untouched"], "exp102: FiLM not 0 or global RNG moved: stop"
log(f"device {DEV}; parameters {chk['params']}")

DL, TD = torch.utils.data.DataLoader, torch.utils.data.TensorDataset
train_loader = DL(TD(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=a.bs, shuffle=True)
val_loader = DL(TD(torch.from_numpy(x_va), torch.from_numpy(y_va)), batch_size=a.eval_bs, shuffle=False)
opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)


def run_eval(loader):
    model.eval()
    tot, cor, n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEV), yb.to(DEV)
            out = F.log_softmax(model(xb)[1], 1)
            tot += F.nll_loss(out, yb, reduction="sum").item()
            cor += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    return tot / n, 100.0 * cor / n


hist, best, bad, step, stop = [], float("inf"), 0, 0, False
best_state, best_ep = None, 0
for ep in range(1, a.epochs + 1):
    model.train()
    te_ = time.time()
    tl, tc, tn, ol = 0.0, 0, 0, []
    for xb, yb in train_loader:
        xb, yb = xb.to(DEV), yb.to(DEV)
        if a.warmup and step < a.warmup:
            for g in opt.param_groups:
                g["lr"] = a.lr * (step + 1) / a.warmup
        opt.zero_grad(set_to_none=True)
        out = F.log_softmax(model(xb)[1], 1)
        loss = F.nll_loss(out, yb)
        if a.label_smooth:
            loss = loss + a.label_smooth * (-(out.mean(1)).mean() - F.nll_loss(out, yb))
        if a.arm == "P" and a.orbit_loss == "sup":   # small_run25 / 30 orbit_extra, "sup"
            lb = F.log_softmax(model.branch_logits, -1)
            nll_b = -lb.gather(2, yb[:, None, None].expand(-1, lb.shape[1], 1)).mean()
            reg = ((1.0 - a.label_smooth) * nll_b + a.label_smooth * (-(lb.mean(-1)).mean())) if a.label_smooth else nll_b
            ol.append(float(reg))
            loss = loss + a.orbit_lambda * reg
        if a.arm == "P" and a.orbit_sd:
            lb0 = F.log_softmax(model.branch_logits[:, 0, :], -1)
            od0 = out.detach()
            loss = loss + a.orbit_sd * (od0.exp() * (od0 - lb0)).sum(-1).mean()
        loss.backward()
        opt.step()
        step += 1
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite loss at step {step}")
        tl += loss.item() * len(yb)
        tc += (out.argmax(1) == yb).sum().item()
        tn += len(yb)
        if a.max_steps and step >= a.max_steps:
            stop = True
            break
    vl, va = run_eval(val_loader)
    lr_now = opt.param_groups[0]["lr"]
    if step >= a.warmup:
        sched.step(vl)
    hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va, lr=lr_now,
                     orbit=float(np.mean(ol)) if ol else None, sec=time.time() - te_))
    msg = f"ep {ep} train {tl / tn:.4f} / {100 * tc / tn:.2f}%  val {vl:.4f} / {va:.2f}%  lr {lr_now:.2e}"
    if vl < best:
        best, bad, best_ep = vl, 0, ep
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        msg += "  * best"
    else:
        bad += 1
    log(msg)
    if stop or bad >= a.patience:
        log(f"stop at epoch {ep} ({'max_steps' if stop else 'early stopping'}), best val loss {best:.4f} (epoch {best_ep})")
        break

assert best_state is not None, "validation loss never finite"
model.load_state_dict(best_state)
model.eval()


def predict(x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            out.append(torch.softmax(model(torch.from_numpy(x[i:i + a.eval_bs]).to(DEV))[1], 1).cpu().numpy())
    return np.concatenate(out)


def predict_c0(x):
    if a.arm != "P" or a.cfob:
        return predict(x)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            xb = torch.from_numpy(x[i:i + a.eval_bs]).to(DEV)
            Z = spec80_fn(xb)
            S0 = torch.stack([Z.real, Z.imag], 1).to(xb.dtype)
            o0 = model.head(model.drop(model.body(S0)))
            out.append(torch.softmax(o0, 1).cpu().numpy())
    return np.concatenate(out)


res, probs = {}, {}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_zc = lambda v: np.asarray(v[:, 0], np.float64) + 1j * np.asarray(v[:, 1], np.float64)
if a.m7:   # experiment 110: M7 is fitted on the training windows; nothing of the network changes
    import m7_inv as M7  # noqa: E402
    _m7 = M7.fit(M7.band_features(_zc(x_tr)), y_tr, NC)
    chk["exp110"] = dict(n_fit=int(len(y_tr)), parameters=int(M7.n_parameters(NC)), a=1.0)
if a.m7v2:   # experiment 114: M7' + counterfactual stability u(x) + single-pass copy-0
    import m7_inv2 as M72  # noqa: E402
    _m7v2 = M72.fit(_zc(x_tr), y_tr, NC, u_tr=u_tr)
    chk["exp114_m7v2"] = dict(n_fit=int(len(y_tr)), k_rx=int(K_TR), parameters=int(M72.n_parameters(NC)), eps=0.05, gamma=4.0)


def m7_eval(key, pkey, xt, yt, pr):
    """experiment 110: adds the fused results of one test set"""
    sf = M7.fuse(pr, M7.evidence(M7.band_features(_zc(xt)), _m7))
    pf = sf.argmax(1)
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (yt, pf), 1)
    res[key].update(m7_acc=float(100 * (pf == yt).mean()), m7_per_class={f"dev{DEVS[c]}": float(100 * cm[c, c] / cm[c].sum()) for c in range(NC)},
                    m7_confusion=cm.tolist())
    sf = np.exp(sf - sf.max(1, keepdims=True))
    probs[f"m7_{pkey}"] = (sf / sf.sum(1, keepdims=True)).astype(np.float16)


def m7v2_eval(key, pkey, xt, yt, pr):
    """experiment 114: adds M7', counterfactual fusion, u=1 fusion, and single-pass copy-0 results"""
    prc = predict(M72.derotate_x_np(xt, _m7v2["cal"]))
    pr0 = predict_c0(xt)
    ev2 = M72.evidence(_zc(xt), _m7v2)
    sf2 = M72.fuse(pr, ev2, p_cfr=prc, k_rx=K_TR, eps=0.05)
    sf2_u1 = M72.fuse(pr, ev2, p_cfr=None, k_rx=K_TR, eps=0.05)
    sf2_c0 = M72.fuse(pr0, ev2, p_cfr=None, k_rx=K_TR, eps=0.05)
    res[key].update(
        m7v2_acc=float(100 * (sf2.argmax(1) == yt).mean()),
        m7v2_u1_acc=float(100 * (sf2_u1.argmax(1) == yt).mean()),
        m7v2_alone_acc=float(100 * (ev2.argmax(1) == yt).mean()),
        cfr_acc=float(100 * (prc.argmax(1) == yt).mean()),
        c0_acc=float(100 * (pr0.argmax(1) == yt).mean()),
        c0_m7v2_acc=float(100 * (sf2_c0.argmax(1) == yt).mean()),
    )
    sfe = np.exp(sf2 - sf2.max(1, keepdims=True))
    probs[f"m7v2_{pkey}"] = (sfe / sfe.sum(1, keepdims=True)).astype(np.float16)
    probs[f"cfr_{pkey}"] = prc.astype(np.float16)
    probs[f"c0_{pkey}"] = pr0.astype(np.float16)


for r in RXS:
    xt, yt = TEST[r]
    pr = predict(xt)
    pred = pr.argmax(1)
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (yt, pred), 1)
    res[str(r)] = dict(kind="same_rx" if r in TRS else "cross_rx", n=int(len(yt)),
                       acc=float(100 * (pred == yt).mean()),
                       per_class={f"dev{DEVS[c]}": float(100 * cm[c, c] / cm[c].sum()) for c in range(NC)},
                       confusion=cm.tolist())
    probs[f"rx{r}"] = pr.astype(np.float16)
    probs[f"y_rx{r}"] = yt.astype(np.int8)
    log(f"test rx{r} ({res[str(r)]['kind']}): {res[str(r)]['acc']:.2f}%")
    if a.m7:
        m7_eval(str(r), f"rx{r}", xt, yt, pr)
    if a.m7v2:
        m7v2_eval(str(r), f"rx{r}", xt, yt, pr)
for r in TESTX:   # experiment 106: the second scenario, every receiver
    xt, yt = TESTX[r]
    pr = predict(xt)
    pred = pr.argmax(1)
    cm = np.zeros((NC, NC), int)
    np.add.at(cm, (yt, pred), 1)
    res[f"x{r}"] = dict(kind="extra_same_rx" if r == a.train_rx else "extra_diff_rx", n=int(len(yt)),
                        acc=float(100 * (pred == yt).mean()),
                        per_class={f"dev{DEVS[c]}": float(100 * cm[c, c] / cm[c].sum()) for c in range(NC)},
                        confusion=cm.tolist())
    probs[f"x_rx{r}"] = pr.astype(np.float16)
    probs[f"y_x_rx{r}"] = yt.astype(np.int8)
    _rx = res[f"x{r}"]
    log(f"extra scenario, test rx{r} ({_rx['kind']}): {_rx['acc']:.2f}%")
    if a.m7:
        m7_eval(f"x{r}", f"x_rx{r}", xt, yt, pr)
    if a.m7v2:
        m7v2_eval(f"x{r}", f"x_rx{r}", xt, yt, pr)
for _enm, _TXD in TESTXS.items():
    for r in RXS:
        xt, yt = _TXD[r]
        pr = predict(xt)
        pred = pr.argmax(1)
        cm = np.zeros((NC, NC), int)
        np.add.at(cm, (yt, pred), 1)
        _ekey = f"{_enm}_{r}"
        res[_ekey] = dict(kind="extra_same_rx" if r == a.train_rx else "extra_diff_rx", n=int(len(yt)),
                          acc=float(100 * (pred == yt).mean()),
                          per_class={f"dev{DEVS[c]}": float(100 * cm[c, c] / cm[c].sum()) for c in range(NC)},
                          confusion=cm.tolist())
        probs[f"{_enm}_rx{r}"] = pr.astype(np.float16)
        probs[f"y_{_enm}_rx{r}"] = yt.astype(np.int8)
        if a.m7:
            m7_eval(_ekey, f"{_enm}_rx{r}", xt, yt, pr)
        if a.m7v2:
            m7v2_eval(_ekey, f"{_enm}_rx{r}", xt, yt, pr)
cross = [res[str(r)]["acc"] for r in RXS if r not in TRS]
log(f"mean over the {len(cross)} other receivers: {np.mean(cross):.2f}%")
if a.m7:
    log(f"mean over the {len(cross)} other receivers with M7: {np.mean([res[str(r)]['m7_acc'] for r in RXS if r not in TRS]):.2f}%")
if a.m7v2:
    log(f"mean over the {len(cross)} other receivers with M7': {np.mean([res[str(r)]['m7v2_acc'] for r in RXS if r not in TRS]):.2f}%")
out = dict(tag=TAG, args=vars(a), protocol="WiFi_RFFI, authors' split (wifirffi_run.py header; wifirffi_run7.py: --devs, short cells, --extra_data)",
           devices=DEVS, train_rxs=TRS, best_epoch=best_ep, steps=step, results=res, mean_cross_rx=float(np.mean(cross)),
           checks=chk, hist=hist, seconds=time.time() - t0, sr25_md5=md5(a.sr25), script_md5=md5(os.path.abspath(__file__)),
           sr26_md5=md5(a.sr26) if a.cfob else None)
if a.workdir:
    np.savez_compressed(os.path.join(a.workdir, f"probs_{TAG}.npz"), **probs)
    json.dump(out, open(jpath, "w"), indent=1)
    log(f"wrote {jpath}")
print("WIFIRFFI_DONE", flush=True)
