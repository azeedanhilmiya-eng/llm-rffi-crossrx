"""exp99_wisig.py (2026-12-08, experiment 99, registered before computing; copy of exp98_wisig.py with em_match).
Session-wise CFO anchors by clustering + one-to-one assignment (em_match.py) on WiSig, offline, on top of a CFO-removed small_run25 run (experiment 89 / 93 backbones, wisig_cfr_run2).
Windows rebuilt exactly as small_run25 evaluates them (labels / units asserted against the probs file; backbone accuracy
asserted against the run json). CFO and lag-20 SNR from the ORIGINAL windows (cfo_shrink.feats).
Training statistics from the training windows only (training receivers x days 1-2 minus the validation split):
mu0 = median CFO per transmitter; cfo_shrink calibration sig(s); D = D_train (95th percentile over (unit, class) of
|group median - mu0|), experiment 93's rule (>= 2 training units).
Session = one (receiver, day) unit of the evaluated set (unlabeled). Variants per condition: none (backbone), A = drift-box
evidence with train anchors (sig(s)), EM = em_anchor on the unit's windows.
usage: python exp98_wisig.py --code IB-RFF --dataset ManyRx --round r --seed 2023 --run_json J --probs P --out O
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--code", required=True)
ap.add_argument("--dataset", default="ManyRx", choices=["ManyRx", "ManySig"])
ap.add_argument("--round", type=int, required=True)
ap.add_argument("--seed", type=int, default=2023)
ap.add_argument("--run_json", required=True)
ap.add_argument("--probs", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, a.code)
import cfo_shrink as CS  # noqa: E402
import em_anchor as EM  # noqa: E402
import em_match as MT  # noqa: E402
_saved = sys.argv
sys.argv = ["main.py"]
import main  # noqa: E402
sys.argv = _saved
from utils.load_data import load_single_dataset  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
CONDS = ("seen_same", "seen_d34", "CR", "CRD")
U, Wc, Sc = {}, {}, {}
for r in range(RX):
    for d in (1, 2, 3, 4):
        x, y = load_single_dataset(a.dataset, r, d, TX, "non_equalized")[:2]
        U[r, d] = (np.asarray(y).astype(int), r * 10 + d)
        Wc[r, d], Sc[r, d] = CS.feats(x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64))
tr_units = [(r, d) for r in rx_train for d in (1, 2)]
uid_all = np.concatenate([np.full(len(U[u][0]), U[u][1]) for u in tr_units])
_, vidx = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=a.seed)
tm = np.ones(len(uid_all), bool)
tm[vidx] = False
wt = np.concatenate([Wc[u] for u in tr_units])
st = np.concatenate([Sc[u] for u in tr_units])
yt = np.concatenate([U[u][0] for u in tr_units])
mu0 = np.array([np.median(wt[tm & (yt == k)]) for k in range(TX)])
CAL = CS.calibrate(wt[tm], st[tm], yt[tm], uid_all[tm])
devs = []
for u in np.unique(uid_all[tm]):
    for k in range(TX):
        g = wt[tm & (uid_all == u) & (yt == k)]
        if len(g) >= 5:
            devs.append(abs(np.median(g) - mu0[k]))
D = float(np.percentile(devs, 95))
sets = {"seen_same": (wt[vidx], st[vidx], yt[vidx], uid_all[vidx])}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    sets[c] = (np.concatenate([Wc[u] for u in us]), np.concatenate([Sc[u] for u in us]), np.concatenate([U[u][0] for u in us]),
               np.concatenate([np.full(len(U[u][0]), U[u][1]) for u in us]))
Z = np.load(a.probs)
jc = list(json.load(open(a.run_json))["res"].values())[0]["cond"]
res = dict(params=dict(D=D, mu0=mu0.tolist(), mu_p=CAL["mu_p"], sig_p=CAL["sig_p"], sig_b=CAL["sig_b"].tolist(),
                       s_b=CAL["s_b"].tolist(), eps=EM.EPS, iters=EM.ITERS), cond={})
for ci, c in enumerate(CONDS):
    m = Z["cond"] == ci
    w, s, y, uid = sets[c]
    assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), uid.astype(int)), f"{c}: windows differ: stop"
    lp_all = np.log(np.maximum(Z["probs"][m].astype(np.float64), 1e-12))
    base = 100 * np.mean(lp_all.argmax(1) == y)
    assert abs(base - jc[c]["overall"]["all"]) < 0.02, f"{c}: backbone {base} != json {jc[c]['overall']['all']}: stop"
    if c == "seen_same":   # validation windows of the training units: not a test session; report the backbone and A only
        sig = np.interp(s, CAL["s_b"], CAL["sig_b"])
        pa = EM.box_score(lp_all, w, sig, mu0, D).argmax(1)
        res["cond"][c] = dict(n=int(m.sum()), backbone=float(base), A=float(100 * np.mean(pa == y)), MATCH=None)
        print(f"{c}: backbone {base:.2f}  A {res['cond'][c]['A']:.2f}", flush=True)
        continue
    pa, pe = np.zeros(len(y), int), np.zeros(len(y), int)
    shifts = []
    for u in np.unique(uid):
        k = uid == u
        sig = np.interp(s[k], CAL["s_b"], CAL["sig_b"])
        pa[k] = EM.box_score(lp_all[k], w[k], sig, mu0, D).argmax(1)
        sc, mu, nm = MT.match_score(lp_all[k], w[k], sig, mu0, D)
        pe[k] = sc.argmax(1)
        shifts.append(np.array([nm]))
    sh = np.concatenate(shifts)
    res["cond"][c] = dict(n=int(m.sum()), backbone=float(base), A=float(100 * np.mean(pa == y)), MATCH=float(100 * np.mean(pe == y)),
                          matched_mean=float(np.mean(sh)))
    print(f"{c}: backbone {base:.2f}  A {res['cond'][c]['A']:.2f}  MATCH {res['cond'][c]['MATCH']:.2f}  "
          f"(matched devices per session {np.mean(sh):.2f} / {TX})", flush=True)
print(f"D {D:.2f} kHz", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("EXP99_DONE", flush=True)
