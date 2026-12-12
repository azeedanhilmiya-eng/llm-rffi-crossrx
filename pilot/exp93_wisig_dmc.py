"""exp93_wisig_dmc.py (2026-12-08, experiment 93: exp92_wisig_dmc.py with D = D_train when >= 2 training units; exp92: per-window CFO noise level; registered in 千问实验记录.md before computing). Heavy-tailed DMC
(dmc.py, fixed rules) on top of a CFO-removed WiSig run of small_run25 (wisig_cfr_run2.py), evaluated on the same windows.
- Windows are rebuilt exactly as small_run25 evaluates them (authors' load_single_dataset, units in the same order; the
  seen_same set = the validation split of the training units, train_test_split(test_size 0.3, random_state = seed)); labels
  and unit ids are asserted equal to the probs file. CFOs come from the ORIGINAL (not derotated) windows, v2 estimator.
- Training statistics (mu_c, s, D_train) from the training windows only (training receivers x days 1-2, minus the
  validation split); carrier 2.462 GHz assumed for WiSig (D_prior = 12.3 kHz).
- Also recomputes the backbone-only accuracy from the probs file and asserts it equals the run's json (sanity).
usage: python exp91_wisig_dmc.py --code IB-RFF --dataset ManyRx --round 0 --seed 2023 --run_json J --probs P --out O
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
ap.add_argument("--carrier", type=float, default=2.462e9)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, a.code)
import dmc2 as dmc  # noqa: E402
import diag_fan_errors as dfe  # noqa: E402
_saved = sys.argv
sys.argv = ["main.py"]
import main  # noqa: E402
sys.argv = _saved
from utils.load_data import load_single_dataset  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

TX, RX = (10, 32) if a.dataset == "ManyRx" else (6, 12)
rx_train, rx_test = main.split_receivers(RX, 4, a.round)
CONDS = ("seen_same", "seen_d34", "CR", "CRD")
U, Wc, Cc = {}, {}, {}
for r in range(RX):
    for d in (1, 2, 3, 4):
        x, y = load_single_dataset(a.dataset, r, d, TX, "non_equalized")[:2]
        U[r, d] = (np.asarray(y), r * 10 + d)
        z = x[:, 0].astype(np.float64) + 1j * x[:, 1].astype(np.float64)
        Wc[r, d], Cc[r, d] = dmc.cfo_and_crlb(z)
tr_units = [(r, d) for r in rx_train for d in (1, 2)]
uid_all = np.concatenate([np.full(len(U[u][0]), U[u][1]) for u in tr_units])
_, vidx = train_test_split(np.arange(len(uid_all)), test_size=0.3, random_state=a.seed)
tmask = np.ones(len(uid_all), bool)
tmask[vidx] = False
wt = np.concatenate([Wc[u] for u in tr_units])
ct = np.concatenate([Cc[u] for u in tr_units])
yt = np.concatenate([U[u][0] for u in tr_units])
P = dmc.fit(wt[tmask], ct[tmask], yt[tmask], uid_all[tmask], TX, a.carrier)
if len(np.unique(uid_all[tmask])) >= 2:   # experiment 93: D from the training data when it can be measured
    P["D"] = P["D_train"]
sets = {"seen_same": (wt[vidx], ct[vidx], yt[vidx], uid_all[vidx])}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    sets[c] = (np.concatenate([Wc[u] for u in us]), np.concatenate([Cc[u] for u in us]), np.concatenate([U[u][0] for u in us]),
               np.concatenate([np.full(len(U[u][0]), U[u][1]) for u in us]))
Z = np.load(a.probs)
J = json.load(open(a.run_json))
jc = list(J["res"].values())[0]["cond"]
res = dict(params=dict(kappa=P["kappa"], D=P["D"], D_train=P["D_train"], D_prior=P["D_prior"], eps=dmc.EPS, W=dmc.W_KHZ,
                       mu=[float(v) for v in P["mu"]]), cond={})
for ci, c in enumerate(CONDS):
    m = Z["cond"] == ci
    w, cc, y, uid = sets[c]
    assert np.array_equal(Z["label"][m].astype(int), y.astype(int)) and np.array_equal(Z["unit"][m].astype(int), uid.astype(int)), \
        f"{c}: windows differ from the probs file: stop"
    lp = np.log(np.maximum(Z["probs"][m].astype(np.float64), 1e-12))
    base = 100 * np.mean(lp.argmax(1) == y)
    assert abs(base - jc[c]["overall"]["all"]) < 0.02, f"{c}: backbone accuracy {base} != json {jc[c]['overall']['all']}: stop"
    ev = dmc.evidence(w, cc, P)
    pred = (lp + ev).argmax(1)
    acc = 100 * np.mean(pred == y)
    res["cond"][c] = dict(n=int(m.sum()), backbone=float(base), dmc=float(acc),
                          by_model_backbone=dfe.by_model(lp.argmax(1) == y, uid), by_model_dmc=dfe.by_model(pred == y, uid),
                          s_median_khz=float(np.median(P["kappa"] * cc)))
    print(f"{c}: backbone {base:.2f}  +DMC {acc:.2f}", flush=True)
print("params", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["params"].items() if k != "mu"}, flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("EXP93_DMC_DONE", flush=True)
