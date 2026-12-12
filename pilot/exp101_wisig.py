"""exp101_wisig.py (2026-12-08, experiment 101, registered before computing; = exp100_wisig.py plus sig'(s) of cfo_cal2.py).
Experiment 100's evaluation (hierarchical drift evidence dmc_h, drift box A) recomputed unchanged, plus A' and H' that use the
per-bin CFO spread sig'(s) without cfo_shrink's monotone constraint. Inference only, on a CFO-removed small_run25 run.
Windows rebuilt exactly as small_run25 evaluates them (labels / units asserted against the probs file; backbone accuracy
asserted against the run json). CFO and lag-20 SNR from the ORIGINAL windows (cfo_shrink.feats). Training statistics from
the training windows only (training receivers x days 1-2 minus the validation split).
Guard (registered): if every non-lowest bin of sig' is within 10 % of the monotone sig of the same bin, "moot" = true.
usage: python exp101_wisig.py --code IB-RFF --dataset ManyRx --round r --seed 2023 --run_json J --probs P --out O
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
import dmc_h as DH  # noqa: E402
import cfo_cal2 as C2  # noqa: E402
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
Hm = DH.fit(wt[tm & (st >= 3)], yt[tm & (st >= 3)], uid_all[tm & (st >= 3)], TX)   # reliable training windows only
assert Hm is not None, "fewer than 4 training units: stop"
CAL2 = C2.calibrate(wt[tm], st[tm], yt[tm], uid_all[tm])
assert np.allclose(CAL2["s_b"], CAL["s_b"]), "bins differ between the two calibrations: stop"
moot = bool(np.all(np.abs(CAL2["sig_b"][1:] - CAL["sig_b"][1:]) <= 0.1 * CAL["sig_b"][1:]))
print("sig' per bin (s dB: kHz):", " ".join(f"{a:.2f}:{b:.2f}" for a, b in zip(CAL2["s_b"], CAL2["sig_b"])), flush=True)
print("monotone sig per bin   :", " ".join(f"{b:.2f}" for b in CAL["sig_b"]), "| moot", moot, flush=True)
sets = {"seen_same": (wt[vidx], st[vidx], yt[vidx], uid_all[vidx])}
for c, rxs, days in (("seen_d34", rx_train, (3, 4)), ("CR", rx_test, (1, 2)), ("CRD", rx_test, (3, 4))):
    us = [(r, d) for r in rxs for d in days]
    sets[c] = (np.concatenate([Wc[u] for u in us]), np.concatenate([Sc[u] for u in us]), np.concatenate([U[u][0] for u in us]),
               np.concatenate([np.full(len(U[u][0]), U[u][1]) for u in us]))
Z = np.load(a.probs)
jc = list(json.load(open(a.run_json))["res"].values())[0]["cond"]
res = dict(params=dict(D=D, tau_rx=Hm["tau_rx"], tau_c=Hm["tau_c"].tolist(), mu_h=Hm["mu"].tolist(), mu0=mu0.tolist(), mu_p=CAL["mu_p"], sig_p=CAL["sig_p"], sig_b=CAL["sig_b"].tolist(),
                       s_b=CAL["s_b"].tolist(), eps=EM.EPS, iters=EM.ITERS, sig2_b=CAL2["sig_b"].tolist(), moot=moot), cond={})
for ci, c in enumerate(CONDS):
    m = Z["cond"] == ci
    w, s, y, uid = sets[c]
    assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), uid.astype(int)), f"{c}: windows differ: stop"
    lp_all = np.log(np.maximum(Z["probs"][m].astype(np.float64), 1e-12))
    base = 100 * np.mean(lp_all.argmax(1) == y)
    assert abs(base - jc[c]["overall"]["all"]) < 0.02, f"{c}: backbone {base} != json {jc[c]['overall']['all']}: stop"
    sig = np.interp(s, CAL["s_b"], CAL["sig_b"])
    pa = EM.box_score(lp_all, w, sig, mu0, D).argmax(1)
    ph = (lp_all + DH.evidence(w, sig, Hm)).argmax(1)
    sig2 = C2.sig(s, CAL2)
    pa2 = EM.box_score(lp_all, w, sig2, mu0, D).argmax(1)
    ph2 = (lp_all + DH.evidence(w, sig2, Hm)).argmax(1)
    acc = lambda p: float(100 * np.mean(p == y))
    res["cond"][c] = dict(n=int(m.sum()), backbone=float(base), A=acc(pa), H=acc(ph), A2=acc(pa2), H2=acc(ph2),
                          per_tx_H2=[float(100 * np.mean(ph2[y == k] == k)) for k in range(TX)],
                          per_tx_H=[float(100 * np.mean(ph[y == k] == k)) for k in range(TX)],
                          per_tx_backbone=[float(100 * np.mean(lp_all.argmax(1)[y == k] == k)) for k in range(TX)])
    r_ = res["cond"][c]
    print(f"{c}: backbone {base:.2f}  A {r_['A']:.2f}  H {r_['H']:.2f}  A' {r_['A2']:.2f}  H' {r_['H2']:.2f}", flush=True)
print(f"D {D:.2f} kHz; tau_rx {Hm['tau_rx']:.2f}; tau_c {np.round(Hm['tau_c'], 2).tolist()}", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("EXP101_DONE", flush=True)
