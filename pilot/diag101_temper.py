"""diag101_temper.py (2026-12-08, diagnostic after experiment 101; no training; recorded as a diagnostic, not a method).
Is the remaining CRD gap of CFO-removed B2 + H' caused by an over-confident waveform backbone? On one CFO-removed small_run25
run (windows rebuilt as exp101_wisig.py, same assertions): (1) for windows that B2 + H' gets wrong, the backbone margin
lp[pred] - lp[true] against the evidence margin E[true] - E[pred] (H' evidence), per condition and for transmitters 2 / 4;
(2) accuracy of lp / T + E for T in 1, 1.5, 2, 3, 5 (tempering the backbone), per condition. Test labels are used only to score.
usage: python diag101_temper.py --code IB-RFF --dataset ManyRx --round r --seed 2023 --run_json J --probs P --out O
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
CAL2 = C2.calibrate(wt[tm], st[tm], yt[tm], uid_all[tm])
TS = (1.0, 1.5, 2.0, 3.0, 5.0)
res = dict(T=list(TS), cond={})
for ci, c in enumerate(CONDS):
    m = Z["cond"] == ci
    w, s, y, uid = sets[c]
    assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), uid.astype(int)), f"{c}: windows differ: stop"
    lp = np.log(np.maximum(Z["probs"][m].astype(np.float64), 1e-12))
    base = 100 * np.mean(lp.argmax(1) == y)
    assert abs(base - jc[c]["overall"]["all"]) < 0.02, f"{c}: backbone {base} != json: stop"
    E = DH.evidence(w, C2.sig(s, CAL2), Hm)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))      # renormalise
    pred = (lp + E).argmax(1)
    bad = pred != y
    i = np.arange(len(y))
    mb = lp[i, pred] - lp[i, y]
    me = E[i, y] - E[i, pred]
    out = dict(acc={str(T): float(100 * np.mean(((lp / T) + E).argmax(1) == y)) for T in TS}, n=int(len(y)))
    for nm, k in (("all", bad), ("tx2", bad & (y == 2)), ("tx4", bad & (y == 4))):
        out[nm] = dict(n_wrong=int(k.sum()), mb_med=float(np.median(mb[k])) if k.any() else None,
                       me_med=float(np.median(me[k])) if k.any() else None,
                       frac_mb_gt5=float(np.mean(mb[k] > 5)) if k.any() else None,
                       pred_hist=np.bincount(pred[k], minlength=TX).tolist())
    res["cond"][c] = out
    print(f"{c}: acc by T " + " ".join(f"{T}:{out['acc'][str(T)]:.2f}" for T in TS) +
          f" | wrong {out['all']['n_wrong']}: backbone margin med {out['all']['mb_med']:.1f}, evidence margin med {out['all']['me_med']:.1f}, "
          f"margin>5 {100 * out['all']['frac_mb_gt5']:.0f}% | tx4 wrong {out['tx4']['n_wrong']} (mb {out['tx4']['mb_med'] if out['tx4']['mb_med'] is None else round(out['tx4']['mb_med'], 1)}, "
          f"me {out['tx4']['me_med'] if out['tx4']['me_med'] is None else round(out['tx4']['me_med'], 1)}, to {out['tx4']['pred_hist']})", flush=True)
json.dump(res, open(a.out, "w"), indent=1)
print("DIAG101_DONE", flush=True)
