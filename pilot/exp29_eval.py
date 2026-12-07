"""Experiment 29 verdict (pre-registered in 千问实验记录.md, 2026-11-24): B-aug vs B on all 4 folds, seed 2023.
C1: B-aug X - B X; C2: B-aug +2t+3 - B +2t+3 (new full method - old full method). Paired bootstrap over the 32 test
receivers (5000 resamples, seed 0), CR and CRD. Also reported (no verdict): B-aug X - B +2t ("is it plain
augmentation"), B-aug +2t+3 - B-aug X (what the reading adds after augmentation), B +2t+3 - B X.
Readings as route_eval.py / fsr_txaware.py (same code; fold means are checked against route_eval's json if given).
usage (in results/4090): python3 ../../exp29_eval.py --out night_1124/exp29_r0123.json [--check night_1124/exp32_r0123.json]
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--B", default="fsrB/fresh_B_r{r}.npz")
ap.add_argument("--G", default="night_1124/saug_out/fresh/fresh_saug_r{r}.npz")
ap.add_argument("--P", default="qwen_lm_v9/fresh/fresh_p_r{r}.npz")
ap.add_argument("--check", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU = 0.5, 10.0


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def readings(z, f, LP, st):
    """returns X, +2t, +2t+3 log-scores (as route_eval.readings, plus the +2t reading without P)"""
    LX = lg(z[f"{st}_probs"])
    ri = z[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(z[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (z[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    L2t = LX + np.where((sh & ~skip)[:, None], LR, 0)
    return LX, L2t, L2t + LP


OK, RX = {}, {}
for r in a.folds:
    B, G, P = (np.load(p.format(r=r)) for p in (a.B, a.G, a.P))
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
    for st in ("CR", "CRD"):
        for fld in ("y", "unit", "k", "cls", "D"):
            assert np.array_equal(B[f"{st}_{fld}"], G[f"{st}_{fld}"]), (r, st, fld)
        y = B[f"{st}_y"].astype(int)
        fl = B[f"{st}_snr0"] < TAU
        LP = np.where(fl[:, None], lsm(P[f"{st}_logits"]), 0)
        bx, b2, b3 = readings(B, f, LP, st)
        gx, g2, g3 = readings(G, f, LP, st)
        for k, L in {"B X": bx, "B +2t": b2, "B +2t+3": b3, "B-aug X": gx, "B-aug +2t": g2, "B-aug +2t+3": g3}.items():
            OK.setdefault((st, k), {})[r] = L.argmax(1) == y
        RX.setdefault(st, {})[r] = r * 100 + B[f"{st}_unit"].astype(int) // 10


def boot(st, k1, k2):
    o1 = np.concatenate([OK[(st, k1)][r] for r in a.folds]); o2 = np.concatenate([OK[(st, k2)][r] for r in a.folds])
    rx = np.concatenate([RX[st][r] for r in a.folds])
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)))


CMP = {"C1 B-aug X - B X": ("B-aug X", "B X"), "C2 B-aug +2t+3 - B +2t+3": ("B-aug +2t+3", "B +2t+3"),
       "report: B-aug X - B +2t": ("B-aug X", "B +2t"), "report: B-aug +2t+3 - B-aug X": ("B-aug +2t+3", "B-aug X"),
       "report: B +2t+3 - B X": ("B +2t+3", "B X")}
O = dict(args=vars(a), acc={}, cmp={}, verdict={})
for st in ("CR", "CRD"):
    for (s, k), d in OK.items():
        if s == st:
            O["acc"][f"{st}|{k}"] = {"per_fold": {r: float(100 * d[r].mean()) for r in a.folds},
                                     "fold_mean": float(np.mean([100 * d[r].mean() for r in a.folds]))}
    for name, (k1, k2) in CMP.items():
        O["cmp"][f"{st}|{name}"] = boot(st, k1, k2)
for c in ("C1 B-aug X - B X", "C2 B-aug +2t+3 - B +2t+3"):
    O["verdict"][c] = "pass" if all(O["cmp"][f"{st}|{c}"]["ci"][0] > 0 for st in ("CR", "CRD")) else "fail"
if a.check:
    R = json.load(open(a.check))
    for key, v in R["acc"].items():
        if key in O["acc"]:
            assert abs(v["fold_mean"] - O["acc"][key]["fold_mean"]) < 1e-9, (key, v["fold_mean"], O["acc"][key]["fold_mean"])
    O["checked_against"] = a.check
json.dump(O, open(a.out, "w"), indent=1)
print(f"== experiment 29, folds {a.folds}" + (f" (readings identical to {a.check})" if a.check else ""))
for st in ("CR", "CRD"):
    print(f"  {st}: " + "  ".join(f"{k} {O['acc'][f'{st}|{k}']['fold_mean']:.2f}" for k in ("B X", "B +2t", "B +2t+3", "B-aug X", "B-aug +2t", "B-aug +2t+3")))
    for name in CMP:
        v = O["cmp"][f"{st}|{name}"]
        print(f"      {name:32s} {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  rx +{v['better']}/-{v['worse']} of {v['n_rx']}")
print("  verdicts:", O["verdict"])
print(f"-> {a.out}")
