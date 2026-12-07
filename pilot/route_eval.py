"""Experiment 32 (pre-registered in 千问实验记录.md, 2026-11-24): frame-structure routing between the original B and
B-aug (experiment 29). Numpy only, existing per-packet outputs.
Rule: normal window (resync class 0 and L-STF periodicity SNR >= 10 dB) -> B, plain reading (what the old full method
does on these windows); every other window -> B-aug with the full reading (+2t+3: transmitter-aware re-read, x P on
windows with SNR < 10 dB). f_t and P as in fsr_txaware.py (B's seen_same of the same seed / fold; P of the same seed).
Readings reported per fold and pooled: B X, B +2t+3 (old full method), B-aug X, B-aug +2t+3, route, route-plain
(other windows -> B-aug plain). Paired bootstrap over test receivers: route - B +2t+3, route - B-aug +2t+3.
usage (in results/4090): python3 ../../route_eval.py --folds 0 [1 2 3] --label TEXT --out OUT.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", required=True)
ap.add_argument("--B", default="fsrB/fresh_B_r{r}.npz")
ap.add_argument("--G", default="night_1124/saug_out/fresh/fresh_saug_r{r}.npz")
ap.add_argument("--P", default="qwen_lm_v9/fresh/fresh_p_r{r}.npz")
ap.add_argument("--rule", default="v1", choices=["v1", "bad"], help="v1 = experiment 32; bad = experiment 32b (only SNR < 10 dB windows -> B-aug +2t+3, the rest -> B +2t+3)")
ap.add_argument("--label", default="")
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
    LX = lg(z[f"{st}_probs"])
    ri = z[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(z[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (z[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    L2t = LX + np.where((sh & ~skip)[:, None], LR, 0)
    return LX, L2t + LP


OK, RX = {}, {}
for r in a.folds:
    B, G, P = (np.load(p.format(r=r)) for p in (a.B, a.G, a.P))
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
    for st in ("CR", "CRD"):
        for fld in ("y", "unit", "k", "cls", "D"):
            assert np.array_equal(B[f"{st}_{fld}"], G[f"{st}_{fld}"]), (r, st, fld, "B vs B-aug")
        y = B[f"{st}_y"].astype(int)
        fl = B[f"{st}_snr0"] < TAU
        normal = (B[f"{st}_cls"] == 0) & ~fl
        LP = np.where(fl[:, None], lsm(P[f"{st}_logits"]), 0)
        BX, Bfull = readings(B, f, LP, st)
        GX, Gfull = readings(G, f, LP, st)
        pred = {"B X": BX.argmax(1), "B +2t+3": Bfull.argmax(1), "B-aug X": GX.argmax(1), "B-aug +2t+3": Gfull.argmax(1),
                "route": (np.where(normal, BX.argmax(1), Gfull.argmax(1)) if a.rule == "v1"
                          else np.where(fl, Gfull.argmax(1), Bfull.argmax(1))), "route-plain": np.where(normal, BX.argmax(1), GX.argmax(1))}
        for k, p in pred.items():
            OK.setdefault((st, k), {})[r] = p == y
        RX.setdefault(st, {})[r] = (r * 100 + B[f"{st}_unit"].astype(int) // 10, float(1 - normal.mean()) if a.rule == "v1" else float(fl.mean()))


def boot(st, k1, k2):
    o1 = np.concatenate([OK[(st, k1)][r] for r in a.folds]); o2 = np.concatenate([OK[(st, k2)][r] for r in a.folds])
    rx = np.concatenate([RX[st][r][0] for r in a.folds])
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()))


O = dict(label=a.label, args=vars(a), folds=a.folds, acc={}, cmp={}, routed_share={})
for st in ("CR", "CRD"):
    O["routed_share"][st] = {r: RX[st][r][1] for r in a.folds}
    for (s, k), d in OK.items():
        if s == st:
            O["acc"][f"{st}|{k}"] = {"per_fold": {r: float(100 * d[r].mean()) for r in a.folds},
                                     "fold_mean": float(np.mean([100 * d[r].mean() for r in a.folds]))}
    for k2 in ("B +2t+3", "B-aug +2t+3", "B X"):
        O["cmp"][f"{st}|route - {k2}"] = boot(st, "route", k2)
json.dump(O, open(a.out, "w"), indent=1)
print(f"== {a.label}: folds {a.folds}")
for st in ("CR", "CRD"):
    print(f"  {st}: " + "  ".join(f"{k} {O['acc'][f'{st}|{k}']['fold_mean']:.2f}" for k in ("B X", "B +2t+3", "B-aug X", "B-aug +2t+3", "route-plain", "route"))
          + f"   (windows sent to B-aug {100 * np.mean(list(O['routed_share'][st].values())):.1f} %)")
    for k, v in O["cmp"].items():
        if k.startswith(st + "|"):
            print(f"      {k:28s} {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  rx +{v['better']}/-{v['worse']}")
print(f"-> {a.out}")
