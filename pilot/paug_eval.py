"""Experiment 33, report-only item (pre-registered in 千问实验记录.md, 2026-11-25): P-aug (pretrained) replacing P as
the bad-window partner of the full method (B +2t+3), plus P vs P-aug alone by window type. Numpy only.
Readings as fsr_txaware.py / route_eval.py (f_t from B's seen_same; P multiplies only windows with snr0 < 10 dB).
Paired bootstrap over the test receivers of the given folds (5000 resamples, seed 0).
usage (in results/4090): python3 ../../paug_eval.py --folds 0 1 2 [3] --out night_1124/exp33_paug_partner.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", required=True)
ap.add_argument("--B", default="fsrB/fresh_B_r{r}.npz")
ap.add_argument("--P", default="qwen_lm_v9/fresh/fresh_p_r{r}.npz")
ap.add_argument("--Q", default="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU = 0.5, 10.0


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def full(B, f, PP, st):
    LX = lg(B[f"{st}_probs"])
    ri = B[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    fl = B[f"{st}_snr0"] < TAU
    return (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(PP[f"{st}_logits"]), 0)).argmax(1)


OK, RX, TYP = {}, {}, {}
for r in a.folds:
    B, P, Q = (np.load(p.format(r=r)) for p in (a.B, a.P, a.Q))
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
    for st in ("CR", "CRD"):
        for fld in ("y", "unit", "k"):
            assert np.array_equal(B[f"{st}_{fld}"], P[f"{st}_{fld}"]) and np.array_equal(B[f"{st}_{fld}"], Q[f"{st}_{fld}"]), (r, st, fld)
        y = B[f"{st}_y"].astype(int)
        c = B[f"{st}_cls"].astype(int)
        D = B[f"{st}_D"].astype(int)
        fl = B[f"{st}_snr0"] < TAU
        TYP[(st, r)] = {"aligned": (c == 0) & ~fl, "late": (c == 1) & (D > 0) & ~fl, "trunc": (c == 1) & (D < 0) & ~fl,
                        "bad": fl, "all": np.ones(len(y), bool)}
        OK[(st, r, "P alone")] = P[f"{st}_logits"].argmax(1) == y
        OK[(st, r, "P-aug alone")] = Q[f"{st}_logits"].argmax(1) == y
        OK[(st, r, "full (P)")] = full(B, f, P, st) == y
        OK[(st, r, "full (P-aug)")] = full(B, f, Q, st) == y
        RX[(st, r)] = r * 100 + B[f"{st}_unit"].astype(int) // 10


def boot(st, k1, k2):
    o1 = np.concatenate([OK[(st, r, k1)] for r in a.folds]); o2 = np.concatenate([OK[(st, r, k2)] for r in a.folds])
    rx = np.concatenate([RX[(st, r)] for r in a.folds])
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)))


O = dict(folds=a.folds, args=vars(a), acc={}, cmp={})
print(f"== experiment 33 partner check, folds {a.folds} (pretrained P-aug)")
for st in ("CR", "CRD"):
    for k in ("P alone", "P-aug alone", "full (P)", "full (P-aug)"):
        for t in ("all", "bad", "aligned", "late", "trunc"):
            pf = {r: float(100 * OK[(st, r, k)][TYP[(st, r)][t]].mean()) for r in a.folds}
            O["acc"][f"{st}|{k}|{t}"] = dict(per_fold=pf, fold_mean=float(np.mean(list(pf.values()))))
    print(f"  {st}:")
    for k in ("P alone", "P-aug alone", "full (P)", "full (P-aug)"):
        print(f"    {k:13s} " + "  ".join(f"{t} {O['acc'][f'{st}|{k}|{t}']['fold_mean']:6.2f}" for t in ("all", "bad", "aligned", "trunc"))
              + "   per fold all " + " / ".join(f"{v:.2f}" for v in O["acc"][f"{st}|{k}|all"]["per_fold"].values()))
    O["cmp"][f"{st}|full (P-aug) - full (P)"] = v = boot(st, "full (P-aug)", "full (P)")
    print(f"    full (P-aug) - full (P): {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  rx +{v['better']}/-{v['worse']} of {v['n_rx']}")
json.dump(O, open(a.out, "w"), indent=1)
print(f"-> {a.out}")
