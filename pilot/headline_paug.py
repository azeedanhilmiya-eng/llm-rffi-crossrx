"""Report headline (11-26, user: "我们的方法就是第二个模型改进后的"): full method = B +2t + P-aug, seed 2023, ManyRx 4 folds,
against each baseline's OWN method (plain reading, seed 2023). Same readings as paug_eval.py (copied, unchanged).
Also: error decomposition by window type for the full method, and per-transmitter CR -> CRD loss.
Paired bootstrap over the 32 test receivers (5000 resamples, seed 0). Descriptive; not a pre-registered criterion
(exp 19 registered the same comparison for the P version).
usage (in results/4090): python3 ../../headline_paug.py --out night_1124/headline_paug.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--B", default="fsrB/fresh_B_r{r}.npz")
ap.add_argument("--Q", default="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
ap.add_argument("--BL", default="night_1124/manyrx_s2023/{m}_s2023_r{r}.npz")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU, FOLDS = 0.5, 10.0, [0, 1, 2, 3]
BLS = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}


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


OK, RX, TYP, Y = {}, {}, {}, {}
for r in FOLDS:
    B, Q = np.load(a.B.format(r=r)), np.load(a.Q.format(r=r))
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
    for st in ("CR", "CRD"):
        y = B[f"{st}_y"].astype(int)
        c, D, fl = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < TAU
        TYP[(st, r)] = {"aligned": (c == 0) & ~fl, "late": (c == 1) & (D > 0) & ~fl, "trunc": (c == 1) & (D < 0) & ~fl, "bad": fl}
        Y[(st, r)] = y
        OK[(st, r, "ours")] = full(B, f, Q, st) == y
        OK[(st, r, "B")] = B[f"{st}_probs"].argmax(1) == y
        for name, m in BLS.items():
            Z = np.load(a.BL.format(m=m, r=r))
            for fld in ("y", "unit", "k"):
                assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (name, r, st, fld)
            OK[(st, r, name)] = Z[f"{st}_probs"].argmax(1) == y
        RX[(st, r)] = r * 100 + B[f"{st}_unit"].astype(int) // 10


def boot(st, k1, k2):
    o1 = np.concatenate([OK[(st, r, k1)] for r in FOLDS]); o2 = np.concatenate([OK[(st, r, k2)] for r in FOLDS])
    rx = np.concatenate([RX[(st, r)] for r in FOLDS])
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)))


O = dict(args=vars(a), acc={}, cmp={}, err={}, tx={})
for st in ("CR", "CRD"):
    for k in ["ours", "B"] + list(BLS):
        O["acc"][f"{st}|{k}"] = float(np.mean([100 * OK[(st, r, k)].mean() for r in FOLDS]))
    for name in BLS:
        O["cmp"][f"{st}|ours - {name}"] = boot(st, "ours", name)
    # error decomposition (pooled packets): share of all errors and points of error per window type
    ok = np.concatenate([OK[(st, r, "ours")] for r in FOLDS])
    n = len(ok)
    for t in ("bad", "aligned", "late", "trunc"):
        m = np.concatenate([TYP[(st, r)][t] for r in FOLDS])
        O["err"][f"{st}|{t}"] = dict(frac=float(100 * m.mean()), acc=float(100 * ok[m].mean()),
                                     err_pts=float(100 * (~ok & m).sum() / n), share=float(100 * (~ok & m).sum() / (~ok).sum()))
    O["err"][f"{st}|total_err_pts"] = float(100 * (~ok).sum() / n)
    y = np.concatenate([Y[(st, r)] for r in FOLDS])
    for t in range(10):
        O["tx"][f"{st}|{t}"] = dict(acc=float(100 * ok[y == t].mean()), err_pts=float(100 * (~ok & (y == t)).sum() / n))
O["tx"]["CR->CRD extra err pts per tx"] = {t: O["tx"][f"CRD|{t}"]["err_pts"] - O["tx"][f"CR|{t}"]["err_pts"] for t in range(10)}
json.dump(O, open(a.out, "w"), indent=1)
for st in ("CR", "CRD"):
    print(st, "  ".join(f"{k} {O['acc'][f'{st}|{k}']:.2f}" for k in ["ours", "B"] + list(BLS)))
    for name in BLS:
        v = O["cmp"][f"{st}|ours - {name}"]
        print(f"    ours - {name:8s} {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  rx +{v['better']}/-{v['worse']}")
    print("    err:", {t: (round(O['err'][f'{st}|{t}']['frac'], 1), round(O['err'][f'{st}|{t}']['acc'], 1),
                        round(O['err'][f'{st}|{t}']['err_pts'], 2), round(O['err'][f'{st}|{t}']['share'])) for t in ("bad", "aligned", "late", "trunc")},
          "total", round(O["err"][f"{st}|total_err_pts"], 2))
x = O["tx"]["CR->CRD extra err pts per tx"]
print("CR->CRD extra error points per tx:", {t: round(v, 2) for t, v in x.items()}, "sum", round(sum(x.values()), 2))
print("tx4 CR / CRD acc:", round(O["tx"]["CR|4"]["acc"], 1), round(O["tx"]["CRD|4"]["acc"], 1),
      "| tx4 share of CRD errors:", round(100 * O["tx"]["CRD|4"]["err_pts"] / O["err"]["CRD|total_err_pts"], 1))
print("->", a.out)
