"""Exploratory (NOT registered; 11-30, user "研究一下到底有没有合适的方法" = can the two readers become one model?).
ManyRx seed 2023 only (the only seed with the 4-teacher distilled model KD, experiment 10). Readings copied from
exp38_eval.py (lg / lsm / full / plus2t; f_t from the detector fields of seen_same, as there):
  KD          : the distilled single model, read once
  KD+2t       : the SAME single model, misaligned windows read twice (frame-structure reading)   <- one model
  KD+2t+Paug  : + P-aug on bad windows (two models)
  ours        : B + 2t + P-aug (the main method, two models)
  B+2t        : B + 2t (one model, no time reader)
Paired bootstrap over the 32 test receivers (5000 resamples, RandomState(0)), as exp38_eval.py's boot_d.
usage (in results/4090): python3 ../../single_model_explore.py
"""
import numpy as np
THR, TAU, FOLDS = 0.5, 10.0, [0, 1, 2, 3]
BLS = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}
lg = lambda p: np.log(np.maximum(p.astype(np.float64), 1e-30))
def lsm(z):
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def read(M, f, PP, st, use_rs=True, use_p=True):
    LX = lg(M[f"{st}_probs"]); ri = M[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX); LR[ri] = lg(M[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool); sh[ri] = True
    skip = sh & (M[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    out = LX + (np.where((sh & ~skip)[:, None], LR, 0) if use_rs else 0)
    if use_p:
        out = out + np.where((M[f"{st}_snr0"] < TAU)[:, None], lsm(PP[f"{st}_logits"]), 0)
    return out.argmax(1)
def boot_d(d):
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return 100 * d[:, 1].sum() / d[:, 0].sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d[:, 1] > 0).sum()), int((d[:, 1] < 0).sum())
OK, RX = {}, {}
for st in ("CR", "CRD"):
    for r in FOLDS:
        B = np.load(f"fsrB/fresh_B_r{r}.npz"); K = np.load(f"qwen_lm_v9/fresh/fresh_kd_r{r}.npz")
        Q = np.load(f"night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
        for nm, Z in (("KD", K), ("Q", Q)):
            for fld in ("y", "unit", "k"):
                assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (st, r, nm, fld)
        for fld in ("cls", "D", "rs_idx", "snr0"):
            assert np.array_equal(B[f"{st}_{fld}"], K[f"{st}_{fld}"]), (st, r, "detector", fld)
        ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
        f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
        y = B[f"{st}_y"].astype(int); key = (st, r)
        RX[key] = r * 100 + B[f"{st}_unit"].astype(int) // 10
        OK[key + ("KD",)] = K[f"{st}_probs"].argmax(1) == y
        OK[key + ("KD+2t",)] = read(K, f, Q, st, True, False) == y
        OK[key + ("KD+2t+Paug",)] = read(K, f, Q, st, True, True) == y
        OK[key + ("ours",)] = read(B, f, Q, st, True, True) == y
        OK[key + ("B+2t",)] = read(B, f, Q, st, True, False) == y
        OK[key + ("B",)] = B[f"{st}_probs"].argmax(1) == y
        for n, m in BLS.items():
            Z = np.load(f"night_1124/manyrx_s2023/{m}_s2023_r{r}.npz")
            assert np.array_equal(Z[f"{st}_y"], B[f"{st}_y"])
            OK[key + (n,)] = Z[f"{st}_probs"].argmax(1) == y
def acc(st, k): return np.mean([100 * OK[(st, r, k)].mean() for r in FOLDS])
def cmp(st, k1, k2):
    o1 = np.concatenate([OK[(st, r, k1)] for r in FOLDS]); o2 = np.concatenate([OK[(st, r, k2)] for r in FOLDS])
    rx = np.concatenate([RX[(st, r)] for r in FOLDS]); us = np.unique(rx)
    return boot_d(np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in us], float))
names = ["KD", "KD+2t", "KD+2t+Paug", "ours", "B+2t", "B"] + list(BLS)
for st in ("CR", "CRD"):
    print(f"{st} (mean of 4 folds): " + "  ".join(f"{k} {acc(st, k):.2f}" for k in names))
for k1, k2 in [("KD+2t", "ours"), ("KD+2t", "B+2t"), ("KD+2t+Paug", "ours")] + [("KD+2t", b) for b in BLS] + [("ours", b) for b in BLS]:
    for st in ("CR", "CRD"):
        g, lo, hi, b, w = cmp(st, k1, k2)
        print(f"  {k1} - {k2} {st}: {g:+.2f} [{lo:+.2f}, {hi:+.2f}]  rx +{b}/-{w}")
