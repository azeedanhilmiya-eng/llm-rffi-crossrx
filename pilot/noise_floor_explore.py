# Exploratory (not registered): how much does the time-domain path weigh in clean(), and how noisy is a comparison
# between two independent trainings? Readings copied from exp38_eval.py. Run in results/4090.
import numpy as np, itertools
THR = 0.5; FOLDS = [0, 1, 2, 3]
B_ = {("ManyRx", 2023): "fsrB/fresh_B_r{r}.npz", ("ManyRx", 2024): "fair_1123/s2024/fresh_B_r{r}.npz",
      ("ManyRx", 2025): "fair_1123/s2025/fresh_B_r{r}.npz", ("ManySig", 2023): "fair_1123/manysig/fresh_B_r{r}.npz",
      ("ManySig", 2024): "night_1124/manysig/fresh_B_s2024_r{r}.npz", ("ManySig", 2025): "night_1124/manysig/fresh_B_s2025_r{r}.npz"}
P0 = {("ManyRx", 2023): "qwen_lm_v9/fresh/fresh_p_r{r}.npz", ("ManyRx", 2024): "fair_1123/s2024/fresh_p_r{r}.npz",
      ("ManyRx", 2025): "night_1124/p_s2025/fresh_p_r{r}.npz", ("ManySig", 2023): "fair_1123/manysig/fresh_p_r{r}.npz",
      ("ManySig", 2024): "fair_1123/manysig/fresh_p_r{r}.npz", ("ManySig", 2025): "fair_1123/manysig/fresh_p_r{r}.npz"}
Q = {("ManyRx", 2023): "night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz"}
for s in (2023, 2024, 2025):
    Q[("ManySig", s)] = "night_1129/exp38/fresh/fresh_paug_ManySig_s%d_r{r}.npz" % s
lg = lambda p: np.log(np.maximum(p.astype(np.float64), 1e-30))
def lsm(z):
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def clean(B, f, PP, st):
    LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool); sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    none = B[f"{st}_cls"].astype(int) == 2
    return np.where(none[:, None], lsm(PP[f"{st}_logits"]), np.where((sh & ~skip)[:, None], LR, LX)).argmax(1)
def boot_d(d):
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return 100 * d[:, 1].sum() / d[:, 0].sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
OK = {}
for (ds, s), bp in B_.items():
    for st in ("CR", "CRD"):
        cnt = dict(n=0, c2=0, B_c2=0, P0_c2=0, Q_c2=0, B_rest=0, Bpaths=0)
        for r in FOLDS:
            B = np.load(bp.format(r=r)); P = np.load(P0[(ds, s)].format(r=r))
            ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
            f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
            y = B[f"{st}_y"].astype(int); c2 = B[f"{st}_cls"].astype(int) == 2
            rx = r * 100 + B[f"{st}_unit"].astype(int) // 10
            cnt["n"] += len(y); cnt["c2"] += c2.sum()
            cnt["B_c2"] += (B[f"{st}_probs"].argmax(1) == y)[c2].sum()
            cnt["P0_c2"] += (P[f"{st}_logits"].argmax(1) == y)[c2].sum()
            if (ds, s) in Q:
                QQ = np.load(Q[(ds, s)].format(r=r)); cnt["Q_c2"] += (QQ[f"{st}_logits"].argmax(1) == y)[c2].sum()
            OK[(ds, s, st, r)] = (clean(B, f, P, st) == y, rx)
        c2 = cnt["c2"]
        print(f"{ds} s{s} {st}: cls2 {100*c2/cnt['n']:.2f}% of {cnt['n']} | on cls2: B {100*cnt['B_c2']/c2:.1f}  P0 {100*cnt['P0_c2']/c2:.1f}"
              + (f"  P-aug {100*cnt['Q_c2']/c2:.1f}" if (ds, s) in Q else ""))
print("\nclean(B,P0) seed vs seed, per-receiver paired bootstrap (true method difference = 0; only training noise):")
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        for s1, s2 in itertools.combinations((2023, 2024, 2025), 2):
            o1 = np.concatenate([OK[(ds, s1, st, r)][0] for r in FOLDS]); o2 = np.concatenate([OK[(ds, s2, st, r)][0] for r in FOLDS])
            rx = np.concatenate([OK[(ds, s1, st, r)][1] for r in FOLDS])
            us = np.unique(rx); d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in us], float)
            g, lo, hi = boot_d(d)
            print(f"  {ds} {st} s{s1}-s{s2}: {g:+.2f} [{lo:+.2f}, {hi:+.2f}]  half-width {(hi-lo)/2:.2f}  n_rx {len(us)}")
