"""diag105b (2026-12-09): diag105_drift_bins.py plus B0/B2 + M6t (experiment 103 supplement) when a 5th argument (exp103 wifi dir) is given.
Accuracy by device-CFO drift bin on WiFi_RFFI (authors' protocol), for B0+M6 and B2+M6 (exp102w) and B0/B2 + derotation (exp88).
drift = |w - mu0_c|, mu0_c = training-split median CFO of the true class on the training receiver (as diag103_wifirffi.py)."""
import os, random, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import cfo_shrink as CS
npz, d102, d88 = sys.argv[2:5]
d103w = sys.argv[5] if len(sys.argv) > 5 else None
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]; RXS = [1, 2, 3, 4, 5]
Z = np.load(npz)
X, RXa, DEVa, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int)
W = {}
for r in RXS:
    for d in DEVS:
        sel = np.nonzero((RXa == r) & (DEVa == d))[0]
        sel = sel[np.argsort(IDX[sel], kind="stable")]
        x = X[sel].astype(np.float64)
        W[r, d] = CS.feats(x[..., 0] + 1j * x[..., 1])[0]
def perm(n, seed):
    i = list(range(n)); random.seed(seed); random.shuffle(i); return np.array(i)
MODELS = {"B0+M6": (d102, "probs_wr_T_tr{r}_cfob_s{s}.npz"), "B2+M6": (d102, "probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz"),
          "B0 去频偏": (d88, "probs_wr_T_tr{r}_cfr_s{s}.npz"), "B2 去频偏": (d88, "probs_wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}.npz")}
if d103w:
    MODELS.update({"B0+M6t": (d103w, "probs_wr_T_tr{r}_cfobt5_s{s}.npz"), "B2+M6t": (d103w, "probs_wr_P_tr{r}_pk9sr3-20_osup_cfobt5_s{s}.npz")})
R = {m: dict(t=[], dr=[], ok=[]) for m in MODELS}
for s in range(5):
    p = perm(500, s); tr, te = p[:300], p[50:]
    for r in RXS:
        wtr = np.concatenate([W[r, d][tr] for d in DEVS]); ytr = np.repeat(np.arange(10), 300)
        mu0 = np.array([np.median(wtr[ytr == k]) for k in range(10)])
        P = {m: np.load(os.path.join(dd, pat.format(r=r, s=s))) for m, (dd, pat) in MODELS.items()}
        for t in RXS:
            if t == r: continue
            w = np.concatenate([W[t, d][te] for d in DEVS]); y = np.repeat(np.arange(10), len(te))
            for m in MODELS:
                assert np.array_equal(y, P[m][f"y_rx{t}"].astype(int)), f"{m}: test order differs"
                R[m]["t"].append(np.full(len(y), t)); R[m]["dr"].append(np.abs(w - mu0[y])); R[m]["ok"].append(P[m][f"rx{t}"].argmax(1) == y)
R = {m: {k: np.concatenate(v) for k, v in D.items()} for m, D in R.items()}
B = [(0, 5), (5, 10), (10, 20), (20, 28.725), (28.725, 40), (40, 1e9)]
print("| 模型 | 20 格 | " + " | ".join(f"漂移 {a:g}–{(f'{b:g}' if b < 1e8 else '∞')} kHz" for a, b in B) + " |")
print("|---" * (2 + len(B)) + "|")
for m, D in R.items():
    cells = []
    for a, b in B:
        g = (D["dr"] >= a) & (D["dr"] < b)
        cells.append(f"{100 * D['ok'][g].mean():.1f}（{100 * g.mean():.1f} %）" if g.sum() else "—")
    print(f"| {m} | {100 * D['ok'].mean():.2f} | " + " | ".join(cells) + " |")
