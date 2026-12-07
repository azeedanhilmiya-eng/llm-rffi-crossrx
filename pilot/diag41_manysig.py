"""ManySig: per fold B / ours / baselines; per receiver ours vs ASKNet and IB-RFF (3-seed mean). Read-only."""
import numpy as np
exec(open("/Volumes/Untitled/科研/北航开题/03_experiments/pilot/baselines_run/diag41_ours_vs_clean.py").read().split("CATS =")[0])
BL = {("ManySig", 2023): "fair_1123/manysig/{m}_s2023_r{r}.npz", ("ManySig", 2024): "night_1124/manysig/{m}_s2024_r{r}.npz",
      ("ManySig", 2025): "night_1124/manysig/{m}_s2025_r{r}.npz"}
M = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}
def full(B, f, Q, st):
    LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int); LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool); sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR); fl = B[f"{st}_snr0"] < TAU
    return (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(Q[f"{st}_logits"]), 0)).argmax(1)
ACC = {}
for st in ("CR", "CRD"):
    for r in FOLDS:
        for s in SEEDS:
            P = PATHS[("ManySig", s)]
            B = np.load(P["B"].format(r=r)); Q = np.load(QDEF.replace("{ds}", "ManySig").replace("{s}", str(s)).format(r=r))
            y = B[f"{st}_y"].astype(int); rx = B[f"{st}_unit"].astype(int) // 10
            pr = {"ours": full(B, f_of(B), Q, st), "B": B[f"{st}_probs"].argmax(1)}
            for k, m in M.items():
                pr[k] = np.load(BL[("ManySig", s)].format(m=m, r=r))[f"{st}_probs"].argmax(1)
            for u in np.unique(rx):
                for k, p in pr.items():
                    ACC.setdefault((st, r, u, k), []).append(100 * (p == y)[rx == u].mean())
for st in ("CR", "CRD"):
    print(f"\nManySig {st}: per test receiver, 3-seed mean accuracy")
    print("  fold rx |   ours      B    ASKNet  IB-RFF  WaveMLP   FAN | ours-ASKNet")
    for r in FOLDS:
        us = sorted({k[2] for k in ACC if k[0] == st and k[1] == r})
        for u in us:
            a = {k: np.mean(ACC[(st, r, u, k)]) for k in ("ours", "B", "ASKNet", "IB-RFF", "WaveMLP", "FAN")}
            print(f"   {r+1}   {u:2d} | " + "  ".join(f"{a[k]:6.2f}" for k in ("ours", "B", "ASKNet", "IB-RFF", "WaveMLP", "FAN")) + f" | {a['ours']-a['ASKNet']:+6.2f}")
