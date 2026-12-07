"""Experiment 28 comparisons across models (paired over test receivers), same reading code as fsr_txaware.py."""
import json, sys
import numpy as np
THR, TAU = 0.5, 10.0
SEEDS = {2023: dict(B="fsrB/fresh_B_r{r}.npz", P="qwen_lm_v9/fresh/fresh_p_r{r}.npz", ask="night_1124/manyrx_s2023/asknet_s2023_r{r}.npz",
                    aug="night_1124/aug/asknetaug_s2023_r{r}.npz"),
         2024: dict(B="fair_1123/s2024/fresh_B_r{r}.npz", P="fair_1123/s2024/fresh_p_r{r}.npz", ask="fair_1123/s2024/asknet_s2024_r{r}.npz",
                    aug="night_1124/aug/asknetaug_s2024_r{r}.npz"),
         2025: dict(B="fair_1123/s2025/fresh_B_r{r}.npz", P="night_1124/p_s2025/fresh_p_r{r}.npz", ask="fair_1123/s2025/asknet_s2025_r{r}.npz",
                    aug="night_1124/aug/asknetaug_s2025_r{r}.npz")}
lg = lambda p: np.log(np.maximum(p.astype(np.float64), 1e-30))
def lsm(z):
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
seeds = [int(s) for s in sys.argv[1:]] or [2023, 2024]
out = {}
for s in seeds:
    F = SEEDS[s]; ok = {}; rxs = {}
    for r in range(4):
        B = np.load(F["B"].format(r=r)); P = np.load(F["P"].format(r=r))
        ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
        f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
        for st in ("CR", "CRD"):
            def read(z, mode):
                LX = lg(z[f"{st}_probs"]); y = z[f"{st}_y"].astype(int)
                if mode == "X": return LX.argmax(1) == y
                ri = z[f"{st}_rs_idx"].astype(int); LR = np.zeros_like(LX); LR[ri] = lg(z[f"{st}_rs_probs"])
                sh = np.zeros(len(y), bool); sh[ri] = True
                skip = sh & (z[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
                L = LX + np.where((sh & ~skip)[:, None], LR, 0)
                if mode == "+2t+3":
                    L = L + np.where((z[f"{st}_snr0"] < TAU)[:, None], lsm(P[f"{st}_logits"]), 0)
                return L.argmax(1) == y
            zB, zA, zG = B, np.load(F["ask"].format(r=r)), np.load(F["aug"].format(r=r))
            for k, (z, m) in {"ours B+2t+3": (zB, "+2t+3"), "ASKNet X": (zA, "X"), "ASKNet +2t": (zA, "+2t"),
                              "ASKNet-aug X": (zG, "X"), "ASKNet-aug +2t": (zG, "+2t"), "ASKNet-aug +2t+3": (zG, "+2t+3")}.items():
                ok.setdefault((k, st), []).append(read(z, m))
            rxs.setdefault(st, []).append(r * 100 + zB[f"{st}_unit"].astype(int) // 10)
    res = {}
    for st in ("CR", "CRD"):
        rx = np.concatenate(rxs[st]); U = np.unique(rx)
        acc = {k: [100 * a.mean() for a in ok[(k, s_)]] for (k, s_) in ok if s_ == st}
        res[st] = {"fold_mean": {k: float(np.mean(v)) for k, v in acc.items()}, "per_fold": acc, "cmp": {}}
        for a_, b_ in (("ASKNet +2t", "ASKNet-aug X"), ("ours B+2t+3", "ASKNet-aug X"), ("ours B+2t+3", "ASKNet-aug +2t+3"),
                       ("ASKNet-aug X", "ASKNet X"), ("ASKNet-aug +2t+3", "ASKNet-aug X")):
            oa, ob = np.concatenate(ok[(a_, st)]), np.concatenate(ok[(b_, st)])
            d = np.array([[(rx == u).sum(), oa[rx == u].sum() - ob[rx == u].sum()] for u in U], float)
            rs = np.random.RandomState(0)
            bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
            res[st]["cmp"][f"{a_} - {b_}"] = dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                                 better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=len(d),
                                                 folds_positive=int(sum(x > y for x, y in zip(acc[a_], acc[b_]))))
    out[s] = res
    for st in ("CR", "CRD"):
        print(f"== seed {s} {st}: " + "  ".join(f"{k} {v:.2f}" for k, v in res[st]["fold_mean"].items()))
        for k, v in res[st]["cmp"].items():
            print(f"     {k:36s} {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  rx +{v['better']}/-{v['worse']}  folds+ {v['folds_positive']}/4")
json.dump(out, open("night_1124/exp28/compare_" + "_".join(map(str, seeds)) + ".json", "w"), indent=1)
