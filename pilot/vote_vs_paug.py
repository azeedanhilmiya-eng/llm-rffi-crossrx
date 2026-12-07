"""Our method (B +2t + P-aug, seed 2023) vs plain multi-model voting (exp 26-C sets: 12 baseline models = 4 baselines x
3 seeds; B x 3 seeds), ManyRx 4 folds. Descriptive (exp 26 registered this for the P version). Paired bootstrap over the
32 test receivers (5000, seed 0). Run from results/4090: python3 ../../vote_vs_paug.py --out night_1124/vote_vs_paug.json"""
import argparse, json
import numpy as np
import importlib.util
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
spec = importlib.util.spec_from_file_location("hp", "../../headline_paug.py")
BLF = {2023: "night_1124/manyrx_s2023/{m}_s2023_r{r}.npz", 2024: "fair_1123/s2024/{m}_s2024_r{r}.npz", 2025: "fair_1123/s2025/{m}_s2025_r{r}.npz"}
BF = {2023: "fsrB/fresh_B_r{r}.npz", 2024: "fair_1123/s2024/fresh_B_r{r}.npz", 2025: "fair_1123/s2025/fresh_B_r{r}.npz"}
H = json.load(open("night_1124/headline_paug.json"))
THR, TAU = 0.5, 10.0
def lg(p): return np.log(np.maximum(p.astype(np.float64), 1e-30))
def lsm(z):
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
OK, RX = {}, {}
for r in range(4):
    B = np.load(BF[2023].format(r=r)); Q = np.load(f"night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(10)])
    for st in ("CR", "CRD"):
        y = B[f"{st}_y"].astype(int)
        LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int); LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
        sh = np.zeros(len(LX), bool); sh[ri] = True
        skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR); fl = B[f"{st}_snr0"] < TAU
        OK[(st, r, "ours")] = (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(Q[f"{st}_logits"]), 0)).argmax(1) == y
        V12, VB = 0, 0
        for s in (2023, 2024, 2025):
            for m in ("asknet", "wavemlp", "ibrff", "fan"):
                Z = np.load(BLF[s].format(m=m, r=r))
                for fld in ("y", "unit", "k"): assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (s, m, r, st, fld)
                V12 = V12 + lg(Z[f"{st}_probs"])
            Z = np.load(BF[s].format(r=r))
            for fld in ("y", "unit", "k"): assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (s, "B", r, st, fld)
            VB = VB + lg(Z[f"{st}_probs"])
        OK[(st, r, "vote12")] = V12.argmax(1) == y; OK[(st, r, "voteB3")] = VB.argmax(1) == y
        RX[(st, r)] = r * 100 + B[f"{st}_unit"].astype(int) // 10
def boot(st, k1, k2):
    o1 = np.concatenate([OK[(st, r, k1)] for r in range(4)]); o2 = np.concatenate([OK[(st, r, k2)] for r in range(4)])
    rx = np.concatenate([RX[(st, r)] for r in range(4)])
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()))
O = {"acc": {}, "cmp": {}}
for st in ("CR", "CRD"):
    for k in ("ours", "vote12", "voteB3"): O["acc"][f"{st}|{k}"] = float(np.mean([100 * OK[(st, r, k)].mean() for r in range(4)]))
    assert abs(O["acc"][f"{st}|ours"] - H["acc"][f"{st}|ours"]) < 1e-9
    for k in ("vote12", "voteB3"): O["cmp"][f"{st}|ours - {k}"] = boot(st, "ours", k)
json.dump(O, open(a.out, "w"), indent=1)
for st in ("CR", "CRD"):
    print(st, {k: round(v, 2) for k, v in O["acc"].items() if k.startswith(st + "|")})
    for k in ("vote12", "voteB3"):
        v = O["cmp"][f"{st}|ours - {k}"]; print(f"   ours - {k}: {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] rx +{v['better']}/-{v['worse']}")
