"""Experiment 35 E5 verdict (pre-registered 11-26): P-aug with shuffled pretrained weights vs pretrained / random (exp 33).
g = (shuffled - random) / (pretrained - random) on hard windows and overall, CR and CRD, 4 folds pooled; hard windows as
exp33_eval.py. g >= 2/3: weight statistics (H-P1 holds); g <= 1/3: learned structure (H-P1 fails); between: both.
Also paired bootstrap (32 test receivers, 5000, seed 0) for shuffled - random and pretrained - shuffled.
usage (in results/4090): python3 ../../e5_eval.py --out e35/exp35_E5.json"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
P = {"pre": "night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz", "rand": "night_1124/paug_out/fresh/fresh_paug_random_r{r}.npz",
     "shuf": "e35/fresh/fresh_shuf_r{r}.npz"}
OK, RX, M = {}, {}, {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz"); Z = {k: np.load(v.format(r=r)) for k, v in P.items()}
    for st in ("CR", "CRD"):
        for k, z in Z.items():
            for fld in ("y", "unit", "k"): assert np.array_equal(B[f"{st}_{fld}"], z[f"{st}_{fld}"]), (r, st, k, fld)
        y = B[f"{st}_y"].astype(int); c = B[f"{st}_cls"].astype(int); fl = B[f"{st}_snr0"] < 10
        M[(st, r)] = {"hard": (c == 2) | ((c == 1) & fl), "all": np.ones(len(y), bool)}
        for k, z in Z.items(): OK[(st, r, k)] = z[f"{st}_logits"].argmax(1) == y
        RX[(st, r)] = r * 100 + B[f"{st}_unit"].astype(int) // 10
def pooled(st, k, sub):
    o = np.concatenate([OK[(st, r, k)][M[(st, r)][sub]] for r in range(4)]); return 100 * o.mean()
def boot(st, sub, k1, k2):
    o1 = np.concatenate([OK[(st, r, k1)][M[(st, r)][sub]] for r in range(4)]); o2 = np.concatenate([OK[(st, r, k2)][M[(st, r)][sub]] for r in range(4)])
    rx = np.concatenate([RX[(st, r)][M[(st, r)][sub]] for r in range(4)])
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0); bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
O = {"acc": {}, "g": {}, "cmp": {}}
for st in ("CR", "CRD"):
    for sub in ("all", "hard"):
        v = {k: pooled(st, k, sub) for k in P}; O["acc"][f"{st}|{sub}"] = v
        g = (v["shuf"] - v["rand"]) / (v["pre"] - v["rand"]); O["g"][f"{st}|{sub}"] = g
        O["cmp"][f"{st}|{sub}|shuf-rand"] = boot(st, sub, "shuf", "rand"); O["cmp"][f"{st}|{sub}|pre-shuf"] = boot(st, sub, "pre", "shuf")
        print(f"{st} {sub:4s} pre {v['pre']:.2f} shuf {v['shuf']:.2f} rand {v['rand']:.2f}  g = {g:.2f}   shuf-rand {O['cmp'][f'{st}|{sub}|shuf-rand']['gain']:+.2f} {[round(x,2) for x in O['cmp'][f'{st}|{sub}|shuf-rand']['ci']]}  pre-shuf {O['cmp'][f'{st}|{sub}|pre-shuf']['gain']:+.2f} {[round(x,2) for x in O['cmp'][f'{st}|{sub}|pre-shuf']['ci']]}")
json.dump(O, open(a.out, "w"), indent=1); print("->", a.out)
