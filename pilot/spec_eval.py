"""Experiment 34 (pre-registered in 千问实验记录.md, 2026-11-25): which part of the spectrum B / B-aug use.
Reads spec_{B,Baug}_r{0..3}.npz (qwen_lm_v18.py --stage spec). Numpy only.
H1 "B-aug relies more on the magnitude spectrum": seen_same accuracy under randphase, B-aug - B >= 10 points in at
   least 3 folds and >= 10 on the 4-fold mean.
H2 "the augmentation did learn shift tolerance" (check): seen_same drop none - tshift, B-aug <= half of B's, all folds.
Reported: accuracies of every condition; cross-receiver gap (seen_same - CR / CRD) under none, randphase, mag;
B-aug in the whole-cell collapse cells (11-25 per-cell scan): share of packets whose randphase prediction equals the
plain (wrong) prediction, vs the same share on the other test packets.
usage (in results/4090): python3 ../../spec_eval.py --dir night_1124/spec_out --out night_1124/exp34.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--out", required=True)
a = ap.parse_args()
COND = ["none", "randphase", "mag", "phaseonly", "tshift", "inband", "outband", "low32"]
SETS = ["seen_same", "CR", "CRD"]
CELLS = {0: {"CR": [(1, 6), (3, 5), (6, 6), (7, 4)], "CRD": [(0, 4), (1, 6), (5, 8), (7, 5)]},
         1: {"CR": [(12, 4)], "CRD": [(8, 4), (10, 4), (11, 4), (12, 4), (14, 4), (15, 4), (11, 6), (12, 9)]},
         2: {"CR": [], "CRD": [(21, 4)]},
         3: {"CR": [(25, 4), (26, 2), (27, 5)], "CRD": [(24, 2), (31, 0)]}}
ACC, Z = {}, {}
for m in ("B", "Baug"):
    for r in a.folds:
        f = os.path.join(a.dir, f"spec_{m}_r{r}.npz")
        if not os.path.exists(f):
            print("missing", f)
            continue
        z = np.load(f, allow_pickle=True)
        Z[(m, r)] = z
        info = json.loads(str(z["info"]))
        for s in SETS:
            y = z[f"{s}_y"].astype(int)
            for c in COND:
                ACC[(m, r, s, c)] = float(100 * (z[f"{s}_{c}_probs"].astype(np.float32).argmax(1) == y).mean())
        ACC[(m, r, "check")] = (info.get("cr_acc_full"), info.get("cr_acc_json"))
for (m, r), z in Z.items():   # same packets in both models
    if (("B" if m == "Baug" else "Baug"), r) in Z:
        o = Z[("B" if m == "Baug" else "Baug", r)]
        for s in SETS:
            assert np.array_equal(z[f"{s}_sel"], o[f"{s}_sel"]) and np.array_equal(z[f"{s}_y"], o[f"{s}_y"]), (m, r, s)
F = [r for r in a.folds if ("B", r) in Z and ("Baug", r) in Z]
O = dict(folds=F, acc={f"{m}|r{r}|{s}|{c}": v for (m, r, s, c), v in ((k, v) for k, v in ACC.items() if len(k) == 4)})
print(f"== experiment 34, folds with both models: {F}")
for m in ("B", "Baug"):
    print(f"  {m}: CR full check " + ", ".join(f"r{r} {ACC[(m, r, 'check')][0]:.2f} (json {ACC[(m, r, 'check')][1]:.2f})" for r in F))
for s in SETS:
    print(f"  {s}: condition: B mean -> B-aug mean (per fold B / B-aug)")
    for c in COND:
        b = [ACC[("B", r, s, c)] for r in F]; g = [ACC[("Baug", r, s, c)] for r in F]
        print(f"    {c:10s} {np.mean(b):6.2f} -> {np.mean(g):6.2f}  ({np.mean(g) - np.mean(b):+6.2f})   "
              + "  ".join(f"{x:.1f}/{y_:.1f}" for x, y_ in zip(b, g)))
# H1, H2
d1 = [ACC[("Baug", r, "seen_same", "randphase")] - ACC[("B", r, "seen_same", "randphase")] for r in F]
h1 = len(F) == 4 and sum(x >= 10 for x in d1) >= 3 and np.mean(d1) >= 10
drop = {m: [ACC[(m, r, "seen_same", "none")] - ACC[(m, r, "seen_same", "tshift")] for r in F] for m in ("B", "Baug")}
h2 = len(F) == 4 and all(g <= 0.5 * b for b, g in zip(drop["B"], drop["Baug"]))
O["H1"] = dict(diff_per_fold=d1, mean=float(np.mean(d1)) if F else None, verdict="pass" if h1 else "fail")
O["H2"] = dict(drop_B=drop["B"], drop_Baug=drop["Baug"], verdict="pass" if h2 else "fail")
print(f"  H1 randphase seen_same B-aug - B per fold {[round(x, 2) for x in d1]} mean {np.mean(d1):+.2f} -> {O['H1']['verdict']}")
print(f"  H2 tshift drop B {[round(x, 2) for x in drop['B']]} vs B-aug {[round(x, 2) for x in drop['Baug']]} -> {O['H2']['verdict']}")
# cross-receiver gap
O["gap"] = {}
for m in ("B", "Baug"):
    for c in ("none", "randphase", "mag"):
        for t in ("CR", "CRD"):
            g = [ACC[(m, r, "seen_same", c)] - ACC[(m, r, t, c)] for r in F]
            O["gap"][f"{m}|{c}|{t}"] = float(np.mean(g))
    print(f"  gap seen_same - CR / CRD, {m}: " + "  ".join(
        f"{c} {O['gap'][f'{m}|{c}|CR']:+.2f} / {O['gap'][f'{m}|{c}|CRD']:+.2f}" for c in ("none", "randphase", "mag")))
# collapse cells (B-aug)
O["cells"] = {}
for t in ("CR", "CRD"):
    same_c, n_c, same_o, n_o = 0, 0, 0, 0
    for r in F:
        z = Z[("Baug", r)]
        y = z[f"{t}_y"].astype(int); rx = z[f"{t}_unit"].astype(int) // 10
        p0 = z[f"{t}_none_probs"].astype(np.float32).argmax(1); p1 = z[f"{t}_randphase_probs"].astype(np.float32).argmax(1)
        inc = np.zeros(len(y), bool)
        for x, tx in CELLS.get(r, {}).get(t, []):
            inc |= (rx == x) & (y == tx)
        wrong = p0 != y
        same_c += int(((p1 == p0) & inc & wrong).sum()); n_c += int((inc & wrong).sum())
        same_o += int(((p1 == p0) & ~inc & wrong).sum()); n_o += int((~inc & wrong).sum())
    O["cells"][t] = dict(cell_wrong=n_c, cell_same_under_randphase=same_c, other_wrong=n_o, other_same=same_o)
    print(f"  B-aug {t}: wrong packets in collapse cells {n_c}, randphase keeps the same wrong class {100 * same_c / max(n_c, 1):.1f} %;"
          f" other wrong packets {n_o}: {100 * same_o / max(n_o, 1):.1f} %")
json.dump(O, open(a.out, "w"), indent=1)
print(f"-> {a.out}")
