"""Experiment 56 evaluation, written before any experiment-56 output existed (pre-registered in 千问实验记录.md,
2026-12-03 ~23:54). TA-L (TLA, TL0; seeds 0, 1) vs the October reproduction of Shen's heterogeneous training
(runs_shen_lora/hetero_s0, s1: same data, split and test packets). Per-receiver accuracy averaged over the two seeds.
  L1  TLA mean over the 15 unseen receivers >= Shen reproduction mean - 2, and TLA mean over the 10 unseen non-RTL
      receivers >= 95 (the paper's statement).
  L2  TLA - Shen over the 15 unseen receivers: mean > 0 with bootstrap (over receivers, 5000, RandomState(0)) lower
      bound > 0.
Report only: TL0, per-receiver table, seen receivers, worst receiver, the single-receiver reproductions.
usage: python3 exp56_eval.py --dir RUNS_EXP56 --shen ~/rffi_data/runs_shen_lora --out OUT.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--shen", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]
TRAIN = {"rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"}
UNSEEN = [r for r in TEST if r not in TRAIN]
NONRTL = [r for r in UNSEEN if not r.startswith("rtl")]
M = {}
for arm in ("TLA", "TL0"):
    J = [json.load(open(os.path.join(a.dir, f"tl_{arm}_hetero_s{s}.json"))) for s in (0, 1)]
    M[arm] = {r: float(np.mean([j["acc"][r]["acc"] for j in J])) for r in TEST}
    M[arm + "_info"] = [dict(epochs=len(j["history"]), best=j["best_epoch"], minutes=round(j["minutes"], 1), params=j["params"]) for j in J]
for cfg, nm in (("hetero", "Shen hetero"), ("conv_rtl1", "conv RTL-1"), ("conv_n2101", "conv N210-1")):
    J = [json.load(open(os.path.join(a.shen, f"{cfg}_s{s}.json"))) for s in (0, 1)]
    M[nm] = {r: float(100 * np.mean([j["acc"][r]["single"] for j in J])) for r in TEST}
assert all(json.load(open(os.path.join(a.shen, f"hetero_s{s}.json")))["acc"][r]["train"] == (r in TRAIN) for s in (0, 1) for r in TEST)
COLS = ["TLA", "TL0", "Shen hetero", "conv RTL-1", "conv N210-1"]
L = ["per-receiver single-packet accuracy (%), mean of seeds 0 / 1; * = training receiver of the heterogeneous protocol",
     f"{'rx':12s}" + "".join(f"{c:>13s}" for c in COLS)]
for r in TEST:
    L.append(f"{r:12s}" + "".join(f"{M[c][r]:13.1f}" for c in COLS) + (" *" if r in TRAIN else ""))
summ = {}
for c in COLS:
    summ[c] = dict(unseen=float(np.mean([M[c][r] for r in UNSEEN])), nonrtl=float(np.mean([M[c][r] for r in NONRTL])),
                   rtl_unseen=float(np.mean([M[c][r] for r in UNSEEN if r.startswith("rtl")])),
                   worst=float(min(M[c][r] for r in UNSEEN)), seen=float(np.mean([M[c][r] for r in TRAIN])))
    L.append(f"{c:12s}: unseen 15 mean {summ[c]['unseen']:.2f} | unseen non-RTL 10 {summ[c]['nonrtl']:.2f} | unseen RTL 5 {summ[c]['rtl_unseen']:.2f} | "
             f"worst unseen {summ[c]['worst']:.1f} | seen 5 {summ[c]['seen']:.2f}")
diff = np.array([M["TLA"][r] - M["Shen hetero"][r] for r in UNSEEN])
rs = np.random.RandomState(0)
bs = [diff[rs.randint(0, len(diff), len(diff))].mean() for _ in range(5000)]
ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
l1 = bool(summ["TLA"]["unseen"] >= summ["Shen hetero"]["unseen"] - 2 and summ["TLA"]["nonrtl"] >= 95)
l2 = bool(diff.mean() > 0 and ci[0] > 0)
d0 = np.array([M["TL0"][r] - M["Shen hetero"][r] for r in UNSEEN])
L.append(f"TLA - Shen hetero over the 15 unseen receivers: {diff.mean():+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]; better on {int((diff > 1e-9).sum())}, worse on {int((diff < -1e-9).sum())}")
L.append(f"report only: TL0 - Shen hetero {d0.mean():+.2f}; TLA - TL0 {np.mean([M['TLA'][r] - M['TL0'][r] for r in UNSEEN]):+.2f}")
L.append("training: " + "; ".join(f"{arm} s{s} {v['epochs']}/{v['best']} ep, {v['minutes']} min, {v['params']} par" for arm in ("TLA", "TL0") for s, v in enumerate(M[arm + "_info"])))
L.append("=== readings (registered)")
L.append(f"   L1 (TLA unseen mean >= Shen - 2 = {summ['Shen hetero']['unseen'] - 2:.2f}, and non-RTL unseen >= 95): {l1}")
L.append(f"   L2 (TLA - Shen > 0 with lower bound > 0): {l2}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(dict(per_rx=M, summary=summ, diff=dict(mean=float(diff.mean()), ci=ci), verdict=dict(L1=l1, L2=l2)), open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
