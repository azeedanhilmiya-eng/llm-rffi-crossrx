"""Experiment 70 evaluation (dose-response of the centred dispersion), written before any experiment-70 output existed
(pre-registered in 千问实验记录.md, 2026-12-04 23:03). Arms T0, TAc20, TQ10, TQ20, TQ40, TQ80 on ManyRx and ManySig, seeds
2023-2025, 4 folds; three seeds pooled per dataset (paired bootstrap over receivers, 5000, RandomState(0)); hard = weak + no L-STF.
  validity: in every setting TAc20 - T0 on hard windows has CR and CRD points > 0; pooled lower bounds > 0 on both datasets;
            every arm's all-window CR >= 80 in every setting (argument checks are done while loading).
  D1 ManyRx: TQ40 - T0 hard, CR and CRD points >= 0.85 x (TAc20 - T0); and TQ40 - TQ20 hard, CR and CRD lower bounds > 0.
  D2 ManySig: TQ40 - T0 hard, CR and CRD points >= 0.85 x (TAc20 - T0).
  D3 (separate reading) ManyRx: aligned windows, TQ80 - TQ40, CR and CRD points < 0.
usage (in results/4090): python3 ../../exp70_eval.py --out night_1204/exp70/exp70_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from night1204_lib import SETS, Setting, diff, fm, pooled_acc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=".")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
ARMS = ["T0", "TAc20", "TQ10", "TQ20", "TQ40", "TQ80"]
SEEDS = (2023, 2024, 2025)
O = dict(acc={}, diff={}, pooled={}, info={})
L = ["=== experiment 70: dispersion dose-response; accuracy all / hard (CR, CRD)"]
C = {}
for ds in ("ManyRx", "ManySig"):
    C[ds] = []
    for seed in SEEDS:
        S = Setting(a.base, ds, seed)
        for m in ARMS:
            S.load(m)
        C[ds].append(S)
        O["info"][f"{ds} s{seed}"] = S.info
        L.append(f"--- {ds} s{seed} ({len(np.unique(S.RX['CR']))} receivers)")
        for m in ARMS:
            q = O["acc"][f"{ds} s{seed}|{m}"] = S.acc(m)
            L.append(f"   {m:5s} CR {q['CR'][0]:6.2f} / {q['CR'][6]:6.2f}   CRD {q['CRD'][0]:6.2f} / {q['CRD'][6]:6.2f}")
        for k in ("TAc20-T0", "TQ20-T0", "TQ40-T0", "TQ80-T0", "TQ10-T0"):
            m1, m2 = k.split("-")
            for sub in ("hard", "aligned", "all"):
                for st in SETS:
                    O["diff"][f"{ds} s{seed}|{k}|{sub}|{st}"] = diff([S], m1, m2, sub, st)
            L.append(f"   {k:9s} hard CR {fm(O['diff'][f'{ds} s{seed}|{k}|hard|CR'])}  CRD {fm(O['diff'][f'{ds} s{seed}|{k}|hard|CRD'])}")
for ds in ("ManyRx", "ManySig"):
    P = O["pooled"][ds] = {}
    L.append(f"--- {ds}, seeds 2023-2025 pooled: dose curve (accuracy hard / aligned / all, CR | CRD)")
    for m in ARMS:
        L.append(f"   {m:5s} " + " | ".join(" / ".join(f"{pooled_acc(C[ds], m, sub, st):6.2f}" for sub in ("hard", "aligned", "all")) for st in SETS))
    for k in ("TAc20-T0", "TQ10-T0", "TQ20-T0", "TQ40-T0", "TQ80-T0", "TQ40-TQ20", "TQ80-TQ40", "TQ40-TAc20"):
        m1, m2 = k.split("-")
        for sub in ("hard", "aligned", "all", "weak", "no L-STF"):
            for st in SETS:
                P[f"{k}|{sub}|{st}"] = diff(C[ds], m1, m2, sub, st)
        L.append(f"   {k:10s} hard CR {fm(P[f'{k}|hard|CR'])} CRD {fm(P[f'{k}|hard|CRD'])} | aligned CR {fm(P[f'{k}|aligned|CR'])} CRD {fm(P[f'{k}|aligned|CRD'])}")
    for st in SETS:
        g = P[f"TAc20-T0|hard|{st}"][0]
        L.append(f"   share of TAc20's hard gain ({st}): " + ", ".join(f"{m} {100 * P[f'{m}-T0|hard|{st}'][0] / g:.0f} %" for m in ("TQ10", "TQ20", "TQ40", "TQ80")))
R_, G_ = O["pooled"]["ManyRx"], O["pooled"]["ManySig"]
valid = (all(O["diff"][f"{ds} s{s}|TAc20-T0|hard|{st}"][0] > 0 for ds in ("ManyRx", "ManySig") for s in SEEDS for st in SETS)
         and all(O["pooled"][ds][f"TAc20-T0|hard|{st}"][1] > 0 for ds in ("ManyRx", "ManySig") for st in SETS)
         and all(O["acc"][f"{ds} s{s}|{m}"]["CR"][0] >= 80 for ds in ("ManyRx", "ManySig") for s in SEEDS for m in ARMS))
ratio = lambda P, st: P[f"TQ40-T0|hard|{st}"][0] >= 0.85 * P[f"TAc20-T0|hard|{st}"][0]  # noqa: E731
d1 = all(ratio(R_, st) and R_[f"TQ40-TQ20|hard|{st}"][1] > 0 for st in SETS)
d2 = all(ratio(G_, st) for st in SETS)
d3 = all(R_[f"TQ80-TQ40|aligned|{st}"][0] < 0 for st in SETS)
if not valid:
    reading = "validity guard failed: criteria not evaluated (result invalid)"
elif d1 and d2:
    reading = "D1 and D2 hold: at matched strength the dispersion recovers most of the shift gain on both datasets (the shift's effect on hard windows is essentially a phase effect)"
elif d1:
    reading = "D1 holds, D2 does not: holds on ManyRx, not confirmed on ManySig"
else:
    reading = "D1 fails: the remaining gap is specific to linear phase (the shift), not a matter of strength"
r3 = "" if not valid else ("D3 holds: at the largest dose the aligned windows start to pay" if d3 else "D3 does not hold: no cost on aligned windows within this range")
O["verdict"] = dict(valid=bool(valid), D1=bool(d1), D2=bool(d2), D3=bool(d3), reading=reading, reading_D3=r3)
L += ["=== readings (registered)", f"   valid {valid}; D1 {d1}; D2 {d2}; D3 {d3}", "   " + reading, "   " + r3]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
