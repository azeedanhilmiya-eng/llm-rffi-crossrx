"""Experiment 73 evaluation (phase-only vs magnitude-only perturbation), written before any experiment-73 output existed
(pre-registered in 千问实验记录.md, 2026-12-04 23:12). Arms T0, TAc20, TQ20, TPh20, TMag3, TMag6 on ManyRx and ManySig,
seeds 2023-2025, 4 folds; three seeds pooled per dataset; paired bootstrap over receivers (5000, RandomState(0)).
  validity: in every setting TQ20 - T0 on hard windows has CR and CRD points > 0; every arm's all-window CR >= 80.
  P1 ManyRx: TPh20 - T0 hard, CR and CRD points >= 0.8 x (TQ20 - T0) and lower bounds > 0.
  P2 ManyRx: TMag6 - T0 hard, CR and CRD points <= 0.3 x (TQ20 - T0).
  P3 ManySig: the point conditions of P1 and P2 both hold.
usage (in results/4090): python3 ../../exp73_eval.py --out night_1204/exp73/exp73_eval.json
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
ARMS = ["T0", "TAc20", "TQ20", "TPh20", "TMag3", "TMag6"]
SEEDS = (2023, 2024, 2025)
O = dict(acc={}, diff={}, pooled={}, info={})
L = ["=== experiment 73: phase-only (TQ20, TPh20) vs magnitude-only (TMag3, TMag6); accuracy all / hard (CR, CRD)"]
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
        for k in ("TQ20-T0", "TPh20-T0", "TMag6-T0", "TMag3-T0"):
            m1, m2 = k.split("-")
            for st in SETS:
                O["diff"][f"{ds} s{seed}|{k}|hard|{st}"] = diff([S], m1, m2, "hard", st)
            L.append(f"   {k:9s} hard CR {fm(O['diff'][f'{ds} s{seed}|{k}|hard|CR'])}  CRD {fm(O['diff'][f'{ds} s{seed}|{k}|hard|CRD'])}")
for ds in ("ManyRx", "ManySig"):
    P = O["pooled"][ds] = {}
    L.append(f"--- {ds}, seeds 2023-2025 pooled (accuracy hard / aligned / all, CR | CRD)")
    for m in ARMS:
        L.append(f"   {m:5s} " + " | ".join(" / ".join(f"{pooled_acc(C[ds], m, sub, st):6.2f}" for sub in ("hard", "aligned", "all")) for st in SETS))
    for k in ("TAc20-T0", "TQ20-T0", "TPh20-T0", "TMag6-T0", "TMag3-T0", "TPh20-TQ20"):
        m1, m2 = k.split("-")
        for sub in ("hard", "all", "aligned", "weak", "no L-STF"):
            for st in SETS:
                P[f"{k}|{sub}|{st}"] = diff(C[ds], m1, m2, sub, st)
        L.append(f"   {k:10s} hard CR {fm(P[f'{k}|hard|CR'])} CRD {fm(P[f'{k}|hard|CRD'])} | aligned CR {fm(P[f'{k}|aligned|CR'])} CRD {fm(P[f'{k}|aligned|CRD'])}")
R_, G_ = O["pooled"]["ManyRx"], O["pooled"]["ManySig"]
valid = (all(O["diff"][f"{ds} s{s}|TQ20-T0|hard|{st}"][0] > 0 for ds in ("ManyRx", "ManySig") for s in SEEDS for st in SETS)
         and all(O["acc"][f"{ds} s{s}|{m}"]["CR"][0] >= 80 for ds in ("ManyRx", "ManySig") for s in SEEDS for m in ARMS))
p1pt = lambda P: all(P[f"TPh20-T0|hard|{st}"][0] >= 0.8 * P[f"TQ20-T0|hard|{st}"][0] for st in SETS)  # noqa: E731
p2pt = lambda P: all(P[f"TMag6-T0|hard|{st}"][0] <= 0.3 * P[f"TQ20-T0|hard|{st}"][0] for st in SETS)  # noqa: E731
p1 = p1pt(R_) and all(R_[f"TPh20-T0|hard|{st}"][1] > 0 for st in SETS)
p2 = p2pt(R_)
p3 = p1pt(G_) and p2pt(G_)
if not valid:
    reading = "validity guard failed: criteria not evaluated (result invalid)"
elif p1 and p2:
    reading = ("P1 and P2 hold: the useful part is the phase, and not only the quadratic shape: the model leans on the receiver "
               "all-pass (phase-response) kind of nuisance" + ("; P3 holds: the same on ManySig" if p3 else "; P3 does not hold on ManySig"))
elif not p2:
    reading = "P2 fails: a magnitude-only perturbation helps as much: a generic spectral-perturbation effect; the phase-reliance claim does not hold"
else:
    reading = "P2 holds, P1 does not: the useful part is the phase, but only the quadratic shape (group-delay slope)"
O["verdict"] = dict(valid=bool(valid), P1=bool(p1), P2=bool(p2), P3=bool(p3), reading=reading)
L += ["=== readings (registered)", f"   valid {valid}; P1 {p1}; P2 {p2}; P3 {p3}", "   " + reading]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
