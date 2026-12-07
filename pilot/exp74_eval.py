"""Experiment 74 evaluation (seeds 2026, 2027 added), written before any experiment-74 output existed (pre-registered in
千问实验记录.md, 2026-12-04 23:12). Arms T0, TAc20, TQ20, TQ40, TPh20, TMag6, OPSR, OPSR-Q on ManyRx and ManySig.
  S1: the registered ManyRx criteria are recomputed on seeds 2023-2025 pooled and on seeds 2023-2027 pooled; a criterion is
      "stable" when both give the same answer:
        R1 (exp 69, here over all seeds of the pool): TQ20 - T0 hard, CR and CRD points >= 0.5 x (TAc20 - T0), lower bounds
           > 0, and every single seed's points >= 0.5 x (TAc20 - T0);
        D1 (exp 70): TQ40 - T0 hard points >= 0.85 x (TAc20 - T0), and TQ40 - TQ20 hard lower bounds > 0;
        Q1 (exp 72): OPSR-Q - OPSR hard, points > 0 and lower bounds > 0;
        P1 (exp 73): TPh20 - T0 hard points >= 0.8 x (TQ20 - T0) and lower bounds > 0;
        P2 (exp 73): TMag6 - T0 hard points <= 0.3 x (TQ20 - T0).
  Report only: the ManySig counterparts (point conditions), and seeds 2026 + 2027 alone.
usage (in results/4090): python3 ../../exp74_eval.py --out night_1204/exp74/exp74_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from night1204_lib import SETS, Setting, diff, fm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=".")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
ARMS = ["T0", "TAc20", "TQ20", "TQ40", "TPh20", "TMag6", "OPSR", "OPSRQ"]
ALL = (2023, 2024, 2025, 2026, 2027)
O = dict(acc={}, crit={}, numbers={})
L = ["=== experiment 74: seeds 2026, 2027 added; registered ManyRx criteria on 3 vs 5 seeds"]
C = {}
for ds in ("ManyRx", "ManySig"):
    for seed in ALL:
        S = Setting(a.base, ds, seed)
        for m in ARMS:
            S.load(m)
        C[(ds, seed)] = S
        O["acc"][f"{ds} s{seed}"] = {m: S.acc(m) for m in ARMS}
        q = O["acc"][f"{ds} s{seed}"]
        L.append(f"   {ds} s{seed} hard CR: " + "  ".join(f"{m} {q[m]['CR'][6]:.1f}" for m in ARMS))
PAIRS = ("TAc20-T0", "TQ20-T0", "TQ40-T0", "TQ40-TQ20", "OPSRQ-OPSR", "TPh20-T0", "TMag6-T0")


def numbers(ds, seeds):
    Ss = [C[(ds, s)] for s in seeds]
    return {f"{k}|{st}": diff(Ss, *k.split("-"), "hard", st) for k in PAIRS for st in SETS}


def crit(ds, seeds, points_only=False):
    N = numbers(ds, seeds)
    lb = (lambda k, st: True) if points_only else (lambda k, st: N[f"{k}|{st}"][1] > 0)  # noqa: E731
    one = {s: numbers(ds, [s]) for s in seeds}
    r1 = all(N[f"TQ20-T0|{st}"][0] >= 0.5 * N[f"TAc20-T0|{st}"][0] and lb("TQ20-T0", st) for st in SETS) and \
        all(one[s][f"TQ20-T0|{st}"][0] >= 0.5 * one[s][f"TAc20-T0|{st}"][0] for s in seeds for st in SETS)
    d1 = all(N[f"TQ40-T0|{st}"][0] >= 0.85 * N[f"TAc20-T0|{st}"][0] and lb("TQ40-TQ20", st) for st in SETS)
    q1 = all(N[f"OPSRQ-OPSR|{st}"][0] > 0 and lb("OPSRQ-OPSR", st) for st in SETS)
    p1 = all(N[f"TPh20-T0|{st}"][0] >= 0.8 * N[f"TQ20-T0|{st}"][0] and lb("TPh20-T0", st) for st in SETS)
    p2 = all(N[f"TMag6-T0|{st}"][0] <= 0.3 * N[f"TQ20-T0|{st}"][0] for st in SETS)
    return dict(R1=bool(r1), D1=bool(d1), Q1=bool(q1), P1=bool(p1), P2=bool(p2)), N


for ds in ("ManyRx", "ManySig"):
    po = ds == "ManySig"
    c3, n3 = crit(ds, ALL[:3], po)
    c5, n5 = crit(ds, ALL, po)
    c2, n2 = crit(ds, ALL[3:], po)
    O["crit"][ds] = {"2023-2025": c3, "2023-2027": c5, "2026-2027 (report only)": c2}
    O["numbers"][ds] = {"2023-2025": n3, "2023-2027": n5, "2026-2027": n2}
    L.append(f"--- {ds}{' (report only, point conditions)' if po else ''}: hard-window differences, CR | CRD")
    for k in PAIRS:
        L.append(f"   {k:11s} 3 seeds {fm(n3[f'{k}|CR'])} | {fm(n3[f'{k}|CRD'])}    5 seeds {fm(n5[f'{k}|CR'])} | {fm(n5[f'{k}|CRD'])}"
                 f"    2026-27 {n2[f'{k}|CR'][0]:+.2f} | {n2[f'{k}|CRD'][0]:+.2f}")
    L.append("   criteria (3 seeds -> 5 seeds; 2026-27 alone): " + "; ".join(f"{k} {c3[k]} -> {c5[k]} ({c2[k]})" for k in c3))
stable = {k: O["crit"]["ManyRx"]["2023-2025"][k] == O["crit"]["ManyRx"]["2023-2027"][k] for k in O["crit"]["ManyRx"]["2023-2025"]}
changed = [k for k, v in stable.items() if not v]
reading = ("S1: all five ManyRx criteria give the same answer on 3 and 5 seeds (stable)" if not changed else
           "S1: changed on 5 seeds: " + ", ".join(f"{k} {O['crit']['ManyRx']['2023-2025'][k]} -> {O['crit']['ManyRx']['2023-2027'][k]}" for k in changed)
           + " (the 5-seed answer counts)")
O["verdict"] = dict(stable=stable, reading=reading, five_seed=O["crit"]["ManyRx"]["2023-2027"])
L += ["=== readings (registered)", "   " + reading]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
