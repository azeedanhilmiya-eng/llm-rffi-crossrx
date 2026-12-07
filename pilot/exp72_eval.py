"""Experiment 72 evaluation (OPSR + centred dispersion = OPSR-Q), written before any experiment-72 output existed
(pre-registered in 千问实验记录.md, 2026-12-04 23:03). ManyRx and ManySig, seeds 2023-2025, 4 folds; three seeds pooled per
dataset; paired bootstrap over receivers (5000, RandomState(0)); hard = weak + no L-STF.
  V1 reproduction: OPSR rerun with small_run18.py (ManyRx seed 2023 fold 0, night_1204/exp72/repro), all-window CR and CRD
     each within 1.0 of experiment 63's 96.07 / 94.42;  V2 OPSR's and OPSR-Q's all-window CR >= 80 in every setting;
     V3 arguments (checked while loading).
  Q1 ManyRx: OPSR-Q - OPSR on hard windows, CR and CRD points > 0 and lower bounds > 0.
  Q2 ManyRx: OPSR-Q - OPSR on all windows, CR and CRD points >= -0.3.
  Q3 ManySig: OPSR-Q - OPSR on hard windows, CR and CRD points > 0.
usage (in results/4090): python3 ../../exp72_eval.py --out night_1204/exp72/exp72_eval.json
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
SEEDS = (2023, 2024, 2025)
O = dict(acc={}, diff={}, pooled={}, info={}, repro={})
L = ["=== experiment 72: OPSR vs OPSR-Q (+ TQ20, TAc20, T0 for reference); accuracy all / hard (CR, CRD)"]
# ---- V1 reproduction
t = "smallO_ManyRx_d64_noaug_m20s5_osup_reg_r0_s2023.json"
cc = lambda p: json.load(open(p))["res"]["r0_s2023"]["cond"]  # noqa: E731
new, old = cc(os.path.join(a.base, "night_1204/exp72/repro", t)), cc(os.path.join(a.base, "day_1204/exp63/ManyRx", t))
J = json.load(open(os.path.join(a.base, "night_1204/exp72/repro", t)))["args"]
assert J["arm"] == "O" and J["shift_aug"] == 0 and J["orbit_loss"] == "sup" and J["round"] == 0 and J["seed"] == 2023 and not J["max_steps"], "repro args"
O["repro"] = {st: [float(new[st]["overall"]["all"]), float(old[st]["overall"]["all"])] for st in SETS}
v1 = all(abs(n - o) <= 1.0 for n, o in O["repro"].values())
L.append("   V1 reproduction (OPSR ManyRx s2023 fold 0, small_run18 vs experiment 63): "
         + ", ".join(f"{st} {n:.2f} vs {o:.2f}" for st, (n, o) in O["repro"].items()) + f" -> {v1}")
C = {}
for ds in ("ManyRx", "ManySig"):
    C[ds] = []
    for seed in SEEDS:
        S = Setting(a.base, ds, seed)
        for m in ("OPSR", "OPSRQ", "T0", "TAc20", "TQ20"):
            S.load(m)
        C[ds].append(S)
        O["info"][f"{ds} s{seed}"] = S.info
        L.append(f"--- {ds} s{seed} ({len(np.unique(S.RX['CR']))} receivers)")
        for m in ("OPSR", "OPSRQ", "TQ20", "TAc20", "T0"):
            q = O["acc"][f"{ds} s{seed}|{m}"] = S.acc(m)
            L.append(f"   {m:5s} CR {q['CR'][0]:6.2f} / {q['CR'][6]:6.2f}   CRD {q['CRD'][0]:6.2f} / {q['CRD'][6]:6.2f}")
        for sub in ("hard", "all", "aligned"):
            for st in SETS:
                O["diff"][f"{ds} s{seed}|OPSRQ-OPSR|{sub}|{st}"] = diff([S], "OPSRQ", "OPSR", sub, st)
        L.append(f"   OPSRQ-OPSR hard CR {fm(O['diff'][f'{ds} s{seed}|OPSRQ-OPSR|hard|CR'])} CRD {fm(O['diff'][f'{ds} s{seed}|OPSRQ-OPSR|hard|CRD'])}"
                 f" | all CR {fm(O['diff'][f'{ds} s{seed}|OPSRQ-OPSR|all|CR'])} CRD {fm(O['diff'][f'{ds} s{seed}|OPSRQ-OPSR|all|CRD'])}")
for ds in ("ManyRx", "ManySig"):
    P = O["pooled"][ds] = {}
    L.append(f"--- {ds}, seeds 2023-2025 pooled (accuracy hard / aligned / all, CR | CRD)")
    for m in ("OPSR", "OPSRQ", "TQ20", "TAc20", "T0"):
        L.append(f"   {m:5s} " + " | ".join(" / ".join(f"{pooled_acc(C[ds], m, sub, st):6.2f}" for sub in ("hard", "aligned", "all")) for st in SETS))
    for k in ("OPSRQ-OPSR", "OPSRQ-TQ20", "OPSRQ-TAc20", "OPSR-TAc20"):
        m1, m2 = k.split("-")
        for sub in ("hard", "all", "aligned", "weak", "no L-STF"):
            for st in SETS:
                P[f"{k}|{sub}|{st}"] = diff(C[ds], m1, m2, sub, st)
        L.append(f"   {k:11s} hard CR {fm(P[f'{k}|hard|CR'])} CRD {fm(P[f'{k}|hard|CRD'])} | all CR {fm(P[f'{k}|all|CR'])} CRD {fm(P[f'{k}|all|CRD'])}")
R_, G_ = O["pooled"]["ManyRx"], O["pooled"]["ManySig"]
v2 = all(O["acc"][f"{ds} s{s}|{m}"]["CR"][0] >= 80 for ds in ("ManyRx", "ManySig") for s in SEEDS for m in ("OPSR", "OPSRQ"))
valid = v1 and v2
q1 = all(R_[f"OPSRQ-OPSR|hard|{st}"][0] > 0 and R_[f"OPSRQ-OPSR|hard|{st}"][1] > 0 for st in SETS)
q2 = all(R_[f"OPSRQ-OPSR|all|{st}"][0] >= -0.3 for st in SETS)
q3 = all(G_[f"OPSRQ-OPSR|hard|{st}"][0] > 0 for st in SETS)
if not valid:
    reading = "validity guard failed: criteria not evaluated (result invalid)"
elif q1 and q2 and q3:
    reading = "Q1, Q2, Q3 hold: the dispersion adds to OPSR; OPSR-Q becomes the main-model candidate"
elif q1 and q2:
    reading = "Q1 and Q2 hold, Q3 does not: the extra gain holds on ManyRx only"
elif q1:
    reading = "Q1 holds, Q2 does not: hard windows up, all windows down: a trade, not an improvement"
else:
    reading = "Q1 fails: OPSR already has this phase robustness; the dispersion adds nothing"
O["verdict"] = dict(valid=bool(valid), V1=bool(v1), V2=bool(v2), Q1=bool(q1), Q2=bool(q2), Q3=bool(q3), reading=reading)
L += ["=== readings (registered)", f"   valid {valid} (V1 {v1}, V2 {v2}); Q1 {q1}; Q2 {q2}; Q3 {q3}", "   " + reading]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
