"""Experiment 78 evaluation, WiSig part (strength of the random smooth all-pass chosen on held-out training receivers),
written before any experiment-78 output existed (pre-registered in 千问实验记录.md, 2026-12-05 11:03).
  Selection (inner, --inner 0/3; night_1205/exp78w/inner/<ds>): for every dataset, fold and seed, score(d) = mean of the
  all-window CR and CRD accuracy on the held-out training receivers; d_hat = argmax (within 0.1 of the best -> the smallest d).
  Selected model: the full-training run with strength d_hat for that fold and seed (T0, TPh20: experiments 68-73 locations;
  TPh5 / 10 / 40 / 80: night_1205/exp78w/full/<ds>). Outer evaluation: three seeds pooled per dataset, paired bootstrap over
  receivers (5000, RandomState(0)).
  validity: every strength's all-window CR >= 80 in every setting; arguments checked while loading.
  M1: SEL - T0, all windows, CR and CRD points > 0 and lower bounds > 0, both datasets.
  M2: SEL - TPh20, all windows, CR and CRD points >= -0.3, both datasets.
  M4 (separate reading): d_hat >= 20 in >= 9 of the 12 selections of each dataset.
usage (in results/4090): python3 ../../exp78_eval.py --out night_1205/exp78w/exp78w_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night1204_lib as NL  # noqa: E402
from night1204_lib import SETS, Setting, diff, fm, pooled_acc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=".")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
_T = dict(arm="T", wd=0.0, label_smooth=0.0)
RNG = {5: (1, 5), 10: (1, 10), 20: (3, 20), 40: (6, 40), 80: (12, 80)}
VT = {0: "d64_noaug", 5: "d64_saug_phs_sr1-5", 10: "d64_saug_phs_sr1-10", 20: "d64_saug_phs", 40: "d64_saug_phs_sr6-40", 80: "d64_saug_phs_sr12-80"}
for d in (5, 10, 40, 80):
    NL.ARMS[f"TPh{d}"] = (VT[d], dict(_T, shift_aug=0.5, shift_mode="phs", shift_min=RNG[d][0], shift_max=RNG[d][1]))
NAME = {0: "T0", 5: "TPh5", 10: "TPh10", 20: "TPh20", 40: "TPh40", 80: "TPh80"}
DOSES = (0, 5, 10, 20, 40, 80)
SEEDS = (2023, 2024, 2025)


def folder(d, ds, seed):
    return None if d in (0, 20) else f"night_1205/exp78w/full/{ds}"


O = dict(inner={}, chosen={}, acc={}, pooled={}, curve={})
L = ["=== experiment 78 (WiSig): strength of the random smooth all-pass chosen on held-out training receivers"]
C = {}
for ds in ("ManyRx", "ManySig"):
    C[ds] = []
    for seed in SEEDS:
        S = Setting(a.base, ds, seed)
        for d in DOSES:
            S.load(NAME[d], folder=folder(d, ds, seed))
        S.load("OPSR")
        sel = {st: [] for st in SETS}
        starts = {st: np.cumsum([0] + [len(S.W[(r, st)][1]) for r in range(4)]) for st in SETS}
        for r in range(4):
            sc = {}
            for d in DOSES:
                t = f"smallT_{ds}_{VT[d]}_in0of3_r{r}_s{seed}"
                J = json.load(open(os.path.join(a.base, f"night_1205/exp78w/inner/{ds}", t + ".json")))
                A_ = J["args"]
                assert A_["inner"] == "0/3" and A_["round"] == r and A_["seed"] == seed and A_["dataset"] == ds and not A_["max_steps"], t
                assert A_["arm"] == "T" and (A_["shift_aug"] == 0 if d == 0 else (A_["shift_mode"] == "phs" and (A_["shift_min"], A_["shift_max"]) == RNG[d])), t
                c = J["res"][f"r{r}_s{seed}"]["cond"]
                sc[d] = 0.5 * (c["CR"]["overall"]["all"] + c["CRD"]["overall"]["all"])
            best = max(sc.values())
            dh = min(d for d in DOSES if sc[d] >= best - 0.1)
            O["inner"][f"{ds}|r{r}|s{seed}"] = sc
            O["chosen"][f"{ds}|r{r}|s{seed}"] = dh
            for st in SETS:
                lo, hi = starts[st][r], starts[st][r + 1]
                sel[st].append(S.OK[NAME[dh]][st][lo:hi])
        S.OK["SEL"] = {st: np.concatenate(v) for st, v in sel.items()}
        C[ds].append(S)
        for m in [NAME[d] for d in DOSES] + ["SEL", "OPSR"]:
            O["acc"][f"{ds} s{seed}|{m}"] = S.acc(m)
    ch = [O["chosen"][f"{ds}|r{r}|s{s}"] for s in SEEDS for r in range(4)]
    L.append(f"--- {ds}: chosen strengths (fold 0-3 x seeds 2023-2025): {ch}")
    P = O["pooled"][ds] = {}
    O["curve"][ds] = {}
    L.append(f"   outer accuracy, seeds pooled (all / hard, CR | CRD):")
    for m in [NAME[d] for d in DOSES] + ["SEL", "OPSR"]:
        q = {f"{sub}|{st}": pooled_acc(C[ds], m, sub, st) for sub in ("all", "hard", "aligned") for st in SETS}
        O["curve"][ds][m] = q
        L.append(f"   {m:5s} {q['all|CR']:6.2f} / {q['hard|CR']:6.2f} | {q['all|CRD']:6.2f} / {q['hard|CRD']:6.2f}")
    for k in ("SEL-T0", "SEL-TPh20", "SEL-OPSR"):
        m1, m2 = k.split("-")
        for sub in ("all", "hard", "aligned"):
            for st in SETS:
                P[f"{k}|{sub}|{st}"] = diff(C[ds], m1, m2, sub, st)
        L.append(f"   {k:9s} all CR {fm(P[f'{k}|all|CR'])} CRD {fm(P[f'{k}|all|CRD'])} | hard CR {fm(P[f'{k}|hard|CR'])} CRD {fm(P[f'{k}|hard|CRD'])}")
    post = max(DOSES, key=lambda d: O["curve"][ds][NAME[d]]["all|CR"] + O["curve"][ds][NAME[d]]["all|CRD"])
    O["curve"][ds]["posthoc_best"] = post
    L.append(f"   post-hoc best fixed strength on the outer receivers (all windows, CR + CRD): {post}; chosen strengths above")
valid = all(O["acc"][f"{ds} s{s}|{NAME[d]}"]["CR"][0] >= 80 for ds in ("ManyRx", "ManySig") for s in SEEDS for d in DOSES)
m1 = all(O["pooled"][ds][f"SEL-T0|all|{st}"][0] > 0 and O["pooled"][ds][f"SEL-T0|all|{st}"][1] > 0 for ds in ("ManyRx", "ManySig") for st in SETS)
m2 = all(O["pooled"][ds][f"SEL-TPh20|all|{st}"][0] >= -0.3 for ds in ("ManyRx", "ManySig") for st in SETS)
m4 = all(sum(O["chosen"][f"{ds}|r{r}|s{s}"] >= 20 for s in SEEDS for r in range(4)) >= 9 for ds in ("ManyRx", "ManySig"))
O["verdict"] = dict(valid=bool(valid), M1=bool(m1), M2=bool(m2), M4=bool(m4))
L += ["=== readings (registered; M3 is the LoRa part)", f"   valid {valid}; M1 {m1}; M2 {m2}; M4 {m4}"]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
