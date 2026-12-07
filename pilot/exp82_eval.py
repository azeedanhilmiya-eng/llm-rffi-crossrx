"""Experiment 82 evaluation, written before any experiment-82 output existed (pre-registered in 千问实验记录.md, 2026-12-07
15:19; user "先登记频偏漂移轨道，跑起来"). ManyRx, seed 2023, folds 0-3; windows and states from fsrB (night1204_lib).
  B0 plain backbone and B2 = B0 + M2: experiment 80 (--dir80, night_1205/exp80w/ManyRx);
  B4 = B0 + M3 (arm Q, CFO orbit) and B5 = B0 + M2 + M3 (arm P with --cfo_sd): this experiment (--dir, ManyRx/ inside).
  sd of M3 per fold (registered): 4865 / 3990 / 5142 / 4725 Hz. Paired bootstrap over the 32 receivers (5000, RandomState(0)).
  validity: every arm's all-window CR >= 80 in every fold; guard: B0's fold 0 rerun with small_run24.py within 0.05 of
            experiment 80's (guard_b0.txt says "GUARD OK"); the registered self-checks recorded in every json of B4 and B5.
  W5: B4 - B0, all windows, CR and CRD points > 0 and lower bounds > 0.
  W6: B5 - B2: CR and CRD points > 0 -> "contributes", lower bounds > 0 -> "confirmed".
  W7: B5 - B0, as W5.
  conclusion: W5 holds and W6 at least "contributes" -> "M3 is the second module"; W5 holds, W6 below -> "M3 helps alone but
            overlaps M2"; W5 does not hold -> "M3 does not count".
  An arm stopped by the fold-0 rule (fold0_rule.txt) has no folds 1-3: its criteria are "not evaluated".
  report only: per-state differences; seen_same / seen_d34 accuracies; accuracy per transmitter and transmitter 4's share
            predicted as 1 or 2 on seen_d34 / CRD; receivers better / worse; epochs.
usage (in results/4090): python3 ../../exp82_eval.py --dir night_1207/exp82 --out night_1207/exp82/exp82_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from night1204_lib import SETS, SUBS, Setting, diff, fm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=".")
ap.add_argument("--dir", default="night_1207/exp82")
ap.add_argument("--dir80", default="night_1205/exp80w/ManyRx")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
RNG = {0: (1, 10), 1: (6, 40), 2: (3, 20), 3: (3, 20)}
SD = {0: 4865, 1: 3990, 2: 5142, 3: 4725}
ARMS = ("B0", "B2", "B4", "B5")
CONDS = ("seen_same", "seen_d34", "CR", "CRD")


def tag(m, r):
    lo, hi = RNG[r]
    s = SD[r]
    return {"B0": f"smallT_ManyRx_d64_noaug_r{r}_s2023",
            "B2": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_r{r}_s2023",
            "B4": f"smallQ_ManyRx_d64_noaug_osup_pk9_cfo{s}_r{r}_s2023",
            "B5": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_cfo{s}_r{r}_s2023"}[m]


def folder(m):
    return os.path.join(a.base, a.dir80) if m in ("B0", "B2") else os.path.join(a.base, a.dir, "ManyRx")


def want(m, r):
    lo, hi = RNG[r]
    w = dict(arm={"B0": "T", "B2": "P", "B4": "Q", "B5": "P"}[m], shift_aug=0.0, warmup=200, wd=0.0, label_smooth=0.0,
             lsc=False, dataset="ManyRx", seed=2023, round=r, max_steps=0, inner="", awgn="")
    if m in ("B2", "B5"):
        w.update(phs_min=lo, phs_max=hi)
    if m in ("B2", "B4", "B5"):
        w.update(phs_k=9, orbit_loss="sup", orbit_lambda=1.0)
    if m in ("B4", "B5"):   # small_run24.py (B0 and B2 were run by small_run22.py, which has no --lsc_amp)
        w.update(cfo_sd=float(SD[r]), lsc_amp=False)
    return w


S = Setting(a.base, "ManyRx", 2023)
stopped = []
rule = os.path.join(a.base, a.dir, "fold0_rule.txt")
if os.path.exists(rule):
    for line in open(rule):
        if line.startswith("STOP"):
            stopped += [m for m in line.split()[1:] if m not in stopped]
gp = os.path.join(a.base, a.dir, "guard_b0.txt")
guard_ok = any(line.strip() == "GUARD OK" for line in open(gp)) if os.path.exists(gp) else None
O = dict(stopped=stopped, guard_ok=guard_ok, guard_text=open(gp).read() if os.path.exists(gp) else None,
         info={}, acc={}, diff={}, fold_acc={}, report={}, verdict={})
LP = {}   # report only: (labels, predictions) per arm and condition, 4 folds pooled
for m in ARMS:
    ok, fold_acc, lp = {}, {}, {}
    for r in range(4):
        t = tag(m, r)
        p = os.path.join(folder(m), t + ".json")
        if not os.path.exists(p):
            continue
        J = json.load(open(p))
        A = J["args"]
        for k, v in want(m, r).items():
            got = A.get(k)
            assert (got is not None and abs(got - v) < 1e-12) if isinstance(v, float) else got == v, (t, k, got, v)
        c = J["res"][f"r{r}_s2023"]["cond"]
        fold_acc[r] = [c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]]
        O["info"][f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"],
                                      exp82=J["selfcheck"].get("exp82", {}), exp80=J["selfcheck"].get("exp80", {}))
        Z = np.load(os.path.join(folder(m), f"probs_{t}.npz"))
        pred = Z["probs"].astype(np.float32).argmax(1)
        lab = Z["label"].astype(int)
        names = [str(v) for v in Z["cond_names"]]
        for st in SETS:
            i, y, unit = S.W[(r, st)]
            mm = Z["cond"] == i
            assert np.array_equal(lab[mm], y) and np.array_equal(Z["unit"][mm].astype(int), unit), (t, st)
            ok.setdefault(st, []).append(pred[mm] == y)
        for cn in CONDS:
            mm = Z["cond"] == names.index(cn)
            lp.setdefault(cn, []).append((lab[mm], pred[mm]))
    O["fold_acc"][m] = fold_acc
    if len(fold_acc) == 4:
        S.OK[m] = {st: np.concatenate(v) for st, v in ok.items()}
        LP[m] = {cn: (np.concatenate([u[0] for u in v]), np.concatenate([u[1] for u in v])) for cn, v in lp.items()}
L = ["=== experiment 82, WiSig (ManyRx, seed 2023): accuracy all (aligned / late / truncated / weak / no L-STF / hard)"]
L.append(f"   guard (B0 fold 0 rerun): {O['guard_text'].strip() if O['guard_text'] else 'missing'}")
L.append(f"   fold-0 rule: stopped {stopped if stopped else 'none'}")
for m in ARMS:
    if m in S.OK:
        q = O["acc"][m] = S.acc(m)
        L.append(f"   {m} CR {q['CR'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CR'][1:])})  "
                 f"CRD {q['CRD'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CRD'][1:])})")
    else:
        L.append(f"   {m} incomplete: folds {sorted(O['fold_acc'].get(m, {}))}")
for m in ARMS:
    L.append(f"   {m} per fold (CR / CRD): " + "; ".join(f"r{r} {v[0]:.2f} / {v[1]:.2f}" for r, v in sorted(O["fold_acc"][m].items())))
PAIRS = (("B4", "B0"), ("B5", "B2"), ("B5", "B0"))
for m1, m2 in PAIRS:
    if m1 in S.OK and m2 in S.OK:
        for sub in SUBS:
            for st in SETS:
                O["diff"][f"{m1}-{m2}|{sub}|{st}"] = diff([S], m1, m2, sub, st)
        L.append(f"   {m1}-{m2}: all CR {fm(O['diff'][f'{m1}-{m2}|all|CR'])} CRD {fm(O['diff'][f'{m1}-{m2}|all|CRD'])}; "
                 + "; ".join(f"{sub} {O['diff'][f'{m1}-{m2}|{sub}|CR'][0]:+.2f} / {O['diff'][f'{m1}-{m2}|{sub}|CRD'][0]:+.2f}"
                             for sub in ("aligned", "weak", "no L-STF", "hard")))
        rx = np.concatenate([S.RX[st] for st in SETS])
        o1 = np.concatenate([S.OK[m1][st] for st in SETS])
        o2 = np.concatenate([S.OK[m2][st] for st in SETS])
        dr = np.array([o1[rx == u].mean() - o2[rx == u].mean() for u in np.unique(rx)])
        O["diff"][f"{m1}-{m2}|receivers_better_worse"] = [int((dr > 0).sum()), int((dr < 0).sum())]
        L.append(f"      receivers better / worse: {(dr > 0).sum()} / {(dr < 0).sum()} of {len(dr)}; min {100 * dr.min():+.2f}")
# report only: the four conditions, per transmitter, transmitter 4's confusions
L.append("=== report only: all four conditions (seen_same / seen_d34 / CR / CRD), per transmitter, transmitter 4")
for m in ARMS:
    if m not in LP:
        continue
    R = O["report"][m] = {}
    R["overall"] = {cn: float(100 * (LP[m][cn][0] == LP[m][cn][1]).mean()) for cn in CONDS}
    R["per_tx"] = {cn: [float(100 * (LP[m][cn][1][LP[m][cn][0] == t] == t).mean()) for t in range(10)] for cn in CONDS}
    R["tx4_as"] = {cn: {str(j): float(100 * (LP[m][cn][1][LP[m][cn][0] == 4] == j).mean()) for j in (1, 2)}
                   for cn in ("seen_same", "seen_d34", "CR", "CRD")}
    L.append(f"   {m}: " + " / ".join(f"{cn} {R['overall'][cn]:.2f}" for cn in CONDS)
             + "; tx4 as 1 / 2: " + " | ".join(f"{cn} {R['tx4_as'][cn]['1']:.1f} / {R['tx4_as'][cn]['2']:.1f}" for cn in ("seen_d34", "CRD")))
    for cn in CONDS:
        L.append(f"      {cn:9s} per tx: " + " ".join(f"{v:5.1f}" for v in R["per_tx"][cn]))
d = O["diff"]
pos = lambda k: all(d[f"{k}|all|{st}"][0] > 0 and d[f"{k}|all|{st}"][1] > 0 for st in SETS)  # noqa: E731
pts = lambda k: all(d[f"{k}|all|{st}"][0] > 0 for st in SETS)  # noqa: E731
valid = (all(v[0] >= 80 for m in ARMS for v in O["fold_acc"][m].values())
         and guard_ok is True
         and all(O["info"][f"{m}|r{r}"]["exp82"] for m in ("B4", "B5") for r in O["fold_acc"][m])
         and all(O["info"][f"B5|r{r}"]["exp80"] for r in O["fold_acc"]["B5"]))
V = O["verdict"]
V["valid"] = bool(valid)
V["W5"] = "not evaluated" if ("B4" in stopped or "B4-B0|all|CR" not in d) else bool(pos("B4-B0"))
V["W6"] = ("not evaluated" if ("B5" in stopped or "B5-B2|all|CR" not in d)
           else ("confirmed" if pos("B5-B2") else "contributes" if pts("B5-B2") else "no"))
V["W7"] = "not evaluated" if ("B5" in stopped or "B5-B0|all|CR" not in d) else bool(pos("B5-B0"))
if not valid:
    V["reading"] = "validity guard failed: criteria not evaluated (result invalid)"
elif V["W5"] is True and V["W6"] in ("contributes", "confirmed"):
    V["reading"] = "M3 is the second module: W5 holds and W6 is at least 'contributes'"
elif V["W5"] is True:
    V["reading"] = "M3 helps alone but overlaps M2: W5 holds, W6 below 'contributes'"
elif V["W5"] == "not evaluated":
    V["reading"] = "W5 not evaluated"
else:
    V["reading"] = "M3 does not count: W5 does not hold"
L.append("=== readings (registered)")
L.append("   " + "; ".join(f"{k} {v}" for k, v in V.items() if k != "reading"))
L.append("   " + V["reading"])
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
