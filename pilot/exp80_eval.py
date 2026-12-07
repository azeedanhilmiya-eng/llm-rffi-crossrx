"""Experiment 80 evaluation, WiSig part (step 1), written before any experiment-80 output existed (pre-registered in
千问实验记录.md, 2026-12-05 19:01, amended 19:11). ManyRx, seed 2023, folds 0-3; windows and states from fsrB (night1204_lib).
  B0 plain backbone; B1 = B0 + M1; B2 = B0 + M2; B3 = B0 + M1 + M2 (night_1205/exp80w/ManyRx). Paired bootstrap over the
  32 receivers (5000, RandomState(0)).
  validity: every arm's all-window CR >= 80 in every fold; B0 - T0 (experiment 68, same settings), all windows, CR and CRD both
            within +-1.5; the registered self-checks passed (recorded in every json of B1-B3).
  W1: B1 - B0, all windows, CR and CRD points > 0 and lower bounds > 0.   W2: B2 - B0, the same.   W3: B3 - B0, the same.
  W4 (separate reading): B3 - B2 (M1 given M2) and B3 - B1 (M2 given M1): CR and CRD points > 0 -> "contributes",
            lower bounds > 0 -> "confirmed".
  An arm stopped by the fold-0 rule (fold0_rule.txt) has no folds 1-3: its criteria are "not evaluated".
  Amendment 19:33 (user "M1 只做幅度，按这个改登记重跑"; edited 19:3x, before any B1 / B3 output existed): B1 and B3 use the
  amplitude-only M1a (small_run23.py --lsc_amp, tag "_lsca"); the criteria are unchanged.
usage (in results/4090): python3 ../../exp80_eval.py --out night_1205/exp80w/exp80w_eval.json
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
ap.add_argument("--dir", default="night_1205/exp80w")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
RNG = {0: (1, 10), 1: (6, 40), 2: (3, 20), 3: (3, 20)}
ARMS = ("B0", "B1", "B2", "B3")


def tag(m, r):
    lo, hi = RNG[r]
    return {"B0": f"smallT_ManyRx_d64_noaug_r{r}_s2023", "B1": f"smallT_ManyRx_d64_noaug_lsca_r{r}_s2023",
            "B2": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_r{r}_s2023",
            "B3": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_lsca_r{r}_s2023"}[m]


def want(m, r):
    lo, hi = RNG[r]
    w = dict(arm="T" if m in ("B0", "B1") else "P", shift_aug=0.0, warmup=200, wd=0.0, label_smooth=0.0, lsc=False,
             dataset="ManyRx", seed=2023, round=r, max_steps=0, inner="", awgn="")
    if m in ("B1", "B3"):   # amendment 19:33: amplitude-only M1a (small_run23.py)
        w["lsc_amp"] = True
    if m in ("B2", "B3"):
        w.update(phs_min=lo, phs_max=hi, phs_k=9, orbit_loss="sup", orbit_lambda=1.0)
    return w


S = Setting(a.base, "ManyRx", 2023)
S.load("T0")
D = os.path.join(a.base, a.dir, "ManyRx")
stopped = []
for _rf in ("fold0_rule.txt", "fold0_rule_b.txt", "fold0_rule_c.txt"):   # stages q1205_03 / 04 (B0, B2) / 05 (B1, B3)
    rule = os.path.join(a.base, a.dir, _rf)
    if os.path.exists(rule):
        for line in open(rule):
            if line.startswith("STOP"):
                stopped += [m for m in line.split()[1:] if m not in stopped]
O = dict(stopped=stopped, info={}, acc={}, diff={}, fold_acc={}, verdict={})
have = {}
for m in ARMS:
    ok, fold_acc = {}, {}
    for r in range(4):
        t = tag(m, r)
        p = os.path.join(D, t + ".json")
        if not os.path.exists(p):
            continue
        J = json.load(open(p))
        A = J["args"]
        for k, v in want(m, r).items():
            got = A.get(k)
            assert (abs(got - v) < 1e-12) if isinstance(v, float) else got == v, (t, k, got, v)
        c = J["res"][f"r{r}_s2023"]["cond"]
        fold_acc[r] = [c["CR"]["overall"]["all"], c["CRD"]["overall"]["all"]]
        sc = J["selfcheck"].get("exp80", {})
        O["info"][f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], exp80=sc, cr_shift=J.get("cr_shift"))
        Z = np.load(os.path.join(D, f"probs_{t}.npz"))
        for st in SETS:
            i, y, unit = S.W[(r, st)]
            mm = Z["cond"] == i
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (t, st)
            ok.setdefault(st, []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
    O["fold_acc"][m] = fold_acc
    have[m] = len(fold_acc) == 4
    if have[m]:
        S.OK[m] = {st: np.concatenate(v) for st, v in ok.items()}
L = ["=== experiment 80, WiSig (ManyRx, seed 2023): accuracy all (aligned / late / truncated / weak / no L-STF / hard)"]
L.append(f"   fold-0 rule: stopped {stopped if stopped else 'none'}")
for m in ("T0",) + ARMS:
    if m in S.OK:
        q = O["acc"][m] = S.acc(m)
        L.append(f"   {m:3s} CR {q['CR'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CR'][1:])})  "
                 f"CRD {q['CRD'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CRD'][1:])})")
    else:
        L.append(f"   {m:3s} incomplete: folds {sorted(O['fold_acc'].get(m, {}))}")
for m in ARMS:
    L.append(f"   {m} per fold (CR / CRD): " + "; ".join(f"r{r} {v[0]:.2f} / {v[1]:.2f}" for r, v in sorted(O["fold_acc"][m].items())))
PAIRS = (("B1", "B0"), ("B2", "B0"), ("B3", "B0"), ("B3", "B2"), ("B3", "B1"), ("B0", "T0"))
for m1, m2 in PAIRS:
    if m1 in S.OK and m2 in S.OK:
        for sub in SUBS:
            for st in SETS:
                O["diff"][f"{m1}-{m2}|{sub}|{st}"] = diff([S], m1, m2, sub, st)
        L.append(f"   {m1}-{m2}: all CR {fm(O['diff'][f'{m1}-{m2}|all|CR'])} CRD {fm(O['diff'][f'{m1}-{m2}|all|CRD'])}; "
                 + "; ".join(f"{sub} {O['diff'][f'{m1}-{m2}|{sub}|CR'][0]:+.2f} / {O['diff'][f'{m1}-{m2}|{sub}|CRD'][0]:+.2f}"
                             for sub in ("aligned", "weak", "no L-STF", "hard")))
        # report only: receivers better / worse (CR and CRD windows together)
        rx = np.concatenate([S.RX[st] for st in SETS])
        o1 = np.concatenate([S.OK[m1][st] for st in SETS])
        o2 = np.concatenate([S.OK[m2][st] for st in SETS])
        dr = np.array([o1[rx == u].mean() - o2[rx == u].mean() for u in np.unique(rx)])
        O["diff"][f"{m1}-{m2}|receivers_better_worse"] = [int((dr > 0).sum()), int((dr < 0).sum())]
        L.append(f"      receivers better / worse: {(dr > 0).sum()} / {(dr < 0).sum()} of {len(dr)}; min {100 * dr.min():+.2f}")
d = O["diff"]
pos = lambda k: all(d[f"{k}|all|{st}"][0] > 0 and d[f"{k}|all|{st}"][1] > 0 for st in SETS)  # noqa: E731
pts = lambda k: all(d[f"{k}|all|{st}"][0] > 0 for st in SETS)  # noqa: E731
valid = (all(v[0] >= 80 for m in ARMS for v in O["fold_acc"][m].values())
         and "B0-T0|all|CR" in d and all(abs(d[f"B0-T0|all|{st}"][0]) <= 1.5 for st in SETS)
         and all(O["info"][f"{m}|r{r}"]["exp80"] for m in ("B1", "B2", "B3") for r in O["fold_acc"][m]))
V = O["verdict"]
V["valid"] = bool(valid)
for name, k, m in (("W1", "B1-B0", "B1"), ("W2", "B2-B0", "B2"), ("W3", "B3-B0", "B3")):
    V[name] = "not evaluated" if (m in stopped or k + "|all|CR" not in d) else bool(pos(k))
for name, k in (("W4 M1 given M2", "B3-B2"), ("W4 M2 given M1", "B3-B1")):
    V[name] = "not evaluated" if k + "|all|CR" not in d else ("confirmed" if pos(k) else "contributes" if pts(k) else "no")
if not valid:
    V["reading"] = "validity guard failed: criteria not evaluated (result invalid)"
elif all(V[w] is True for w in ("W1", "W2", "W3")):
    V["reading"] = "W1, W2, W3 hold: both modules beat the plain backbone on WiSig"
else:
    V["reading"] = "; ".join(f"{w} {V[w]}" for w in ("W1", "W2", "W3"))
L.append("=== readings (registered)")
L.append("   " + "; ".join(f"{k} {v}" for k, v in V.items() if k != "reading"))
L.append("   " + V["reading"])
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
