"""Experiment 84 evaluation, written before any experiment-84 output existed (pre-registered in 千问实验记录.md, 2026-12-07
17:02; user "做窗内自校准层"). ManyRx, seed 2023, folds 0-3; windows and states from fsrB (night1204_lib).
  B0 plain backbone and B2 = B0 + M2: experiment 80 (--dir80, night_1205/exp80w/ManyRx);
  B6 = B0 + M5 (arm T --wsc) and B7 = B0 + M2 + M5 (arm P --wsc): this experiment (--dir, ManyRx/ inside).
  Paired bootstrap over the 32 receivers (5000, RandomState(0)).
  validity: every arm's all-window CR >= 80 in every fold; guard: B0's fold 0 rerun with small_run25.py within 0.05 of
            experiment 80's (guard_b0.txt says "GUARD OK"); the registered self-checks recorded in every json of B6 and B7.
  W8: B6 - B0, all windows, CR and CRD points > 0 and lower bounds > 0.
  W9: B7 - B2: CR and CRD points > 0 -> "contributes", lower bounds > 0 -> "confirmed".
  W10: B7 - B0, as W8.
  conclusion: W8 holds and W9 at least "contributes" -> "M5 is the second module"; W8 holds, W9 below -> "M5 helps alone but
            overlaps M2"; W8 does not hold -> "M5 does not count".
  An arm stopped by the fold-0 rule (fold0_rule.txt) has no folds 1-3: its criteria are "not evaluated".
  report only: per-state differences; the CR differences without the windows experiment 83 marked "anomalous CFO and
            shape-inconsistent" (night_1207/exp83/exp83_foreign_day{1,2}.npz); gamma and |gamma W g| / |h| after training;
            seen_same / seen_d34 accuracies; receivers better / worse; epochs.
usage (in results/4090): python3 ../../exp84_eval.py --dir night_1207/exp84 --out night_1207/exp84/exp84_eval.json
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
ap.add_argument("--dir", default="night_1207/exp84")
ap.add_argument("--foreign", default="night_1207/exp83")
ap.add_argument("--dir80", default="night_1205/exp80w/ManyRx")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
RNG = {0: (1, 10), 1: (6, 40), 2: (3, 20), 3: (3, 20)}
ARMS = ("B0", "B2", "B6", "B7")
CONDS = ("seen_same", "seen_d34", "CR", "CRD")


def tag(m, r):
    lo, hi = RNG[r]
    return {"B0": f"smallT_ManyRx_d64_noaug_r{r}_s2023",
            "B2": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_r{r}_s2023",
            "B6": f"smallT_ManyRx_d64_noaug_wsc_r{r}_s2023",
            "B7": f"smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_wsc_r{r}_s2023"}[m]


def folder(m):
    return os.path.join(a.base, a.dir80) if m in ("B0", "B2") else os.path.join(a.base, a.dir, "ManyRx")


def want(m, r):
    lo, hi = RNG[r]
    w = dict(arm={"B0": "T", "B2": "P", "B6": "T", "B7": "P"}[m], shift_aug=0.0, warmup=200, wd=0.0, label_smooth=0.0,
             lsc=False, dataset="ManyRx", seed=2023, round=r, max_steps=0, inner="", awgn="")
    if m in ("B2", "B7"):
        w.update(phs_min=lo, phs_max=hi, phs_k=9, orbit_loss="sup", orbit_lambda=1.0)
    if m in ("B6", "B7"):   # small_run25.py (B0 and B2 were run by small_run22.py, which has no --lsc_amp / --cfo_sd / --wsc)
        w.update(wsc=True, wsc_d=32, wsc_heads=2, wsc_ff=64, wsc_eps=0.05, cfo_sd=0.0, lsc_amp=False)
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
                                      exp84=J["selfcheck"].get("exp84", {}), exp80=J["selfcheck"].get("exp80", {}),
                                      trained=J["selfcheck"].get("exp84_trained"))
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
L = ["=== experiment 84, WiSig (ManyRx, seed 2023): accuracy all (aligned / late / truncated / weak / no L-STF / hard)"]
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
PAIRS = (("B6", "B0"), ("B7", "B2"), ("B7", "B0"))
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
L.append("=== report only: all four conditions (seen_same / seen_d34 / CR / CRD), per transmitter")
for m in ARMS:
    if m not in LP:
        continue
    R = O["report"][m] = {}
    R["overall"] = {cn: float(100 * (LP[m][cn][0] == LP[m][cn][1]).mean()) for cn in CONDS}
    R["per_tx"] = {cn: [float(100 * (LP[m][cn][1][LP[m][cn][0] == t] == t).mean()) for t in range(10)] for cn in CONDS}
    L.append(f"   {m}: " + " / ".join(f"{cn} {R['overall'][cn]:.2f}" for cn in CONDS))
    for cn in CONDS:
        L.append(f"      {cn:9s} per tx: " + " ".join(f"{v:5.1f}" for v in R["per_tx"][cn]))
# report only: CR / CRD differences without experiment 83's "anomalous CFO and shape-inconsistent" windows (days 1-2 = CR only)
fp = [os.path.join(a.base, a.foreign, f"exp83_foreign_day{dd}.npz") for dd in (1, 2)]
if all(os.path.exists(p_) for p_ in fp) and all(m in S.OK for m in ("B0", "B2", "B6", "B7")):
    FG = {dd: dict(np.load(p_)) for dd, p_ in zip((1, 2), fp)}
    mask = []
    for r in range(4):
        i, y, unit = S.W[(r, "CR")]
        mk = np.zeros(len(y), bool)
        for u in np.unique(unit):
            rx, dd = int(u) // 10, int(u) % 10
            fb = unit == u
            fmk = FG[dd]["rx"] == rx
            assert np.array_equal(FG[dd]["y"][fmk].astype(int), y[fb])
            mk[fb] = (np.abs(FG[dd]["f80r"][fmk]) >= 100e3) & (FG[dd]["nc"][fmk].astype(int) != y[fb])
        mask.append(mk)
    mask = np.concatenate(mask)
    keep = ~mask
    rxc = S.RX["CR"]
    from night1204_lib import boot  # noqa: E402
    O["report"]["clean_CR"] = {f"{m1}-{m2}": boot(S.OK[m1]["CR"][keep], S.OK[m2]["CR"][keep], rxc[keep]) for m1, m2 in PAIRS}
    O["report"]["clean_CR_acc"] = {m: float(100 * S.OK[m]["CR"][keep].mean()) for m in ARMS}
    L.append(f"=== report only: CR without the {int(mask.sum())} experiment-83 foreign windows: acc " + ", ".join(f"{m} {v:.2f}" for m, v in O["report"]["clean_CR_acc"].items())
             + "; " + "; ".join(f"{k} {fm(v)}" for k, v in O["report"]["clean_CR"].items()))
O["report"]["trained"] = {k: v["trained"] for k, v in O["info"].items() if v.get("trained")}
if O["report"]["trained"]:
    L.append("=== report only: trained branch (gamma; |gamma W g| / |h| p10/p50/p90): " + "; ".join(
        f"{k} {v['gamma']:+.3f} {np.round(v['ratio_pct'], 3).tolist()}" for k, v in O["report"]["trained"].items()))
d = O["diff"]
pos = lambda k: all(d[f"{k}|all|{st}"][0] > 0 and d[f"{k}|all|{st}"][1] > 0 for st in SETS)  # noqa: E731
pts = lambda k: all(d[f"{k}|all|{st}"][0] > 0 for st in SETS)  # noqa: E731
valid = (all(v[0] >= 80 for m in ARMS for v in O["fold_acc"][m].values())
         and guard_ok is True
         and all(O["info"][f"{m}|r{r}"]["exp84"] for m in ("B6", "B7") for r in O["fold_acc"][m])
         and all(O["info"][f"B7|r{r}"]["exp80"] for r in O["fold_acc"]["B7"]))
V = O["verdict"]
V["valid"] = bool(valid)
V["W8"] = "not evaluated" if ("B6" in stopped or "B6-B0|all|CR" not in d) else bool(pos("B6-B0"))
V["W9"] = ("not evaluated" if ("B7" in stopped or "B7-B2|all|CR" not in d)
           else ("confirmed" if pos("B7-B2") else "contributes" if pts("B7-B2") else "no"))
V["W10"] = "not evaluated" if ("B7" in stopped or "B7-B0|all|CR" not in d) else bool(pos("B7-B0"))
if not valid:
    V["reading"] = "validity guard failed: criteria not evaluated (result invalid)"
elif V["W8"] is True and V["W9"] in ("contributes", "confirmed"):
    V["reading"] = "M5 is the second module: W8 holds and W9 is at least 'contributes'"
elif V["W8"] is True:
    V["reading"] = "M5 helps alone but overlaps M2: W8 holds, W9 below 'contributes'"
elif V["W8"] == "not evaluated":
    V["reading"] = "W8 not evaluated"
else:
    V["reading"] = "M5 does not count: W8 does not hold"
L.append("=== readings (registered)")
L.append("   " + "; ".join(f"{k} {v}" for k, v in V.items() if k != "reading"))
L.append("   " + V["reading"])
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
