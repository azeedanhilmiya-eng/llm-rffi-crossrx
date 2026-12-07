"""Experiment 68 evaluation, written before any experiment-68 output existed (pre-registered in 千问实验记录.md, 2026-12-04).
ManyRx, seed 2023, 4 folds, window-pooled; paired bootstrap over 32 receivers (5000, RandomState(0)). Hard = weak + no L-STF.
  Validity (all must hold, else the criteria are not evaluated):
    V1 this T0 vs experiment 48's T0: all-window CR and CRD each within 1.0;
    V2 TAc20 - T0 on hard windows: CR and CRD points > 0 with lower bounds > 0;
    V3 every arm's all-window CR >= 80.
  Q1 (phase reliance): TQ - T0 on hard windows, CR and CRD points >= 0.5 x (TAc20 - T0) and lower bounds > 0.
  Q2 (offset coverage): TAcW - TAc20 on no-L-STF windows, CR and CRD points >= +3.0.
usage (in results/4090): python3 ../../exp68_eval.py --dir day_1204/exp68 --out day_1204/exp68/exp68_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
CN, SETS = ["seen_same", "seen_d34", "CR", "CRD"], ("CR", "CRD")
S5 = ["aligned", "late", "truncated", "weak", "no L-STF"]
ARMS = {"T0": ("smallT_ManyRx_d64_noaug", dict(shift_aug=0.0)),
        "TAc20": ("smallT_ManyRx_d64_saug_circ", dict(shift_aug=0.5, shift_mode="circ", shift_min=3, shift_max=20)),
        "TAcW": ("smallT_ManyRx_d64_saug_circ_sr3-128", dict(shift_aug=0.5, shift_mode="circ", shift_min=3, shift_max=128)),
        "TQ": ("smallT_ManyRx_d64_saug_quad", dict(shift_aug=0.5, shift_mode="quad", shift_min=3, shift_max=20))}
REF48 = ("day_1203/exp48/ManyRx", "smallT_ManyRx_d64_noaug")


def boot(o1, o2, rx):
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return [float(100 * d[:, 1].sum() / d[:, 0].sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


present = [m for m, (t, _) in ARMS.items() if all(os.path.exists(os.path.join(a.dir, "ManyRx", f"{t}_r{r}_s2023.json")) for r in range(4))]
OK, RX, ST, info = {}, {}, {}, {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
    for i, st in enumerate(CN):
        if st not in SETS:
            continue
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, D, s0 = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"]
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2)))))
        for m, (d_, t_) in [(m, (os.path.join(a.dir, "ManyRx"), ARMS[m][0])) for m in present] + [("T0 (exp48)", REF48)]:
            Z = np.load(os.path.join(d_, f"probs_{t_}_r{r}_s2023.npz"))
            mm = Z["cond"] == i
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
            OK.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
    for m in present:
        J = json.load(open(os.path.join(a.dir, "ManyRx", f"{ARMS[m][0]}_r{r}_s2023.json")))
        A_ = J["args"]
        assert A_["arm"] == "T" and A_["round"] == r and A_["seed"] == 2023 and not A_["max_steps"] and not A_.get("wd") and not A_.get("label_smooth"), (m, r)
        for k, v in ARMS[m][1].items():
            assert A_.get(k, "zero" if k == "shift_mode" else None) == v, (m, r, k, A_.get(k))
        info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), shift=J["cr_shift"], selfcheck=J["selfcheck"].get("exp68_quad"))
OK = {k: np.concatenate(v) for k, v in OK.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
O = dict(present=present, acc={}, diff={}, info=info)
L = [f"=== experiment 68 (ManyRx seed 2023, 4 folds); arms with 4 folds: {present}", "   arm          CR all (aligned / late / truncated / weak / no L-STF)   CRD all"]
for m in present + ["T0 (exp48)"]:
    O["acc"][m] = {st: [float(100 * OK[(m, st)].mean())] + [float(100 * OK[(m, st)][ST[st] == s].mean()) for s in range(5)] for st in SETS}
    q = O["acc"][m]
    L.append(f"   {m:11s}  {q['CR'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CR'][1:])})  {q['CRD'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CRD'][1:])})")


def diff(m1, m2, sel):
    return {st: boot(OK[(m1, st)][np.isin(ST[st], sel)], OK[(m2, st)][np.isin(ST[st], sel)], RX[st][np.isin(ST[st], sel)]) for st in SETS}


fm = lambda d: "  ".join(f"{st} {d[st][0]:+.2f} [{d[st][1]:+.2f}, {d[st][2]:+.2f}]" for st in SETS)  # noqa: E731
for m1, m2 in (("TAc20", "T0"), ("TQ", "T0"), ("TAcW", "TAc20"), ("TAcW", "T0"), ("TQ", "TAc20")):
    if m1 in present and m2 in present:
        for sub, sel in (("all", (0, 1, 2, 3, 4)), ("hard", (3, 4)), ("no L-STF", (4,)), ("aligned", (0,))):
            O["diff"][f"{m1}-{m2}|{sub}"] = diff(m1, m2, sel)
            L.append(f"   {m1:5s} - {m2:5s} {sub:8s} {fm(O['diff'][f'{m1}-{m2}|{sub}'])}")
need = {"T0", "TAc20", "TAcW", "TQ"}
if not need <= set(present):
    reading, v = f"arms missing {sorted(need - set(present))}: criteria involving them not evaluated", {}
else:
    d = O["diff"]
    v1 = all(abs(O["acc"]["T0"][st][0] - O["acc"]["T0 (exp48)"][st][0]) <= 1.0 for st in SETS)
    v2 = all(d["TAc20-T0|hard"][st][0] > 0 and d["TAc20-T0|hard"][st][1] > 0 for st in SETS)
    v3 = all(O["acc"][m]["CR"][0] >= 80 for m in present)
    q1 = all(d["TQ-T0|hard"][st][0] >= 0.5 * d["TAc20-T0|hard"][st][0] and d["TQ-T0|hard"][st][1] > 0 for st in SETS)
    q2 = all(d["TAcW-TAc20|no L-STF"][st][0] >= 3.0 for st in SETS)
    v = dict(V1=bool(v1), V2=bool(v2), V3=bool(v3), Q1=bool(q1), Q2=bool(q2))
    if not (v1 and v2 and v3):
        reading = "validity guard failed: criteria not evaluated (result invalid)"
    elif q1 and not q2:
        reading = "Q1 holds, Q2 does not: phase reliance (A) supported, offset coverage (B) not"
    elif q2 and not q1:
        reading = "Q2 holds, Q1 does not: offset coverage (B) supported, phase reliance (A) not"
    elif q1 and q2:
        reading = "Q1 and Q2 hold: both mechanisms act"
    else:
        reading = "neither Q1 nor Q2 holds: mechanism still unknown"
O["verdict"] = dict(**v, reading=reading)
L.append("=== readings (registered)")
L.append(f"   {v}")
L.append("   " + reading)
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
