"""Experiment 69 evaluation, written before any experiment-69 output existed (pre-registered in 千问实验记录.md, 2026-12-04).
Arms T0, TAc20, TQ (small_run18.py) on ManySig seed 2023 and ManyRx seeds 2024, 2025, 4 folds each. Window-pooled; paired
bootstrap over receivers (5000, RandomState(0)); hard = weak + no L-STF.
  validity: in every setting TAc20 - T0 on hard windows has CR and CRD points > 0; pooled ManyRx 2024+2025 lower bounds > 0;
            every arm's all-window CR >= 80.
  R1 ManyRx: pooled 2024+2025, TQ - T0 on hard windows, CR and CRD points >= 0.5 x (TAc20 - T0) with lower bounds > 0;
             each seed's points >= 0.5 x (TAc20 - T0).
  R2 ManySig: TQ - T0 on hard windows, CR and CRD points >= 0.5 x (TAc20 - T0).
usage (in results/4090): python3 ../../exp69_eval.py --dir day_1204/exp69 --out day_1204/exp69/exp69_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--exp68", default="day_1204/exp68/ManyRx")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
CN, SETS = ["seen_same", "seen_d34", "CR", "CRD"], ("CR", "CRD")
BDIR = {"ManyRx": "fsrB", "ManySig": "fair_1123/manysig"}
ARMS = {"T0": ("noaug", dict(shift_aug=0.0)), "TAc20": ("saug_circ", dict(shift_aug=0.5, shift_mode="circ", shift_min=3, shift_max=20)),
        "TQ": ("saug_quad", dict(shift_aug=0.5, shift_mode="quad", shift_min=3, shift_max=20))}


def boot(o1, o2, rx):
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return [float(100 * d[:, 1].sum() / d[:, 0].sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def collect(ds, seed, d_):
    OK, RX, ST, info = {}, {}, {}, {}
    for r in range(4):
        B = np.load(os.path.join(BDIR[ds], f"fresh_B_r{r}.npz"))
        for i, st in enumerate(CN):
            if st not in SETS:
                continue
            y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
            cls, D, s0 = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"]
            RX.setdefault(st, []).append(r * 100 + unit // 10)
            ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2)))))
            for m, (t_, _) in ARMS.items():
                Z = np.load(os.path.join(d_, f"probs_smallT_{ds}_d64_{t_}_r{r}_s{seed}.npz"))
                mm = Z["cond"] == i
                assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (ds, seed, m, r, st)
                OK.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
        for m, (t_, want) in ARMS.items():
            J = json.load(open(os.path.join(d_, f"smallT_{ds}_d64_{t_}_r{r}_s{seed}.json")))
            A_ = J["args"]
            assert A_["arm"] == "T" and A_["round"] == r and A_["seed"] == seed and A_["dataset"] == ds and not A_["max_steps"], (ds, seed, m, r)
            for k, v in want.items():
                assert A_.get(k, "zero" if k == "shift_mode" else None) == v, (ds, seed, m, r, k, A_.get(k))
            info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), shift=J["cr_shift"])
    cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
    return cat(OK), cat(RX), cat(ST), info


def diffs(OK, RX, ST):
    out = {}
    for m1, m2 in (("TAc20", "T0"), ("TQ", "T0"), ("TQ", "TAc20")):
        for sub, sel in (("all", (0, 1, 2, 3, 4)), ("hard", (3, 4)), ("aligned", (0,))):
            for st in SETS:
                msk = np.isin(ST[st], sel)
                out[f"{m1}-{m2}|{sub}|{st}"] = boot(OK[(m1, st)][msk], OK[(m2, st)][msk], RX[st][msk])
    return out


SET = {"ManySig s2023": ("ManySig", 2023, os.path.join(a.dir, "ManySig")), "ManyRx s2024": ("ManyRx", 2024, os.path.join(a.dir, "ManyRx")),
       "ManyRx s2025": ("ManyRx", 2025, os.path.join(a.dir, "ManyRx")), "ManyRx s2023 (exp 68)": ("ManyRx", 2023, a.exp68)}
O, C = dict(acc={}, diff={}, pooled={}), {}
L = ["=== experiment 69: T0 / TAc20 / TQ; accuracy all (aligned / late / truncated / weak / no L-STF)"]
fm = lambda d: f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"  # noqa: E731
for name, (ds, seed, d_) in SET.items():
    OK, RX, ST, info = collect(ds, seed, d_)
    C[name] = (OK, RX, ST)
    L.append(f"--- {name} ({len(np.unique(RX['CR']))} receivers)")
    for m in ARMS:
        O["acc"][f"{name}|{m}"] = {st: [float(100 * OK[(m, st)].mean())] + [float(100 * OK[(m, st)][ST[st] == s].mean()) for s in range(5)] for st in SETS}
        q = O["acc"][f"{name}|{m}"]
        L.append(f"   {m:5s} CR {q['CR'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CR'][1:])})  CRD {q['CRD'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CRD'][1:])})")
    d = O["diff"][name] = diffs(OK, RX, ST)
    for k in ("TAc20-T0|hard", "TQ-T0|hard", "TQ-TAc20|hard", "TQ-T0|all", "TQ-T0|aligned"):
        L.append(f"   {k:16s} CR {fm(d[k + '|CR'])}  CRD {fm(d[k + '|CRD'])}")


def pool(names):
    OK, RX, ST = {}, {}, {}
    for n in names:
        o, rx, s = C[n]
        for k, v in o.items():
            OK.setdefault(k, []).append(v)
        for st in SETS:
            RX.setdefault(st, []).append(rx[st])
            ST.setdefault(st, []).append(s[st])
    cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
    return diffs(cat(OK), cat(RX), cat(ST))


for key, names in (("ManyRx 2024+2025", ["ManyRx s2024", "ManyRx s2025"]), ("ManyRx 2023+2024+2025 (report only)", ["ManyRx s2023 (exp 68)", "ManyRx s2024", "ManyRx s2025"])):
    d = O["pooled"][key] = pool(names)
    L.append(f"--- pooled {key}")
    for k in ("TAc20-T0|hard", "TQ-T0|hard", "TQ-TAc20|hard", "TQ-T0|all"):
        L.append(f"   {k:16s} CR {fm(d[k + '|CR'])}  CRD {fm(d[k + '|CRD'])}")
D, P = O["diff"], O["pooled"]["ManyRx 2024+2025"]
half = lambda d, st: d[f"TQ-T0|hard|{st}"][0] >= 0.5 * d[f"TAc20-T0|hard|{st}"][0]  # noqa: E731
valid = (all(D[n][f"TAc20-T0|hard|{st}"][0] > 0 for n in ("ManySig s2023", "ManyRx s2024", "ManyRx s2025") for st in SETS)
         and all(P[f"TAc20-T0|hard|{st}"][1] > 0 for st in SETS)
         and all(O["acc"][f"{n}|{m}"]["CR"][0] >= 80 for n in ("ManySig s2023", "ManyRx s2024", "ManyRx s2025") for m in ARMS))
r1 = all(half(P, st) and P[f"TQ-T0|hard|{st}"][1] > 0 for st in SETS) and all(half(D[n], st) for n in ("ManyRx s2024", "ManyRx s2025") for st in SETS)
r2 = all(half(D["ManySig s2023"], st) for st in SETS)
if not valid:
    reading = "validity guard failed: criteria not evaluated (result invalid)"
elif r1 and r2:
    reading = "R1 and R2 hold: the phase-reliance mechanism is confirmed"
elif r1:
    reading = "R1 holds, R2 does not: holds on ManyRx, not confirmed on ManySig"
else:
    reading = "R1 fails: experiment 68 did not replicate on the new seeds"
O["verdict"] = dict(valid=bool(valid), R1=bool(r1), R2=bool(r2), reading=reading)
L.append("=== readings (registered)")
L.append(f"   valid {valid}; R1 {r1}; R2 {r2}")
L.append("   " + reading)
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
