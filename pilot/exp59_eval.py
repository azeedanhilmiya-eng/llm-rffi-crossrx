"""Experiment 59 evaluation, written before any experiment-59 output existed (pre-registered in 千问实验记录.md,
2026-12-04 01:16). TKP = TinyK with the fixed lag-20 autocorrelation timing metric (small_run9.py --canon acorr).
Stage A (ManyRx, seed 2023): T0 (exp 48), TA (exp 50), TK (exp 58, reference), TKP, TKPA (report only).
  fold-0 rule: TKP fold-0 CR >= 94.89 and CRD >= 93.16 (otherwise criteria not evaluated; run_exp59.sh stops).
  X1: TKP - TA all windows CR and CRD points >= -0.3, and TKP's CR after zero-padded shifts of 8 and 16 (mean over folds)
      >= its clean CR (mean over folds) - 1.0.   X2: not X1, TKP - T0 > 0 with lower bounds > 0 on CR and CRD.   X3: else.
Stage B (only if X1; run_exp59.sh's gate59.py): B1 ManySig TKP vs TA (exp 51), M1: TKP - TA CR and CRD points >= -0.3 and
  TKP's CR after shifts of 8 / 16 >= TA's - 1.0 (amended before launch: TA itself drops 3.25 at 16 on ManySig); B2 seeds 2024 / 2025 on ManyRx, TA and TKP trained in this experiment, S1: TKP - TA CR and CRD
  points >= -0.3 for each seed; B3 TA seed 2023 fold 0 retrained with small_run9.py vs exp 50 (report only).
Differences: window-pooled, paired bootstrap over test receivers (e5_eval.py's boot_e5, 5000, RandomState(0)).
usage (in results/4090): python3 ../../exp59_eval.py --dir day_1204/exp59 --out day_1204/exp59/exp59_eval.json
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
CN = ["seen_same", "seen_d34", "CR", "CRD"]
SETS = ("CR", "CRD")
S5 = ["aligned", "late", "truncated", "weak", "no L-STF"]


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def wrap(d):
    return (d + 128.0) % 256.0 - 128.0


def state5(B, st):
    cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
    return np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2))))


def collect(tags, args, bdir, ds, seed, folds, conds, sub=None):
    """tags {model: (dir, tag)} -> ok, RX, ST, DD, YY, TAU (models with 'tau'), info"""
    ok, RX, ST, DD, YY, TAU, info = {}, {}, {}, {}, {}, {}, {}
    for r in folds:
        B = np.load(os.path.join(bdir, f"fresh_B_r{r}.npz"))
        for st in conds:
            i = CN.index(st)
            y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
            s5 = state5(B, st)
            RX.setdefault(st, []).append(r * 100 + unit // 10)
            ST.setdefault(st, []).append(s5)
            DD.setdefault(st, []).append(B[f"{st}_D"].astype(int))
            YY.setdefault(st, []).append(y)
            for m, (d_, t_) in tags.items():
                Z = np.load(os.path.join(d_, sub or ds, f"probs_{t_}_r{r}_s{seed}.npz"))
                mm = Z["cond"] == i
                assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
                ok.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
                if "tau" in Z.files:
                    t = Z["tau"][mm].astype(np.float64)
                    mu = np.angle(np.exp(2j * np.pi * t[s5 == 0] / 256).mean()) * 256 / (2 * np.pi)
                    TAU.setdefault((m, st), []).append(wrap(t - mu))
        for m, (d_, t_) in tags.items():
            J = json.load(open(os.path.join(d_, sub or ds, f"{t_}_r{r}_s{seed}.json")))
            assert J["args"]["round"] == r and J["args"]["seed"] == seed and not J["args"]["max_steps"] and J["args"]["dataset"] == ds, (m, r)
            arm, aug, canon = args[m]
            assert J["args"]["arm"] == arm and bool(J["args"]["shift_aug"]) == aug and (canon is None or J["args"].get("canon") == canon), (m, r)
            c = J["res"][f"r{r}_s{seed}"]["cond"]
            info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1),
                                     params=J["params"], cr_shift=J["cr_shift"], cr_clean=c["CR"]["overall"]["all"], crd_clean=c["CRD"]["overall"]["all"],
                                     track=J["selfcheck"].get("exp59_track"))
    cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
    return cat(ok), cat(RX), cat(ST), cat(DD), cat(YY), cat(TAU), info


def shift_of(info, m, folds):
    return dict(clean=float(np.mean([info[f"{m}|r{r}"]["cr_clean"] for r in folds])),
                **{k: float(np.mean([info[f"{m}|r{r}"]["cr_shift"][k] for r in folds])) for k in ("zshift8", "zshift16")})


# ---------------------------------------------------------------- stage A
TAGS = {"T0": ("day_1203/exp48", "smallT_ManyRx_d64_noaug"), "TA": ("day_1203/exp50", "smallT_ManyRx_d64_saug"),
        "TK": ("day_1204/exp58", "smallK_ManyRx_d64_noaug"), "TKP": (a.dir, "smallK_ManyRx_d64_noaug_ac"), "TKPA": (a.dir, "smallK_ManyRx_d64_saug_ac")}
ARGS = {"T0": ("T", False, None), "TA": ("T", True, None), "TK": ("K", False, "learned"), "TKP": ("K", False, "acorr"), "TKPA": ("K", True, "acorr")}
have = lambda m, r, ds="ManyRx", s=2023: os.path.exists(os.path.join(TAGS[m][0], ds, f"{TAGS[m][1]}_r{r}_s{s}.json"))  # noqa: E731
FULL = all(have("TKP", r) for r in range(4))
FOLDS = list(range(4)) if FULL else [0]
MODELS = [m for m in TAGS if all(have(m, r) for r in FOLDS)]
assert {"T0", "TA", "TKP"} <= set(MODELS), "T0 / TA / TKP output missing"
ok, RX, ST, DD, YY, TAU, info = collect({m: TAGS[m] for m in MODELS}, ARGS, "fsrB", "ManyRx", 2023, FOLDS, SETS)
A = {m: ok[(m, "CR")] for m in MODELS}
O = dict(mode="full" if FULL else "fold0", folds=FOLDS, models=MODELS, acc={}, state={}, diff={}, rxdist={}, late={}, info=info, shift={}, tau={})
L = [f"=== stage A, ManyRx seed 2023, {'4 folds' if FULL else 'fold 0 only'}; models {MODELS}", "   accuracy, all | " + " / ".join(S5)]
for st in SETS:
    for m in MODELS:
        o = ok[(m, st)]
        O["acc"][f"{m}|{st}"] = float(100 * o.mean())
        O["state"][f"{m}|{st}"] = [float(100 * o[ST[st] == s].mean()) for s in range(5)]
        per = np.array([100 * o[RX[st] == u].mean() for u in np.unique(RX[st])])
        O["rxdist"][f"{m}|{st}"] = dict(min=float(per.min()), p10=float(np.percentile(per, 10)), median=float(np.median(per)))
        L.append(f"   {st:3s} {m:5s} {100 * o.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{m}|{st}"])
                 + f" | receivers min {per.min():.1f} p10 {np.percentile(per, 10):.1f} median {np.median(per):.1f}")
L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers)")
for m1, m2 in [p for p in (("TKP", "TA"), ("TKP", "T0"), ("TA", "T0"), ("TKP", "TK"), ("TKPA", "TA"), ("TKPA", "TKP")) if p[0] in MODELS and p[1] in MODELS]:
    for sub, sid in (("all", None), ("aligned", 0), ("late", 1), ("no L-STF", 4)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:4s} - {m2:4s} {sub:8s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
L.append("   late windows by detector offset D (1-10 / 11-20 / > 20), accuracy:")
BINS = ((1, 10), (11, 20), (21, 10 ** 6))
for st in SETS:
    lm = ST[st] == 1
    for m in MODELS:
        O["late"][f"{m}|{st}"] = [float(100 * ok[(m, st)][lm & (DD[st] >= lo) & (DD[st] <= hi)].mean()) for lo, hi in BINS]
    L.append(f"   {st:3s}: " + "; ".join(f"{m} " + " / ".join(f"{v:.1f}" for v in O["late"][f"{m}|{st}"]) for m in MODELS))
    L.append("      late by transmitter (n >= 30, diagnostic only), TA / TKP: " + "; ".join(
        f"tx{tx} {100 * ok[('TA', st)][lm & (YY[st] == tx)].mean():.1f}/{100 * ok[('TKP', st)][lm & (YY[st] == tx)].mean():.1f}"
        for tx in np.unique(YY[st]) if (lm & (YY[st] == tx)).sum() >= 30))
for m in [m for m in ("TK", "TKP", "TKPA") if (m, "CR") in TAU]:
    for st in SETS:
        sel = (ST[st] == 0) | (ST[st] == 1)
        t, Dv = TAU[(m, st)][sel], DD[st][sel].astype(float)
        O["tau"][f"{m}|{st}"] = dict(corr=float(np.corrcoef(t, Dv)[0, 1]), slope=float(np.polyfit(Dv, t, 1)[0]),
                                     spread_aligned_p90=float(np.percentile(np.abs(TAU[(m, st)][ST[st] == 0]), 90)))
    L.append(f"   tau of {m}: " + "; ".join(f"{st} corr {O['tau'][f'{m}|{st}']['corr']:.3f} slope {O['tau'][f'{m}|{st}']['slope']:.3f} "
                                           f"aligned spread {O['tau'][f'{m}|{st}']['spread_aligned_p90']:.1f}" for st in SETS))
for m in MODELS:
    O["shift"][m] = shift_of(info, m, FOLDS)
L.append("   CR clean / zero-padded shift 8 / 16 (mean over folds): " + "; ".join(
    f"{m} {O['shift'][m]['clean']:.2f} / {O['shift'][m]['zshift8']:.2f} / {O['shift'][m]['zshift16']:.2f}" for m in MODELS))
L.append("   per fold TKP (CR / CRD / shift 16; start-up tracking corr, slope): " + "; ".join(
    f"r{r} {info[f'TKP|r{r}']['cr_clean']:.2f} / {info[f'TKP|r{r}']['crd_clean']:.2f} / {info[f'TKP|r{r}']['cr_shift']['zshift16']:.2f}"
    + (f" ({info[f'TKP|r{r}']['track']['corr']:.3f}, {info[f'TKP|r{r}']['track']['slope']:.3f})" if info[f'TKP|r{r}']['track'] else "") for r in FOLDS))
L.append("   training (epochs / best, minutes): " + "; ".join(f"{k} {v['epochs']}/{v['best_epoch']}, {v['minutes']}" for k, v in sorted(info.items()) if k.startswith("TKP")))
d = O["diff"]
r0 = info["TKP|r0"]
rule = bool(r0["cr_clean"] >= 94.89 and r0["crd_clean"] >= 93.16)
O["fold0_rule"] = dict(CR=r0["cr_clean"], CRD=r0["crd_clean"], passed=rule)
L.append("=== readings (registered)")
L.append(f"   fold-0 rule (TKP fold-0 CR >= 94.89 and CRD >= 93.16): CR {r0['cr_clean']:.2f}, CRD {r0['crd_clean']:.2f} -> {'pass' if rule else 'FAIL'}")
V = {}
if not FULL:
    V["reading"] = "fold-0 rule failed: criteria not evaluated" if not rule else "incomplete: fewer than 4 folds of TKP"
    L.append("   -> " + V["reading"])
else:
    sh = O["shift"]["TKP"]
    x1a = all(d[f"TKP-TA|all|{st}"]["gain"] >= -0.3 for st in SETS)
    x1b = sh["zshift8"] >= sh["clean"] - 1.0 and sh["zshift16"] >= sh["clean"] - 1.0
    x1 = bool(x1a and x1b)
    x2 = bool((not x1) and all(d[f"TKP-T0|all|{st}"]["gain"] > 0 and d[f"TKP-T0|all|{st}"]["ci"][0] > 0 for st in SETS))
    rec = {st: float(d[f"TKP-T0|all|{st}"]["gain"] / d[f"TA-T0|all|{st}"]["gain"]) for st in SETS}
    V.update(X1=x1, X1_accuracy=bool(x1a), X1_shift=bool(x1b), X2=x2, X3=bool(not x1 and not x2), recovered=rec, reading="X1" if x1 else "X2" if x2 else "X3")
    L.append(f"   X1 accuracy part (TKP - TA >= -0.3 on CR and CRD): {x1a}; shift part (>= clean - 1.0 = {sh['clean'] - 1.0:.2f}): {x1b} -> X1 {x1}")
    L.append(f"   X2: {x2}; recovered fraction (TKP - T0) / (TA - T0): CR {rec['CR']:.2f}, CRD {rec['CRD']:.2f} -> {V['reading']}")
O["verdict"] = V

# ---------------------------------------------------------------- stage B (only if its files exist)
B1 = os.path.join(a.dir, "ManySig")
if all(os.path.exists(os.path.join(B1, f"smallK_ManySig_d64_noaug_ac_r{r}_s2023.json")) for r in range(4)):
    tg = {"TA": ("day_1203/exp51", "smallT_ManySig_d64_saug"), "TKP": (a.dir, "smallK_ManySig_d64_noaug_ac")}
    ok2, RX2, ST2, _, _, _, info2 = collect(tg, ARGS, "fair_1123/manysig", "ManySig", 2023, range(4), SETS)
    L.append(f"=== stage B1, ManySig seed 2023 (bootstrap over {len(np.unique(RX2['CR']))} receivers)")
    B1o = {}
    for st in SETS:
        B1o[st] = boot_e5(ok2[("TKP", st)], ok2[("TA", st)], RX2[st])
        L.append(f"   {st}: TA {100 * ok2[('TA', st)].mean():.2f}, TKP {100 * ok2[('TKP', st)].mean():.2f}; TKP - TA {fmt(B1o[st])}; by state TKP - TA: "
                 + " ".join(f"{S5[s]} {100 * (ok2[('TKP', st)][ST2[st] == s].mean() - ok2[('TA', st)][ST2[st] == s].mean()):+.2f}" for s in range(5) if (ST2[st] == s).any()))
    sh2 = {m: shift_of(info2, m, range(4)) for m in ("TA", "TKP")}
    m1a = all(B1o[st]["gain"] >= -0.3 for st in SETS)
    # amended before launch (01:3x): TA itself drops 1.45 / 3.25 under shifts on ManySig, so the shift part compares with TA
    m1b = all(sh2["TKP"][k] >= sh2["TA"][k] - 1.0 for k in ("zshift8", "zshift16"))
    O["B1"] = dict(diff=B1o, shift=sh2, M1=bool(m1a and m1b), M1_accuracy=bool(m1a), M1_shift=bool(m1b))
    L.append("   CR clean / shift 8 / 16: " + "; ".join(f"{m} {v['clean']:.2f} / {v['zshift8']:.2f} / {v['zshift16']:.2f}" for m, v in sh2.items()))
    L.append(f"   M1 accuracy part {m1a}; shift part {m1b} -> M1 {O['B1']['M1']}")
S = os.path.join(a.dir, "seeds")
seeds = [s_ for s_ in (2024, 2025) if all(os.path.exists(os.path.join(S, f"{t}_r{r}_s{s_}.json")) for r in range(4)
                                          for t in ("smallT_ManyRx_d64_saug", "smallK_ManyRx_d64_noaug_ac"))]
if seeds:
    L.append(f"=== stage B2, ManyRx extra seeds {seeds} (TA and TKP trained in experiment 59; bootstrap over 32 receivers)")
    O["B2"] = {}
    tg = {"TA": (a.dir, "smallT_ManyRx_d64_saug"), "TKP": (a.dir, "smallK_ManyRx_d64_noaug_ac")}
    for s_ in seeds:
        okS, RXS, _, _, _, _, infoS = collect(tg, ARGS, "fsrB", "ManyRx", s_, range(4), SETS, sub="seeds")
        dS = {st: boot_e5(okS[("TKP", st)], okS[("TA", st)], RXS[st]) for st in SETS}
        O["B2"][str(s_)] = dict(acc={f"{m}|{st}": float(100 * okS[(m, st)].mean()) for m in tg for st in SETS}, diff=dS,
                                shift={m: shift_of(infoS, m, range(4)) for m in tg}, ok=bool(all(dS[st]["gain"] >= -0.3 for st in SETS)))
        L.append(f"   seed {s_}: " + "; ".join(f"{st} TA {O['B2'][str(s_)]['acc'][f'TA|{st}']:.2f} TKP {O['B2'][str(s_)]['acc'][f'TKP|{st}']:.2f} "
                                             f"TKP - TA {fmt(dS[st])}" for st in SETS)
                 + f" | CR shift 16: TA {O['B2'][str(s_)]['shift']['TA']['zshift16']:.2f}, TKP {O['B2'][str(s_)]['shift']['TKP']['zshift16']:.2f}")
    if len(seeds) == 2:
        mean3 = {st: float(np.mean([d[f"TKP-TA|all|{st}"]["gain"]] + [O["B2"][str(s_)]["diff"][st]["gain"] for s_ in seeds])) for st in SETS}
        O["B2"]["S1"] = bool(all(O["B2"][str(s_)]["ok"] for s_ in seeds))
        O["B2"]["mean3_TKP_minus_TA"] = mean3
        L.append(f"   S1 (each extra seed: TKP - TA >= -0.3 on CR and CRD): {O['B2']['S1']}; 3-seed mean TKP - TA: CR {mean3['CR']:+.2f}, CRD {mean3['CRD']:+.2f}")
RP = os.path.join(a.dir, "repro", "smallT_ManyRx_d64_saug_r0_s2023.json")
if os.path.exists(RP):
    J1, J0 = json.load(open(RP)), json.load(open("day_1203/exp50/ManyRx/smallT_ManyRx_d64_saug_r0_s2023.json"))
    c1, c0 = J1["res"]["r0_s2023"]["cond"], J0["res"]["r0_s2023"]["cond"]
    O["B3"] = {c: float(c1[c]["overall"]["all"] - c0[c]["overall"]["all"]) for c in CN}
    L.append("=== stage B3 (report only): TA seed 2023 fold 0 retrained with small_run9.py minus exp 50: " + ", ".join(f"{c} {v:+.2f}" for c, v in O["B3"].items())
             + f"; epochs {len(J1['history'])} vs {len(J0['history'])}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
