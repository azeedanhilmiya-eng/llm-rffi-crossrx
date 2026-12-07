"""Experiment 58 evaluation, written before any experiment-58 output existed (pre-registered in 千问实验记录.md,
2026-12-04 00:39, supplement 00:43). ManyRx, seed 2023. T0 (experiment 48), TA (experiment 50), TK (TinyK, no
augmentation), TKA (TinyK + shift augmentation), TKF (TinyK with the fixed power score); small_run8.py.
Fold-0 rule (registered; run_exp58.sh applies it): TK fold-0 CR >= 94.89 and CRD >= 93.16, otherwise the run stops and
the registered criteria are not evaluated. Without 4 folds of TK this script reports fold 0 only.
Differences: window-pooled, paired bootstrap over the test receivers (e5_eval.py's boot_e5, 5000, RandomState(0)).
  W1 "structure replaces the augmentation": TK - TA on all windows, CR and CRD points >= -0.3; and TK's CR after
     zero-padded shifts of 8 and of 16 samples (mean over the 4 folds) >= TK's clean CR (mean over the 4 folds) - 1.0.
  W2 "replaces part of it": not W1, and TK - T0 on all windows CR and CRD > 0 with lower bounds > 0; recovered fraction
     (TK - T0) / (TA - T0) reported.
  W3 otherwise.
Report only: TKA - TA, TKA - TK, TKF - TK; accuracy by window state; late windows by detector offset D (1-10, 11-20,
> 20) and by transmitter; receiver distribution; differences to ASKNet's own method; zero-padded shifts; tau and |v| of
TK (|v| percentiles; correlation of tau, centred on the circular mean over aligned windows, with D on aligned + late
windows, and the least-squares slope); epochs, minutes, the start-up self-check values.
usage (in results/4090): python3 ../../exp58_eval.py --dir day_1204/exp58 --out day_1204/exp58/exp58_eval.json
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
TAGS = {"T0": ("day_1203/exp48", "smallT_ManyRx_d64_noaug"), "TA": ("day_1203/exp50", "smallT_ManyRx_d64_saug"),
        "TK": (a.dir, "smallK_ManyRx_d64_noaug"), "TKA": (a.dir, "smallK_ManyRx_d64_saug"), "TKF": (a.dir, "smallK_ManyRx_d64_noaug_cf")}
ARGS = {"T0": ("T", False, None), "TA": ("T", True, None), "TK": ("K", False, "learned"), "TKA": ("K", True, "learned"), "TKF": ("K", False, "fixed")}
have = lambda m, r: os.path.exists(os.path.join(TAGS[m][0], "ManyRx", f"{TAGS[m][1]}_r{r}_s2023.json"))  # noqa: E731
FULL = all(have("TK", r) for r in range(4))
FOLDS = list(range(4)) if FULL else [0]
assert all(have(m, r) for m in ("T0", "TA", "TK") for r in FOLDS), "T0 / TA / TK output missing"
MODELS = [m for m in TAGS if all(have(m, r) for r in FOLDS)]


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def wrap(d):
    return (d + 128.0) % 256.0 - 128.0


ok, RX, ST, DD, YY, TAU, VAB, info = {}, {}, {}, {}, {}, {}, {}, {}
for r in FOLDS:
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
    for i, st in enumerate(CN):
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
        s5 = np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2))))
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(s5)
        DD.setdefault(st, []).append(Dv)
        YY.setdefault(st, []).append(y)
        if st in SETS:
            A = np.load(f"night_1124/manyrx_s2023/asknet_s2023_r{r}.npz")
            assert np.array_equal(A[f"{st}_y"].astype(int), y)
            ok.setdefault(("ASKNet", st), []).append(A[f"{st}_probs"].argmax(1) == y)
        for m in MODELS:
            d_, t_ = TAGS[m]
            Z = np.load(os.path.join(d_, "ManyRx", f"probs_{t_}_r{r}_s2023.npz"))
            mm = Z["cond"] == i
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
            ok.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
            if m == "TK":
                t = Z["tau"][mm].astype(np.float64)
                mu = np.angle(np.exp(2j * np.pi * t[s5 == 0] / 256).mean()) * 256 / (2 * np.pi)   # circular mean, aligned
                TAU.setdefault(st, []).append(wrap(t - mu))
                VAB.setdefault(st, []).append(Z["vabs"][mm].astype(np.float64))
    for m in MODELS:
        d_, t_ = TAGS[m]
        J = json.load(open(os.path.join(d_, "ManyRx", f"{t_}_r{r}_s2023.json")))
        assert J["args"]["round"] == r and J["args"]["seed"] == 2023 and not J["args"]["max_steps"], (m, r, "not a full run")
        arm, aug, canon = ARGS[m]
        assert J["args"]["arm"] == arm and bool(J["args"]["shift_aug"]) == aug and (canon is None or J["args"]["canon"] == canon), (m, r)
        info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1),
                                 params=J["params"], cr_shift=J["cr_shift"], cr_clean=J["res"][f"r{r}_s2023"]["cond"]["CR"]["overall"]["all"],
                                 crd_clean=J["res"][f"r{r}_s2023"]["cond"]["CRD"]["overall"]["all"],
                                 exp58=J["selfcheck"].get("exp58"), exp58_trained=J["selfcheck"].get("exp58_trained"))
cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
ok, RX, ST, DD, YY, TAU, VAB = cat(ok), cat(RX), cat(ST), cat(DD), cat(YY), cat(TAU), cat(VAB)
O = dict(mode="full" if FULL else "fold0", folds=FOLDS, models=MODELS, acc={}, state={}, diff={}, rxdist={}, late={}, late_tx={}, info=info, shift={}, tau={})
L = [f"mode: {'4 folds' if FULL else 'fold 0 only (TK has fewer than 4 folds)'}; models {MODELS}",
     "=== ManyRx, folds pooled: accuracy, all | " + " / ".join(S5)]
for st in SETS:
    for m in MODELS + ["ASKNet"]:
        o = ok[(m, st)]
        O["acc"][f"{m}|{st}"] = float(100 * o.mean())
        O["state"][f"{m}|{st}"] = [float(100 * o[ST[st] == s].mean()) for s in range(5)]
        per = np.array([100 * o[RX[st] == u].mean() for u in np.unique(RX[st])])
        O["rxdist"][f"{m}|{st}"] = dict(min=float(per.min()), p10=float(np.percentile(per, 10)), median=float(np.median(per)))
        L.append(f"   {st:3s} {m:6s} {100 * o.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{m}|{st}"])
                 + f" | receivers min {per.min():.1f} p10 {np.percentile(per, 10):.1f} median {np.median(per):.1f}")
L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers)")
PAIRS = [("TK", "TA"), ("TK", "T0"), ("TA", "T0"), ("TKA", "TA"), ("TKA", "TK"), ("TKF", "TK")] + [(x, "ASKNet") for x in MODELS]
for m1, m2 in [p for p in PAIRS if p[0] in MODELS + ["ASKNet"] and p[1] in MODELS + ["ASKNet"]]:
    for sub, sid in (("all", None), ("aligned", 0), ("late", 1), ("no L-STF", 4)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:3s} - {m2:6s} {sub:8s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
L.append("   late windows by detector offset D (1-10 / 11-20 / > 20; n), accuracy:")
BINS = ((1, 10), (11, 20), (21, 10 ** 6))
for st in SETS:
    lm = ST[st] == 1
    ns = [int((lm & (DD[st] >= lo) & (DD[st] <= hi)).sum()) for lo, hi in BINS]
    for m in MODELS:
        O["late"][f"{m}|{st}"] = [float(100 * ok[(m, st)][lm & (DD[st] >= lo) & (DD[st] <= hi)].mean()) if n_ else None for (lo, hi), n_ in zip(BINS, ns)]
    L.append(f"   {st:3s} (n {ns}): " + "; ".join(f"{m} " + " / ".join("-" if v is None else f"{v:.1f}" for v in O["late"][f"{m}|{st}"]) for m in MODELS))
    tx_line = []
    for tx in np.unique(YY[st]):
        mk = lm & (YY[st] == tx)
        if mk.sum() >= 30:
            O["late_tx"][f"{st}|tx{tx}"] = dict(n=int(mk.sum()), **{m: float(100 * ok[(m, st)][mk].mean()) for m in ("TA", "TK") if m in MODELS})
            tx_line.append(f"tx{tx} n{mk.sum()} TA {O['late_tx'][f'{st}|tx{tx}']['TA']:.1f} TK {O['late_tx'][f'{st}|tx{tx}']['TK']:.1f}")
    L.append(f"      late windows by transmitter (n >= 30; diagnostic only): " + "; ".join(tx_line))
for st in SETS:
    sel = (ST[st] == 0) | (ST[st] == 1)
    t, Dv = TAU[st][sel], DD[st][sel].astype(float)
    corr = float(np.corrcoef(t, Dv)[0, 1]) if t.std() > 0 and Dv.std() > 0 else None
    slope = float(np.polyfit(Dv, t, 1)[0]) if Dv.std() > 0 else None
    O["tau"][st] = dict(vabs_pct=[float(np.percentile(VAB[st], q)) for q in (0, 1, 10, 50, 90)], corr_tau_D=corr, slope_tau_D=slope,
                        tau_spread_aligned=float(np.percentile(np.abs(TAU[st][ST[st] == 0]), 90)))
    L.append(f"   TK tau on {st}: |v| percentiles 0/1/10/50/90 {[round(v, 2) for v in O['tau'][st]['vabs_pct']]}; aligned + late windows: "
             f"corr(tau, D) {corr if corr is None else round(corr, 3)}, slope {slope if slope is None else round(slope, 3)} (1 = tau follows the packet start); "
             f"90th percentile |tau - circular mean| on aligned windows {O['tau'][st]['tau_spread_aligned']:.1f}")
for m in MODELS:
    O["shift"][m] = dict(clean=float(np.mean([info[f"{m}|r{r}"]["cr_clean"] for r in FOLDS])),
                         **{k: float(np.mean([info[f"{m}|r{r}"]["cr_shift"][k] for r in FOLDS])) for k in ("zshift8", "zshift16")})
L.append("   CR clean / zero-padded shift 8 / 16 samples (mean over folds): " + "; ".join(
    f"{m} {O['shift'][m]['clean']:.2f} / {O['shift'][m]['zshift8']:.2f} / {O['shift'][m]['zshift16']:.2f}" for m in MODELS))
L.append("   training (epochs / best epoch, minutes, parameters): " + "; ".join(
    f"{k} {v['epochs']}/{v['best_epoch']}, {v['minutes']}, {v['params']}" for k, v in sorted(info.items())))
L.append("   arm K start-up self-check (fold 0): " + "; ".join(f"{m} {info[f'{m}|r0']['exp58']}" for m in MODELS if m.startswith("TK")))
d = O["diff"]
L.append("=== readings (registered)")
r0 = info["TK|r0"]
rule = bool(r0["cr_clean"] >= 94.89 and r0["crd_clean"] >= 93.16)
O["fold0_rule"] = dict(CR=r0["cr_clean"], CRD=r0["crd_clean"], passed=rule)
L.append(f"   fold-0 rule (TK fold-0 CR >= 94.89 and CRD >= 93.16): CR {r0['cr_clean']:.2f}, CRD {r0['crd_clean']:.2f} -> {'pass' if rule else 'FAIL'}")
if not FULL:
    O["verdict"] = dict(reading="fold-0 rule failed: registered criteria not evaluated" if not rule else "incomplete: fewer than 4 folds of TK")
    L.append("   -> " + O["verdict"]["reading"])
else:
    sh = O["shift"]["TK"]
    w1a = all(d[f"TK-TA|all|{st}"]["gain"] >= -0.3 for st in SETS)
    w1b = sh["zshift8"] >= sh["clean"] - 1.0 and sh["zshift16"] >= sh["clean"] - 1.0
    w1 = bool(w1a and w1b)
    w2 = bool((not w1) and all(d[f"TK-T0|all|{st}"]["gain"] > 0 and d[f"TK-T0|all|{st}"]["ci"][0] > 0 for st in SETS))
    rec = {st: (float(d[f"TK-T0|all|{st}"]["gain"] / d[f"TA-T0|all|{st}"]["gain"]) if abs(d[f"TA-T0|all|{st}"]["gain"]) > 1e-9 else None) for st in SETS}
    O["verdict"] = dict(W1=w1, W1_accuracy=bool(w1a), W1_shift=bool(w1b), W2=w2, W3=bool(not w1 and not w2), recovered=rec,
                        reading="W1" if w1 else "W2" if w2 else "W3")
    L.append(f"   W1 accuracy part (TK - TA all windows >= -0.3 on CR and CRD): {w1a}; shift part (TK CR after shifts 8 and 16 "
             f">= clean - 1.0 = {sh['clean'] - 1.0:.2f}): {w1b} -> W1 {w1}")
    L.append(f"   W2 (not W1; TK - T0 > 0 with lower bounds > 0 on CR and CRD): {w2}; recovered fraction (TK - T0) / (TA - T0): "
             + ", ".join(f"{st} {'n/a' if rec[st] is None else format(rec[st], '.2f')}" for st in SETS))
    L.append("   -> " + {"W1": "W1: the structure replaces the shift augmentation (next: targeted novelty check, ManySig confirmation, to be registered)",
                         "W2": "W2: the structure replaces part of the augmentation (report as is)",
                         "W3": "W3: the structure does not replace the augmentation"}[O["verdict"]["reading"]])
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
