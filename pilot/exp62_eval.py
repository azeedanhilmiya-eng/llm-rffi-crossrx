"""Experiment 62 evaluation, written before any experiment-62 output existed (pre-registered in 千问实验记录.md,
2026-12-04 11:07). Candidates (arm O of small_run14.py, OP9 base, no augmentation): OPS (--orbit_loss sup), OPC
(--orbit_loss cons), OPD (--orbit_drop 3); diagnostic (report only) OPR (--wd 1e-4 --label_smooth 0.1).
References: T0 (exp 48), TA (exp 50), TK (exp 58), TAc (exp 60), OP9 (exp 61).
Per-candidate fold-0 rule (run_exp62.sh): a candidate with fold-0 CR < 93.42 and CRD < 91.22 is dropped.
For each candidate S with 4 folds (window-pooled, paired bootstrap over 32 receivers, boot_e5, 5000, RandomState(0)):
  X1: S - TA all windows CR and CRD points >= -0.3, and S's CR after zero-padded shifts of 8 and 16 (mean over folds)
      >= its clean CR (mean over folds) - 1.0.   X2: not X1, S - T0 > 0 with lower bounds > 0 on CR and CRD.   X3: else.
S* = the X1 candidate with the highest mean of pooled CR and CRD (gate62.py on the server uses the same rule).
Stage B (only if some S*): B1 ManySig S* vs TA (exp 51), M1: S* - TA CR and CRD points >= -0.3 and S*'s CR after shifts
  of 8 / 16 >= TA's - 1.0; B2 ManyRx seeds 2024 / 2025 (TA and S* trained in this experiment), S1: S* - TA CR and CRD
  points >= -0.3 for each seed.
usage (in results/4090): python3 ../../exp62_eval.py --dir day_1204/exp62 --out day_1204/exp62/exp62_eval.json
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
REFS = {"OPS": "m20s5_osup", "OPC": "m20s5_ocons", "OPD": "m20s5_d3"}


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def state5(B, st):
    cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
    return np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2))))


def collect(tags, want, bdir, ds, seed, folds, sub=None):
    """tags {model: (dir, tag)}; want {model: {arg: value}} -> ok, RX, ST, DD, info (all four conditions)"""
    ok, RX, ST, DD, info = {}, {}, {}, {}, {}
    for r in folds:
        B = np.load(os.path.join(bdir, f"fresh_B_r{r}.npz"))
        for i, st in enumerate(CN):
            y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
            RX.setdefault(st, []).append(r * 100 + unit // 10)
            ST.setdefault(st, []).append(state5(B, st))
            DD.setdefault(st, []).append(B[f"{st}_D"].astype(int))
            for m, (d_, t_) in tags.items():
                Z = np.load(os.path.join(d_, sub or ds, f"probs_{t_}_r{r}_s{seed}.npz"))
                mm = Z["cond"] == i
                assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
                ok.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
        for m, (d_, t_) in tags.items():
            J = json.load(open(os.path.join(d_, sub or ds, f"{t_}_r{r}_s{seed}.json")))
            A = J["args"]
            assert A["round"] == r and A["seed"] == seed and not A["max_steps"] and A["dataset"] == ds, (m, r)
            for k, v in want[m].items():
                got = A.get(k, "zero" if k == "shift_mode" else None)
                assert (bool(got) == v) if k == "shift_aug" else (got == v), (m, r, k, got)
            c = J["res"][f"r{r}_s{seed}"]["cond"]
            info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1),
                                     params=J["params"], cr_shift=J["cr_shift"], cr_clean=c["CR"]["overall"]["all"], crd_clean=c["CRD"]["overall"]["all"],
                                     selfcheck=J["selfcheck"].get("exp62"), taps=None)
    cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
    return cat(ok), cat(RX), cat(ST), cat(DD), info


def shift_of(info, m, folds):
    return dict(clean=float(np.mean([info[f"{m}|r{r}"]["cr_clean"] for r in folds])),
                **{k: float(np.mean([info[f"{m}|r{r}"]["cr_shift"][k] for r in folds])) for k in ("zshift8", "zshift16")})


# ---------------------------------------------------------------- stage A
TAGS = {"T0": ("day_1203/exp48", "smallT_ManyRx_d64_noaug"), "TA": ("day_1203/exp50", "smallT_ManyRx_d64_saug"), "TK": ("day_1204/exp58", "smallK_ManyRx_d64_noaug"),
        "TAc": ("day_1204/exp60", "smallT_ManyRx_d64_saug_circ"),
        "OP9": ("day_1204/exp61", "smallO_ManyRx_d64_noaug_m20s5"),
        "OPS": (a.dir, "smallO_ManyRx_d64_noaug_m20s5_osup"), "OPC": (a.dir, "smallO_ManyRx_d64_noaug_m20s5_ocons"),
        "OPD": (a.dir, "smallO_ManyRx_d64_noaug_m20s5_d3"), "OPR": (a.dir, "smallO_ManyRx_d64_noaug_m20s5_reg")}
WANT = {"T0": dict(arm="T", shift_aug=False, shift_mode="zero"), "TA": dict(arm="T", shift_aug=True, shift_mode="zero"), "TK": dict(arm="K", shift_aug=False),
        "TAc": dict(arm="T", shift_aug=True, shift_mode="circ"),
        "OP9": dict(arm="O", orbit_max=20, orbit_step=5, shift_aug=False),
        "OPS": dict(arm="O", orbit_step=5, orbit_loss="sup", orbit_drop=0, shift_aug=False), "OPC": dict(arm="O", orbit_step=5, orbit_loss="cons", orbit_drop=0, shift_aug=False),
        "OPD": dict(arm="O", orbit_step=5, orbit_loss="none", orbit_drop=3, shift_aug=False), "OPR": dict(arm="O", orbit_step=5, orbit_loss="none", wd=1e-4, label_smooth=0.1, shift_aug=False)}
nf = {m: sum(os.path.exists(os.path.join(TAGS[m][0], "ManyRx", f"{TAGS[m][1]}_r{r}_s2023.json")) for r in range(4)) for m in TAGS}
MODELS = [m for m in TAGS if nf[m] == 4]
assert {"T0", "TA"} <= set(MODELS)
O = dict(folds_present=nf, models=MODELS, acc={}, state={}, diff={}, rxdist={}, late={}, shift={}, verdict={}, fold0={})
L = [f"=== stage A, ManyRx seed 2023; folds present {nf}"]
for m in REFS:   # fold-0 numbers of every candidate (also of those dropped by the fold-0 rule)
    f0 = os.path.join(TAGS[m][0], "ManyRx", f"{TAGS[m][1]}_r0_s2023.json")
    if os.path.exists(f0):
        c = json.load(open(f0))["res"]["r0_s2023"]["cond"]
        O["fold0"][m] = dict(CR=c["CR"]["overall"]["all"], CRD=c["CRD"]["overall"]["all"])
        O["fold0"][m]["dropped"] = bool(O["fold0"][m]["CR"] < 93.42 and O["fold0"][m]["CRD"] < 91.22)
L.append("   fold 0 (T0 93.42 / 91.22, TA 96.35 / 95.10): " + "; ".join(f"{m} {v['CR']:.2f} / {v['CRD']:.2f}{' DROPPED' if v['dropped'] else ''}" for m, v in O["fold0"].items()))
ok, RX, ST, DD, info = collect({m: TAGS[m] for m in MODELS}, WANT, "fsrB", "ManyRx", 2023, range(4))
O["info"] = info
L.append("   accuracy (4 folds pooled), all | " + " / ".join(S5))
for st in CN:
    for m in MODELS:
        o = ok[(m, st)]
        O["acc"][f"{m}|{st}"] = float(100 * o.mean())
        O["state"][f"{m}|{st}"] = [float(100 * o[ST[st] == s].mean()) for s in range(5)]
        line = f"   {st:9s} {m:4s} {100 * o.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{m}|{st}"])
        if st in SETS:
            per = np.array([100 * o[RX[st] == u].mean() for u in np.unique(RX[st])])
            O["rxdist"][f"{m}|{st}"] = dict(min=float(per.min()), p10=float(np.percentile(per, 10)), median=float(np.median(per)))
            line += f" | receivers min {per.min():.1f} p10 {np.percentile(per, 10):.1f} median {np.median(per):.1f}"
        L.append(line)
L.append(f"   differences on CR / CRD (bootstrap over {len(np.unique(RX['CR']))} receivers)")
CAND = [m for m in REFS if m in MODELS]
PAIRS = [(m, x) for m in CAND for x in ("TA", "T0")] + [("TA", "T0")] + [(m, "TK") for m in CAND if "TK" in MODELS] \
    + [(m, "TAc") for m in CAND if "TAc" in MODELS] + [(m, "OP9") for m in CAND + ["OPR"] if "OP9" in MODELS and m in MODELS] + [("OPR", "TA")] * ("OPR" in MODELS)
for m1, m2 in PAIRS:
    for sub, sid in (("all", None), ("aligned", 0), ("late", 1), ("no L-STF", 4)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:3s} - {m2:3s} {sub:8s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
L.append("   late windows by detector offset D (1-10 / 11-20 / > 20), accuracy:")
for st in SETS:
    lm = ST[st] == 1
    for m in MODELS:
        O["late"][f"{m}|{st}"] = [float(100 * ok[(m, st)][lm & (DD[st] >= lo) & (DD[st] <= hi)].mean()) for lo, hi in ((1, 10), (11, 20), (21, 10 ** 6))]
    L.append(f"   {st:3s}: " + "; ".join(f"{m} " + " / ".join(f"{v:.1f}" for v in O["late"][f"{m}|{st}"]) for m in MODELS))
for m in MODELS:
    O["shift"][m] = shift_of(info, m, range(4))
L.append("   CR clean / zero-padded shift 8 / 16 (mean over folds): " + "; ".join(
    f"{m} {O['shift'][m]['clean']:.2f} / {O['shift'][m]['zshift8']:.2f} / {O['shift'][m]['zshift16']:.2f}" for m in MODELS))
for m in [m for m in MODELS if m not in ("T0", "TA", "TK", "TAc", "OP9")]:
    L.append(f"   {m} per fold (CR / CRD / shift 16; epochs/best): " + "; ".join(
        f"r{r} {info[f'{m}|r{r}']['cr_clean']:.2f} / {info[f'{m}|r{r}']['crd_clean']:.2f} / {info[f'{m}|r{r}']['cr_shift']['zshift16']:.2f} ({info[f'{m}|r{r}']['epochs']}/{info[f'{m}|r{r}']['best_epoch']})"
        for r in range(4)))
    if info[f"{m}|r0"]["taps"]:
        L.append(f"      learned reference, fold 0: real {[round(v, 3) for v in info[f'{m}|r0']['taps']['real']]} imag {[round(v, 3) for v in info[f'{m}|r0']['taps']['imag']]}")
    if info[f"{m}|r0"]["selfcheck"]:
        L.append(f"      start-up self-check, fold 0: {info[f'{m}|r0']['selfcheck']}")
d = O["diff"]
L.append("=== readings (registered)")
for m in CAND:
    sh = O["shift"][m]
    x1a = all(d[f"{m}-TA|all|{st}"]["gain"] >= -0.3 for st in SETS)
    x1b = sh["zshift8"] >= sh["clean"] - 1.0 and sh["zshift16"] >= sh["clean"] - 1.0
    x1 = bool(x1a and x1b)
    x2 = bool((not x1) and all(d[f"{m}-T0|all|{st}"]["gain"] > 0 and d[f"{m}-T0|all|{st}"]["ci"][0] > 0 for st in SETS))
    rec = {st: float(d[f"{m}-T0|all|{st}"]["gain"] / d[f"TA-T0|all|{st}"]["gain"]) for st in SETS}
    O["verdict"][m] = dict(X1=x1, X1_accuracy=bool(x1a), X1_shift=bool(x1b), X2=x2, X3=bool(not x1 and not x2), recovered=rec,
                           reading="X1" if x1 else "X2" if x2 else "X3", mean_acc=float(np.mean([O["acc"][f"{m}|{st}"] for st in SETS])))
    L.append(f"   {m}: X1 accuracy part {x1a}, shift part {x1b} (need >= {sh['clean'] - 1.0:.2f}) -> X1 {x1}; X2 {x2}; "
             f"recovered (S - T0) / (TA - T0): CR {rec['CR']:.2f}, CRD {rec['CRD']:.2f} -> {O['verdict'][m]['reading']}")
for m in REFS:
    if m not in CAND:
        L.append(f"   {m}: " + ("dropped by the fold-0 rule" if O["fold0"].get(m, {}).get("dropped") else "fewer than 4 folds: not evaluated"))
passed = [m for m in CAND if O["verdict"][m]["X1"]]
star = max(passed, key=lambda m: O["verdict"][m]["mean_acc"]) if passed else None
O["chosen"] = star
L.append(f"   S* (best X1 candidate): {star}")

# ---------------------------------------------------------------- stage B (only if its files exist)
if star:
    ref = REFS[star]
    if all(os.path.exists(os.path.join(a.dir, "ManySig", f"smallO_ManySig_d64_noaug_{ref}_r{r}_s2023.json")) for r in range(4)):
        tg = {"TA": ("day_1203/exp51", "smallT_ManySig_d64_saug"), star: (a.dir, f"smallO_ManySig_d64_noaug_{ref}")}
        ok2, RX2, ST2, _, info2 = collect(tg, WANT, "fair_1123/manysig", "ManySig", 2023, range(4))
        L.append(f"=== stage B1, ManySig seed 2023, {star} vs TA (bootstrap over {len(np.unique(RX2['CR']))} receivers)")
        B1 = {st: boot_e5(ok2[(star, st)], ok2[("TA", st)], RX2[st]) for st in SETS}
        for st in SETS:
            L.append(f"   {st}: TA {100 * ok2[('TA', st)].mean():.2f}, {star} {100 * ok2[(star, st)].mean():.2f}; {star} - TA {fmt(B1[st])}; by state: "
                     + " ".join(f"{S5[s]} {100 * (ok2[(star, st)][ST2[st] == s].mean() - ok2[('TA', st)][ST2[st] == s].mean()):+.2f}" for s in range(5) if (ST2[st] == s).any()))
        sh2 = {m: shift_of(info2, m, range(4)) for m in tg}
        m1a = all(B1[st]["gain"] >= -0.3 for st in SETS)
        m1b = all(sh2[star][k] >= sh2["TA"][k] - 1.0 for k in ("zshift8", "zshift16"))
        O["B1"] = dict(diff=B1, shift=sh2, M1=bool(m1a and m1b), M1_accuracy=bool(m1a), M1_shift=bool(m1b))
        L.append("   CR clean / shift 8 / 16: " + "; ".join(f"{m} {v['clean']:.2f} / {v['zshift8']:.2f} / {v['zshift16']:.2f}" for m, v in sh2.items()))
        L.append(f"   M1 accuracy part {m1a}; shift part {m1b} -> M1 {O['B1']['M1']}")
    tg = {"TA": (a.dir, "smallT_ManyRx_d64_saug"), star: (a.dir, f"smallO_ManyRx_d64_noaug_{ref}")}
    seeds = [s_ for s_ in (2024, 2025) if all(os.path.exists(os.path.join(a.dir, "seeds", f"{t}_r{r}_s{s_}.json")) for r in range(4) for _, t in tg.values())]
    if seeds:
        L.append(f"=== stage B2, ManyRx extra seeds {seeds} (TA and {star} trained in experiment 62; bootstrap over 32 receivers)")
        O["B2"] = {}
        for s_ in seeds:
            okS, RXS, _, _, infoS = collect(tg, WANT, "fsrB", "ManyRx", s_, range(4), sub="seeds")
            dS = {st: boot_e5(okS[(star, st)], okS[("TA", st)], RXS[st]) for st in SETS}
            O["B2"][str(s_)] = dict(acc={f"{m}|{st}": float(100 * okS[(m, st)].mean()) for m in tg for st in SETS}, diff=dS,
                                    shift={m: shift_of(infoS, m, range(4)) for m in tg}, ok=bool(all(dS[st]["gain"] >= -0.3 for st in SETS)))
            L.append(f"   seed {s_}: " + "; ".join(f"{st} TA {O['B2'][str(s_)]['acc'][f'TA|{st}']:.2f} {star} {O['B2'][str(s_)]['acc'][f'{star}|{st}']:.2f} "
                                                 f"diff {fmt(dS[st])}" for st in SETS)
                     + f" | CR shift 16: TA {O['B2'][str(s_)]['shift']['TA']['zshift16']:.2f}, {star} {O['B2'][str(s_)]['shift'][star]['zshift16']:.2f}")
        if len(seeds) == 2:
            mean3 = {st: float(np.mean([d[f"{star}-TA|all|{st}"]["gain"]] + [O["B2"][str(s_)]["diff"][st]["gain"] for s_ in seeds])) for st in SETS}
            O["B2"]["S1"] = bool(all(O["B2"][str(s_)]["ok"] for s_ in seeds))
            O["B2"]["mean3"] = mean3
            L.append(f"   S1 (each extra seed: {star} - TA >= -0.3 on CR and CRD): {O['B2']['S1']}; 3-seed mean {star} - TA: CR {mean3['CR']:+.2f}, CRD {mean3['CRD']:+.2f}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
