"""Experiment 50 (M2) evaluation, written before any experiment-50 output existed (pre-registered in 千问实验记录.md,
2026-12-03, amended the same day to seed 2023 only). ManyRx, 4 folds, seed 2023, each model read alone (argmax).
Models: T0 (experiment 48's TB), TA (T0 + shift augmentation), TD (delta-rule blocks), TDA (TD + augmentation),
TF (report only; optional - evaluated when all 4 folds exist), and for reference NB0 (experiment 48), NB (experiment
46), big B (fsrB), ASKNet's own method.
Aligned = cls == 0 and snr0 >= 10 dB; late = cls == 1, D > 0, snr0 >= 10 dB (fields of the B files), as experiments 46-48.
Differences: window-pooled, paired bootstrap over the 32 test receivers, e5_eval.py's boot_e5 (5000, RandomState(0)).
  J1  TD - T0 on late windows: CR and CRD > 0 with the lower bounds > 0; and on aligned windows CR, CRD points >= -0.3.
  J2  TDA - TA on all windows: CR and CRD > 0 with the lower bounds > 0.
  J3  final group - ASKNet's own method on all windows: CR and CRD points >= -0.5.
Use: J1 and J2 -> module adopted, final = TDA (ManySig confirmation only if J3 also holds);
     J2 only -> final = TDA, "the module handles misalignment" not supported;
     J1 only -> the augmentation can replace the module; next base = TA or TDA, the higher mean of all-window CR, CRD;
     neither -> this delta-rule form does not do the located layers' job; next base = T0 or TA, the same rule.
     J3 is computed for the group named by the rule; ManySig only when the module is adopted and J3 holds.
Report only: accuracy by window state, receiver distribution, differences to big B / ASKNet / NB, the CR accuracy
under zero-padded shifts of 8 / 16 samples (mean over folds), TF - T0 and TF - NB0, parameters, epochs, time.
usage (in results/4090): python3 ../../exp50_eval.py --dir day_1203/exp50 --out day_1203/exp50/exp50_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--dir46", default="day_1203/exp46")
ap.add_argument("--dir48", default="day_1203/exp48")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
SETS = ("CR", "CRD")
CN = ["seen_same", "seen_d34", "CR", "CRD"]
S5 = ["aligned", "late", "truncated", "weak (STF found)", "no L-STF"]
B_F, ASK_F = "fsrB/fresh_B_r{r}.npz", "night_1124/manyrx_s2023/asknet_s2023_r{r}.npz"
TAGS = {"T0": (a.dir48, "smallT_ManyRx_d64_noaug"), "NB0": (a.dir48, "smallB_ManyRx_w48_noaug"),
        "TA": (a.dir, "smallT_ManyRx_d64_saug"), "TD": (a.dir, "smallD_ManyRx_d64_noaug"),
        "TDA": (a.dir, "smallD_ManyRx_d64_saug"), "TF": (a.dir, "smallF_ManyRx_d64_noaug")}


def files(mdl, r):
    """-> (probs npz, json)"""
    if mdl == "NB":
        return (os.path.join(a.dir46, f"probs_smallB_w48_saug_r{r}_s2023.npz"),
                os.path.join(a.dir46, f"smallB_w48_saug_r{r}_s2023.json"))
    d, t = TAGS[mdl]
    return os.path.join(d, "ManyRx", f"probs_{t}_r{r}_s2023.npz"), os.path.join(d, "ManyRx", f"{t}_r{r}_s2023.json")


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


have = lambda m: all(os.path.exists(f) for r in range(4) for f in files(m, r))
REQ = ["T0", "TA", "TD", "TDA", "NB0", "NB"]
miss = [m for m in REQ if not have(m)]
assert not miss, f"files missing for {miss}"
OURS = REQ + (["TF"] if have("TF") else [])
MODELS = OURS + ["bigB", "ASKNet"]
L, O = [f"models: {MODELS}" + ("" if "TF" in OURS else "  (TF not complete: not evaluated)")], {}
ok, RX, ST, info = {}, {}, {}, {}
for r in range(4):
    B = np.load(B_F.format(r=r))
    A = np.load(ASK_F.format(r=r))
    for st in SETS:
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
        ok.setdefault(("bigB", st), []).append(B[f"{st}_probs"].argmax(1) == y)
        assert np.array_equal(A[f"{st}_y"].astype(int), y) and np.array_equal(A[f"{st}_unit"].astype(int), unit)
        ok.setdefault(("ASKNet", st), []).append(A[f"{st}_probs"].argmax(1) == y)
        for mdl in OURS:
            Z = np.load(files(mdl, r)[0])
            m = Z["cond"] == CN.index(st)
            assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), unit), (mdl, r, st)
            ok.setdefault((mdl, st), []).append(Z["probs"][m].astype(np.float32).argmax(1) == y)
    for mdl in OURS:
        J = json.load(open(files(mdl, r)[1]))
        info[f"{mdl}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], params=J["params"],
                                   minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1), cr_shift=J.get("cr_shift"))
ok = {k: np.concatenate(v) for k, v in ok.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
o = O.setdefault("ManyRx", dict(acc={}, state={}, diff={}, rxdist={}, info=info, shift={}))
L.append("=== ManyRx: accuracy (4 folds pooled), all | " + " / ".join(S5))
for st in SETS:
    for mdl in MODELS:
        okm = ok[(mdl, st)]
        o["acc"][f"{mdl}|{st}"] = float(100 * okm.mean())
        o["state"][f"{mdl}|{st}"] = [float(100 * okm[ST[st] == s].mean()) for s in range(5)]
        per = np.array([100 * okm[RX[st] == u].mean() for u in np.unique(RX[st])])
        o["rxdist"][f"{mdl}|{st}"] = dict(min=float(per.min()), p10=float(np.percentile(per, 10)), median=float(np.median(per)))
        L.append(f"   {st:3s} {mdl:6s} {100 * okm.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in o["state"][f"{mdl}|{st}"])
                 + f" | receivers min {per.min():.1f} p10 {np.percentile(per, 10):.1f} median {np.median(per):.1f}")
L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers)")
PAIRS = [("TD", "T0"), ("TDA", "TA"), ("TA", "T0"), ("TDA", "T0")] + [(m, ref) for m in ("T0", "TA", "TD", "TDA") for ref in ("bigB", "ASKNet", "NB")]
if "TF" in OURS:
    PAIRS += [("TF", "T0"), ("TF", "NB0")]
for m1, m2 in PAIRS:
    for sub, sid in (("all", None), ("aligned", 0), ("late", 1)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            o["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:3s} - {m2:6s} {sub:7s} " + "  ".join(f"{st} {fmt(o['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
L.append("   CR under zero-padded shifts of 8 / 16 samples (mean over folds; report only):")
for mdl in OURS:
    vals = [info[f"{mdl}|r{r}"]["cr_shift"] for r in range(4)]
    if all(v for v in vals):
        o["shift"][mdl] = {k: float(np.mean([v[k] for v in vals])) for k in ("zshift8", "zshift16")}
        L.append(f"      {mdl:4s} {o['shift'][mdl]['zshift8']:6.2f} / {o['shift'][mdl]['zshift16']:6.2f}")
L.append("   training (epochs / best epoch, parameters, minutes): " + "; ".join(
    f"{k} {v['epochs']}/{v['best_epoch']}, {v['params']}, {v['minutes']}" for k, v in sorted(info.items()) if k.split("|")[0] not in ("NB",)))

d = o["diff"]
sig = lambda key: d[key]["gain"] > 0 and d[key]["ci"][0] > 0
j1 = all(sig(f"TD-T0|late|{st}") for st in SETS) and all(d[f"TD-T0|aligned|{st}"]["gain"] >= -0.3 for st in SETS)
j2 = all(sig(f"TDA-TA|all|{st}") for st in SETS)
mean_all = lambda m: float(np.mean([o["acc"][f"{m}|{st}"] for st in SETS]))
if j2:
    final, case = "TDA", ("module adopted (J1, J2)" if j1 else "module useful, but 'handles misalignment' not supported (J2 only)")
elif j1:
    final, case = max(("TA", "TDA"), key=mean_all), "augmentation can replace the module (J1 only); module not a contribution"
else:
    final, case = max(("T0", "TA"), key=mean_all), "this delta-rule form does not do the located layers' job (neither)"
j3 = all(o["acc"][f"{final}|{st}"] - o["acc"][f"ASKNet|{st}"] >= -0.5 for st in SETS)
go_sig = j2 and j1 and j3
O["verdict"] = dict(J1=j1, J2=j2, J3=j3, final=final, case=case, manysig=go_sig,
                    J3_gap={st: o["acc"][f"{final}|{st}"] - o["acc"][f"ASKNet|{st}"] for st in SETS})
L.append("=== readings (registered, ManyRx)")
L.append(f"   J1 (TD - T0: late windows better, aligned not below -0.3): {'holds' if j1 else 'not supported'}")
L.append(f"   J2 (TDA - TA: all windows better): {'holds' if j2 else 'not supported'}")
L.append(f"   -> {case}; group carried forward: {final}")
L.append(f"   J3 ({final} - ASKNet own method >= -0.5 on CR and CRD): {'holds' if j3 else 'not supported'} "
         f"(CR {O['verdict']['J3_gap']['CR']:+.2f}, CRD {O['verdict']['J3_gap']['CRD']:+.2f})")
L.append(f"   ManySig confirmation: {'yes (register its details first)' if go_sig else 'no'}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
