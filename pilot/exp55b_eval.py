"""Experiment 55 part B evaluation, written before any experiment-55 output existed (pre-registered in
千问实验记录.md, 2026-12-03 ~23:28). ManyRx, seed 2023, 4 folds; TA (experiment 50) vs TR, TS, TRS (small_run6.py).
Differences: window-pooled, paired bootstrap over the test receivers (e5_eval.py's boot_e5, 5000, RandomState(0)).
  F1  X - TA on all windows: CR and CRD > 0 with lower bounds > 0.
  F2  X - TA on the 16 N210 receivers, all windows: CR and CRD points >= -0.3.
  pass = F1 and F2; among passing arms the largest mean all-window gain (CR, CRD) is chosen.
  Contributions (point estimates, mean all-window gain): TRS passes and exceeds TS and TR by >= 0.3 -> both matter;
  TS passes and TRS is not 0.3 above TS -> the training change alone suffices; TR passes and TRS is not 0.3 above TR
  -> the model change alone suffices.
Report only: the fold-1 B210 receivers (the target), receiver 5, the X310 groups, N210; accuracy by window state;
receiver distribution; X - ASKNet's own method; zero-padded shifts; epochs; reliability-vector norms; band-drop rate.
usage (in results/4090): python3 ../../exp55b_eval.py --dir day_1203/exp55 --out day_1203/exp55/exp55b_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import resync_eval as rse  # noqa: E402  (receiver hardware models, authors' index order)

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
CN = ["seen_same", "seen_d34", "CR", "CRD"]
SETS = ("CR", "CRD")
S5 = ["aligned", "late", "truncated", "weak", "no L-STF"]
TAGS = {"TA": ("day_1203/exp50", "smallT_ManyRx_d64_saug"), "TR": (a.dir, "smallT_ManyRx_d64_saug_re"),
        "TS": (a.dir, "smallT_ManyRx_d64_saug_bd05"), "TRS": (a.dir, "smallT_ManyRx_d64_saug_re_bd05")}
ARMS = ["TR", "TS", "TRS"]
MODEL = np.array(rse.RX_MODEL)
GROUPS = [("N210 (16 rx)", lambda rx, fo: MODEL[rx] == "N210"), ("B210 fold 1 (6 rx)", lambda rx, fo: (MODEL[rx] == "B210") & (fo == 1)),
          ("B210 rx 5", lambda rx, fo: rx == 5), ("X310 fold 3 (8 rx)", lambda rx, fo: (MODEL[rx] == "X310") & (fo == 3)),
          ("X310 rx 23", lambda rx, fo: rx == 23)]


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


ok, RX, ST, FO, info = {}, {}, {}, {}, {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
    A = np.load(f"night_1124/manyrx_s2023/asknet_s2023_r{r}.npz")
    for st in SETS:
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
        RX.setdefault(st, []).append(unit // 10)
        FO.setdefault(st, []).append(np.full(len(y), r))
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
        assert np.array_equal(A[f"{st}_y"].astype(int), y)
        ok.setdefault(("ASKNet", st), []).append(A[f"{st}_probs"].argmax(1) == y)
        for m, (d_, t_) in TAGS.items():
            Z = np.load(os.path.join(d_, "ManyRx", f"probs_{t_}_r{r}_s2023.npz"))
            mm = Z["cond"] == CN.index(st)
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
            ok.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
    for m, (d_, t_) in TAGS.items():
        J = json.load(open(os.path.join(d_, "ManyRx", f"{t_}_r{r}_s2023.json")))
        sc = J["selfcheck"]
        info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], params=J["params"],
                                 minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1), cr_shift=J.get("cr_shift"),
                                 rel_norm=sc.get("rel_norm"), band_drop=sc.get("band_drop_train"), rel_init=sc.get("rel_init"),
                                 acc={c: round(J["res"][f"r{r}_s2023"]["cond"][c]["overall"]["all"], 2) for c in ("CR", "CRD")})
ok = {k: np.concatenate(v) for k, v in ok.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
FO = {k: np.concatenate(v) for k, v in FO.items()}
MODELS = ["TA"] + ARMS
O = dict(acc={}, state={}, diff={}, group={}, rxdist={}, info=info)
L = ["=== ManyRx, 4 folds pooled: accuracy, all | " + " / ".join(S5)]
for st in SETS:
    for m in MODELS + ["ASKNet"]:
        o = ok[(m, st)]
        O["acc"][f"{m}|{st}"] = float(100 * o.mean())
        O["state"][f"{m}|{st}"] = [float(100 * o[ST[st] == s].mean()) for s in range(5)]
        per = np.array([100 * o[RX[st] == u].mean() for u in np.unique(RX[st])])
        O["rxdist"][f"{m}|{st}"] = dict(min=float(per.min()), p10=float(np.percentile(per, 10)), median=float(np.median(per)))
        L.append(f"   {st:3s} {m:6s} {100 * o.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{m}|{st}"])
                 + f" | receivers min {per.min():.1f} p10 {np.percentile(per, 10):.1f} median {np.median(per):.1f}")
L.append("   per fold CR / CRD: " + "; ".join(f"{m} " + " ".join(f"{info[f'{m}|r{r}']['acc']['CR']:.2f}/{info[f'{m}|r{r}']['acc']['CRD']:.2f}" for r in range(4)) for m in MODELS))
L.append("   receiver groups: accuracy all windows / aligned windows")
for st in SETS:
    for g, fn in GROUPS:
        mk = fn(RX[st], FO[st])
        row = {m: (float(100 * ok[(m, st)][mk].mean()), float(100 * ok[(m, st)][mk & (ST[st] == 0)].mean())) for m in MODELS + ["ASKNet"]}
        O["group"][f"{st}|{g}"] = row
        L.append(f"   {st:3s} {g:19s} " + "  ".join(f"{m} {row[m][0]:5.1f}/{row[m][1]:5.1f}" for m in MODELS + ["ASKNet"]))
L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers; N210: 16)")
n210 = {st: MODEL[RX[st]] == "N210" for st in SETS}
for m1, m2 in [(x, "TA") for x in ARMS] + [("TRS", "TS"), ("TRS", "TR")] + [(x, "ASKNet") for x in MODELS]:
    for sub in ("all", "aligned", "no L-STF", "N210 all"):
        for st in SETS:
            msk = (np.ones(len(RX[st]), bool) if sub == "all" else ST[st] == 0 if sub == "aligned" else ST[st] == 4 if sub == "no L-STF" else n210[st])
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:3s} - {m2:6s} {sub:8s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
L.append("   CR under zero-padded shifts of 8 / 16 samples (mean over folds): " + "; ".join(
    f"{m} " + " / ".join(f"{np.mean([info[f'{m}|r{r}']['cr_shift'][k] for r in range(4)]):.2f}" for k in ("zshift8", "zshift16")) for m in MODELS))
L.append("   training (epochs / best epoch, minutes, parameters): " + "; ".join(
    f"{k} {v['epochs']}/{v['best_epoch']}, {v['minutes']}, {v['params']}" for k, v in sorted(info.items())))
for m in ("TR", "TRS"):
    L.append(f"   {m} reliability-vector norm by relative token energy (dB), per fold: " + "; ".join(
        " ".join(f"{k}:{v:.2f}" for k, v in info[f"{m}|r{r}"]["rel_norm"].items()) for r in range(4)))
for m in ("TS", "TRS"):
    L.append(f"   {m} share of training windows with a suppressed band, per fold: " + " ".join(f"{info[f'{m}|r{r}']['band_drop']['frac']:.3f}" for r in range(4)))
d = O["diff"]
V = {}
for x in ARMS:
    f1 = all(d[f"{x}-TA|all|{st}"]["gain"] > 0 and d[f"{x}-TA|all|{st}"]["ci"][0] > 0 for st in SETS)
    f2 = all(d[f"{x}-TA|N210 all|{st}"]["gain"] >= -0.3 for st in SETS)
    V[x] = dict(F1=f1, F2=f2, passed=f1 and f2, mean_all_gain=float(np.mean([d[f"{x}-TA|all|{st}"]["gain"] for st in SETS])))
passed = [x for x in ARMS if V[x]["passed"]]
V["chosen"] = max(passed, key=lambda x: V[x]["mean_all_gain"]) if passed else None
g = {x: V[x]["mean_all_gain"] for x in ARMS}
if V["TRS"]["passed"] and g["TRS"] >= g["TS"] + 0.3 and g["TRS"] >= g["TR"] + 0.3:
    contrib = "both components contribute"
elif V["TS"]["passed"] and g["TRS"] < g["TS"] + 0.3:
    contrib = "the training change (sub-band suppression) alone suffices; the model change is not needed"
elif V["TR"]["passed"] and g["TRS"] < g["TR"] + 0.3:
    contrib = "the model change (reliability input) alone suffices"
elif passed:
    contrib = "no registered contribution statement applies: report the three gains"
else:
    contrib = "none passes"
V["contributions"] = contrib
O["verdict"] = V
L.append("=== readings (registered)")
for x in ARMS:
    L.append(f"   {x}: F1 (all windows better, CR and CRD significant) {V[x]['F1']}; F2 (N210 >= -0.3) {V[x]['F2']} -> "
             f"{'passes' if V[x]['passed'] else 'does not pass'} (mean all-window gain {V[x]['mean_all_gain']:+.2f})")
L.append(f"   -> {'chosen: ' + V['chosen'] if V['chosen'] else 'none passes: these two forms of sub-band reliability do not solve the B210 problem'}")
L.append(f"   contributions: {contrib}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
