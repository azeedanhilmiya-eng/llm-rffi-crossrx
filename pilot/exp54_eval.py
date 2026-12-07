"""Experiment 54 evaluation, written before any experiment-54 output existed (pre-registered in 千问实验记录.md,
2026-12-03 ~22:25). ManyRx, seed 2023, 4 folds; TA (experiment 50) vs TW, TP, TWP (small_run5.py).
Precondition (registered self-check): for every arm and fold, the validation states saved by small_run5.py
(states_<tag>.npz: val_cls, val_snr0) equal the B file's seen_same_cls (identical) and seen_same_snr0 (<= 1e-3 dB);
otherwise the run is void and this script stops.
States as the earlier evaluations (aligned / late / truncated / weak / no L-STF; B files' cls, D, snr0).
Differences: window-pooled, paired bootstrap over the 32 test receivers (e5_eval.py's boot_e5, 5000, RandomState(0)).
  H1  X - TA on no-L-STF windows: CR and CRD > 0 with lower bounds > 0.
  H2  X - TA on all windows: CR and CRD points >= -0.3.
  pass = H1 and H2; among passing arms the one with the largest mean all-window gain (CR, CRD) is chosen.
Report only: no-L-STF and aligned accuracy on seen_same / seen_d34 / CR / CRD (seen - new gap), accuracy by state,
receiver distribution, X - ASKNet's own method, zero-padded shifts, epochs, training state shares and weights.
usage (in results/4090): python3 ../../exp54_eval.py --dir day_1203/exp54 --out day_1203/exp54/exp54_eval.json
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
TAGS = {"TA": ("day_1203/exp50", "smallT_ManyRx_d64_saug"), "TW": (a.dir, "smallT_ManyRx_d64_saug_sw05"),
        "TP": (a.dir, "smallT_ManyRx_d64_saug_pp05"), "TWP": (a.dir, "smallT_ManyRx_d64_saug_sw05_pp05")}
ARMS = ["TW", "TP", "TWP"]


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


ok, RX, ST, info, chk = {}, {}, {}, {}, {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
    for arm in ARMS:   # precondition: the training script's states reproduce the B files
        d_, t_ = TAGS[arm]
        S_ = np.load(os.path.join(d_, "ManyRx", f"states_{t_}_r{r}_s2023.npz"))
        same = np.array_equal(S_["val_cls"].astype(int), B["seen_same_cls"].astype(int))
        dsnr = float(np.abs(S_["val_snr0"].astype(np.float64) - B["seen_same_snr0"].astype(np.float64)).max())
        chk[f"{arm}|r{r}"] = dict(cls_identical=bool(same), snr0_maxdiff=dsnr)
        assert same and dsnr <= 1e-3, f"states differ from the B file ({arm} r{r}): run void, stop"
    for i, st in enumerate(CN):
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
        if st in SETS:
            A = np.load(f"night_1124/manyrx_s2023/asknet_s2023_r{r}.npz")
            assert np.array_equal(A[f"{st}_y"].astype(int), y)
            ok.setdefault(("ASKNet", st), []).append(A[f"{st}_probs"].argmax(1) == y)
        for m, (d_, t_) in TAGS.items():
            Z = np.load(os.path.join(d_, "ManyRx", f"probs_{t_}_r{r}_s2023.npz"))
            mm = Z["cond"] == i
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
            ok.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
    for m, (d_, t_) in TAGS.items():
        J = json.load(open(os.path.join(d_, "ManyRx", f"{t_}_r{r}_s2023.json")))
        info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1),
                                 cr_shift=J.get("cr_shift"), exp54=J["selfcheck"].get("exp54"),
                                 proto_last=[h.get("proto") for h in J["history"]][-1] if J["history"] else None)
ok = {k: np.concatenate(v) for k, v in ok.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
MODELS = ["TA"] + ARMS
O = dict(precondition=chk, acc={}, state={}, diff={}, seen={}, rxdist={}, info=info)
L = [f"precondition: states of the training script equal the B files for all {len(chk)} arm x fold runs "
     f"(max snr0 difference {max(v['snr0_maxdiff'] for v in chk.values()):.2e} dB)"]
L.append("=== ManyRx, 4 folds pooled: accuracy, all | " + " / ".join(S5))
for st in SETS:
    for m in MODELS + ["ASKNet"]:
        o = ok[(m, st)]
        O["acc"][f"{m}|{st}"] = float(100 * o.mean())
        O["state"][f"{m}|{st}"] = [float(100 * o[ST[st] == s].mean()) for s in range(5)]
        per = np.array([100 * o[RX[st] == u].mean() for u in np.unique(RX[st])])
        O["rxdist"][f"{m}|{st}"] = dict(min=float(per.min()), p10=float(np.percentile(per, 10)), median=float(np.median(per)))
        L.append(f"   {st:3s} {m:6s} {100 * o.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{m}|{st}"])
                 + f" | receivers min {per.min():.1f} p10 {np.percentile(per, 10):.1f} median {np.median(per):.1f}")
L.append("   no-L-STF / aligned accuracy on seen_same / seen_d34 / CR / CRD (seen_same - CR gap on no-L-STF):")
for m in MODELS:
    row = {st: (float(100 * ok[(m, st)][ST[st] == 4].mean()), float(100 * ok[(m, st)][ST[st] == 0].mean())) for st in CN}
    O["seen"][m] = row
    L.append(f"   {m:4s} " + "  ".join(f"{st} {row[st][0]:5.1f}/{row[st][1]:5.1f}" for st in CN) + f"  gap {row['seen_same'][0] - row['CR'][0]:+.1f}")
L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers)")
for m1, m2 in [(x, "TA") for x in ARMS] + [(x, "ASKNet") for x in MODELS]:
    for sub, sid in (("all", None), ("no L-STF", 4), ("weak", 3), ("aligned", 0)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:3s} - {m2:6s} {sub:8s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
L.append("   CR under zero-padded shifts of 8 / 16 samples (mean over folds): " + "; ".join(
    f"{m} " + " / ".join(f"{np.mean([info[f'{m}|r{r}']['cr_shift'][k] for r in range(4)]):.2f}" for k in ("zshift8", "zshift16")) for m in MODELS))
L.append("   training (epochs / best epoch, minutes): " + "; ".join(f"{k} {v['epochs']}/{v['best_epoch']}, {v['minutes']}" for k, v in sorted(info.items())))
L.append("   training state shares and weights (fold 0): " + "; ".join(
    f"{m} p {[round(x, 3) for x in info[f'{m}|r0']['exp54']['train_p']]} w {[round(x, 2) for x in info[f'{m}|r0']['exp54']['weights']]}" for m in ARMS))
d = O["diff"]
V = {}
for x in ARMS:
    h1 = all(d[f"{x}-TA|no L-STF|{st}"]["gain"] > 0 and d[f"{x}-TA|no L-STF|{st}"]["ci"][0] > 0 for st in SETS)
    h2 = all(d[f"{x}-TA|all|{st}"]["gain"] >= -0.3 for st in SETS)
    V[x] = dict(H1=h1, H2=h2, passed=h1 and h2, mean_all_gain=float(np.mean([d[f"{x}-TA|all|{st}"]["gain"] for st in SETS])))
passed = [x for x in ARMS if V[x]["passed"]]
V["chosen"] = max(passed, key=lambda x: V[x]["mean_all_gain"]) if passed else None
O["verdict"] = V
L.append("=== readings (registered)")
for x in ARMS:
    L.append(f"   {x}: H1 (no-L-STF better, CR and CRD significant) {V[x]['H1']}; H2 (all windows >= -0.3) {V[x]['H2']} -> "
             f"{'passes' if V[x]['passed'] else 'does not pass'} (mean all-window gain {V[x]['mean_all_gain']:+.2f})")
L.append(f"   -> {'chosen: ' + V['chosen'] + ' (ManySig confirmation to be registered)' if V['chosen'] else 'none passes: neither training change makes TA learn the no-L-STF windows'}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
