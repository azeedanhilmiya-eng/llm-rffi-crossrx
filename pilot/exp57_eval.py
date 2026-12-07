"""Experiment 57 evaluation, written before any experiment-57 output existed (pre-registered in 千问实验记录.md,
2026-12-04 ~00:17). ManyRx, seed 2023, 4 folds. T0 (experiment 48: TinyB, no augmentation), TA (experiment 50: TinyB +
shift augmentation), TE (TinyE, no augmentation), TEA (TinyE + shift augmentation); small_run7.py.
Differences: window-pooled, paired bootstrap over the 32 test receivers (e5_eval.py's boot_e5, 5000, RandomState(0)).
  V1 "structure replaces the augmentation": TE - TA on all windows, CR and CRD points >= -0.3; and TE's CR after
     zero-padded shifts of 8 and of 16 samples (mean over the 4 folds, from the training script's json) >= TE's clean
     CR (mean over the same 4 folds) - 1.0.
  V2 "replaces part of it": not V1, and TE - T0 on all windows CR and CRD > 0 with lower bounds > 0; the recovered
     fraction (TE - T0) / (TA - T0) is reported.
  V3 otherwise.
Report only: TEA - TA, TEA - TE, accuracy by window state (aligned / late / truncated / weak / no L-STF; B files' cls,
D, snr0), receiver distribution, differences to ASKNet's own method, zero-padded shifts of all four models, epochs,
minutes, the start-up self-check values of arm E.
usage (in results/4090): python3 ../../exp57_eval.py --dir day_1204/exp57 --out day_1204/exp57/exp57_eval.json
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
        "TE": (a.dir, "smallE_ManyRx_d64_noaug"), "TEA": (a.dir, "smallE_ManyRx_d64_saug")}
MODELS = ["T0", "TA", "TE", "TEA"]


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


ok, RX, ST, info = {}, {}, {}, {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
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
        assert J["args"]["round"] == r and J["args"]["seed"] == 2023 and not J["args"]["max_steps"], (m, r, "not a full run")
        assert (J["args"]["arm"], bool(J["args"]["shift_aug"])) == {"T0": ("T", False), "TA": ("T", True), "TE": ("E", False), "TEA": ("E", True)}[m], (m, r)
        info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1),
                                 params=J["params"], cr_shift=J["cr_shift"], cr_clean=J["res"][f"r{r}_s2023"]["cond"]["CR"]["overall"]["all"],
                                 exp57=J["selfcheck"].get("exp57"))
ok = {k: np.concatenate(v) for k, v in ok.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
O = dict(acc={}, state={}, diff={}, rxdist={}, info=info, shift={})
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
L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers)")
PAIRS = [("TE", "TA"), ("TE", "T0"), ("TA", "T0"), ("TEA", "TA"), ("TEA", "TE")] + [(x, "ASKNet") for x in MODELS]
for m1, m2 in PAIRS:
    for sub, sid in (("all", None), ("aligned", 0), ("late", 1), ("no L-STF", 4)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:3s} - {m2:6s} {sub:8s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
for m in MODELS:
    O["shift"][m] = dict(clean=float(np.mean([info[f"{m}|r{r}"]["cr_clean"] for r in range(4)])),
                         **{k: float(np.mean([info[f"{m}|r{r}"]["cr_shift"][k] for r in range(4)])) for k in ("zshift8", "zshift16")})
L.append("   CR clean / zero-padded shift 8 / 16 samples (mean over folds): " + "; ".join(
    f"{m} {O['shift'][m]['clean']:.2f} / {O['shift'][m]['zshift8']:.2f} / {O['shift'][m]['zshift16']:.2f}" for m in MODELS))
L.append("   training (epochs / best epoch, minutes, parameters): " + "; ".join(
    f"{k} {v['epochs']}/{v['best_epoch']}, {v['minutes']}, {v['params']}" for k, v in sorted(info.items())))
L.append("   arm E start-up self-check (fold 0): " + "; ".join(f"{m} {info[f'{m}|r0']['exp57']}" for m in ("TE", "TEA")))
d = O["diff"]
sh = O["shift"]["TE"]
v1a = all(d[f"TE-TA|all|{st}"]["gain"] >= -0.3 for st in SETS)
v1b = sh["zshift8"] >= sh["clean"] - 1.0 and sh["zshift16"] >= sh["clean"] - 1.0
v1 = bool(v1a and v1b)
v2 = bool((not v1) and all(d[f"TE-T0|all|{st}"]["gain"] > 0 and d[f"TE-T0|all|{st}"]["ci"][0] > 0 for st in SETS))
rec = {st: (float(d[f"TE-T0|all|{st}"]["gain"] / d[f"TA-T0|all|{st}"]["gain"]) if abs(d[f"TA-T0|all|{st}"]["gain"]) > 1e-9 else None) for st in SETS}
O["verdict"] = dict(V1=v1, V1_accuracy=bool(v1a), V1_shift=bool(v1b), V2=v2, V3=bool(not v1 and not v2), recovered=rec,
                    reading="V1" if v1 else "V2" if v2 else "V3")
L.append("=== readings (registered)")
L.append(f"   V1 accuracy part (TE - TA all windows >= -0.3 on CR and CRD): {v1a}; shift part (TE CR after shifts 8 and 16 "
         f">= clean - 1.0 = {sh['clean'] - 1.0:.2f}): {v1b} -> V1 {v1}")
L.append(f"   V2 (not V1; TE - T0 > 0 with lower bounds > 0 on CR and CRD): {v2}; recovered fraction (TE - T0) / (TA - T0): "
         + ", ".join(f"{st} {'n/a' if rec[st] is None else format(rec[st], '.2f')}" for st in SETS))
L.append("   -> " + {"V1": "V1: the structure replaces the shift augmentation (next: novelty check, ManySig confirmation, to be registered)",
                     "V2": "V2: the structure replaces part of the augmentation (report as is)",
                     "V3": "V3: the structure does not replace the augmentation"}[O["verdict"]["reading"]])
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
