"""Experiment 63 evaluation, written before any experiment-63 output existed (pre-registered in 千问实验记录.md,
2026-12-04 14:21). ManyRx, seed 2023, 4 folds; window-pooled; paired bootstrap over 32 receivers (boot_e5, 5000, seed 0).
  C1 fair control: OPS - TAR on all windows, CR and CRD points >= -0.3.
  C2 single-branch inference: OPS-1 - OPS on all windows, CR and CRD points >= -0.3.
Report only: TAR - TA, OPSR - OPS, OPSR - TAR, OP9-1 - OP9, OPS-3, zero-padded shifts, window states.
usage (in results/4090): python3 ../../exp63_eval.py --dir day_1204/exp63 --out day_1204/exp63/exp63_eval.json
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
D = a.dir
TAGS = {"TA": ("day_1203/exp50/ManyRx", "smallT_ManyRx_d64_saug", dict(arm="T", shift_aug=True)),
        "OP9": ("day_1204/exp61/ManyRx", "smallO_ManyRx_d64_noaug_m20s5", dict(arm="O", orbit_step=5)),
        "OPS": ("day_1204/exp62/ManyRx", "smallO_ManyRx_d64_noaug_m20s5_osup", dict(arm="O", orbit_loss="sup")),
        "TAR": (f"{D}/ManyRx", "smallT_ManyRx_d64_saug_reg", dict(arm="T", shift_aug=True, wd=1e-4, label_smooth=0.1)),
        "OPSR": (f"{D}/ManyRx", "smallO_ManyRx_d64_noaug_m20s5_osup_reg", dict(arm="O", orbit_loss="sup", wd=1e-4, label_smooth=0.1)),
        "OPS-1": (f"{D}/eval_OPS1", "smallO_ManyRx_d64_noaug_m0s1_osup_ev", dict(arm="O", orbit_max=0)),
        "OPS-3": (f"{D}/eval_OPS3", "smallO_ManyRx_d64_noaug_m5s5_osup_ev", dict(arm="O", orbit_max=5, orbit_step=5)),
        "OP9-1": (f"{D}/eval_OP91", "smallO_ManyRx_d64_noaug_m0s1_ev", dict(arm="O", orbit_max=0))}


def boot(o1, o2, rx):
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


fmt = lambda d: f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"  # noqa: E731
ok, RX, ST, info = {}, {}, {}, {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
    for i, st in enumerate(CN):
        if st not in SETS:
            continue
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, Dv, s0 = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"]
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
        for m, (d_, t_, _) in TAGS.items():
            Z = np.load(os.path.join(d_, f"probs_{t_}_r{r}_s2023.npz"))
            mm = Z["cond"] == i
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
            ok.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
    for m, (d_, t_, want) in TAGS.items():
        J = json.load(open(os.path.join(d_, f"{t_}_r{r}_s2023.json")))
        A_ = J["args"]
        assert A_["round"] == r and A_["seed"] == 2023 and not A_["max_steps"], (m, r)
        for k, v in want.items():
            assert (bool(A_.get(k)) == v) if k == "shift_aug" else (A_.get(k) == v), (m, r, k, A_.get(k))
        info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), best=J["best_epoch"], cr=J["res"][f"r{r}_s2023"]["cond"]["CR"]["overall"]["all"],
                                 shift=J["cr_shift"], eval_from=J["selfcheck"].get("exp63_eval_from"))
ok = {k: np.concatenate(v) for k, v in ok.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
O = dict(acc={}, state={}, diff={}, shift={}, info=info)
L = ["=== ManyRx seed 2023, 4 folds pooled: all | " + " / ".join(S5)]
for m in TAGS:
    for st in SETS:
        o = ok[(m, st)]
        O["acc"][f"{m}|{st}"] = float(100 * o.mean())
        O["state"][f"{m}|{st}"] = [float(100 * o[ST[st] == s].mean()) for s in range(5)]
    O["shift"][m] = dict(clean=float(np.mean([info[f"{m}|r{r}"]["cr"] for r in range(4)])),
                         z8=float(np.mean([info[f"{m}|r{r}"]["shift"]["zshift8"] for r in range(4)])),
                         z16=float(np.mean([info[f"{m}|r{r}"]["shift"]["zshift16"] for r in range(4)])))
    L.append(f"   {m:6s} CR {O['acc'][f'{m}|CR']:6.2f} ({' / '.join(f'{v:.1f}' for v in O['state'][f'{m}|CR'])})  CRD {O['acc'][f'{m}|CRD']:6.2f}"
             f"  | CR shift 8 / 16: {O['shift'][m]['z8']:.2f} / {O['shift'][m]['z16']:.2f}  | epochs {[info[f'{m}|r{r}']['epochs'] for r in range(4)]}")
L.append("   differences (bootstrap over 32 receivers)")
for m1, m2 in (("OPS", "TAR"), ("OPS-1", "OPS"), ("TAR", "TA"), ("OPSR", "OPS"), ("OPSR", "TAR"), ("OP9-1", "OP9"), ("OPS-3", "OPS"), ("OPS-1", "TAR"), ("OPS-1", "TA")):
    for sub, sid in (("all", None), ("no L-STF", 4)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:5s} - {m2:4s} {sub:8s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
d = O["diff"]
c1 = bool(all(d[f"OPS-TAR|all|{st}"]["gain"] >= -0.3 for st in SETS))
c2 = bool(all(d[f"OPS-1-OPS|all|{st}"]["gain"] >= -0.3 for st in SETS))
O["verdict"] = dict(C1=c1, C2=c2)
L.append("=== readings (registered)")
L.append(f"   C1 (OPS - TAR >= -0.3 on CR and CRD): {c1} -> " + ("OPS still matches augmentation when both are regularized" if c1 else
         "OPS matched TA because TA lacked the regularisation; OPS lags behind regularised augmentation"))
L.append(f"   C2 (OPS-1 - OPS >= -0.3 on CR and CRD): {c2} -> " + ("single-branch inference suffices; inference cost equals TA's" if c2 else
         "the orbit average is needed at inference"))
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
