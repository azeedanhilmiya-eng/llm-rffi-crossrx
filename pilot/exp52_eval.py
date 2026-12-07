"""Experiment 52 evaluation, written before any experiment-52 output existed (pre-registered in 千问实验记录.md,
2026-12-03 ~22:05). Inputs: diag52_r{0-3}.npz (predictions of TA and T0 under each perturbation) and the B files for
the window states and receivers. Drop = clean accuracy - perturbed accuracy, window-pooled over the 4 folds; paired
bootstrap over the 32 test receivers (e5_eval.py's boot_e5, 5000, RandomState(0)).
  DA  TA drop >= 2 with lower bound > 0 for CR or CRD, under fd 0.5 or cfo 10 kHz or ph 90 deg -> direction A.
  DB  TA drop >= 3 with lower bound > 0 for CR or CRD, under snr 10 dB -> direction B.
Use: DA only -> A first; DB only -> B first; both -> report both to the user; neither -> both have little room.
Report only: accuracy curves (all windows and by window state) for TA and T0; zero-padded shifts from experiment 50.
usage (in results/4090): python3 ../../exp52_eval.py --dir day_1203/exp52 --out day_1203/exp52/exp52_eval.json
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
SETS = ("CR", "CRD")
S5 = ["aligned", "late", "truncated", "weak", "no L-STF"]
MODELS = ("TA", "T0")


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


ok, RX, ST, CONDS = {}, {}, {}, None
for r in range(4):
    Z = np.load(os.path.join(a.dir, "ManyRx", f"diag52_r{r}.npz"))
    J = json.load(open(os.path.join(a.dir, "ManyRx", f"diag52_r{r}.json")))
    CONDS = CONDS or J["conds"]
    assert J["conds"] == CONDS
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
    for st in SETS:
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        assert np.array_equal(Z[f"y__{st}"].astype(int), y) and np.array_equal(Z[f"unit__{st}"].astype(int), unit), (r, st)
        cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
        for m in MODELS:
            for c in CONDS:
                ok.setdefault((m, st, c), []).append(Z[f"{m}__{st}__{c}"].astype(int) == y)
ok = {k: np.concatenate(v) for k, v in ok.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
O = dict(acc={}, state={}, drop={})
L = ["=== ManyRx, 4 folds pooled: accuracy under each perturbation (all | " + " / ".join(S5) + ")"]
for st in SETS:
    for m in MODELS:
        L.append(f"   {st:3s} {m}")
        for c in CONDS:
            o = ok[(m, st, c)]
            O["acc"][f"{m}|{st}|{c}"] = float(100 * o.mean())
            O["state"][f"{m}|{st}|{c}"] = [float(100 * o[ST[st] == s].mean()) for s in range(5)]
            L.append(f"      {c:8s} {100 * o.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{m}|{st}|{c}"]))
L.append(f"   drops (clean - perturbed; bootstrap over {len(np.unique(RX['CR']))} receivers)")
for m in MODELS:
    for c in CONDS[1:]:
        for st in SETS:
            O["drop"][f"{m}|{st}|{c}"] = boot_e5(ok[(m, st, "clean")], ok[(m, st, c)], RX[st])
        L.append(f"   {m} {c:8s} " + "  ".join(
            f"{st} {O['drop'][f'{m}|{st}|{c}']['gain']:+.2f} [{O['drop'][f'{m}|{st}|{c}']['ci'][0]:+.2f}, {O['drop'][f'{m}|{st}|{c}']['ci'][1]:+.2f}]"
            for st in SETS))
hit = lambda c, thr: any(O["drop"][f"TA|{st}|{c}"]["gain"] >= thr and O["drop"][f"TA|{st}|{c}"]["ci"][0] > 0 for st in SETS)
da = {c: hit(c, 2.0) for c in ("fd0.5", "cfo10", "ph90")}
db = hit("snr10", 3.0)
DA = any(da.values())
dec = ("A first" if DA and not db else "B first" if db and not DA else
       "both: report both drops to the user" if DA and db else "neither: both directions have little room")
O["verdict"] = dict(DA=DA, DA_by=da, DB=db, decision=dec)
L.append("=== readings (registered)")
L.append(f"   DA (TA drop >= 2, lower bound > 0, under fd0.5 / cfo10 / ph90): {DA} {da}")
L.append(f"   DB (TA drop >= 3, lower bound > 0, under snr10): {db}")
L.append(f"   -> {dec}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
