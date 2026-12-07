"""Experiment 65 evaluation, written before any experiment-65 output existed (pre-registered in 千问实验记录.md, 2026-12-04).
Per-receiver single-packet accuracy, averaged over seeds 0 and 1 first. 15 unseen receivers: rtl_2-9 (RTL, 8) and
pluto_2, b200_2, b200_mini_2, b210_2, n210_1-3 (non-RTL, 7). Bootstrap over the 15 receivers (5000, RandomState(0)).
  L1 OPSR-L unseen mean >= 90.50 (Shen reproduction 92.50 - 2) and non-RTL mean >= 95.
  L2 OPSR-L - Shen: mean of per-receiver differences > 0 and bootstrap lower bound > 0.
  L3 OPSR-L - TAR-L: mean of per-receiver differences >= -0.3.
Report only: T0R-L, TAR-L - Shen, RTL / non-RTL means, seen receivers, epochs, minutes.
usage: python3 exp65_eval.py --dir RUNS/hetero --shen ~/rffi_data/runs_shen_lora --out OUT.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--shen", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
UNSEEN = [f"rtl_{i}" for i in range(2, 10)] + ["pluto_2", "b200_2", "b200_mini_2", "b210_2", "n210_1", "n210_2", "n210_3"]
SEEN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
RTL = [r for r in UNSEEN if r.startswith("rtl")]
NON = [r for r in UNSEEN if not r.startswith("rtl")]
ARMS = {"OPSR-L": "O", "TAR-L": "TA", "T0R-L": "T0"}
acc, info = {}, {}
for nm, arm in ARMS.items():
    rows = []
    for s in (0, 1):
        J = json.load(open(os.path.join(a.dir, f"lora_{arm}R_hetero_s{s}.json")))
        A_ = J["args"]
        assert A_["arm"] == arm and A_["seed"] == s and not A_["max_steps"] and A_["wd"] == 1e-4 and A_["label_smooth"] == 0.1, (nm, s)
        assert J["params"] == 219147 and J["selfcheck"]["ramp_vs_roll"] <= 1e-4, (nm, s)
        assert all(J["acc"][r]["train"] == (r in SEEN) for r in UNSEEN + SEEN), (nm, s)
        rows.append([J["acc"][r]["acc"] for r in UNSEEN + SEEN])
        info[f"{nm}|s{s}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(J["minutes"], 1))
    acc[nm] = np.mean(rows, 0)
rows = []
for s in (0, 1):
    J = json.load(open(os.path.join(a.shen, f"hetero_s{s}.json")))
    assert J["seed"] == s and all(J["acc"][r]["train"] == (r in SEEN) for r in UNSEEN + SEEN)
    rows.append([100 * J["acc"][r]["single"] for r in UNSEEN + SEEN])
acc["Shen (reproduced)"] = np.mean(rows, 0)
nu = len(UNSEEN)
iR, iN = [UNSEEN.index(r) for r in RTL], [UNSEEN.index(r) for r in NON]


def boot(d):
    rs = np.random.RandomState(0)
    bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(5000)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int((d > 1e-9).sum()), int((d < -1e-9).sum())]


O = dict(per_rx={m: dict(zip(UNSEEN + SEEN, map(float, v))) for m, v in acc.items()}, mean={}, diff={}, info=info)
L = ["=== experiment 65: Shen LoRa, heterogeneous protocol; seed-averaged single-packet accuracy",
     "   model                unseen 15   RTL 8   non-RTL 7   worst unseen   seen 5"]
for m, v in acc.items():
    u = v[:nu]
    O["mean"][m] = dict(unseen=float(u.mean()), rtl=float(u[iR].mean()), non_rtl=float(u[iN].mean()), worst=float(u.min()), seen=float(v[nu:].mean()))
    L.append(f"   {m:18s}  {u.mean():8.2f}  {u[iR].mean():6.2f}  {u[iN].mean():9.2f}  {u.min():11.1f}  {v[nu:].mean():7.2f}")
L.append("   per receiver (unseen): " + "  ".join(f"{r} " + "/".join(f"{acc[m][i]:.1f}" for m in acc) for i, r in enumerate(UNSEEN)))
L.append(f"   (order: {' / '.join(acc)})")
for m1, m2 in (("OPSR-L", "Shen (reproduced)"), ("OPSR-L", "TAR-L"), ("TAR-L", "Shen (reproduced)"), ("OPSR-L", "T0R-L"), ("TAR-L", "T0R-L")):
    d = acc[m1][:nu] - acc[m2][:nu]
    O["diff"][f"{m1} - {m2}"] = dict(all=boot(d), rtl=boot(d[iR]), non_rtl=boot(d[iN]))
    b = O["diff"][f"{m1} - {m2}"]
    L.append(f"   {m1} - {m2}: unseen {b['all'][0]:+.2f} [{b['all'][1]:+.2f}, {b['all'][2]:+.2f}] ({b['all'][3]}/{b['all'][4]})"
             f"  RTL {b['rtl'][0]:+.2f}  non-RTL {b['non_rtl'][0]:+.2f}")
mo = O["mean"]["OPSR-L"]
l1 = bool(mo["unseen"] >= 90.50 and mo["non_rtl"] >= 95)
d2 = O["diff"]["OPSR-L - Shen (reproduced)"]["all"]
l2 = bool(d2[0] > 0 and d2[1] > 0)
l3 = bool(O["diff"]["OPSR-L - TAR-L"]["all"][0] >= -0.3)
O["verdict"] = dict(L1=l1, L2=l2, L3=l3)
L.append("=== readings (registered)")
L.append(f"   L1 OPSR-L unseen {mo['unseen']:.2f} >= 90.50 and non-RTL {mo['non_rtl']:.2f} >= 95: {l1}")
L.append(f"   L2 OPSR-L - Shen > 0 with lower bound > 0: {l2}")
L.append(f"   L3 OPSR-L - TAR-L >= -0.3: {l3}")
L.append("   epochs / minutes: " + "; ".join(f"{k} {v['epochs']} ep {v['minutes']} min" for k, v in info.items()))
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
