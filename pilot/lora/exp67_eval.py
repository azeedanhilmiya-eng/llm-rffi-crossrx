"""Experiment 67 evaluation, written before any experiment-67 output existed (pre-registered in 千问实验记录.md, 2026-12-04 19:47).
Per-receiver single-packet accuracy on the 15 unseen receivers, averaged over seeds 0 and 1 first. G = OPSR-L - T0R-L; mean
over receivers with a bootstrap over the 15 receivers (5000, RandomState(0)).
  C1 flip: A1 at levels 80,320 and 320,640: G > 0 with lower bound > 0.
  C2 monotone: A1 G(0) < G(8,80) < G(80,320) < G(320,640) (points).
  C3 gap, not variability: G_A2(80,320) < G_A1(80,320) - 2.0.
usage: python3 exp67_eval.py --dir RUNS --out OUT.json   (RUNS holds A1/ and A2/)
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
UNSEEN = [f"rtl_{i}" for i in range(2, 10)] + ["pluto_2", "b200_2", "b200_mini_2", "b210_2", "n210_1", "n210_2", "n210_3"]
RTL = [i for i, r in enumerate(UNSEEN) if r.startswith("rtl")]
NON = [i for i, r in enumerate(UNSEEN) if not r.startswith("rtl")]
LV = ["0,0", "8,80", "80,320", "320,640"]


def load(cond, arm, tr):
    rows = {}
    for s in (0, 1):
        tag = f"lora_{arm}R_hetero{'_tr80-320' if tr else ''}_s{s}"
        J = json.load(open(os.path.join(a.dir, cond, tag + ".json")))
        A_ = J["args"]
        assert A_["arm"] == arm and A_["seed"] == s and not A_["max_steps"] and A_["wd"] == 1e-4 and A_["label_smooth"] == 0.1, tag
        assert (A_.get("train_off") or "") == ("80,320" if tr else ""), tag
        assert J["selfcheck"]["exp67_identity"] <= 1e-3 and J["selfcheck"]["exp67_power"] <= 1e-4, tag
        for lv, d in J["acc_levels"].items():
            assert all(d[r]["train"] is False for r in UNSEEN), tag
            rows.setdefault(lv, []).append([d[r]["acc"] for r in UNSEEN])
    return {lv: np.mean(v, 0) for lv, v in rows.items() if len(v) == 2}


def boot(d):
    rs = np.random.RandomState(0)
    bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(5000)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int((d > 1e-9).sum()), int((d < -1e-9).sum())]


A1 = {arm: load("A1", arm, False) for arm in ("T0", "O")}
A2 = {arm: load("A2", arm, True) for arm in ("T0", "O")}
O = dict(acc={}, G={})
L = ["=== experiment 67: LoRa with synthetic acquisition offsets; unseen 15, seed-averaged (T0R-L / OPSR-L; G = OPSR-L - T0R-L)"]
for cond, D_, lvs in (("A1 (train aligned)", A1, LV), ("A2 (train shifted 80-320)", A2, ["0,0", "80,320"])):
    for lv in lvs:
        t, o = D_["T0"][lv], D_["O"][lv]
        g = boot(o - t)
        O["acc"][f"{cond}|{lv}"] = dict(T0R=float(t.mean()), OPSR=float(o.mean()), T0R_rtl=float(t[RTL].mean()), OPSR_rtl=float(o[RTL].mean()),
                                         T0R_non=float(t[NON].mean()), OPSR_non=float(o[NON].mean()))
        O["G"][f"{cond}|{lv}"] = g
        L.append(f"   {cond:26s} test {lv:8s}: T0R-L {t.mean():6.2f}  OPSR-L {o.mean():6.2f}  G {g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}] ({g[3]}/{g[4]})"
                 f"  | RTL {t[RTL].mean():.1f} / {o[RTL].mean():.1f}  non-RTL {t[NON].mean():.1f} / {o[NON].mean():.1f}")
G = O["G"]
g1 = [G[f"A1 (train aligned)|{lv}"] for lv in LV]
c1 = bool(all(g[0] > 0 and g[1] > 0 for g in g1[2:]))
c2 = bool(all(g1[i][0] < g1[i + 1][0] for i in range(3)))
c3 = bool(G["A2 (train shifted 80-320)|80,320"][0] < G["A1 (train aligned)|80,320"][0] - 2.0)
if c1 and c2 and c3:
    reading = "C1, C2, C3 hold: the invariance-information trade-off is supported on the LoRa intervention"
elif c1 and c2:
    reading = "C1 and C2 hold, C3 does not: invariance helps under offsets, but the gap (not variability) is not shown to be the driver"
elif not c1:
    reading = "C1 fails: the predicted flip did not appear; the theory is rejected on this intervention"
else:
    reading = "C1 holds, C2 does not: flip without a monotone trend"
O["verdict"] = dict(C1=c1, C2=c2, C3=c3, reading=reading)
L.append("=== readings (registered)")
L.append(f"   C1 flip at 80,320 and 320,640: {c1};  C2 monotone: {c2};  C3 G_A2 < G_A1 - 2 at 80,320: {c3}")
L.append("   " + reading)
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
