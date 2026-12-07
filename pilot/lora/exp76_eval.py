"""Experiment 76 evaluation (Shen et al.'s AWGN and CIS on our LoRa model), written before any experiment-76 output
existed (pre-registered in 千问实验记录.md, 2026-12-05 00:04). Arms N, C, CN (lora_run4.py, --dir) against T0 (lora_run3.py,
experiment 71, --t0dir), seeds 0-5, all --wd 1e-4 --label_smooth 0.1. Per-receiver single-packet accuracy averaged over the
six seeds first; 15 unseen receivers; bootstrap over receivers (5000, RandomState(0)) of the mean per-receiver difference.
  validity: T0 seed 0 unseen mean within 1.5 of 86.65; every arm's six-seed unseen mean >= 50; self-checks recorded.
  E1: N - T0 mean > 0 and lower bound > 0.   E2: C - T0 mean > 0 and lower bound > 0.
  E3: the best of N, C, CN has an unseen mean >= 90.50 (Shen reproduction 92.50 - 2).
  report: share of the gap closed (arm - T0) / (92.50 - T0); RTL / non-RTL; CN - C, CN - N.
usage: python3 exp76_eval.py --dir RESULTS/night_1204/exp76/hetero --t0dir RESULTS/night_1204/exp71/hetero --out OUT.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--t0dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="0,1,2,3,4,5")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
SEEDS = [int(s) for s in a.seeds.split(",")]
UNSEEN = [f"rtl_{i}" for i in range(2, 10)] + ["pluto_2", "b200_2", "b200_mini_2", "b210_2", "n210_1", "n210_2", "n210_3"]
SEEN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
RTL = [r for r in UNSEEN if r.startswith("rtl")]
SHEN = 92.50
ARMS = {"T0": (a.t0dir, "lora_T0R", dict(front=None, awgn=None)), "N": (a.dir, "lora_T0_awgn0-49R", dict(front="spec", awgn="0,49")),
        "C": (a.dir, "lora_T0_cisR", dict(front="cis", awgn="")), "CN": (a.dir, "lora_T0_cis_awgn0-49R", dict(front="cis", awgn="0,49"))}
acc, per_seed, info = {}, {}, {}
for nm, (d, t, want) in ARMS.items():
    rows = []
    for s in SEEDS:
        J = json.load(open(os.path.join(d, f"{t}_hetero_s{s}.json")))
        A_ = J["args"]
        assert A_["arm"] == "T0" and A_["seed"] == s and not A_["max_steps"] and A_["wd"] == 1e-4 and A_["label_smooth"] == 0.1, (nm, s)
        assert all(v is None or A_.get(k) == v for k, v in want.items()), (nm, s, want)
        assert J["selfcheck"]["ramp_vs_roll"] <= 1e-4 and (nm == "T0" or "exp76" in J["selfcheck"]), (nm, s)
        lv = J["acc_levels"]["0,0"]
        assert all(lv[r]["train"] == (r in SEEN) for r in UNSEEN + SEEN), (nm, s)
        rows.append([lv[r]["acc"] for r in UNSEEN + SEEN])
        info[f"{nm}|s{s}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(J["minutes"], 1), params=J["params"],
                                  selfcheck=J["selfcheck"].get("exp76"))
    per_seed[nm] = np.array(rows)
    acc[nm] = per_seed[nm].mean(0)
nu = len(UNSEEN)
iR = [UNSEEN.index(r) for r in RTL]
iN = [i for i in range(nu) if i not in iR]


def boot(d):
    rs = np.random.RandomState(0)
    bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(5000)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int((d > 1e-9).sum()), int((d < -1e-9).sum())]


t0s0 = float(per_seed["T0"][SEEDS.index(0), :nu].mean())
O = dict(per_rx={m: dict(zip(UNSEEN + SEEN, map(float, v))) for m, v in acc.items()}, mean={}, diff={}, info=info,
         per_seed_unseen={m: [float(x) for x in v[:, :nu].mean(1)] for m, v in per_seed.items()}, repro=dict(T0_s0=t0s0, exp65=86.65))
L = [f"=== experiment 76: LoRa, seeds {SEEDS}; seed-averaged single-packet accuracy (Shen reproduction {SHEN})",
     f"   T0 seed 0 unseen mean {t0s0:.2f} (experiment 65: 86.65)",
     "   arm   unseen 15   RTL 8   non-RTL 7   worst   seen 5  | per seed (unseen)"]
for m, v in acc.items():
    u = v[:nu]
    O["mean"][m] = dict(unseen=float(u.mean()), rtl=float(u[iR].mean()), non_rtl=float(u[iN].mean()), worst=float(u.min()), seen=float(v[nu:].mean()))
    L.append(f"   {m:4s}  {u.mean():8.2f}  {u[iR].mean():6.2f}  {u[iN].mean():8.2f}  {u.min():6.2f}  {v[nu:].mean():6.2f}  | "
             + " ".join(f"{x:.1f}" for x in O["per_seed_unseen"][m]))
gap = SHEN - O["mean"]["T0"]["unseen"]
for k in ("N - T0", "C - T0", "CN - T0", "CN - C", "CN - N"):
    m1, m2 = k.split(" - ")
    d = acc[m1][:nu] - acc[m2][:nu]
    O["diff"][k] = dict(all=boot(d), rtl=boot(d[iR]), non_rtl=boot(d[iN]))
    b = O["diff"][k]
    L.append(f"   {k:7s}: unseen {b['all'][0]:+.2f} [{b['all'][1]:+.2f}, {b['all'][2]:+.2f}] ({b['all'][3]}/{b['all'][4]})  RTL {b['rtl'][0]:+.2f}  non-RTL {b['non_rtl'][0]:+.2f}"
             + (f"   share of the gap to Shen closed {100 * b['all'][0] / gap:.0f} %" if m2 == "T0" else ""))
valid = abs(t0s0 - 86.65) <= 1.5 and all(O["mean"][m]["unseen"] >= 50 for m in acc)
e1 = O["diff"]["N - T0"]["all"][0] > 0 and O["diff"]["N - T0"]["all"][1] > 0
e2 = O["diff"]["C - T0"]["all"][0] > 0 and O["diff"]["C - T0"]["all"][1] > 0
best = max(("N", "C", "CN"), key=lambda m: O["mean"][m]["unseen"])
e3 = O["mean"][best]["unseen"] >= SHEN - 2
if not valid:
    reading = "validity guard failed: criteria not evaluated (result invalid)"
else:
    parts = [f"E1 (noise) {'holds' if e1 else 'does not hold'}", f"E2 (CIS) {'holds' if e2 else 'does not hold'}",
             f"E3: best arm {best} at {O['mean'][best]['unseen']:.2f} {'>=' if e3 else '<'} 90.50"]
    reading = "; ".join(parts)
O["verdict"] = dict(valid=bool(valid), E1=bool(e1), E2=bool(e2), E3=bool(e3), best=best, reading=reading)
L += ["=== readings (registered)", f"   valid {valid}; E1 {e1}; E2 {e2}; E3 {e3}", "   " + reading]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
