"""Experiment 71 evaluation (phase-only / magnitude-only perturbations on Shen's LoRa data), written before any
experiment-71 output existed (pre-registered in 千问实验记录.md, 2026-12-04 23:12). lora_run3.py, arms T0, TQ20, TQ40,
TPh20, TMag6 (all --wd 1e-4 --label_smooth 0.1), seeds 0-5. Per-receiver single-packet accuracy averaged over the six
seeds first; 15 unseen receivers; bootstrap over receivers (5000, RandomState(0)) of the mean per-receiver difference.
  validity: T0 seed 0 unseen mean within 1.5 of experiment 65's 86.65 (day_1204/exp65/hetero/lora_T0R_hetero_s0.json);
            every arm's six-seed unseen mean >= 50; self-checks passed (recorded in every json).
  G1: TQ20 - T0 mean > 0 and lower bound > 0.   G2: TPh20 - T0 mean > 0 and lower bound > 0.
  G3 (read only when G1 or G2 holds): TMag6 - T0 <= 0.3 x max(TQ20 - T0, TPh20 - T0).
usage: python3 exp71_eval.py --dir RESULTS/night_1204/exp71/hetero --ref RESULTS/day_1204/exp65/hetero --out OUT.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="0,1,2,3,4,5")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
SEEDS = [int(s) for s in a.seeds.split(",")]
UNSEEN = [f"rtl_{i}" for i in range(2, 10)] + ["pluto_2", "b200_2", "b200_mini_2", "b210_2", "n210_1", "n210_2", "n210_3"]
SEEN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
RTL = [r for r in UNSEEN if r.startswith("rtl")]
ARMS = {"T0": ("T0", "lora_T0R", {}), "TQ20": ("TQ", "lora_TQ20R", dict(pmin=3, pmax=20)), "TQ40": ("TQ", "lora_TQ40R", dict(pmin=6, pmax=40)),
        "TPh20": ("TPh", "lora_TPh20R", dict(pmin=3, pmax=20)), "TMag6": ("TMag", "lora_TMag6R", dict(mag_db=6.0))}
acc, per_seed, info = {}, {}, {}
for nm, (arm, t, want) in ARMS.items():
    rows = []
    for s in SEEDS:
        J = json.load(open(os.path.join(a.dir, f"{t}_hetero_s{s}.json")))
        A_ = J["args"]
        assert A_["arm"] == arm and A_["seed"] == s and not A_["max_steps"] and A_["wd"] == 1e-4 and A_["label_smooth"] == 0.1, (nm, s)
        assert all(A_[k] == v for k, v in want.items()), (nm, s, want)
        assert J["params"] == 219147 and J["selfcheck"]["ramp_vs_roll"] <= 1e-4, (nm, s)
        if arm != "T0":
            assert "exp71" in J["selfcheck"], (nm, s, "self-check missing")
        lv = J["acc_levels"]["0,0"]
        assert all(lv[r]["train"] == (r in SEEN) for r in UNSEEN + SEEN), (nm, s)
        rows.append([lv[r]["acc"] for r in UNSEEN + SEEN])
        info[f"{nm}|s{s}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], minutes=round(J["minutes"], 1), selfcheck=J["selfcheck"].get("exp71"))
    per_seed[nm] = np.array(rows)
    acc[nm] = per_seed[nm].mean(0)
nu = len(UNSEEN)
iR = [UNSEEN.index(r) for r in RTL]
iN = [i for i in range(nu) if i not in iR]


def boot(d):
    rs = np.random.RandomState(0)
    bs = [d[rs.randint(0, len(d), len(d))].mean() for _ in range(5000)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int((d > 1e-9).sum()), int((d < -1e-9).sum())]


J0 = json.load(open(os.path.join(a.ref, "lora_T0R_hetero_s0.json")))
ref0 = float(np.mean([v["acc"] for v in (J0.get("acc_levels", {}).get("0,0") or J0["acc"]).values() if not v["train"]]))
t0s0 = float(per_seed["T0"][SEEDS.index(0), :nu].mean()) if 0 in SEEDS else float("nan")
O = dict(per_rx={m: dict(zip(UNSEEN + SEEN, map(float, v))) for m, v in acc.items()}, mean={}, diff={}, info=info,
         repro=dict(T0_s0=t0s0, exp65_T0_s0=ref0), per_seed_unseen={m: [float(x) for x in v[:, :nu].mean(1)] for m, v in per_seed.items()})
L = [f"=== experiment 71: LoRa, seeds {SEEDS}; seed-averaged single-packet accuracy",
     f"   reproduction: T0 seed 0 unseen mean {t0s0:.2f} vs experiment 65 {ref0:.2f}",
     "   arm      unseen 15   RTL 8   non-RTL 7   worst   seen 5   | per seed (unseen)"]
for m, v in acc.items():
    u = v[:nu]
    O["mean"][m] = dict(unseen=float(u.mean()), rtl=float(u[iR].mean()), non_rtl=float(u[iN].mean()), worst=float(u.min()), seen=float(v[nu:].mean()))
    L.append(f"   {m:7s}  {u.mean():8.2f}  {u[iR].mean():6.2f}  {u[iN].mean():8.2f}  {u.min():6.2f}  {v[nu:].mean():6.2f}   | "
             + " ".join(f"{x:.1f}" for x in O["per_seed_unseen"][m]))
for m in ("TQ20", "TQ40", "TPh20", "TMag6"):
    d = acc[m][:nu] - acc["T0"][:nu]
    O["diff"][f"{m} - T0"] = dict(all=boot(d), rtl=boot(d[iR]), non_rtl=boot(d[iN]))
    b = O["diff"][f"{m} - T0"]
    L.append(f"   {m} - T0: unseen {b['all'][0]:+.2f} [{b['all'][1]:+.2f}, {b['all'][2]:+.2f}] ({b['all'][3]}/{b['all'][4]})"
             f"  RTL {b['rtl'][0]:+.2f}  non-RTL {b['non_rtl'][0]:+.2f}")
valid = abs(t0s0 - 86.65) <= 1.5 and all(O["mean"][m]["unseen"] >= 50 for m in acc)
D = {m: O["diff"][f"{m} - T0"]["all"] for m in ("TQ20", "TPh20", "TMag6")}
g1 = D["TQ20"][0] > 0 and D["TQ20"][1] > 0
g2 = D["TPh20"][0] > 0 and D["TPh20"][1] > 0
g3 = (g1 or g2) and D["TMag6"][0] <= 0.3 * max(D["TQ20"][0], D["TPh20"][0])
if not valid:
    reading = "validity guard failed: criteria not evaluated (result invalid)"
elif g1 or g2:
    reading = ("G1 or G2 holds: phase perturbation also improves cross-receiver accuracy on LoRa; the nuisance is at least partly "
               "the receivers' hardware phase response: the method is not WiSig-specific" + ("; G3 holds: magnitude-only does not do the same" if g3 else "; G3 does not hold: magnitude-only helps too"))
elif D["TQ20"][2] < 0 and D["TPh20"][2] < 0:
    reading = "neither holds and both upper bounds < 0: phase perturbation hurts on LoRa: it removes transmitter information; the WiSig gain comes from acquisition states"
else:
    reading = "neither G1 nor G2 holds: no resolvable effect of phase perturbation on LoRa"
O["verdict"] = dict(valid=bool(valid), G1=bool(g1), G2=bool(g2), G3=bool(g3), reading=reading)
L += ["=== readings (registered)", f"   valid {valid}; G1 {g1}; G2 {g2}; G3 {g3}", "   " + reading]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
