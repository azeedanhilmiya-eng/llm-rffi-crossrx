"""Experiment 78 evaluation, LoRa part, written before any experiment-78 output existed (pre-registered in 千问实验记录.md,
2026-12-05 11:03). Selection: score(d) = mean held-out accuracy over the 5 training receivers x seeds 0, 1 (lora_run5.py
--holdout, --inner_dir); d_hat = argmax (within 0.1 of the best -> the smallest d). Selected model: 5 training receivers,
strength d_hat, seeds 0-5 (T0 and TPh20: experiment 71, --t0dir; others: --full_dir). Outer: 15 unseen receivers,
per-receiver accuracy averaged over the six seeds, bootstrap over receivers (5000, RandomState(0)).
  validity: T0 seed 0 within 1.5 of 86.65; every strength's six-seed unseen mean >= 50.
  M3: SEL - T0 >= -0.5.   M4 (LoRa half): d_hat <= 10.
usage: python3 exp78_eval.py --inner_dir R/night_1205/exp78l/inner --full_dir R/night_1205/exp78l/full --t0dir R/night_1204/exp71/hetero --out OUT
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--inner_dir", required=True)
ap.add_argument("--full_dir", required=True)
ap.add_argument("--t0dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
TRAIN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
UNSEEN = [f"rtl_{i}" for i in range(2, 10)] + ["pluto_2", "b200_2", "b200_mini_2", "b210_2", "n210_1", "n210_2", "n210_3"]
RTL = [i for i, r in enumerate(UNSEEN) if r.startswith("rtl")]
NON = [i for i in range(len(UNSEEN)) if i not in RTL]
RNG = {5: (1, 5), 10: (1, 10), 20: (3, 20), 40: (6, 40), 80: (12, 80)}
DOSES = (0, 5, 10, 20, 40, 80)
tag = lambda d: "lora_T0" if d == 0 else f"lora_TPh{d}"  # noqa: E731


def check(A_, d, s):
    assert A_["seed"] == s and not A_["max_steps"] and A_["wd"] == 1e-4 and A_["label_smooth"] == 0.1, (d, s)
    assert (A_["arm"] == "T0") if d == 0 else (A_["arm"] == "TPh" and (A_["pmin"], A_["pmax"]) == RNG[d]), (d, s, A_["arm"])


O = dict(inner={}, outer={}, diff={})
sc = {}
for d in DOSES:
    v = []
    for s in (0, 1):
        for h in TRAIN:
            J = json.load(open(os.path.join(a.inner_dir, f"{tag(d)}_ho{h}R_hetero_s{s}.json")))
            check(J["args"], d, s)
            assert J["args"]["holdout"] == h and list(J["acc_levels"]["0,0"]) == [h], (d, s, h)
            v.append(J["acc_levels"]["0,0"][h]["acc"])
            O["inner"][f"d{d}|{h}|s{s}"] = v[-1]
    sc[d] = float(np.mean(v))
best = max(sc.values())
dh = min(d for d in DOSES if sc[d] >= best - 0.1)
O["score"], O["chosen"] = sc, dh
acc = {}
for d in DOSES:
    rows = []
    for s in range(6):
        p = os.path.join(a.t0dir if d in (0, 20) else a.full_dir, f"{tag(d)}R_hetero_s{s}.json")
        J = json.load(open(p))
        check(J["args"], d, s)
        lv = J["acc_levels"]["0,0"]
        assert all(not lv[r]["train"] for r in UNSEEN), (d, s)
        rows.append([lv[r]["acc"] for r in UNSEEN])
    acc[d] = np.array(rows)


def boot(x):
    rs = np.random.RandomState(0)
    bs = [x[rs.randint(0, len(x), len(x))].mean() for _ in range(5000)]
    return [float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


L = ["=== experiment 78 (LoRa): strength of the random smooth all-pass chosen on held-out training receivers",
     "   inner score (held-out training receiver, mean of 5 receivers x 2 seeds): " + ", ".join(f"{d}: {sc[d]:.2f}" for d in DOSES),
     f"   chosen strength d_hat = {dh}", "   outer, 15 unseen receivers (six seeds): strength  mean  RTL  non-RTL  | - T0 [95 %]"]
t0 = acc[0].mean(0)
for d in DOSES:
    m = acc[d].mean(0)
    b = boot(m - t0)
    O["outer"][d] = dict(mean=float(m.mean()), rtl=float(m[RTL].mean()), non_rtl=float(m[NON].mean()), minus_T0=b,
                         per_seed=[float(x) for x in acc[d].mean(1)])
    L.append(f"   {d:3d}  {m.mean():6.2f}  {m[RTL].mean():6.2f}  {m[NON].mean():6.2f}  | {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]" + ("   <- chosen" if d == dh else ""))
t0s0 = float(acc[0][0].mean())
valid = abs(t0s0 - 86.65) <= 1.5 and all(O["outer"][d]["mean"] >= 50 for d in DOSES)
m3 = O["outer"][dh]["minus_T0"][0] >= -0.5
m4 = dh <= 10
post = max(DOSES, key=lambda d: O["outer"][d]["mean"])
O["verdict"] = dict(valid=bool(valid), M3=bool(m3), M4_lora=bool(m4), posthoc_best=post, T0_s0=t0s0)
L += [f"   post-hoc best fixed strength on the unseen receivers: {post}",
      "=== readings (registered; M1, M2 are the WiSig part)", f"   valid {valid} (T0 seed 0 {t0s0:.2f}); M3 {m3}; M4 (LoRa) {m4}"]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
