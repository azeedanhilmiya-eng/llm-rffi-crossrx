"""Summarise tta_pilot.py (2026-11-11).
- Check: 'none' on the balanced composition must reproduce the training logs (zero_CR / zero_CRD vs the NE_none logs
  are printed per model) and diag_fan_errors.json unit by unit.
- Method families: tent (lr, epochs), t3a (M). For fold r the config is chosen on the OTHER three folds by pooled CRD
  accuracy on the balanced composition, and the same choice is used everywhere else (CR, imbalanced). 'oracle' =
  chosen on all folds (reference). sinkhorn is a reference that uses the balanced-class prior.
- Accuracy of a model = pooled over its units; mean and 95 % CI over the 12 models; paired gain vs 'none'.
usage: python3 tta_summary.py TTA_DIR DIAG_JSON OUT.json
"""
import glob
import json
import os
import sys

import numpy as np

T11 = 2.201
tdir, diag_path, out_path = sys.argv[1:4]
D = json.load(open(diag_path))
runs = {(d["fold"], d["seed"]): d for d in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(tdir, "tta_r*_s*.json"))))}
methods = sorted(runs[next(iter(runs))]["units"][0]["m"].keys())
bad = []
for (rd, s), d in runs.items():
    du = D["runs"][f"r{rd}_s{s}"]["cond"]
    for u in d["units"]:
        if u["comp"] != "bal":
            continue
        ref = du["CR" if u["day"] <= 2 else "CRD"]["units"][str(u["rx"] * 10 + u["day"])]
        if u["n"] != ref["n"] or abs(100 * u["m"]["none"]["c"] / u["n"] - ref["acc"]) > 1e-6:
            bad.append((rd, s, u["rx"], u["day"]))
print(len(runs), "models; 'none' equals diag_fan_errors.json:", "OK" if not bad else f"MISMATCH {bad[:5]}")

SETS = {"CR": (1, 2), "CRD": (3, 4)}


def acc(d, cond, comp, meth, tx4=False):
    us = [u for u in d["units"] if u["day"] in SETS[cond] and u["comp"] == comp]
    if tx4:
        return 100 * sum(u["m"][meth]["c4"] for u in us) / sum(u["n4"] for u in us)
    return 100 * sum(u["m"][meth]["c"] for u in us) / sum(u["n"] for u in us)


def pooled_folds(meth, folds):
    us = [u for (rd, s), d in runs.items() if rd in folds for u in d["units"] if u["day"] in (3, 4) and u["comp"] == "bal"]
    return 100 * sum(u["m"][meth]["c"] for u in us) / sum(u["n"] for u in us)


def ci(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(T11 * v.std(ddof=1) / np.sqrt(len(v)))]


fams = {"tent": [m for m in methods if m.startswith("tent")], "t3a": [m for m in methods if m.startswith("t3a")]}
S = dict(models=len(runs), none_check_ok=not bad, rows={})
choice = {}
for fam, ms in fams.items():
    choice[fam] = {rd: max(ms, key=lambda m: pooled_folds(m, [f for f in range(4) if f != rd])) for rd in range(4)}
    choice[fam + "_oracle"] = {rd: max(ms, key=lambda m: pooled_folds(m, range(4))) for rd in range(4)}
choice["sinkhorn"] = {rd: "sinkhorn" for rd in range(4)}
choice["none"] = {rd: "none" for rd in range(4)}
print("chosen on other folds:", {k: v for k, v in choice.items() if not k.endswith("oracle") and k not in ("none", "sinkhorn")})
print("oracle:", {k: v[0] for k, v in choice.items() if k.endswith("oracle")})
for name in ("none", "tent", "t3a", "sinkhorn", "tent_oracle", "t3a_oracle"):
    row = {}
    for comp in ("bal", "imb"):
        for cond in ("CR", "CRD"):
            v = [acc(d, cond, comp, choice[name][rd]) for (rd, s), d in runs.items()]
            v0 = [acc(d, cond, comp, "none") for (rd, s), d in runs.items()]
            v4 = [acc(d, cond, comp, choice[name][rd], tx4=True) for (rd, s), d in runs.items()]
            g = np.array(v) - np.array(v0)
            row[f"{comp}_{cond}"] = dict(acc=ci(v), gain=ci(g), better=int((g > 0).sum()), tx4=float(np.mean(v4)))
    S["rows"][name] = row
    print(f"{name:12s} " + "  ".join(f"{k}: {r['acc'][0]:.2f} ({r['gain'][0]:+.2f} ± {r['gain'][1]:.2f}, {r['better']}/12; tx4 {r['tx4']:.1f})"
                                     for k, r in row.items()))
S["choice"] = {k: {str(rd): m for rd, m in v.items()} for k, v in choice.items()}
json.dump(S, open(out_path, "w"), indent=1)
