"""Summarise fewshot_room.py (2026-11-11): room for few-shot new-receiver adaptation on the authors' ManyRx protocol.
- Check: zero-shot correct/n per (receiver, day) must equal diag_fan_errors.json (same weights) unit by unit.
- Selection (no peeking): for fold r and budget k, (lr, step) maximises the pooled day-2 accuracy of the OTHER three
  folds (all seeds, receivers, draws). "oracle" = the same pick made on all four folds, for reference only.
- Accuracy of a model = pooled over its 8 test receivers (sum correct / sum n), averaged over draws; mean and 95 % CI
  over the 12 models (t, 11 dof). Gains are paired per model against zero-shot on the same query packets.
usage: python3 room_summary.py ROOM_DIR DIAG_JSON OUT.json
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

T11 = 2.201  # t(0.975, 11)
room_dir, diag_path, out_path = sys.argv[1:4]
D = json.load(open(diag_path))
names, rmodel = D["rx_names"], D["rx_model"]
runs = {(d["fold"], d["seed"]): d for d in (json.load(open(f)) for f in sorted(glob.glob(os.path.join(room_dir, "room_r*_s*.json"))))}
print(len(runs), "models")

# ---- zero-shot check against the diagnosis run
bad = []
for (rd, s), d in runs.items():
    du = D["runs"][f"r{rd}_s{s}"]["cond"]
    for r, z in d["zero"].items():
        for day in (1, 2, 3, 4):
            u = du["CR" if day <= 2 else "CRD"]["units"][str(int(r) * 10 + day)]
            mine = 100 * z[f"d{day}"]["correct"] / z[f"d{day}"]["n"]
            if z[f"d{day}"]["n"] != u["n"] or abs(mine - u["acc"]) > 1e-6:
                bad.append((rd, s, r, day, mine, u["acc"]))
print("zero-shot check:", "OK (all units equal diag_fan_errors.json)" if not bad else f"MISMATCH {bad[:5]}")

ks = sorted({f["k"] for d in runs.values() for f in d["ft"]})
cfgs = sorted({(f["lr"], f["step"]) for d in runs.values() for f in d["ft"]})


def pooled(recs, key):
    return 100 * sum(f["c_" + key] for f in recs) / sum(f["n_" + key] for f in recs)


# index: (fold, seed, k, lr, step) -> list of records
IDX = defaultdict(list)
for (rd, s), d in runs.items():
    for f in d["ft"]:
        IDX[(rd, s, f["k"], f["lr"], f["step"])].append(f)


def pick(k, folds):
    sc = {c: pooled([f for (rd, s, kk, lr, st), v in IDX.items() if kk == k and rd in folds and (lr, st) == c for f in v], "d2")
          for c in cfgs}
    return max(sc, key=sc.get), sc


def zero_acc(d, rxs, key):
    days = (2,) if key == "d2" else (3, 4)
    return 100 * sum(d["zero"][str(r)][f"d{x}"]["correct"] for r in rxs for x in days) / \
        sum(d["zero"][str(r)][f"d{x}"]["n"] for r in rxs for x in days)


def ft_acc(recs, rxs, key):
    """pooled over receivers rxs within each draw, then averaged over draws"""
    by = defaultdict(list)
    for f in recs:
        if f["rx"] in rxs:
            by[f["draw"]].append(f)
    return float(np.mean([pooled(v, key) for v in by.values()]))


def ci(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(T11 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


S = dict(models=len(runs), zero_check_ok=not bad, configs=[list(c) for c in cfgs], per_k={}, per_rx={})
groups = {"all": None, "N210": "N210", "B210": "B210", "X310": "X310"}
for k in ks:
    sel = {rd: pick(k, [x for x in range(4) if x != rd])[0] for rd in range(4)}
    orc = pick(k, list(range(4)))[0]
    ent = dict(selected={str(rd): list(c) for rd, c in sel.items()}, oracle=list(orc), groups={})
    for g, mtype in groups.items():
        row = {}
        for key in ("d2", "d34"):
            z, ftv, oc = [], [], []
            for (rd, s), d in runs.items():
                rxs = [r for r in d["test_rx"] if mtype is None or rmodel[r] == mtype]
                if not rxs:
                    continue
                z.append(zero_acc(d, rxs, key))
                ftv.append(ft_acc(IDX[(rd, s, k) + tuple(sel[rd])], rxs, key))
                oc.append(ft_acc(IDX[(rd, s, k) + tuple(orc)], rxs, key))
            row[key] = dict(n_models=len(z), zero=ci(z), ft=ci(ftv), gain=ci(np.array(ftv) - np.array(z)),
                            gain_pos=int((np.array(ftv) > np.array(z)).sum()), oracle_ft=ci(oc))
        ent["groups"][g] = row
    S["per_k"][str(k)] = ent
    print(f"k={k}  selected {sel}  oracle {orc}")
    for g, row in ent["groups"].items():
        print(f"  {g:5s} " + "  ".join(
            f"{key}: zero {row[key]['zero'][0]:.2f}  FT {row[key]['ft'][0]:.2f}  gain {row[key]['gain'][0]:+.2f} ± {row[key]['gain'][1]:.2f}"
            f" ({row[key]['gain_pos']}/{row[key]['n_models']})  [oracle FT {row[key]['oracle_ft'][0]:.2f}]" for key in ("d2", "d34")))

# ---- per receiver (mean over seeds and draws), with the selected config
for r in range(32):
    rd = r // 8
    row = dict(name=names[r], model=rmodel[r], fold=rd)
    for key in ("d2", "d34"):
        row[key] = {"zero": float(np.mean([zero_acc(runs[(rd, s)], [r], key) for s in (2023, 2024, 2025) if (rd, s) in runs]))}
        for k in ks:
            sel = tuple(S["per_k"][str(k)]["selected"][str(rd)])
            row[key][f"k{k}"] = float(np.mean([ft_acc(IDX[(rd, s, k) + sel], [r], key) for s in (2023, 2024, 2025) if (rd, s) in runs]))
    S["per_rx"][str(r)] = row
worst = sorted(S["per_rx"].values(), key=lambda v: v["d2"]["zero"])[:6]
print("worst receivers by zero-shot day-2 accuracy:")
for v in worst:
    print(f"  {v['name']:6s} {v['model']}  " + "  ".join(
        f"{key}: " + " ".join(f"{kk} {v[key][kk]:.1f}" for kk in v[key]) for key in ("d2", "d34")))
json.dump(S, open(out_path, "w"), indent=1)
