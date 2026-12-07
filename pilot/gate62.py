"""Experiment 62 gate (pre-registered in 千问实验记录.md, 2026-12-04 11:07): X1 for each candidate (osup, ocons, d3) with 4
folds, point estimates only, the same arithmetic as exp62_eval.py: window-pooled S - TA on CR and CRD (>= -0.3) and S's
CR after zero-padded shifts of 8 / 16 (mean over folds) >= its clean CR (mean over folds) - 1.0. S* = the X1 candidate
with the highest mean of pooled CR and CRD.
usage (in R): python pilot/gate60.py [ROOT] -> ROOT/runs/exp62/gate_X1.json and chosen.txt; exit 0 if some S* exists
"""
import json
import os
import sys

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
E = os.path.join(R, "runs/exp62")


def load(d, t):
    ok, key, sh = {}, {}, []
    for r in range(4):
        Z = np.load(os.path.join(R, d, f"probs_{t}_r{r}_s2023.npz"))
        J = json.load(open(os.path.join(R, d, f"{t}_r{r}_s2023.json")))
        assert J["args"]["seed"] == 2023 and J["args"]["round"] == r and not J["args"]["max_steps"], (t, r)
        for ci, c in ((2, "CR"), (3, "CRD")):
            mm = Z["cond"] == ci
            ok.setdefault(c, []).append(Z["probs"][mm].astype(np.float32).argmax(1) == Z["label"][mm])
            key.setdefault(c, []).append(np.stack([Z["label"][mm].astype(int), Z["unit"][mm].astype(int)]))
        sh.append((J["res"][f"r{r}_s2023"]["cond"]["CR"]["overall"]["all"], J["cr_shift"]["zshift8"], J["cr_shift"]["zshift16"]))
    return ok, key, sh


okA, keyA, _ = load("runs/exp50/ManyRx", "smallT_ManyRx_d64_saug")
out = {"cands": {}, "chosen": None}
for ref in ("osup", "ocons", "d3"):
    t = f"smallO_ManyRx_d64_noaug_m20s5_{ref}"
    if not all(os.path.exists(os.path.join(E, "ManyRx", f"{t}_r{r}_s2023.json")) for r in range(4)):
        out["cands"][ref] = "fewer than 4 folds (dropped by the fold-0 rule or failed)"
        continue
    ok, key, sh = load("runs/exp62/ManyRx", t)
    for c in ("CR", "CRD"):
        assert all(np.array_equal(p, q) for p, q in zip(keyA[c], key[c])), f"windows differ ({ref}, {c})"
    acc = {c: float(100 * np.concatenate(ok[c]).mean()) for c in ("CR", "CRD")}
    diff = {c: float(acc[c] - 100 * np.concatenate(okA[c]).mean()) for c in ("CR", "CRD")}
    cl, z8, z16 = (float(v) for v in np.mean(sh, 0))
    x1a, x1b = all(v >= -0.3 for v in diff.values()), (z8 >= cl - 1.0 and z16 >= cl - 1.0)
    out["cands"][ref] = dict(acc=acc, diff_minus_TA=diff, clean=cl, zshift8=z8, zshift16=z16, X1_accuracy=bool(x1a), X1_shift=bool(x1b),
                             X1=bool(x1a and x1b), mean_acc=float(np.mean(list(acc.values()))))
passed = [r for r, v in out["cands"].items() if isinstance(v, dict) and v["X1"]]
out["chosen"] = max(passed, key=lambda r: out["cands"][r]["mean_acc"]) if passed else None
json.dump(out, open(os.path.join(E, "gate_X1.json"), "w"), indent=1)
open(os.path.join(E, "chosen.txt"), "w").write(out["chosen"] or "")
print("== gate X1:", json.dumps(out))
sys.exit(0 if out["chosen"] else 1)
