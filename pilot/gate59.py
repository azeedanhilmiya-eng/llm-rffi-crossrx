"""Experiment 59 gate (pre-registered in 千问实验记录.md, 2026-12-04 01:16): X1 for TKP (ManyRx, seed 2023), point
estimates only, the same arithmetic as exp59_eval.py: window-pooled accuracy differences TKP - TA on CR and CRD (>= -0.3)
and TKP's CR after zero-padded shifts of 8 / 16 samples (mean over folds) >= its clean CR (mean over folds) - 1.0.
usage (in R): python pilot/gate59.py [ROOT]  -> ROOT/runs/exp59/gate_X1.json; exit 0 if X1 holds, 1 otherwise
"""
import json
import os
import sys

import numpy as np

R = sys.argv[1] if len(sys.argv) > 1 else "/media/lib613/748f1d0b-13d9-4518-9f0e-6e3fd5b6a9e5/rffi_crossrx"
SRC = {"TA": ("runs/exp50/ManyRx", "smallT_ManyRx_d64_saug"), "TKP": ("runs/exp59/ManyRx", "smallK_ManyRx_d64_noaug_ac")}
ok, key, sh = {}, {}, {}
for m, (d, t) in SRC.items():
    for r in range(4):
        Z = np.load(os.path.join(R, d, f"probs_{t}_r{r}_s2023.npz"))
        J = json.load(open(os.path.join(R, d, f"{t}_r{r}_s2023.json")))
        assert J["args"]["seed"] == 2023 and J["args"]["round"] == r and not J["args"]["max_steps"], (m, r)
        for ci, c in ((2, "CR"), (3, "CRD")):
            mm = Z["cond"] == ci
            ok.setdefault((m, c), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == Z["label"][mm])
            key.setdefault((m, c), []).append(np.stack([Z["label"][mm].astype(int), Z["unit"][mm].astype(int)]))
        sh.setdefault(m, []).append((J["res"][f"r{r}_s2023"]["cond"]["CR"]["overall"]["all"], J["cr_shift"]["zshift8"], J["cr_shift"]["zshift16"]))
for c in ("CR", "CRD"):
    assert all(np.array_equal(p, q) for p, q in zip(key[("TA", c)], key[("TKP", c)])), f"windows differ ({c})"
diff = {c: float(100 * (np.concatenate(ok[("TKP", c)]).mean() - np.concatenate(ok[("TA", c)]).mean())) for c in ("CR", "CRD")}
cl, z8, z16 = (float(v) for v in np.mean(sh["TKP"], 0))
x1a = all(v >= -0.3 for v in diff.values())
x1b = z8 >= cl - 1.0 and z16 >= cl - 1.0
out = dict(diff_TKP_minus_TA=diff, clean=cl, zshift8=z8, zshift16=z16, X1_accuracy=bool(x1a), X1_shift=bool(x1b), X1=bool(x1a and x1b))
os.makedirs(os.path.join(R, "runs/exp59"), exist_ok=True)
json.dump(out, open(os.path.join(R, "runs/exp59/gate_X1.json"), "w"), indent=1)
print("== gate X1:", out)
sys.exit(0 if out["X1"] else 1)
