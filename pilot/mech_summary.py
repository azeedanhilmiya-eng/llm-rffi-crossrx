"""Experiment 30: summary over folds of the mechanism outputs (p_r*.npz, bpre_r*.npz, brand_r*.npz, probe.json).
usage: python3 mech_summary.py MECH_DIR
"""
import glob
import json
import os
import sys

import numpy as np

D = sys.argv[1]


def pi(a, k):
    return a[..., k] / np.maximum((a[..., k - 1] + a[..., k + 1]) / 2, 1e-12)


rows = {}
for f in sorted(glob.glob(os.path.join(D, "*_r[0-3].npz"))):
    base = os.path.basename(f)
    r = int(base[-5])
    z = np.load(f, allow_pickle=True)
    I = json.loads(str(z["info"]))
    views = []
    if base.startswith("p_r"):
        views = [("P-pre", "pre_", I["pre"]), ("P-rand", "rand_", I["rand"])]
    elif base.startswith("bpre_r"):
        views = [("B-pre", "", I)]
    elif base.startswith("brand_r"):
        views = [("B-rand", "", I)]
    for name, pf, info in views:
        if f"{pf}attn_good" not in z.files:
            continue
        ag, ab = z[f"{pf}attn_good"], z[f"{pf}attn_bad"]
        hg = z[f"{pf}hid_good"]
        o = info["occlusion"]
        d = dict(cr_acc=info["cr_acc"], acc_good=info["acc_good"], acc_bad=info["acc_bad"],
                 heads_pi5_good=int((pi(ag, 5) > 1.5).sum()), heads_pi5_bad=int((pi(ab, 5) > 1.5).sum()),
                 max_pi5_good=float(pi(ag, 5).max()), max_pi5_bad=float(pi(ab, 5).max()),
                 lag510_mass_good=float((ag[..., 5] + ag[..., 10]).max()),
                 occ_drop_stf=float(o["none"] - np.mean([o["40"], o["80"], o["120"]])),
                 occ_drop_edge=float(o["none"] - np.mean([o["0"], o["200"]])),
                 hid_contrast_last=float(hg[-1, 5] - (hg[-1, 4] + hg[-1, 6]) / 2))
        rows.setdefault(name, {})[r] = d
keys = ["cr_acc", "acc_good", "acc_bad", "heads_pi5_good", "heads_pi5_bad", "max_pi5_good", "lag510_mass_good",
        "occ_drop_stf", "occ_drop_edge", "hid_contrast_last"]
print("model   folds  " + "  ".join(f"{k}" for k in keys))
S = {}
for name, d in rows.items():
    S[name] = {k: float(np.mean([v[k] for v in d.values()])) for k in keys}
    S[name]["folds"] = sorted(d)
    S[name]["per_fold"] = d
    print(f"{name:7s} {str(sorted(d)):10s} " + "  ".join(f"{S[name][k]:.2f}" for k in keys))
pj = os.path.join(D, "probe.json")
if os.path.exists(pj):
    P = json.load(open(pj))["mean"]
    print("== receiver probe (within transmitter, chance 12.5 %) / transmitter probe, mean over folds")
    for n, d in sorted(P.items(), key=lambda kv: kv[1]["rx_probe"]):
        print(f"  {n:8s} rx {d['rx_probe']:5.1f} %  tx {d['tx_probe']:5.1f} %  folds {d['folds']}")
    S["probe"] = P
json.dump(S, open(os.path.join(D, "summary.json"), "w"), indent=1)
