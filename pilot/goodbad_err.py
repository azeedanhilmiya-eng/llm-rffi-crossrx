"""Accuracy of plain FAN on good vs bad test packets (2026-11-11), from diag_fan_errors.py's per-packet output.
A bad packet has L-STF periodicity SNR snr0 < TH dB (bad_pkts.npz row 0; the same rule as pktfilter_run.py).
Rows of each test unit in probs_r<r>_s<seed>.npz are in the authors' order (tx-major, first 100 per tx), as the rows of
bad_pkts.npz; the labels are checked against bad_pkts.npz's tx row, so a misalignment stops the script.
usage: python3 goodbad_err.py PROBS_DIR BAD_PKTS.npz OUT.json [--th 10]
"""
import argparse
import glob
import json
import os
import re

import numpy as np

RX_NAMES = ["1-1", "1-19", "1-20", "2-1", "2-19", "3-19", "7-7", "7-14", "8-7", "8-8", "8-14", "13-7", "13-14", "14-7",
            "18-2", "18-19", "19-1", "19-2", "19-19", "19-20", "20-1", "20-19", "20-20", "23-1", "23-3", "23-5",
            "23-6", "23-7", "24-5", "24-6", "24-13", "24-16"]   # authors' receiver index order (diag_fan_errors.py)
ap = argparse.ArgumentParser()
ap.add_argument("probs_dir"); ap.add_argument("bad"); ap.add_argument("out")
ap.add_argument("--th", type=float, default=10.0)
a = ap.parse_args()
B = np.load(a.bad)
res = {}
for f in sorted(glob.glob(os.path.join(a.probs_dir, "probs_r*_s*.npz"))):
    r, s = map(int, re.findall(r"probs_r(\d)_s(\d+)", f)[0])
    z = np.load(f)
    names = list(z["cond_names"])
    pred, y, unit, cond = z["probs"].astype(np.float32).argmax(1), z["label"].astype(int), z["unit"], z["cond"]
    for c in ("CR", "CRD"):
        m = cond == names.index(c)
        bad = np.zeros(m.sum(), bool)
        um, ym = unit[m], y[m]
        for u in np.unique(um):
            k = um == u
            arr = B[f"{RX_NAMES[u // 10]}|{u % 10}"]
            assert arr.shape[1] == k.sum() and np.array_equal(arr[6].astype(int), ym[k]), (f, c, u)
            bad[k] = arr[0] < a.th
        ok = pred[m] == ym
        res[f"r{r}_s{s}_{c}"] = dict(fold=r, seed=s, cond=c, n=int(m.sum()), n_bad=int(bad.sum()),
                                     acc=float(100 * ok.mean()), acc_good=float(100 * ok[~bad].mean()),
                                     acc_bad=float(100 * ok[bad].mean()) if bad.any() else None,
                                     err_from_bad=float(100 * (~ok & bad).sum() / max((~ok).sum(), 1)),
                                     acc_per_tx=[float(100 * ok[ym == t].mean()) for t in range(10)])
for c in ("CR", "CRD"):
    v = [d for d in res.values() if d["cond"] == c]
    print(c, f"n_runs {len(v)}  acc {np.mean([d['acc'] for d in v]):.2f}  good {np.mean([d['acc_good'] for d in v]):.2f}"
             f"  bad {np.mean([d['acc_bad'] for d in v]):.2f}  bad share {np.mean([d['n_bad'] / d['n'] for d in v]) * 100:.2f} %"
             f"  errors from bad {np.mean([d['err_from_bad'] for d in v]):.1f} %")
json.dump(res, open(a.out, "w"), indent=1)
