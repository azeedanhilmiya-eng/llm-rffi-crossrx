"""Experiment 30 (pre-registered in 千问实验记录.md, 2026-11-24): receiver-information probe.
For every model and fold (PCA-64 features of the test set CR from mech_p.py / qwen_lm_v17.py --stage mech /
mech_bl.py): inside each transmitter, a logistic-regression probe predicts the RECEIVER (8 classes) from the
standardised features, 5-fold stratified cross-validation, balanced accuracy; averaged over transmitters (chance 12.5 %).
Reference: the same probe predicting the TRANSMITTER (10 classes) from all packets. Output JSON + table.
usage: python mech_probe.py --dir MECH_DIR --out probe.json
"""
import argparse
import glob
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def probe(Z, lab):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    return 100 * balanced_accuracy_score(lab, cross_val_predict(clf, Z, lab, cv=cv))


def views(path):
    z = np.load(path, allow_pickle=True)
    y, rx = z["y"].astype(int), z["unit"].astype(int) // 10
    if "feat" in z.files:
        yield os.path.basename(path).rsplit("_r", 1)[0], z["feat"], y, rx
    for nm in ("pre", "rand"):
        if f"{nm}_feat" in z.files:
            yield "P" + nm, z[f"{nm}_feat"], y, rx


R = {}
for f in sorted(glob.glob(os.path.join(a.dir, "*_r[0-3].npz"))):
    r = int(f[-5])
    for name, Z, y, rx in views(f):
        rec = [probe(Z[y == t], rx[y == t]) for t in np.unique(y)]
        R.setdefault(name, {})[r] = dict(rx_probe=float(np.mean(rec)), rx_probe_per_tx=[float(v) for v in rec], tx_probe=float(probe(Z, y)))
        print(f"{name:10s} r{r}: receiver probe {np.mean(rec):5.1f} %  transmitter probe {R[name][r]['tx_probe']:5.1f} %", flush=True)
S = {n: dict(rx_probe=float(np.mean([v["rx_probe"] for v in d.values()])), tx_probe=float(np.mean([v["tx_probe"] for v in d.values()])),
             folds=sorted(d)) for n, d in R.items()}
json.dump(dict(per_fold=R, mean=S), open(a.out, "w"), indent=1)
print("== mean over folds (receiver probe within transmitter, chance 12.5 %; transmitter probe)")
for n, d in sorted(S.items(), key=lambda kv: kv[1]["rx_probe"]):
    print(f"  {n:10s} rx {d['rx_probe']:5.1f} %   tx {d['tx_probe']:5.1f} %   folds {d['folds']}")
