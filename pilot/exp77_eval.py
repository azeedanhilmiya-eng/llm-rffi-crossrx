"""Experiment 77 evaluation (AWGN and CIS on WiSig), written before any experiment-77 output existed (pre-registered in
千问实验记录.md, 2026-12-05 00:04). Arms TN, TC, TCN, OPSRN (small_run20.py, night_1204/exp77/<dataset>) against T0 and OPSR
(night1204_lib locations), ManyRx and ManySig seeds 2023-2025, 4 folds; three seeds pooled per dataset; paired bootstrap
over receivers (5000, RandomState(0)).
  validity: every arm's all-window CR >= 80 in every setting; arguments and self-checks (checked while loading).
  W1: TN - T0, all windows, CR and CRD points >= -0.5 on both datasets.
  W2: TC - T0, the same.
  W3: OPSRN - OPSR, all windows, CR and CRD points >= -0.3 on both datasets, and ManyRx hard-window points > 0.
  The "general ingredient" reading combines these with experiment 76 (E1 / E2 / CN - T0) and is written in the log.
usage (in results/4090): python3 ../../exp77_eval.py --out night_1204/exp77/exp77_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import night1204_lib as NL  # noqa: E402
from night1204_lib import SETS, Setting, diff, fm, pooled_acc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=".")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
NL.ARMS["TN"] = ("d64_noaug_awgn0-49", dict(arm="T", wd=0.0, label_smooth=0.0, shift_aug=0.0, awgn="0,49"))
NL.ARMS["TC"] = ("d64_noaug", dict(arm="C", wd=0.0, label_smooth=0.0, shift_aug=0.0, awgn="", cis_win=16))
NL.ARMS["TCN"] = ("d64_noaug_awgn0-49", dict(arm="C", wd=0.0, label_smooth=0.0, shift_aug=0.0, awgn="0,49", cis_win=16))
NL.ARMS["OPSRN"] = ("d64_noaug_m20s5_osup_awgn0-49_reg", dict(arm="O", orbit_max=20, orbit_step=5, orbit_loss="sup", wd=1e-4,
                                                               label_smooth=0.1, shift_aug=0.0, awgn="0,49"))
NEW = ("TN", "TC", "TCN", "OPSRN")
SEEDS = (2023, 2024, 2025)
O = dict(acc={}, pooled={}, info={})
L = ["=== experiment 77: AWGN and CIS on WiSig; accuracy all / hard (CR, CRD)"]
C = {}
for ds in ("ManyRx", "ManySig"):
    C[ds] = []
    for seed in SEEDS:
        S = Setting(a.base, ds, seed)
        S.load("T0")
        S.load("OPSR")
        for m in NEW:
            S.load(m, folder=f"night_1204/exp77/{ds}")
        C[ds].append(S)
        O["info"][f"{ds} s{seed}"] = {k: v for k, v in S.info.items() if k.split("|")[0] in NEW}
        L.append(f"--- {ds} s{seed}")
        for m in ("T0", "TN", "TC", "TCN", "OPSR", "OPSRN"):
            q = O["acc"][f"{ds} s{seed}|{m}"] = S.acc(m)
            L.append(f"   {m:5s} CR {q['CR'][0]:6.2f} / {q['CR'][6]:6.2f}   CRD {q['CRD'][0]:6.2f} / {q['CRD'][6]:6.2f}")
for ds in ("ManyRx", "ManySig"):
    P = O["pooled"][ds] = {}
    L.append(f"--- {ds}, seeds 2023-2025 pooled (accuracy all / aligned / hard, CR | CRD)")
    for m in ("T0", "TN", "TC", "TCN", "OPSR", "OPSRN"):
        L.append(f"   {m:5s} " + " | ".join(" / ".join(f"{pooled_acc(C[ds], m, sub, st):6.2f}" for sub in ("all", "aligned", "hard")) for st in SETS))
    for k in ("TN-T0", "TC-T0", "TCN-T0", "TCN-TC", "TCN-TN", "OPSRN-OPSR"):
        m1, m2 = k.split("-")
        for sub in ("all", "hard", "aligned", "weak", "no L-STF"):
            for st in SETS:
                P[f"{k}|{sub}|{st}"] = diff(C[ds], m1, m2, sub, st)
        L.append(f"   {k:10s} all CR {fm(P[f'{k}|all|CR'])} CRD {fm(P[f'{k}|all|CRD'])} | hard CR {fm(P[f'{k}|hard|CR'])} CRD {fm(P[f'{k}|hard|CRD'])}")
valid = all(O["acc"][f"{ds} s{s}|{m}"]["CR"][0] >= 80 for ds in ("ManyRx", "ManySig") for s in SEEDS for m in NEW)
ok = lambda k, thr: all(O["pooled"][ds][f"{k}|all|{st}"][0] >= thr for ds in ("ManyRx", "ManySig") for st in SETS)  # noqa: E731
w1, w2 = ok("TN-T0", -0.5), ok("TC-T0", -0.5)
w3 = ok("OPSRN-OPSR", -0.3) and all(O["pooled"]["ManyRx"][f"OPSRN-OPSR|hard|{st}"][0] > 0 for st in SETS)
reading = ("validity guard failed: criteria not evaluated (result invalid)" if not valid else
           f"W1 (AWGN does not cost on WiSig) {w1}; W2 (CIS does not cost on WiSig) {w2}; W3 (OPSR + AWGN) {w3}")
O["verdict"] = dict(valid=bool(valid), W1=bool(w1), W2=bool(w2), W3=bool(w3), reading=reading)
L += ["=== readings (registered)", "   " + reading]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
