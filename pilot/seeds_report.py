"""Experiment 19 summary (2026-11-22): mean and sample s.d. over seeds of every model x reading x set, from the
fair_report.py json of each seed (a model enters only the seeds whose report contains it; the number of seeds is
printed). usage: python3 seeds_report.py REPORT_DIR NAME [NAME ...]   (NAME = report json without .json)"""
import json
import sys

import numpy as np

d, names = sys.argv[1], sys.argv[2:]
reps = []
for n in names:
    try:
        reps.append((n, json.load(open(f"{d}/{n}.json"))))
    except FileNotFoundError:
        print(f"(missing {n}.json: left out)")
keys = sorted({k for _, r in reps for k in r["mean"]})
print(f"seeds: {[n for n, _ in reps]}")
print("model | reading | set : mean over seeds (s.d., n seeds) [per seed]")
for k in keys:
    v = [r["mean"][k] for _, r in reps if k in r["mean"]]
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")
    print(f"  {k:28s} {np.mean(v):6.2f} ({sd:.2f}, n={len(v)})  [" + " ".join(f"{x:.2f}" for x in v) + "]")
print("B minus each baseline, same reading: per-seed pooled gain (95 % CI over receivers)")
ck = sorted({k for _, r in reps for k in r["comparisons"] if "|B " in k and " - " in k and "X+2+3 - " in k})
for k in ck:
    print(f"  {k:36s} " + "  ".join(f"{n[-5:]}: {r['comparisons'][k]['gain']:+.2f} [{r['comparisons'][k]['ci'][0]:+.2f},"
                                    f" {r['comparisons'][k]['ci'][1]:+.2f}]" for n, r in reps if k in r["comparisons"]))
