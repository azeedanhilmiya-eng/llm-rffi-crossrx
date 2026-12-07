"""Summarize FAN / IB-RFF with vs without blind LO alignment on the authors' ManyRx protocol (2026-11-08).
Reads the per-step logs of the align / none chains (make_align_chains.py), pairs the arms by (seed, test round) and
reports, per method and setting (CR / CRD): the 4-round mean per seed, the mean over seeds, and the paired gain
(align - none) over all (seed, round) pairs with its SD, the number of pairs that improve, and a paired t statistic.
usage: python3 summarize_align.py LOG_DIR [--json OUT.json]
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

d = sys.argv[1]
R = defaultdict(dict)   # (method, exp) -> {(arm, seed, round): acc}
for f in glob.glob(os.path.join(d, "*.log")):
    m = re.match(r"(align|none)_s(\d+)_r(\d)_(FAN|IB)_(CRD|CR)", os.path.basename(f))
    if not m:
        continue
    acc = re.findall(r"Test Accuracy: ([0-9.]+)", open(f, encoding="utf-8", errors="replace").read())
    if acc:
        arm, seed, rd, meth, exp = m.groups()
        R[(meth, exp)][(arm, int(seed), int(rd))] = 100 * float(acc[-1])

out = {}
for (meth, exp) in sorted(R, key=lambda k: (k[0] != "FAN", k[1])):
    v = R[(meth, exp)]
    seeds = sorted({s for _, s, _ in v})
    print(f"== {meth} {exp}")
    rows = {}
    for arm in ("none", "align"):
        per_seed = {s: [v.get((arm, s, r)) for r in range(4)] for s in seeds}
        means = {s: float(np.mean(x)) for s, x in per_seed.items() if None not in x}
        rows[arm] = means
        print(f"  {arm:5s} " + "  ".join(f"s{s}: {means[s]:.2f}" if s in means else f"s{s}:   -  " for s in seeds)
              + (f"  | mean {np.mean(list(means.values())):.2f}" if means else ""))
    pairs = [(s, r) for s in seeds for r in range(4) if ("none", s, r) in v and ("align", s, r) in v]
    if pairs:
        g = np.array([v[("align", s, r)] - v[("none", s, r)] for s, r in pairs])
        t = g.mean() / (g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 and g.std() > 0 else float("nan")
        print(f"  gain align-none over {len(g)} pairs: {g.mean():+.2f} +- {g.std(ddof=1) if len(g) > 1 else 0:.2f} (SD), "
              f"{(g > 0).sum()}/{len(g)} improve, paired t {t:.2f}")
        print("  per pair: " + " ".join(f"s{s}r{r}:{x:+.1f}" for (s, r), x in zip(pairs, g)))
        out[f"{meth}_{exp}"] = dict(none=rows["none"], align=rows["align"], gain_mean=float(g.mean()),
                                    gain_sd=float(g.std(ddof=1)) if len(g) > 1 else 0.0, n_pairs=len(g),
                                    n_improve=int((g > 0).sum()), t=float(t),
                                    pairs={f"s{s}r{r}": float(x) for (s, r), x in zip(pairs, g)})
if "--json" in sys.argv:
    json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
