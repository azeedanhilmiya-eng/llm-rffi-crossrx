"""Experiment 20, control 1 report (pre-registered in 千问实验记录.md, 2026-11-23): does "read twice" need the
DETECTED offset? Inputs: tta_B_r<r>.npz (qwen_lm_v13.py --stage tta), r = 0..3. Readings (products of probabilities):
  B        plain;   B+2  shifted windows x re-synchronised (detected D);   B*V1  shifted x shift -D;
  B*V2     shifted x random shift;   B*V3  every window with a preamble x random shift (generic test-time augmentation)
Rules: "the detected offset matters" if B+2 - B*V1 and B+2 - B*V2 have 95 % intervals above 0 on CR and CRD; "not just
generic TTA" if B+2 - B*V3 does too (pooled over the 32 test receivers, bootstrap 5000). usage: python3 tta_report.py
'tta_B_r{r}.npz' OUT.json"""
import json
import sys

import numpy as np

pat, out = sys.argv[1:3]
lg = lambda p: np.log(np.maximum(p.astype(np.float64), 1e-30))
SETS = ("CR", "CRD", "CRf", "CRDf")
R = ("B", "B+2", "B*V1", "B*V2", "B*V3")
acc, prx = {}, {}
for r in range(4):
    z = np.load(pat.format(r=r))
    for s in SETS:
        y = z[f"{s}_y"].astype(np.int64)
        LB = lg(z[f"{s}_probs"])
        L = {"B": LB}
        for nm, key in (("B+2", "rs"), ("B*V1", "v1"), ("B*V2", "v2"), ("B*V3", "v3")):
            idx = z[f"{s}_{key}_idx"].astype(np.int64)
            E = np.zeros_like(LB)
            E[idx] = lg(z[f"{s}_{key}_probs"])
            L[nm] = LB + E
        rx = z[f"{s}_unit"].astype(np.int64) // 10
        for k, M in L.items():
            ok = M.argmax(1) == y
            acc.setdefault((k, s), []).append(float(100 * ok.mean()))
            for q in np.unique(rx):
                prx.setdefault((k, s), {})[(r, int(q))] = (int((rx == q).sum()), int(ok[rx == q].sum()))


def boot(a, b, s, n=5000):
    A, B_ = prx[(a, s)], prx[(b, s)]
    d = np.array([[A[q][0], A[q][1] - B_[q][1]] for q in sorted(A)], float)
    g = 100 * d[:, 1].sum() / d[:, 0].sum()
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(n))]
    return dict(gain=float(g), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()))


O = dict(mean={f"{k}|{s}": float(np.mean(v)) for (k, s), v in acc.items()},
         per_fold={f"{k}|{s}": v for (k, s), v in acc.items()}, comparisons={})
for s in SETS:
    for v in ("B", "B*V1", "B*V2", "B*V3"):
        O["comparisons"][f"{s}|B+2 - {v}"] = boot("B+2", v, s)
ok = lambda s, v: O["comparisons"][f"{s}|B+2 - {v}"]["ci"][0] > 0
O["rule_detected_offset_matters"] = bool(all(ok(s, v) for s in ("CR", "CRD") for v in ("B*V1", "B*V2")))
O["rule_not_just_generic_tta"] = bool(all(ok(s, "B*V3") for s in ("CR", "CRD")))
json.dump(O, open(out, "w"), indent=1)
print("4-fold mean: " + "   ".join(f"{s}: " + " / ".join(f"{k} {O['mean'][f'{k}|{s}']:.2f}" for k in R) for s in SETS))
for s in SETS:
    print(f"  {s:5s} " + "  ".join(f"B+2 - {v}: {c['gain']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] {c['better']}/{c['worse']}"
                                  for v in ("B", "B*V1", "B*V2", "B*V3") for c in [O["comparisons"][f"{s}|B+2 - {v}"]]))
print(f"rule 'detected offset matters': {O['rule_detected_offset_matters']}; rule 'not just generic TTA': "
      f"{O['rule_not_just_generic_tta']}")
