"""Experiments 17-19 report (rules pre-registered in 千问实验记录.md, 2026-11-22): the frame-structure reading (FSR)
applied with ONE rule to every model. Numpy only.
Per packet, for a model X with probabilities p_X:
  X        argmax p_X
  X+2      shifted windows (resync class 1): argmax log p_X + log p_X(re-synchronised copy); others X
  X+3      flagged windows (L-STF periodicity SNR < 10 dB): argmax log p_X + log p_P; others X   (P = the time-domain
           Qwen classifier, the same P for every X)
  X+2+3    both rules (a window that is shifted and flagged gets all three terms)
Inputs: npz files with the fields of qwen_lm_v11.py --stage fresh (B) / bl_fsr.py (baselines) and fresh_ext*.py (P);
every file must agree on labels, units, cell indices; each model uses its own flag (snr0) and window class, which must
agree with B's on >= 99.9 % of the packets (same data, same rule; float edge cases only) -- the report stops otherwise.
usage: python3 fair_report.py --b 'B_r{r}.npz' --p 'P_r{r}.npz' --bl fan='fan_r{r}.npz' --bl ibrff='...' ...
                              [--sets CR CRD CRf CRDf] [--rounds 0 1 2 3] [--label TEXT] --out OUT.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--b", required=True)
ap.add_argument("--p", required=True)
ap.add_argument("--bl", action="append", default=[], help="NAME=PATTERN with {r}")
ap.add_argument("--sets", nargs="+", default=["CR", "CRD", "CRf", "CRDf"])
ap.add_argument("--rounds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--label", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=5000)
a = ap.parse_args()
TAU = 10.0
READ = ("X", "X+2", "X+3", "X+2+3")
MODELS = ["B"] + [s.split("=", 1)[0] for s in a.bl]
PAT = {"B": a.b, **{s.split("=", 1)[0]: s.split("=", 1)[1] for s in a.bl}}


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


acc = {}      # (model, reading, set) -> [acc per fold]
per_rx = {}   # (model, reading, set) -> {(fold, rx): (n, ok)}
checks = []
for r in a.rounds:
    P = np.load(a.p.format(r=r))
    F = {m: np.load(PAT[m].format(r=r)) for m in MODELS}
    for s in a.sets:
        b = F["B"]
        y = b[f"{s}_y"].astype(np.int64)
        for f in ("y", "unit", "k"):
            assert np.array_equal(b[f"{s}_{f}"], P[f"{s}_{f}"]), f"r{r} {s}: {f} differs between B and P"
        LP = lsm(P[f"{s}_logits"])
        rx = b[f"{s}_unit"].astype(np.int64) // 10
        for m in MODELS:
            z = F[m]
            for f in ("y", "unit", "k"):
                assert np.array_equal(z[f"{s}_{f}"], b[f"{s}_{f}"]), f"r{r} {s} {m}: {f} differs from B's file"
            # flag and window class: each model uses the masks computed in its own run (same data, same rule; the
            # files come from two Python environments, so a float edge case may flip a packet) -- must agree with
            # B's on >= 99.9 % of the packets, the disagreements are recorded
            n_cls = int((z[f"{s}_cls"] != b[f"{s}_cls"]).sum())
            n_fl = int(((z[f"{s}_snr0"] < TAU) != (b[f"{s}_snr0"] < TAU)).sum())
            checks.append(dict(round=r, set=s, model=m, cls_disagree=n_cls, flag_disagree=n_fl))
            assert max(n_cls, n_fl) <= 0.001 * len(y), f"r{r} {s} {m}: masks differ from B's on {n_cls} / {n_fl} packets"
            fl = z[f"{s}_snr0"] < TAU
            ri = z[f"{s}_rs_idx"].astype(np.int64)
            sh = np.zeros(len(y), bool)
            sh[ri] = True
            LX = lg(z[f"{s}_probs"])
            LR = np.zeros_like(LX)
            LR[ri] = lg(z[f"{s}_rs_probs"])
            R = {"X": LX, "X+2": LX + np.where(sh[:, None], LR, 0), "X+3": LX + np.where(fl[:, None], LP, 0)}
            R["X+2+3"] = R["X+2"] + np.where(fl[:, None], LP, 0)
            for k, L in R.items():
                ok = L.argmax(1) == y
                acc.setdefault((m, k, s), []).append(float(100 * ok.mean()))
                d = per_rx.setdefault((m, k, s), {})
                for q in np.unique(rx):
                    d[(r, int(q))] = (int((rx == q).sum()), int(ok[rx == q].sum()))
        checks.append(dict(round=r, set=s, n=int(len(y)), flagged=int((b[f"{s}_snr0"] < TAU).sum()),
                           shifted=int(len(b[f"{s}_rs_idx"]))))


def boot(k1, k2):
    """pooled difference k1 - k2 (points) over all test receivers of all folds; 95 % bootstrap interval over
    receivers; receivers better / worse"""
    A, B_ = per_rx[k1], per_rx[k2]
    keys = sorted(A)
    d = np.array([[A[q][0], A[q][1] - B_[q][1]] for q in keys], float)
    g = 100 * d[:, 1].sum() / d[:, 0].sum()
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(a.n_boot))]
    return dict(gain=float(g), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)))


OUT = dict(label=a.label, args=vars(a), checks=checks, mean={}, per_fold={}, comparisons={})
for (m, k, s), v in acc.items():
    OUT["mean"][f"{m}|{k}|{s}"] = float(np.mean(v))
    OUT["per_fold"][f"{m}|{k}|{s}"] = v
for s in a.sets:
    for m in MODELS:
        for k in ("X+2", "X+3", "X+2+3"):
            OUT["comparisons"][f"{s}|{m}|{k} - X"] = boot((m, k, s), (m, "X", s))
    for m in MODELS[1:]:
        for k in READ:
            OUT["comparisons"][f"{s}|B {k} - {m} {k}"] = boot(("B", k, s), (m, k, s))
        OUT["comparisons"][f"{s}|B X+2+3 - {m} X"] = boot(("B", "X+2+3", s), (m, "X", s))
json.dump(OUT, open(a.out, "w"), indent=1)

print(f"== {a.label}: 4-fold mean accuracy (folds {a.rounds}); readings: X = plain, +2 = read twice (shifted), "
      f"+3 = x P on flagged, +2+3 = FSR")
for s in a.sets:
    print(f"  {s:5s} " + "  ".join(f"{m}: " + " / ".join(f"{OUT['mean'][f'{m}|{k}|{s}']:.2f}" for k in READ)
                                   for m in MODELS))
print("== gain of each reading over the same model's plain reading (pooled over receivers, 95 % CI, rx better/worse)")
for s in a.sets:
    for m in MODELS:
        print(f"  {s:5s} {m:8s} " + "  ".join(
            f"{k}: {c['gain']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] {c['better']}/{c['worse']}"
            for k in ("X+2", "X+3", "X+2+3") for c in [OUT["comparisons"][f"{s}|{m}|{k} - X"]]))
print("== B minus each baseline, same reading on both sides")
for s in a.sets:
    for m in MODELS[1:]:
        print(f"  {s:5s} B - {m:8s} " + "  ".join(
            f"{k}: {c['gain']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] {c['better']}/{c['worse']}"
            for k in READ for c in [OUT["comparisons"][f"{s}|B {k} - {m} {k}"]]))
print(f"-> {a.out}")
