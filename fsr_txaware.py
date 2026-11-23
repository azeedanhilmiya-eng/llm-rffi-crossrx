"""Experiment 22 (pre-registered in 千问实验记录.md, 2026-11-23): transmitter-aware "read twice". Numpy only.
Finding behind it (11-23 diagnosis): on both WiSig subsets almost all LATE windows (resync class 1, D > 0) come from ONE
transmitter whose whole L-STF starts ~16 samples later on every receiver (ManySig 8-20, ManyRx tx 9): the delay is a
stable transmitter trait, and correcting it erases a cue the models use.
Rule (fixed before validation, never tuned afterwards):
  late share f_t = fraction of transmitter t's windows with resync class 1 and D > 0, on the TRAINING receivers'
                   windows (seen_same = the authors' validation split of the training receivers, same seed and fold;
                   training labels only, no target data), taken from the reference file --ref (B's fresh/v12 output
                   of the same seed and fold; a data statistic, the same for every model);
  a shifted window with D > 0 is NOT re-synchronised when the model's plain top-1 transmitter t^ has f_t^ >= 0.5
                   (its delay is that transmitter's normal behaviour); every other shifted window (all D < 0 windows
                   and late windows predicted as a usually-on-time transmitter) is read twice as before.
Readings per model: X (plain), +2 (current read twice), +2t (transmitter-aware), +2+3 and +2t+3 (x P on windows with
L-STF periodicity SNR < 10 dB, P = --p). Inputs: npz files with the fields of qwen_lm_v11/v12 --stage fresh (B) or
bl_fsr.py (baselines): <set>_probs, _y, _unit, _k, _cls, _D, _snr0, _rs_idx, _rs_probs; P files with <set>_logits.
usage: python3 fsr_txaware.py --ref 'B_r{r}.npz' --p 'P_r{r}.npz' --m B='B_r{r}.npz' --m fan='...' ...
                              [--sets CR CRD CRf CRDf] [--rounds 0 1 2 3] --label TEXT --out OUT.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--p", required=True)
ap.add_argument("--m", action="append", required=True, help="NAME=PATTERN with {r}")
ap.add_argument("--sets", nargs="+", default=["CR", "CRD", "CRf", "CRDf"])
ap.add_argument("--rounds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--label", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--n_boot", type=int, default=5000)
a = ap.parse_args()
THR, TAU = 0.5, 10.0
READ = ("X", "+2", "+2t", "+2+3", "+2t+3")
MOD = [s.split("=", 1) for s in a.m]


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


acc, prx, info = {}, {}, {"late_share": {}, "skipped": {}}
for r in a.rounds:
    ref = np.load(a.ref.format(r=r))
    ys, cs, Ds = ref["seen_same_y"].astype(int), ref["seen_same_cls"].astype(int), ref["seen_same_D"].astype(int)
    ntx = int(ys.max()) + 1
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(ntx)])
    info["late_share"][r] = [round(float(v), 4) for v in f]
    P = np.load(a.p.format(r=r))
    for name, pat in MOD:
        z = np.load(pat.format(r=r))
        for s in a.sets:
            y = z[f"{s}_y"].astype(int)
            for fld in ("y", "unit", "k"):
                assert np.array_equal(z[f"{s}_{fld}"], P[f"{s}_{fld}"]), f"r{r} {name} {s}: {fld} differs from P"
            LX = lg(z[f"{s}_probs"])
            ri = z[f"{s}_rs_idx"].astype(int)
            LR = np.zeros_like(LX)
            LR[ri] = lg(z[f"{s}_rs_probs"])
            sh = np.zeros(len(y), bool)
            sh[ri] = True
            D = z[f"{s}_D"].astype(int)
            skip = sh & (D > 0) & (f[LX.argmax(1)] >= THR)
            fl = z[f"{s}_snr0"] < TAU
            LP = np.where(fl[:, None], lsm(P[f"{s}_logits"]), 0)
            R = {"X": LX, "+2": LX + np.where(sh[:, None], LR, 0), "+2t": LX + np.where((sh & ~skip)[:, None], LR, 0)}
            R["+2+3"], R["+2t+3"] = R["+2"] + LP, R["+2t"] + LP
            info["skipped"][f"{name}|{s}|r{r}"] = [int(skip.sum()), int(sh.sum())]
            rx = z[f"{s}_unit"].astype(int) // 10
            for k, L in R.items():
                ok = L.argmax(1) == y
                acc.setdefault((name, k, s), []).append(float(100 * ok.mean()))
                d = prx.setdefault((name, k, s), {})
                for q in np.unique(rx):
                    d[(r, int(q))] = (int((rx == q).sum()), int(ok[rx == q].sum()))


def boot(k1, k2):
    A, B_ = prx[k1], prx[k2]
    d = np.array([[A[q][0], A[q][1] - B_[q][1]] for q in sorted(A)], float)
    g = 100 * d[:, 1].sum() / d[:, 0].sum()
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(a.n_boot))]
    return dict(gain=float(g), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)))


O = dict(label=a.label, args=vars(a), info=info, mean={f"{m}|{k}|{s}": float(np.mean(v)) for (m, k, s), v in acc.items()},
         per_fold={f"{m}|{k}|{s}": v for (m, k, s), v in acc.items()}, comparisons={})
for s in a.sets:
    for name, _ in MOD:
        for k1, k2 in (("+2t", "+2"), ("+2t", "X"), ("+2", "X"), ("+2t+3", "+2+3")):
            O["comparisons"][f"{s}|{name}|{k1} - {k2}"] = boot((name, k1, s), (name, k2, s))
json.dump(O, open(a.out, "w"), indent=1)
print(f"== {a.label}: 4-fold mean, readings " + " / ".join(READ))
for s in a.sets:
    for name, _ in MOD:
        print(f"  {s:5s} {name:8s} " + " / ".join(f"{O['mean'][f'{name}|{k}|{s}']:.2f}" for k in READ)
              + "   +2t-+2 {:+.2f} [{:+.2f}, {:+.2f}]  +2t-X {:+.2f}".format(
                  O["comparisons"][f"{s}|{name}|+2t - +2"]["gain"], *O["comparisons"][f"{s}|{name}|+2t - +2"]["ci"],
                  O["comparisons"][f"{s}|{name}|+2t - X"]["gain"]))
print("  late share f_t per fold: " + "  ".join(f"r{r} " + ",".join(f"{v:.2f}" for v in info["late_share"][r]) for r in a.rounds))
print(f"-> {a.out}")
