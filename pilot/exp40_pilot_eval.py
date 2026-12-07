"""Experiment 40 pilot judgement (2026-11-30; registered in 千问实验记录.md before any experiment-40 output existed).
ManyRx seed 2023 fold 0, FRESH packets only (CRf / CRDf = packets 101-200 of the same test cells). The protocol test
sets CR / CRD are NOT read by this script (they wait for the registration of the formal run).
  J = the co-trained model's file (qwen_cotrain.py: <set>_probs = spectral view, <set>_rs_* = spectral view on the
      re-synchronised shifted windows, <set>_logits = waveform view)
  B = B's file (qwen_lm_v11 --stage fresh), Q = P-aug's file (experiment 33, fresh_ext2.py)
Readings: exp38_eval.py's full() ("ours"), with f_t from each file's own seen_same detector fields (identical: checked).
Criteria (GO iff all three hold):
  1. spectral view alone - B alone >= -2.0 points, on CRf and on CRDf;
  2. waveform view - P-aug on the bad windows (snr0 < 10 dB) of CRf + CRDf pooled >= -5.0 points;
  3. ours(J) - ours(B + P-aug) >= -1.0 point, on CRf and on CRDf.
Report only: the same quantities on seen_same / seen_d34 (zero target data); per-receiver differences on CRf / CRDf.
usage (in results/4090): python3 ../../exp40_pilot_eval.py --J night_1130/exp40/fresh_cotrain_ManyRx_r0_s2023.npz
                         --out night_1130/exp40_pilot_eval.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--J", required=True)
ap.add_argument("--B", default="fsrB/fresh_B_r0.npz")
ap.add_argument("--Q", default="night_1124/paug_out/fresh/fresh_paug_pretrained_r0.npz")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU = 0.5, 10.0
C1, C2, C3 = -2.0, -5.0, -1.0
JUDGE, REPORT = ("CRf", "CRDf"), ("seen_same", "seen_d34")
J, B, Q = np.load(a.J), np.load(a.B), np.load(a.Q)


def lg(p):   # exp38_eval.py, verbatim
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def f_of(M):
    ys, cs, Ds = M["seen_same_y"].astype(int), M["seen_same_cls"].astype(int), M["seen_same_D"].astype(int)
    return np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])


def full(M, f, PP, st):   # exp38_eval.py full(), verbatim
    LX = lg(M[f"{st}_probs"])
    ri = M[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(M[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (M[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    fl = M[f"{st}_snr0"] < TAU
    return (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(PP[f"{st}_logits"]), 0)).argmax(1)


fJ, fB = f_of(J), f_of(B)
assert np.allclose(fJ, fB), "f_t differ between J and B"
O = dict(args=vars(a), sets={}, criteria={}, per_rx={})
bad_ok = {"J": [], "Q": []}
for st in JUDGE + REPORT:
    for fld in ("y", "unit", "k", "cls", "D", "Dest", "rs_idx"):
        assert np.array_equal(J[f"{st}_{fld}"].astype(np.int64), B[f"{st}_{fld}"].astype(np.int64)), (st, fld)
    for fld in ("y", "unit", "k"):
        assert np.array_equal(B[f"{st}_{fld}"], Q[f"{st}_{fld}"]), (st, "Q", fld)
    y = B[f"{st}_y"].astype(int)
    okJs = J[f"{st}_probs"].argmax(1) == y
    okB = B[f"{st}_probs"].argmax(1) == y
    okJt = J[f"{st}_logits"].argmax(1) == y
    okQ = Q[f"{st}_logits"].argmax(1) == y
    okJo = full(J, fJ, J, st) == y
    okBo = full(B, fB, Q, st) == y
    bad = B[f"{st}_snr0"] < TAU
    O["sets"][st] = dict(n=int(len(y)), n_bad=int(bad.sum()),
                         spectral_J=100 * okJs.mean(), B=100 * okB.mean(),
                         waveform_J=100 * okJt.mean(), Paug=100 * okQ.mean(),
                         waveform_J_bad=100 * okJt[bad].mean(), Paug_bad=100 * okQ[bad].mean(),
                         ours_J=100 * okJo.mean(), ours_two_models=100 * okBo.mean())
    if st in JUDGE:
        bad_ok["J"].append(okJt[bad])
        bad_ok["Q"].append(okQ[bad])
        rx = B[f"{st}_unit"].astype(int) // 10
        O["per_rx"][st] = {int(u): dict(n=int((rx == u).sum()),
                                        ours_diff=100 * (okJo[rx == u].mean() - okBo[rx == u].mean()),
                                        spectral_diff=100 * (okJs[rx == u].mean() - okB[rx == u].mean()))
                           for u in np.unique(rx)}
d1 = {st: O["sets"][st]["spectral_J"] - O["sets"][st]["B"] for st in JUDGE}
bj, bq = np.concatenate(bad_ok["J"]), np.concatenate(bad_ok["Q"])
d2 = 100 * (bj.mean() - bq.mean())
d3 = {st: O["sets"][st]["ours_J"] - O["sets"][st]["ours_two_models"] for st in JUDGE}
O["criteria"] = {
    "1_spectral_minus_B": dict(diff=d1, threshold=C1, passed=all(v >= C1 for v in d1.values())),
    "2_waveform_minus_Paug_bad": dict(diff=d2, n_bad=int(len(bj)), threshold=C2, passed=bool(d2 >= C2)),
    "3_ours_minus_two_models": dict(diff=d3, threshold=C3, passed=all(v >= C3 for v in d3.values())),
}
O["GO"] = all(c["passed"] for c in O["criteria"].values())
for st in JUDGE + REPORT:
    s = O["sets"][st]
    print(f"{st:9s} n {s['n']:5d} (bad {s['n_bad']:4d}) | spectral J {s['spectral_J']:6.2f}  B {s['B']:6.2f} | waveform J "
          f"{s['waveform_J']:6.2f}  P-aug {s['Paug']:6.2f} | bad: J {s['waveform_J_bad']:6.2f}  P-aug {s['Paug_bad']:6.2f} | "
          f"ours J {s['ours_J']:6.2f}  two models {s['ours_two_models']:6.2f}")
for k, c in O["criteria"].items():
    print(f"criterion {k}: {c['diff']}  threshold {c['threshold']}  -> {'pass' if c['passed'] else 'FAIL'}")
print("PILOT:", "GO" if O["GO"] else "NO-GO")
json.dump(O, open(a.out, "w"), indent=1, default=float)
print("->", a.out)
