"""Experiment 81 evaluation (written 2026-12-05 21:4x, before any experiment-81 output existed; pre-registered in
千问实验记录.md at 21:16, amended 21:24). Reads exp81_measure.py's outputs (exp81_r{0..3}.npz / .json) and the fsrB window
states of the seen_same windows.
  D^s_c(m) = clean accuracy - accuracy after changing the windows along direction c at scale s (R: receiver swap, W: two
  windows of the same link), percentage points, all seen_same windows of the 4 folds pooled, the 2 draws averaged.
  validity: V0 (clean predictions reproduce experiment 80: argmax agreement >= 99.9 %, max prob diff <= 5e-3, every model,
  fold and set); V1 (B1 flips under A, both scales, <= 0.1 %); V2 per direction (every fold: slope in [0.8, 1.2] and
  correlation >= 0.8 for every coefficient; N: median estimated drop 3 +- 0.6 dB). A direction failing V2 is not evaluated.
  consistency: K1 D^R_A(B0) + D^W_A(B0) < 0.5; K2 on hard seen_same windows (weak + no L-STF) D^W_Ph(B0) >= 2.0 and
  D^W_Ph(B2) <= 0.5 D^W_Ph(B0); K3 (report) D^R_Ph(B0) - D^R_Ph(B2) < 0.5. A check whose direction fails V2 is "not
  evaluated" and then counts as not passed (fix 21:3x: the first version computed K2 / K3 even when Ph failed V2).
  selection (only when V0, V1, K1, K2 hold): new directions T, F, Ps, E, N; score = D^R_S(B2) + D^W_S(B2); eligible when
  score >= 0.5 and rho_S < 1 (rho = mean over the folds of d^2 / g^2 from the training receivers); the highest eligible
  score is the second module's direction. If Ph or A scores higher on B2 than every new direction: "strengthen the existing
  module first", no new direction. No eligible direction: "these parametric changes do not explain B2's remaining errors".
  report only: g, d, rho; D per window state; D on the windows a direction actually changed; the share of the
  cross-receiver loss that ALL explains, D^R_ALL / (seen_same - CR); bootstrap intervals of the scores over the
  (fold, receiver) units of the seen_same windows (5000, RandomState(0)).
usage (in results/4090): python3 ../../exp81_eval.py --dir night_1205/exp81 --out night_1205/exp81/exp81_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--bdir", default="fsrB")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
MODELS = ("B0", "B1", "B2", "B3")
DIRS = ["A", "Ph", "T", "F", "Ps", "E", "N"]
CONDS = DIRS + ["ALL"]
NEW = ["T", "F", "Ps", "E", "N"]
SC = ("R", "W")
STN = ["aligned", "late", "truncated", "weak", "no L-STF"]

J, Z, ST, UNIT = {}, {}, [], []
for r in range(4):
    J[r] = json.load(open(os.path.join(a.dir, f"exp81_r{r}.json")))
    Z[r] = dict(np.load(os.path.join(a.dir, f"exp81_r{r}.npz")))
    B = np.load(os.path.join(a.bdir, f"fresh_B_r{r}.npz"))
    y, u = B["seen_same_y"].astype(int), B["seen_same_unit"].astype(int)
    assert np.array_equal(y, Z[r]["y"].astype(int)) and np.array_equal(u, Z[r]["unit"].astype(int)), (r, "window order")
    cls, D_, s0 = B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int), B["seen_same_snr0"]
    ST.append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D_ > 0, 1, 2)))))
    UNIT.append(r * 100 + u // 10)
ST, UNIT = np.concatenate(ST), np.concatenate(UNIT)
Y = np.concatenate([Z[r]["y"].astype(int) for r in range(4)])
draws = sorted({int(k[-1]) for k in Z[0] if k.startswith("d_R")})


def cat(key):
    return np.concatenate([Z[r][key] for r in range(4)])


OKC = {m: cat(f"clean_{m}").astype(int) == Y for m in MODELS}


def dval(m, s, c, rows=None, app=False):
    """D^s_c(m) in points over `rows` (all windows when None), averaged over the draws; app: only changed windows"""
    out = []
    for k in draws:
        ok = cat(f"pred_{m}_{s}{k}_{c}").astype(int) == Y
        sel = np.ones(len(Y), bool) if rows is None else rows.copy()
        if app:
            sel &= cat(f"app_{s}{k}_{c}").astype(bool)
        if sel.sum() == 0:
            return float("nan")
        out.append(100 * (OKC[m][sel].mean() - ok[sel].mean()))
    return float(np.mean(out))


O = dict(n_windows=int(len(Y)), draws=draws, V={}, K={}, D={}, D_app={}, D_state={}, rho={}, dirs={}, selection={})
L = [f"=== experiment 81: per-direction damage on seen_same windows ({len(Y)} windows, 4 folds, draws {draws})"]
# ---------------- validity
v0 = all(v["argmax_agree"] >= 0.999 and v["max_abs_diff"] <= 5e-3 for r in range(4) for m in MODELS for v in J[r]["V0"][m].values())
O["V"]["V0"] = bool(v0)
O["V"]["V0_detail"] = {f"r{r}|{m}|{c}": [v["argmax_agree"], v["max_abs_diff"]] for r in range(4) for m in MODELS for c, v in J[r]["V0"][m].items()}
fl = [float((cat(f"pred_B1_{s}{k}_A").astype(int) != cat("clean_B1").astype(int)).mean()) for s in SC for k in draws]
O["V"]["V1_flip_max"] = max(fl)
O["V"]["V1"] = bool(max(fl) <= 0.001)
v2 = {}
for Dn in DIRS:
    if Dn == "N":
        v2[Dn] = all(2.4 <= J[r]["V2"]["N"]["median_drop"] <= 3.6 for r in range(4))
    else:
        v2[Dn] = all(0.8 <= w["slope"] <= 1.2 and w["corr"] >= 0.8 for r in range(4) for w in J[r]["V2"][Dn].values())
O["V"]["V2"] = v2
L.append(f"validity: V0 {v0}; V1 {O['V']['V1']} (max flip {max(fl):.5f}); V2 " + ", ".join(f"{k} {v}" for k, v in v2.items()))
for Dn in DIRS:
    L.append(f"   V2 {Dn}: " + "; ".join(
        (f"r{r} drop {J[r]['V2']['N']['median_drop']:.2f} dB" if Dn == "N" else
         f"r{r} " + ", ".join(f"{p} {w['slope']:.3f}/{w['corr']:.3f}" for p, w in J[r]["V2"][Dn].items())) for r in range(4)))
# ---------------- gap / device / rho
for Dn in DIRS:
    g = [J[r]["directions"][Dn]["gap"] for r in range(4)]
    d = [J[r]["directions"][Dn]["device"] for r in range(4)]
    rho = [J[r]["directions"][Dn]["rho"] for r in range(4)]
    O["dirs"][Dn] = dict(gap=g, device=d, rho=rho)
    O["rho"][Dn] = float(np.mean(rho))
L.append("gap g / device d / rho = d^2 / g^2 (mean over folds; training receivers):")
for Dn in DIRS:
    q = O["dirs"][Dn]
    L.append(f"   {Dn:3s} g {np.mean(q['gap']):.4g}  d {np.mean(q['device']):.4g}  rho {O['rho'][Dn]:.3f}  (per fold rho "
             + " ".join(f"{v:.3f}" for v in q["rho"]) + ")")
# ---------------- damage
hard = np.isin(ST, (3, 4))
for m in MODELS:
    for s in SC:
        for c in CONDS:
            O["D"][f"{m}|{s}|{c}"] = dval(m, s, c)
            O["D_app"][f"{m}|{s}|{c}"] = dval(m, s, c, app=True)
            O["D_state"][f"{m}|{s}|{c}"] = [dval(m, s, c, ST == j) for j in range(5)] + [dval(m, s, c, hard)]
D = O["D"]
L.append("damage D (points; all seen_same windows) R / W, then [applied windows only] R / W:")
for m in MODELS:
    L.append(f"   {m}: " + "  ".join(f"{c} {D[f'{m}|R|{c}']:+.2f}/{D[f'{m}|W|{c}']:+.2f}" for c in CONDS))
    L.append(f"       applied only: " + "  ".join(f"{c} {O['D_app'][f'{m}|R|{c}']:+.2f}/{O['D_app'][f'{m}|W|{c}']:+.2f}" for c in CONDS))
L.append("damage by window state (aligned / late / truncated / weak / no L-STF / hard), B0 and B2:")
for m in ("B0", "B2"):
    for s in SC:
        L.append(f"   {m} {s}: " + "  ".join(f"{c} " + "/".join(f"{v:+.1f}" for v in O["D_state"][f"{m}|{s}|{c}"]) for c in CONDS))
# ---------------- consistency
k1 = D["B0|R|A"] + D["B0|W|A"]
hw0, hw2 = O["D_state"]["B0|W|Ph"][5], O["D_state"]["B2|W|Ph"][5]
k3 = D["B0|R|Ph"] - D["B2|R|Ph"]
# a direction failing V2 is not evaluated (registration), so a consistency check that uses it is not evaluated either
# (fix 21:3x, after fold 0's V2 in the stage log showed Ph failing; before any evaluation of experiment-81 output)
NE = "not evaluated (V2)"
O["K"] = dict(K1=(bool(k1 < 0.5) if v2["A"] else NE), K1_value=k1,
              K2=(bool(hw0 >= 2.0 and hw2 <= 0.5 * hw0) if v2["Ph"] else NE), K2_values=[hw0, hw2],
              K3=(bool(k3 < 0.5) if v2["Ph"] else NE), K3_value=k3)
L.append(f"consistency: K1 {O['K']['K1']} (D^R_A + D^W_A on B0 = {k1:+.2f}); K2 {O['K']['K2']} (hard windows D^W_Ph B0 "
         f"{hw0:+.2f}, B2 {hw2:+.2f}); K3 (report) {O['K']['K3']} (D^R_Ph B0 - B2 = {k3:+.2f})")
# ---------------- bootstrap of scores (report only)
units, uinv = np.unique(UNIT, return_inverse=True)
NU = np.bincount(uinv).astype(float)
BS = np.random.RandomState(0).randint(0, len(units), (5000, len(units)))
CNT = np.stack([np.bincount(row, minlength=len(units)) for row in BS]).astype(float)   # (5000, units) resample counts


def score_ci(m, c):
    """bootstrap over (fold, receiver) units of D^R + D^W (draws averaged), from per-unit counts"""
    okc = np.bincount(uinv, weights=OKC[m].astype(float), minlength=len(units))
    tot = np.zeros(len(BS))
    n = CNT @ NU
    for s in SC:
        acc = []
        for k in draws:
            okk = np.bincount(uinv, weights=(cat(f"pred_{m}_{s}{k}_{c}").astype(int) == Y).astype(float), minlength=len(units))
            acc.append(100 * (CNT @ okc - CNT @ okk) / n)
        tot += np.mean(acc, 0)
    return [float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))]


score = {c: D[f"B2|R|{c}"] + D[f"B2|W|{c}"] for c in CONDS}
O["selection"]["score_B2"] = score
O["selection"]["score_B2_ci"] = {c: score_ci("B2", c) for c in DIRS}
L.append("scores on B2 (D^R + D^W; bootstrap 95 % over (fold, receiver) units, report only):")
L.append("   " + "  ".join(f"{c} {score[c]:+.2f} [{O['selection']['score_B2_ci'][c][0]:+.2f}, {O['selection']['score_B2_ci'][c][1]:+.2f}]"
                           for c in DIRS))
# ---------------- selection
gate = O["V"]["V0"] and O["V"]["V1"] and O["K"]["K1"] is True and O["K"]["K2"] is True
elig = [c for c in NEW if v2[c] and score[c] >= 0.5 and O["rho"][c] < 1]
best_new = max((score[c] for c in NEW if v2[c]), default=float("-inf"))
old_top = [c for c in ("A", "Ph") if v2[c] and score[c] > best_new]
if not (O["V"]["V0"] and O["V"]["V1"]):
    reading = "validity failed: no selection (result invalid)"
    pick = None
elif not gate:
    reading = (f"K1 {O['K']['K1']}, K2 {O['K']['K2']}: the measurement does not reproduce (or cannot check) the known "
               "module effects, no module is selected")
    pick = None
elif old_top:
    reading = f"{'/'.join(old_top)} scores higher on B2 than every new direction: strengthen the existing module first"
    pick = None
elif not elig:
    reading = "no new direction is eligible: these parametric changes do not explain B2's remaining errors; the second module should address window content (no L-STF windows)"
    pick = None
else:
    pick = max(elig, key=lambda c: score[c])
    form = {"T": "orbit averaging (M2's structure) over timing", "F": "orbit averaging over CFO",
            "Ps": "orbit averaging over the time-domain phase bend", "E": "closed-form canonicalisation of the time envelope",
            "N": "orbit averaging over noise draws"}[pick]
    reading = f"second module direction: {pick} (score {score[pick]:+.2f}, rho {O['rho'][pick]:.3f}); form: {form}"
O["selection"].update(eligible=elig, pick=pick, reading=reading, gate=bool(gate), old_top=old_top)
L.append(f"selection: eligible {elig}; {reading}")
# ---------------- explained share of the cross-receiver loss (report)
for m in MODELS:
    n_s = sum(J[r]["V0"][m]["seen_same"]["n"] for r in range(4))
    n_c = sum(J[r]["V0"][m]["CR"]["n"] for r in range(4))
    acc_s = sum(J[r]["V0"][m]["seen_same"]["acc"] * J[r]["V0"][m]["seen_same"]["n"] for r in range(4)) / n_s
    acc_c = sum(J[r]["V0"][m]["CR"]["acc"] * J[r]["V0"][m]["CR"]["n"] for r in range(4)) / n_c
    O.setdefault("explained", {})[m] = dict(seen_same=acc_s, CR=acc_c, loss=acc_s - acc_c, D_R_ALL=D[f"{m}|R|ALL"],
                                            share=D[f"{m}|R|ALL"] / (acc_s - acc_c) if acc_s != acc_c else float("nan"))
L.append("cross-receiver loss explained by the receiver swap of all seven directions (report): " + "; ".join(
    f"{m} loss {v['loss']:+.2f}, D^R_ALL {v['D_R_ALL']:+.2f}, share {v['share']:.2f}" for m, v in O["explained"].items()))
L.append("share of windows a direction changed (fold 0, draw 0): " + " ".join(
    f"{k} {v:.2f}" for k, v in J[0]["applied"].items() if k.startswith(("R0_", "W0_"))))
print("\n".join(L))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
