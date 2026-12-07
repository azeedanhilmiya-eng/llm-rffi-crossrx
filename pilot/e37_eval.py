"""Experiment 37 analysis (pre-registered in 千问实验记录.md, 2026-11-26). Numpy only.
A (within-cell contrast): cells = (test receiver, day 3 or 4) x tx 4 with >= 10 packets wrong under the current full
  method (B +2t+3, partner P-aug) and >= 5 right. Per packet: cfo relative to the receiver-day median, improper,
  tilt, ripple, dc_leak, snr0, misaligned (cls 1), no L-STF (cls 2), and profile distance differences
  dist(packet, training tx-4 reference) - dist(packet, training tx-1 reference) for the magnitude (RMS dB) and
  relative-phase (mean |p - q|) profiles; references = mean over the fold's training receivers, days 1-2.
  Per quantity: per-cell Cohen's d (wrong - right) / pooled sd; "explains at packet level" when the sign agrees with
  the majority in >= 75 % of the cells and |mean d| >= 0.5.
B (attribution, when attr_B_r*.npz exist): mean attribution per bin of wrong packets (CRD, tx 4) minus right packets
  of the same cells; "driven by few bins" when the top 10 % of bins by |difference| carry >= 50 % of the total |difference|.
usage (in results/4090): python3 ../../e37_eval.py --phys e35/e37_phys.npz [--attr e35/attr_B_r{r}.npz] --out e35/exp37.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--phys", required=True)
ap.add_argument("--attr", default="e35/attr_B_r{r}.npz")
ap.add_argument("--B", default="fsrB/fresh_B_r{r}.npz")
ap.add_argument("--Q", default="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU, TXT = 0.5, 10.0, 4
z = np.load(a.phys, allow_pickle=True)
UNIT, POS, Y = z["unit"].astype(int), z["pos"].astype(int), z["y"].astype(int)
KEY = {(u, p): i for i, (u, p) in enumerate(zip(UNIT, POS))}
PKEY = {(u, p): i for i, (u, p) in enumerate(zip(z["p_unit"].astype(int), z["p_pos"].astype(int)))}
PMAG = z["p_mag"].astype(np.float32)
PREL = z["p_rel_re"].astype(np.float32) + 1j * z["p_rel_im"].astype(np.float32)
PY, PU = z["p_y"].astype(int), z["p_unit"].astype(int)
cfo = z["cfo_hz"].astype(np.float64) / 1e3
cfo_rel = cfo.copy()
for u in np.unique(UNIT):
    m = UNIT == u
    cfo_rel[m] = cfo[m] - np.median(cfo[m])
Q = {"cfo_rel_khz": cfo_rel, "improper": z["improper"], "tilt_db": z["tilt_db"], "ripple_db": z["ripple_db"],
     "dc_leak": z["dc_leak"], "snr0": z["snr0"], "misaligned": (z["cls"] == 1).astype(float), "no_lstf": (z["cls"] == 2).astype(float)}


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(v):
    v = v.astype(np.float64)
    v = v - v.max(1, keepdims=True)
    return v - np.log(np.exp(v).sum(1, keepdims=True))


rows = []           # (fold, rx, day, wrong mask, packet indices into phys, profile indices)
ATT = {}
for r_ in range(4):
    test = list(range(8 * r_, 8 * r_ + 8)); train = [r for r in range(32) if r not in test]
    refm = {}
    for t in (1, 4):
        sel = np.isin(PU // 10, train) & np.isin(PU % 10, [1, 2]) & (PY == t)
        refm[t] = (PMAG[sel].mean(0), PREL[sel].mean(0))
    B = np.load(a.B.format(r=r_)); Pq = np.load(a.Q.format(r=r_))
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(10)])
    st = "CRD"
    yy = B[f"{st}_y"].astype(int); uu = B[f"{st}_unit"].astype(int)
    LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int); LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool); sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    fl = B[f"{st}_snr0"] < TAU
    pred = (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(Pq[f"{st}_logits"]), 0)).argmax(1)
    pos = np.zeros(len(yy), int)
    for u in np.unique(uu):
        m = np.nonzero(uu == u)[0]
        pos[m] = np.arange(len(m))
    gi = np.array([KEY[(u, p)] for u, p in zip(uu, pos)])
    assert np.array_equal(Y[gi], yy), f"fold {r_}: labels of the physics file and the fresh file differ"
    for u in np.unique(uu):
        m = (uu == u) & (yy == TXT)
        wr = pred[m] != TXT
        if wr.sum() >= 10 and (~wr).sum() >= 5:
            pidx = np.array([PKEY[(u, p)] for p in pos[m]])
            dmag = np.sqrt(((PMAG[pidx] - refm[4][0]) ** 2).mean(1)) - np.sqrt(((PMAG[pidx] - refm[1][0]) ** 2).mean(1))
            drel = np.abs(PREL[pidx] - refm[4][1]).mean(1) - np.abs(PREL[pidx] - refm[1][1]).mean(1)
            rows.append(dict(fold=r_, unit=int(u), wrong=wr, gi=gi[m], dmag=dmag, drel=drel, pred=pred[m], setidx=np.nonzero(m)[0]))
print(f"== A: cells (rx, day 3/4) x tx 4 with >= 10 wrong and >= 5 right: {len(rows)}  " + " ".join(f"{w['unit']}:{int(w['wrong'].sum())}" for w in rows))
O = dict(n_cells=len(rows), cells=[(w["fold"], w["unit"], int(w["wrong"].sum()), int((~w["wrong"]).sum())) for w in rows], A={}, B={})
QK = list(Q) + ["dist_mag_tx4_minus_tx1", "dist_rel_tx4_minus_tx1"]
for k in QK:
    ds, diffs = [], []
    for w in rows:
        v = w["dmag"] if k == "dist_mag_tx4_minus_tx1" else (w["drel"] if k == "dist_rel_tx4_minus_tx1" else np.asarray(Q[k], float)[w["gi"]])
        a1, a0 = v[w["wrong"]], v[~w["wrong"]]
        sd = np.sqrt(((len(a1) - 1) * a1.var(ddof=1) + (len(a0) - 1) * a0.var(ddof=1)) / max(len(a1) + len(a0) - 2, 1))
        ds.append((a1.mean() - a0.mean()) / sd if sd > 0 else 0.0)
        diffs.append(a1.mean() - a0.mean())
    ds = np.array(ds)
    maj = np.sign(np.median(ds)) if len(ds) else 0
    agree = float((np.sign(ds) == maj).mean()) if len(ds) else 0
    holds = bool(len(ds) and agree >= 0.75 and abs(ds.mean()) >= 0.5)
    O["A"][k] = dict(mean_d=float(ds.mean()) if len(ds) else None, sign_agree=agree, mean_diff=float(np.mean(diffs)) if diffs else None, holds=holds)
    print(f"   {k:24s} mean d {ds.mean():+.2f}  sign agreement {100 * agree:3.0f} %  mean diff (wrong - right) {np.mean(diffs):+.4f}  -> {'HOLDS' if holds else 'no'}")
predw = np.concatenate([w["pred"][w["wrong"]] for w in rows]) if rows else np.array([])
print("   wrong packets predicted as: " + " ".join(f"tx{t} {100 * (predw == t).mean():.0f}%" for t in range(10) if (predw == t).any()))
# ---------------------------------------------------------------- B
Bres = []
for r_ in range(4):
    fa = a.attr.format(r=r_)
    if not os.path.exists(fa):
        continue
    A_ = np.load(fa, allow_pickle=True)
    idx = A_["CRD_idx"]
    pos_of = {int(i): j for j, i in enumerate(idx)}
    for w in [w for w in rows if w["fold"] == r_]:
        j = np.array([pos_of[int(i)] for i in w["setidx"]])
        att = A_["CRD_attr"][j].astype(np.float64)
        Bres.append((att[w["wrong"]].mean(0), att[~w["wrong"]].mean(0), int(w["wrong"].sum())))
if Bres:
    wsum = sum(b[2] for b in Bres)
    dmean = sum((b[0] - b[1]) * b[2] for b in Bres) / wsum
    ad = np.abs(dmean)
    top = np.argsort(ad)[::-1][:26]
    share = float(ad[top].sum() / ad.sum())
    KF = np.rint(np.fft.fftshift(np.fft.fftfreq(256)) * 256).astype(int)
    O["B"] = dict(cells=len(Bres), top10pct_share=share, holds=bool(share >= 0.5), top_bins_k=[int(KF[i]) for i in top],
                  diff_profile=dmean.tolist())
    print(f"== B: cells with attribution {len(Bres)}; top 10 % bins carry {100 * share:.1f} % of |wrong - right| -> {'HOLDS' if share >= 0.5 else 'no'}")
    print("   top bins (k, 0 = DC, |k| <= 84 in band): " + " ".join(f"{KF[i]}:{dmean[i]:+.3f}" for i in top[:26]))
json.dump(O, open(a.out, "w"), indent=1, default=float)
print(f"-> {a.out}")
