"""Experiment 83 evaluation (pre-registered in 千问实验记录.md, 2026-12-07 16:30, amended 16:33; user "先量 B210 畸变"),
written before any experiment-83 output was looked at. Local, numpy only.
Inputs: exp83_measure.py's exp83_day{1,2}.npz (server run), fsrB's CR windows of every fold (states, labels, units) and
experiment 80's B2 predictions (night_1205/exp80w/ManyRx, CR condition), which are in the same window order.
  V1: the measured windows (y, cls, D, snr0) equal fsrB's CR windows of every fold in order (y and unit equal; cls and D agree
      for >= 99.9 %).  V2 (file sizes) is checked by hand at download.
  Aligned windows = fsrB state 0 (cls 0, |D| <= 2, snr0 >= 10). Models: B210 vs N210 + X310 ("others").
  Q1  R_abs per link (rx, tx, day) = mean over m of |mean over the link's windows of c_m|; R_tim the same with t_m.
  Q2  delta_phi per window = mean over m of |angle(c_m conj(mean phasor of the link's c_m))| / 2; B2 accuracy by quartile of
      delta_phi among B210 aligned windows with snr0 >= 20 dB (quartile edges from those windows).
  Q3  X = 10 log10(p_in / p_out) per window; S_spec = 10 log10(p_grid / p_out).
  Q4  R_reg = 10 log10(max(mean(p_reg56, p_reg64) - p_out, 1e-12 p_grid) / p_grid); link means -> two-way decomposition
      (rx, tx, interaction); rho = var_tx / (var_rx + var_inter).
  Q5  R_dc = 10 log10(p_dc / p_grid).
  D1  median R_abs over the others' links >= 0.9 and B210 (snr0 >= 20) accuracy in the top delta_phi quartile >= 5 points
      below the bottom quartile and B210's median delta_phi >= 2 x the others' -> M4 = absolute-phase canonicalisation.
  D2  B210's median X (aligned) >= the others' + 3 dB and B210 (aligned) accuracy in the top X quartile >= 5 points below the
      bottom quartile -> M4 = within-window self-calibration layer.
  D3  rho_reg < 1 and B210's median R_reg >= the others' + 3 dB -> M4 = receiver non-linearity orbit.
  D4  none -> report only; the candidates go back to the user.
usage (in results/4090): python3 ../../exp83_eval.py --dir night_1207/exp83 --out night_1207/exp83/exp83_eval.json
"""
import argparse
import json
import os
import re

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=".")
ap.add_argument("--dir80", default="night_1205/exp80w/ManyRx")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "diag_fan_errors.py")).read()
RXM = np.array(eval(re.search(r"RX_MODEL = (\[.*?\])", src, re.S).group(1)))
RNG = {0: (1, 10), 1: (6, 40), 2: (3, 20), 3: (3, 20)}
CN = ["seen_same", "seen_d34", "CR", "CRD"]

# ---------------------------------------------------------------- measured windows, in fsrB CR order
days = [d for d in (1, 2) if os.path.exists(os.path.join(a.base, a.dir, f"exp83_day{d}.npz"))]
assert days, "no exp83 output"
M = {d: dict(np.load(os.path.join(a.base, a.dir, f"exp83_day{d}.npz"))) for d in days}
rows, v1 = [], {}
cols = None
for r in range(4):
    B = np.load(os.path.join(a.base, "fsrB", f"fresh_B_r{r}.npz"))
    lo, hi = RNG[r]
    Z = np.load(os.path.join(a.base, a.dir80, f"probs_smallP_ManyRx_d64_noaug_osup_pk9sr{lo}-{hi}_r{r}_s2023.npz"))
    mm = Z["cond"] == CN.index("CR")
    ok_b2 = Z["probs"][mm].astype(np.float32).argmax(1) == Z["label"][mm].astype(int)
    assert np.array_equal(Z["label"][mm].astype(int), B["CR_y"].astype(int)) and np.array_equal(Z["unit"][mm].astype(int), B["CR_unit"].astype(int))
    for u in np.unique(B["CR_unit"]):
        rx, d = int(u) // 10, int(u) % 10
        if d not in days:
            continue
        fb = B["CR_unit"] == u
        fm = M[d]["rx"] == rx
        n_ok = int(fb.sum()) == int(fm.sum())
        y_ok = n_ok and np.array_equal(B["CR_y"][fb].astype(int), M[d]["y"][fm].astype(int))
        cls_ag = float(np.mean(B["CR_cls"][fb] == M[d]["cls"][fm])) if n_ok else 0.0
        D_ag = float(np.mean(B["CR_D"][fb] == M[d]["D"][fm])) if n_ok else 0.0
        v1[f"rx{rx}_d{d}"] = dict(n=int(fb.sum()), y=bool(y_ok), cls=cls_ag, D=D_ag)
        if not y_ok:
            continue
        snr0 = B["CR_snr0"][fb]
        cls, D = B["CR_cls"][fb].astype(int), B["CR_D"][fb].astype(int)
        st = np.where(cls == 2, 4, np.where(snr0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2))))
        rec = {k: v[fm] for k, v in M[d].items()}
        rec.update(state=st, snr0=snr0, ok=ok_b2[fb])
        rows.append(rec)
W = {k: np.concatenate([r_[k] for r_ in rows]) for k in rows[0]}
n_units = len(v1)
V1 = all(v["y"] and v["cls"] >= 0.999 and v["D"] >= 0.999 for v in v1.values())
O = dict(days=days, n_units=n_units, V1=V1, v1_min=dict(cls=min(v["cls"] for v in v1.values()), D=min(v["D"] for v in v1.values()),
         y_all=all(v["y"] for v in v1.values())), n_windows=int(len(W["y"])), results={}, verdict={})
L = [f"=== experiment 83 (days {days}, {n_units} receiver-days, {len(W['y'])} windows): V1 {V1} "
     f"(min cls agreement {O['v1_min']['cls']:.4f}, min D agreement {O['v1_min']['D']:.4f}, labels equal {O['v1_min']['y_all']})"]
B210 = RXM[W["rx"].astype(int)] == "B210"
AL = W["state"] == 0
grp = {"B210": B210, "others": ~B210, "N210": RXM[W["rx"].astype(int)] == "N210", "X310": RXM[W["rx"].astype(int)] == "X310"}

# ---------------------------------------------------------------- Q1 / Q2: phase
link = W["rx"].astype(int) * 100 + W["y"].astype(int) * 10 + W["day"].astype(int)
Rabs, Rtim, lmodel = [], [], []
dphi = np.full(len(W["y"]), np.nan)
for lk in np.unique(link[AL]):
    s = AL & (link == lk)
    if s.sum() < 10:
        continue
    mc = W["c"][s].mean(0)
    Rabs.append(float(np.abs(mc).mean()))
    Rtim.append(float(np.abs(W["t"][s].mean(0)).mean()))
    lmodel.append(RXM[lk // 100])
    ref = mc / np.maximum(np.abs(mc), 1e-12)
    dphi[s] = (np.abs(np.angle(W["c"][s] * np.conj(ref)[None])) / 2).mean(1)
Rabs, Rtim, lmodel = np.array(Rabs), np.array(Rtim), np.array(lmodel)
Q1 = {g: dict(R_abs_median=float(np.median(Rabs[(lmodel == "B210") == (g == "B210")])),
              R_tim_median=float(np.median(Rtim[(lmodel == "B210") == (g == "B210")])), links=int(((lmodel == "B210") == (g == "B210")).sum()))
      for g in ("B210", "others")}
O["results"]["Q1"] = Q1
L.append("=== Q1 absolute-phase consistency per link (aligned windows): " + "; ".join(
    f"{g}: R_abs median {v['R_abs_median']:.3f}, R_tim median {v['R_tim_median']:.3f} ({v['links']} links)" for g, v in Q1.items()))


def quart(val, ok, sel):
    """accuracy (%) of the windows in sel by quartile of val (edges from sel), and the bottom - top difference"""
    v = val[sel]
    e = np.percentile(v, [25, 50, 75])
    q = np.digitize(v, e)
    acc = [float(100 * ok[sel][q == i].mean()) for i in range(4)]
    return dict(edges=[float(x) for x in e], acc=acc, n=int(sel.sum()), bottom_minus_top=acc[0] - acc[3])


hi_snr = W["snr0"] >= 20
Q2 = dict(B210=quart(dphi, W["ok"], AL & B210 & hi_snr & np.isfinite(dphi)),
          others=quart(dphi, W["ok"], AL & ~B210 & hi_snr & np.isfinite(dphi)),
          dphi_median={g: float(np.nanmedian(dphi[AL & m_])) for g, m_ in grp.items()})
O["results"]["Q2"] = Q2
L.append(f"=== Q2 B2 accuracy by delta_phi quartile (aligned, snr0 >= 20): B210 {np.round(Q2['B210']['acc'], 1).tolist()} "
         f"(edges {np.round(Q2['B210']['edges'], 3).tolist()} rad, n {Q2['B210']['n']}); others {np.round(Q2['others']['acc'], 1).tolist()} "
         f"(n {Q2['others']['n']}); median delta_phi " + ", ".join(f"{g} {v:.3f}" for g, v in Q2["dphi_median"].items()))

# ---------------------------------------------------------------- Q3 / Q4 / Q5: noise vs in-band distortion, regrowth, DC
X = 10 * np.log10(W["p_in"] / W["p_out"])
S_spec = 10 * np.log10(W["p_grid"] / W["p_out"])
reg = np.maximum((W["p_reg56"] + W["p_reg64"]) / 2 - W["p_out"], 1e-12 * W["p_grid"])
R_reg = 10 * np.log10(reg / W["p_grid"])
R_dc = 10 * np.log10(np.maximum(W["p_dc"], 1e-30) / W["p_grid"])
med = lambda v, m_: float(np.median(v[m_]))  # noqa: E731
Q3 = {g: dict(X=med(X, AL & m_), S_spec=med(S_spec, AL & m_), snr0=med(W["snr0"], AL & m_), tone_share=med(W["tone_share"], AL & m_),
              crest=med(W["crest"], AL & m_)) for g, m_ in grp.items()}
Q3["B210_by_X_quartile"] = quart(X, W["ok"], AL & B210)
Q3["others_by_X_quartile"] = quart(X, W["ok"], AL & ~B210)
# X against snr0 bins (report only)
Q3["X_by_snr0"] = {g: {f"{lo_}-{hi_}": (med(X, AL & grp[g] & (W["snr0"] >= lo_) & (W["snr0"] < hi_)) if (AL & grp[g] & (W["snr0"] >= lo_) & (W["snr0"] < hi_)).sum() > 30 else None)
                       for lo_, hi_ in ((10, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 60))} for g in ("B210", "others")}
O["results"]["Q3"] = Q3
L.append("=== Q3 medians on aligned windows (X = in-band non-grid / out-of-band non-grid, dB; S_spec = tones / out-of-band, dB):")
for g in grp:
    L.append(f"   {g:6s} X {Q3[g]['X']:6.2f}  S_spec {Q3[g]['S_spec']:6.2f}  snr0 {Q3[g]['snr0']:5.1f}  tone share {Q3[g]['tone_share']:.3f}  crest {Q3[g]['crest']:.2f}")
L.append(f"   B2 accuracy by X quartile (aligned): B210 {np.round(Q3['B210_by_X_quartile']['acc'], 1).tolist()} "
         f"(edges {np.round(Q3['B210_by_X_quartile']['edges'], 2).tolist()}); others {np.round(Q3['others_by_X_quartile']['acc'], 1).tolist()}")
L.append("   median X by snr0 bin: " + " | ".join(f"{g}: " + ", ".join(f"{k} {('%.1f' % v) if v is not None else '-'}" for k, v in Q3["X_by_snr0"][g].items()) for g in ("B210", "others")))
# Q4: link means of R_reg, two-way decomposition over the (rx, tx) table (days pooled)
T = np.full((32, 10), np.nan)
for rx in range(32):
    for t in range(10):
        s = AL & (W["rx"] == rx) & (W["y"] == t)
        if s.sum() >= 10:
            T[rx, t] = float(np.mean(R_reg[s]))
ok_rows = np.isfinite(T).all(1)
Tm = T[ok_rows]
mu = Tm.mean()
re_, te_ = Tm.mean(1) - mu, Tm.mean(0) - mu
inter = Tm - mu - re_[:, None] - te_[None, :]
var_rx, var_tx, var_in = float(re_.var()), float(te_.var()), float(inter.var())
rho = var_tx / max(var_rx + var_in, 1e-30)
Q4 = dict(R_reg_median={g: med(R_reg, AL & m_) for g, m_ in grp.items()}, sd_rx=var_rx ** 0.5, sd_tx=var_tx ** 0.5, sd_inter=var_in ** 0.5,
          rho=rho, receivers_in_table=int(ok_rows.sum()))
O["results"]["Q4"] = Q4
L.append(f"=== Q4 regrowth R_reg (dB, aligned): medians " + ", ".join(f"{g} {v:.1f}" for g, v in Q4["R_reg_median"].items())
         + f"; two-way (rx x tx, {Q4['receivers_in_table']} receivers): sd rx {Q4['sd_rx']:.2f}, tx {Q4['sd_tx']:.2f}, inter {Q4['sd_inter']:.2f}, rho {rho:.2f}")
Q5 = {g: med(R_dc, AL & m_) for g, m_ in grp.items()}
O["results"]["Q5"] = Q5
L.append("=== Q5 DC (dB re tones, aligned): " + ", ".join(f"{g} {v:.1f}" for g, v in Q5.items()))
# report only: accuracy of B2 on aligned windows by group (sanity, should match the 12-07 exploration)
O["results"]["acc_aligned"] = {g: float(100 * W["ok"][AL & m_].mean()) for g, m_ in grp.items()}
L.append("=== B2 accuracy on these aligned windows: " + ", ".join(f"{g} {v:.2f}" for g, v in O["results"]["acc_aligned"].items()))

# ---------------------------------------------------------------- decision (registered order)
V = O["verdict"]
V["D1"] = bool(Q1["others"]["R_abs_median"] >= 0.9 and Q2["B210"]["bottom_minus_top"] >= 5
               and Q2["dphi_median"]["B210"] >= 2 * Q2["dphi_median"]["others"])
V["D2"] = bool(Q3["B210"]["X"] >= Q3["others"]["X"] + 3 and Q3["B210_by_X_quartile"]["bottom_minus_top"] >= 5)
V["D3"] = bool(rho < 1 and Q4["R_reg_median"]["B210"] >= Q4["R_reg_median"]["others"] + 3)
if not V1:
    V["reading"] = "V1 failed: not read"
elif V["D1"]:
    V["reading"] = "D1: M4 = absolute-phase canonicalisation"
elif V["D2"]:
    V["reading"] = "D2: M4 = within-window self-calibration layer"
elif V["D3"]:
    V["reading"] = "D3: M4 = receiver non-linearity orbit"
else:
    V["reading"] = "D4: none of D1-D3; report only, the candidates go back to the user"
L.append("=== readings (registered): " + "; ".join(f"{k} {v}" for k, v in V.items() if k != "reading"))
L.append("   " + V["reading"])
print("\n".join(L))
json.dump(dict(O, v1=v1), open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
