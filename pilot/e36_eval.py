"""Experiment 36 analysis (pre-registered in 千问实验记录.md, 2026-11-26). Numpy only.
Per fold: training reference of every transmitter = training receivers, days 1-2 (scalars: median of cell medians;
profiles: mean of cell profiles). Test cells: each test receiver x tx 4 x days 3-4 (32 cells over 4 folds); control:
the same receivers x tx 4 x days 1-2. Accuracy per cell = the current full method (B +2t+3 with P-aug partner).
Confusion margin of a quantity = distance to the training tx-4 reference - distance to the nearest other transmitter's
reference (scalars |a - b|; magnitude profile RMS dB difference; relative-phase profile mean |p - q| over bins).
Criterion per quantity: Spearman(margin, accuracy) <= -0.5 on the test cells AND > -0.3 on the control cells.
Quality quantities (bad / misaligned / no-L-STF shares, power) are correlated with accuracy directly.
Reported: the same correlations on all CRD cells (every transmitter, 320 cells); receiver-normalised variants
(quantity minus the receiver-day mean over all transmitters); for wrong packets in the tx-4 test cells, the share
predicted as the nearest other transmitter of each quantity.
usage (in results/4090): python3 ../../e36_eval.py --phys e35/e36_phys.npz --out e35/exp36.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--phys", required=True)
ap.add_argument("--B", default="fsrB/fresh_B_r{r}.npz")
ap.add_argument("--Q", default="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU = 0.5, 10.0
z = np.load(a.phys, allow_pickle=True)
y, unit = z["y"].astype(int), z["unit"].astype(int)
rx_p, day_p = unit // 10, unit % 10
CK = z["cell_key"].astype(int)
CMAG, CREL, CN = z["cell_mag"].astype(np.float64), z["cell_rel"].astype(np.complex128), z["cell_n"].astype(float)
SC = {"improper": z["improper"], "tilt_db": z["tilt_db"], "ripple_db": z["ripple_db"], "cfo_khz": z["cfo_hz"] / 1e3}


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(v):
    v = v.astype(np.float64)
    v = v - v.max(1, keepdims=True)
    return v - np.log(np.exp(v).sum(1, keepdims=True))


def rank(v):
    o = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    for val in np.unique(v):   # average ranks of ties
        m = v == val
        if m.sum() > 1:
            r[m] = r[m].mean()
    return r


def spear(u, v):
    m = ~np.isnan(u) & ~np.isnan(v)
    return float(np.corrcoef(rank(u[m]), rank(v[m]))[0, 1]) if m.sum() > 3 else float("nan")


# ---------------------------------------------------------------- per-cell features (receiver, days group, tx)
def cell_feats(r, days, t, norm=False):
    m = (rx_p == r) & np.isin(day_p, days) & (y == t)
    if m.sum() < 10:
        return None
    out = {}
    for k, v in SC.items():
        val = float(np.median(v[m]))
        if norm:
            val -= float(np.median(v[(rx_p == r) & np.isin(day_p, days)]))
        out[k] = val
    idx = [i for i, (rr, dd, tt) in enumerate(CK) if rr == r and dd in days and tt == t]
    w = CN[idx]
    mag = (CMAG[idx] * w[:, None]).sum(0) / w.sum()
    rel = (CREL[idx] * w[:, None]).sum(0) / w.sum()
    if norm:
        ia = [i for i, (rr, dd, tt) in enumerate(CK) if rr == r and dd in days]
        wa = CN[ia]
        mag = mag - (CMAG[ia] * wa[:, None]).sum(0) / wa.sum()
        ra = (CREL[ia] * wa[:, None]).sum(0) / wa.sum()
        rel = rel * np.exp(-1j * np.angle(ra))
    out["mag"], out["rel"] = mag, rel
    return out


def dist(k, p, q):
    if k == "mag":
        return float(np.sqrt(((p - q) ** 2).mean()))
    if k == "rel":
        return float(np.abs(p - q).mean())
    return abs(p - q)


KEYS = ["improper", "tilt_db", "ripple_db", "cfo_khz", "mag", "rel"]


def ref_of(train, t, norm):
    fs = [cell_feats(r, [d], t, norm) for r in train for d in (1, 2)]
    fs = [f for f in fs if f is not None]
    return {k: (float(np.median([f[k] for f in fs])) if k not in ("mag", "rel") else np.mean([f[k] for f in fs], 0)) for k in KEYS}


# ---------------------------------------------------------------- full-method accuracy per (receiver, set, tx)
ACC, PRED = {}, {}
for r_ in range(4):
    B = np.load(a.B.format(r=r_))
    Q = np.load(a.Q.format(r=r_))
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(10)])
    for st in ("CR", "CRD"):
        yy = B[f"{st}_y"].astype(int)
        LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int); LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
        sh = np.zeros(len(LX), bool); sh[ri] = True
        skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
        fl = B[f"{st}_snr0"] < TAU
        pr = (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(Q[f"{st}_logits"]), 0)).argmax(1)
        rr = B[f"{st}_unit"].astype(int) // 10
        for r in np.unique(rr):
            for t in range(10):
                m = (rr == r) & (yy == t)
                if m.sum():
                    ACC[(r, st, t)] = float(100 * (pr[m] == t).mean())
                    PRED[(r, st, t)] = pr[m]

O = dict(args=vars(a), primary={}, normalised={}, all_crd={}, quality={}, nearest_share={})
for norm, label in ((False, "primary"), (True, "normalised")):
    rows = {"test": [], "ctrl": [], "all": []}
    for fold in range(4):
        test = list(range(8 * fold, 8 * fold + 8))
        train = [r for r in range(32) if r not in test]
        refs = {t: ref_of(train, t, norm) for t in range(10)}
        for r in test:
            for grp, days, st in (("test", [3, 4], "CRD"), ("ctrl", [1, 2], "CR")):
                for t in (range(10) if grp == "test" else [4]):
                    cf = cell_feats(r, days, t, norm)
                    if cf is None or (r, st, t) not in ACC:
                        continue
                    mg, near = {}, {}
                    for k in KEYS:
                        dd = {u: dist(k, cf[k], refs[u][k]) for u in range(10)}
                        oth = min((dd[u], u) for u in range(10) if u != t)
                        mg[k], near[k] = dd[t] - oth[0], oth[1]
                    row = dict(fold=fold, rx=r, tx=t, acc=ACC[(r, st, t)], margin=mg, nearest=near)
                    if grp == "test":
                        rows["all"].append(row)
                        if t == 4:
                            rows["test"].append(row)
                    else:
                        rows["ctrl"].append(row)
    res = {}
    for k in KEYS:
        sp = {g: spear(np.array([w["margin"][k] for w in rows[g]]), np.array([w["acc"] for w in rows[g]])) for g in ("test", "ctrl", "all")}
        res[k] = dict(spearman_test=sp["test"], spearman_ctrl=sp["ctrl"], spearman_all_crd=sp["all"],
                      holds=bool(sp["test"] <= -0.5 and sp["ctrl"] > -0.3))
    O[label] = res
    O[f"{label}_n"] = {g: len(v) for g, v in rows.items()}
    print(f"== {label} (test cells {len(rows['test'])}, control {len(rows['ctrl'])}, all CRD {len(rows['all'])})")
    for k in KEYS:
        v = res[k]
        print(f"   {k:10s} Spearman test {v['spearman_test']:+.2f}  control {v['spearman_ctrl']:+.2f}  all CRD {v['spearman_all_crd']:+.2f}  -> {'HOLDS' if v['holds'] else 'no'}")
    if not norm:
        share = {}
        for k in KEYS:
            hit = tot = 0
            for w in rows["test"]:
                p = PRED[(w["rx"], "CRD", 4)]
                wr = p[p != 4]
                hit += int((wr == w["nearest"][k]).sum()); tot += len(wr)
            share[k] = hit / max(tot, 1)
        O["nearest_share"] = share
        print("   wrong tx-4 packets predicted as the nearest other tx of each quantity: " + "  ".join(f"{k} {100 * v:.0f}%" for k, v in share.items()))
        accs = np.array([w["acc"] for w in rows["test"]])
        print("   tx-4 test cells: accuracy per cell (fold, rx): " + " ".join(f"{w['rx']}:{w['acc']:.0f}" for w in rows["test"]))
# quality (direct)
qrows = []
for fold in range(4):
    for r in range(8 * fold, 8 * fold + 8):
        for days, st, grp in (([3, 4], "CRD", "test"), ([1, 2], "CR", "ctrl")):
            m = (rx_p == r) & np.isin(day_p, days) & (y == 4)
            if m.sum() < 10 or (r, st, 4) not in ACC:
                continue
            qrows.append(dict(grp=grp, acc=ACC[(r, st, 4)], bad=float((z["snr0"][m] < 10).mean()), cls1=float((z["cls"][m] == 1).mean()),
                              cls2=float((z["cls"][m] == 2).mean()), power=float(np.median(z["power"][m]))))
print("== quality (tx 4 cells)")
for q in ("bad", "cls1", "cls2", "power"):
    sp = {g: spear(np.array([w[q] for w in qrows if w["grp"] == g]), np.array([w["acc"] for w in qrows if w["grp"] == g])) for g in ("test", "ctrl")}
    mean = {g: float(np.mean([w[q] for w in qrows if w["grp"] == g])) for g in ("test", "ctrl")}
    O["quality"][q] = dict(spearman=sp, mean=mean, holds=bool(sp["test"] <= -0.5 and sp["ctrl"] > -0.3))
    print(f"   {q:6s} mean test {mean['test']:.3f} control {mean['ctrl']:.3f};  Spearman test {sp['test']:+.2f} control {sp['ctrl']:+.2f} -> {'HOLDS' if O['quality'][q]['holds'] else 'no'}")
json.dump(O, open(a.out, "w"), indent=1, default=float)
print(f"-> {a.out}")
