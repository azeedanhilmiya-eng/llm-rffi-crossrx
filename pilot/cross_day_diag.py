"""Where does plain FAN lose accuracy across days on the authors' ManyRx protocol? (2026-11-11; Mac, numpy only)
Inputs (all already computed): diag_fan_errors.py per-packet output of the 12 NE_none models (probs_r*_s*.npz:
conditions seen_same = the authors' 30 % validation split of days 1-2 on training receivers, seen_d34 = training
receivers on days 3-4, CR = test receivers days 1-2, CRD = test receivers days 3-4), units.json (per-unit median CFO
per tx), chan_units.npz (L-STF magnitude shape per receiver x day x tx), bad_pkts.npz (snr0 per packet).
Prints and writes OUT.json:
  A accuracy per condition and day;  B per-tx accuracy and share of the extra cross-day errors (CR -> CRD and
  seen_same -> seen_d34);  C confusion pairs that grow most from CR to CRD;  D per receiver model;  E good vs bad
  packets;  F transmitter-specific drift per day: CFO and L-STF shape relative to days 1-2, after removing what all
  transmitters on the same (receiver, day) share (receiver LO / response drift).
usage: python3 cross_day_diag.py DIAG_DIR BAD_PKTS.npz CHAN_UNITS.npz OUT.json
"""
import glob
import json
import os
import re
import sys

import numpy as np

diag_dir, bad_path, chan_path, out_path = sys.argv[1:5]
D = json.load(open(os.path.join(diag_dir, "diag_fan_errors.json")))
names, rmodel = D["rx_names"], D["rx_model"]
B = np.load(bad_path)
TX = 10
P = {"pred": [], "y": [], "rx": [], "day": [], "cond": [], "model": [], "bad": []}
for f in sorted(glob.glob(os.path.join(diag_dir, "probs_r*_s*.npz"))):
    r, s = map(int, re.findall(r"probs_r(\d)_s(\d+)", f)[0])
    z = np.load(f)
    cn = list(z["cond_names"])
    unit, y = z["unit"].astype(int), z["label"].astype(int)
    bad = np.zeros(len(y), bool)
    for c in ("CR", "CRD", "seen_d34"):   # seen_same rows are a shuffled 30 % split: no per-row match with bad_pkts
        m = z["cond"] == cn.index(c)
        for u in np.unique(unit[m]):
            k = m & (unit == u)
            arr = B[f"{names[u // 10]}|{u % 10}"]
            assert arr.shape[1] == k.sum() and np.array_equal(arr[6].astype(int), y[k]), (f, c, u)
            bad[k] = arr[0] < 10
    P["pred"].append(z["probs"].astype(np.float32).argmax(1)); P["y"].append(y)
    P["rx"].append(unit // 10); P["day"].append(unit % 10)
    P["cond"].append(np.array([cn[i] for i in z["cond"]])); P["model"].append(np.full(len(y), r * 10000 + s))
    P["bad"].append(bad)
P = {k: np.concatenate(v) for k, v in P.items()}
ok = P["pred"] == P["y"]
OUT = {}


def acc(m):
    return float(100 * ok[m].mean()) if m.any() else None


# A
A = {}
for c in ("seen_same", "seen_d34", "CR", "CRD"):
    m = P["cond"] == c
    A[c] = dict(all=acc(m), **{f"day{d}": acc(m & (P["day"] == d)) for d in (1, 2, 3, 4) if (m & (P["day"] == d)).any()})
OUT["A"] = A
print("A accuracy by condition / day:", json.dumps(A))

# B per tx
Bt = {}
for pair in (("CR", "CRD"), ("seen_same", "seen_d34")):
    a0, a1 = P["cond"] == pair[0], P["cond"] == pair[1]
    e0 = np.array([100 - acc(a0 & (P["y"] == t)) for t in range(TX)])
    e1 = np.array([100 - acc(a1 & (P["y"] == t)) for t in range(TX)])
    extra = e1 - e0
    Bt["->".join(pair)] = dict(acc0=(100 - e0).round(2).tolist(), acc1=(100 - e1).round(2).tolist(),
                              drop=(-extra).round(2).tolist(),
                              share_of_extra_errors=(100 * np.clip(extra, 0, None) / np.clip(extra, 0, None).sum()).round(1).tolist())
    print(f"B {pair[0]} -> {pair[1]} per tx: acc0 {np.round(100 - e0, 1).tolist()}\n   acc1 {np.round(100 - e1, 1).tolist()}\n"
          f"   share of the extra errors (%) {Bt['->'.join(pair)]['share_of_extra_errors']}")
OUT["B"] = Bt

# C confusions growing from CR to CRD (rate = share of true-tx packets)
cm = {}
for c in ("CR", "CRD"):
    m = P["cond"] == c
    M = np.zeros((TX, TX))
    np.add.at(M, (P["y"][m], P["pred"][m]), 1)
    cm[c] = M / M.sum(1, keepdims=True) * 100
dif = cm["CRD"] - cm["CR"]
np.fill_diagonal(dif, 0)
top = sorted(((dif[i, j], i, j) for i in range(TX) for j in range(TX) if i != j), reverse=True)[:8]
OUT["C"] = [dict(true=i, pred=j, CR=round(cm["CR"][i, j], 2), CRD=round(cm["CRD"][i, j], 2)) for _, i, j in top]
print("C confusions that grow most CR -> CRD (true->pred, % of true):",
      ", ".join(f"{i}->{j} {cm['CR'][i, j]:.1f}->{cm['CRD'][i, j]:.1f}" for _, i, j in top))

# D per receiver model
Dm = {}
for mt in ("N210", "B210", "X310"):
    mm = np.isin(P["rx"], [i for i in range(32) if rmodel[i] == mt])
    Dm[mt] = {c: acc(mm & (P["cond"] == c)) for c in ("seen_same", "seen_d34", "CR", "CRD")}
OUT["D"] = Dm
print("D by receiver model:", json.dumps(Dm))

# E good vs bad packets
E = {}
for c in ("CR", "CRD", "seen_d34"):
    m = P["cond"] == c
    E[c] = dict(bad_share=float(100 * P["bad"][m].mean()), good=acc(m & ~P["bad"]), bad=acc(m & P["bad"]))
OUT["E"] = E
print("E good / bad packets:", json.dumps(E))
good_drop = E["CR"]["good"] - E["CRD"]["good"]
print(f"   CR -> CRD drop on good packets {good_drop:.2f}, total drop {A['CR']['all'] - A['CRD']['all']:.2f}")

# F transmitter-specific drift
U = json.load(open(os.path.join(diag_dir, "units.json")))
cfo = np.full((32, 4, TX), np.nan)
for v in U.values():
    cfo[v["rx"], v["day"] - 1] = [np.nan if c is None else c for c in v["cfo_median_per_tx"]]
C = np.load(chan_path, allow_pickle=True)
chan_rx = [str(x) for x in C["rx_list"]]
perm = [chan_rx.index(n) for n in names]                     # chan_units order -> authors' order
shape = C["shape"][perm]                                     # (32, 4, 10, 12) dB
ref_cfo = np.nanmean(cfo[:, :2], 1, keepdims=True)           # per (rx, tx), days 1-2
dc = cfo - ref_cfo                                           # (32, 4, 10) kHz
dc_tx = dc - np.nanmedian(dc, 2, keepdims=True)              # remove the part shared by all tx on (rx, day)
ref_sh = np.nanmean(shape[:, :2], 1, keepdims=True)
ds_ = shape - ref_sh                                         # (32, 4, 10, 12)
ds_tx = ds_ - np.nanmedian(ds_, 2, keepdims=True)
sh_rms = np.sqrt(np.nanmean(ds_tx ** 2, 3))                  # (32, 4, 10) dB RMS
F = dict(cfo_drift_khz={}, shape_drift_db={})
for d in (3, 4):
    F["cfo_drift_khz"][f"day{d}"] = np.round(np.nanmedian(dc_tx[:, d - 1], 0), 3).tolist()
    F["shape_drift_db"][f"day{d}"] = np.round(np.nanmedian(sh_rms[:, d - 1], 0), 2).tolist()
F["shape_day2_vs_day1_db"] = np.round(np.nanmedian(np.sqrt(np.nanmean(((shape[:, 1] - shape[:, 0]) - np.nanmedian(shape[:, 1] - shape[:, 0], 1, keepdims=True)) ** 2, 2)), 0), 2).tolist()
OUT["F"] = F
print("F transmitter-specific CFO drift vs days 1-2 (kHz, median over receivers):", json.dumps(F["cfo_drift_khz"]))
print("  L-STF shape drift (dB RMS):", json.dumps(F["shape_drift_db"]), " day2 vs day1:", F["shape_day2_vs_day1_db"])
drop = np.array(Bt["CR->CRD"]["drop"])
for key in ("cfo_drift_khz", "shape_drift_db"):
    v = np.abs(np.mean([F[key]["day3"], F[key]["day4"]], 0))
    rk = lambda a: np.argsort(np.argsort(a))
    rho = np.corrcoef(rk(v), rk(drop))[0, 1]
    print(f"  Spearman(per-tx |{key}|, per-tx CR->CRD drop) = {rho:.2f}  (10 transmitters)")
    OUT["F"][f"spearman_{key}_vs_drop"] = float(rho)
json.dump(OUT, open(out_path, "w"), indent=1)
