"""Diagnosis M2 (questions written before running, 千问实验记录.md 2026-11-24): is the LATE transmitter (ManyRx tx 9,
ManySig 8-20) a hardware trait or a capture artefact? Local, WiSig's own non-equalized pickles, first 200 packets of
every (tx, rx, day) cell. Detection = resync_eval.estimate (lag-20 L-STF coherence, the rule of the method).
Per packet: cls, D, STF run start / length, CFO (lag-20 phase over the STF run, fs 25 MHz), L-STF periodicity SNR;
for late packets (cls 1, D >= 8): power of the samples before the STF start relative to the STF power and to the
noise floor (lag-20 residual over the STF run), the lag-20 coherence inside the pre-STF part, and the mean power
profile around the STF start. Output: <out>.npz (per-packet table + profiles) and <out>.json (summaries).
usage: python3 m2_late_tx.py --pkl ManyRx.pkl.zip --name ManyRx.pkl --out m2_manyrx
"""
import argparse
import json
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resync_eval as rse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pkl", required=True)
ap.add_argument("--name", default="", help="member name inside a zip")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()
t0 = time.time()
if a.pkl.endswith(".zip"):
    ds = pickle.load(zipfile.ZipFile(a.pkl).open(a.name))
else:
    ds = pickle.load(open(a.pkl, "rb"))
rx_list, tx_list = [str(r) for r in ds["rx_list"]], [str(t) for t in ds["tx_list"]]
days = list(ds["capture_date_list"])
ei = list(ds["equalized_list"]).index(0)
print(f"loaded {a.pkl}: {len(tx_list)} tx, {len(rx_list)} rx, {len(days)} days, non-equalized index {ei} "
      f"({time.time() - t0:.0f}s)", flush=True)
MODEL = dict(zip(rse.RX_NAMES, rse.RX_MODEL))
K0, K1 = -20, 40   # profile around the STF start
rows, prof_late, prof_n = [], {}, {}
for ti, tn in enumerate(tx_list):
    for ri, rn in enumerate(rx_list):
        for di in range(len(days)):
            arr = np.asarray(ds["data"][ti][ri][di][ei])[:a.n]
            if arr.size == 0:
                continue
            z = rse.to_complex(np.transpose(arr, (0, 2, 1)) if arr.shape[-1] == 2 else arr).astype(np.complex128)
            est = rse.estimate(z)
            s, ln = est["run_start"].astype(int), est["run_len"].astype(int)
            snr0 = rse.lag20_snr(z, same_pairs=True)
            cfo = est["phi"] * rse.FS / (2 * np.pi * 20)
            for i in range(len(z)):
                late = est["cls"][i] == 1 and est["D"][i] > 0
                pre_db = pre_rel = pre_coh = np.nan
                if est["cls"][i] != 2:
                    a0, a1 = s[i], s[i] + ln[i] + 20          # lag-20 pairs (m, m+20) inside the STF run
                    r = z[i, a0 + 20:a1 + 20] - np.exp(1j * est["phi"][i]) * z[i, a0:a1] if a1 + 20 <= z.shape[1] else None
                    p_stf = np.mean(np.abs(z[i, s[i]:min(s[i] + ln[i] + 40, z.shape[1])]) ** 2)
                    if late and est["D"][i] >= 8 and r is not None and len(r):
                        noise = np.mean(np.abs(r) ** 2) / 2
                        d = int(est["D"][i])
                        pre = z[i, :d]
                        p_pre = np.mean(np.abs(pre) ** 2)
                        pre_db = 10 * np.log10(max(p_pre, 1e-30) / max(noise, 1e-30))
                        pre_rel = 10 * np.log10(max(p_pre, 1e-30) / max(p_stf, 1e-30))
                        if d > 20:
                            u, v = z[i, :d - 20], z[i, 20:d]
                            pre_coh = np.abs(np.sum(v * np.conj(u))) / np.sqrt(np.sum(np.abs(u) ** 2) * np.sum(np.abs(v) ** 2))
                        key = (ti, MODEL.get(rn, "?"))
                        pr = np.full(K1 - K0, np.nan)
                        for k in range(K0, K1):
                            j = d + k
                            if 0 <= j < z.shape[1]:
                                pr[k - K0] = np.abs(z[i, j]) ** 2 / p_stf
                        prof_late[key] = np.nansum([prof_late.get(key, np.zeros(K1 - K0)), np.nan_to_num(pr)], 0)
                        prof_n[key] = prof_n.get(key, np.zeros(K1 - K0)) + ~np.isnan(pr)
                rows.append((ti, ri, di, int(est["cls"][i]), int(est["D"][i]), int(s[i]), int(ln[i]), float(cfo[i]),
                             float(snr0[i]), float(pre_db), float(pre_rel), float(pre_coh)))
    print(f"tx {tn} done ({time.time() - t0:.0f}s)", flush=True)
R = np.array(rows, dtype=[("tx", "i1"), ("rx", "i1"), ("day", "i1"), ("cls", "i1"), ("D", "i2"), ("run_start", "i2"),
                          ("run_len", "i2"), ("cfo", "f4"), ("snr0", "f4"), ("pre_db", "f4"), ("pre_rel", "f4"),
                          ("pre_coh", "f4")])
P = {f"{tx_list[k[0]]}|{k[1]}": (prof_late[k] / np.maximum(prof_n[k], 1)).tolist() for k in prof_late}
np.savez_compressed(a.out + ".npz", rows=R, rx_list=np.array(rx_list), tx_list=np.array(tx_list),
                    rx_model=np.array([MODEL.get(r, "?") for r in rx_list]))

# ---------------------------------------------------------------- summaries
S = {"pkl": a.pkl, "n_per_cell": a.n, "tx_list": tx_list, "rx_list": rx_list, "per_tx": {}, "late_tx": {}, "profiles": P,
     "profile_k": [K0, K1]}
late = (R["cls"] == 1) & (R["D"] > 0)
for ti, tn in enumerate(tx_list):
    m = R["tx"] == ti
    ok = m & (R["cls"] != 2)
    S["per_tx"][tn] = dict(n=int(m.sum()), late=float(late[m].mean()), trunc=float(((R["cls"] == 1) & (R["D"] < 0))[m].mean()),
                           none=float((R["cls"] == 2)[m].mean()), D_late_median=float(np.median(R["D"][m & late])) if (m & late).any() else None,
                           cfo_khz_median=float(np.median(R["cfo"][ok]) / 1e3), cfo_khz_iqr=[float(np.percentile(R["cfo"][ok], q) / 1e3) for q in (25, 75)],
                           snr0_median=float(np.median(R["snr0"][ok])))
lt = max(S["per_tx"], key=lambda t: S["per_tx"][t]["late"])
ti = tx_list.index(lt)
m = (R["tx"] == ti) & late
gmed = float(np.median(R["D"][m]))
cells = []
for ri, rn in enumerate(rx_list):
    for di in range(len(days)):
        c = (R["tx"] == ti) & (R["rx"] == ri) & (R["day"] == di)
        cl = c & late
        cells.append(dict(rx=rn, model=MODEL.get(rn, "?"), day=di + 1, n=int(c.sum()), late=float(late[c].mean()) if c.any() else None,
                          D_med=float(np.median(R["D"][cl])) if cl.any() else None))
within = [abs(c["D_med"] - gmed) <= 2 for c in cells if c["D_med"] is not None]
by = lambda key: {v: dict(late=float(np.mean([c["late"] for c in cells if c[key] == v and c["late"] is not None])),
                          within=float(np.mean([abs(c["D_med"] - gmed) <= 2 for c in cells if c[key] == v and c["D_med"] is not None])))
                  for v in sorted({c[key] for c in cells})}
pre_ok = m & ~np.isnan(R["pre_db"])
S["late_tx"] = dict(tx=lt, D_median=gmed, cells_with_late=len(within), cells_total=len(cells),
                    share_cells_within_2=float(np.mean(within)), by_model=by("model"), by_day=by("day"),
                    pre_db_median=float(np.median(R["pre_db"][pre_ok])), pre_db_iqr=[float(np.percentile(R["pre_db"][pre_ok], q)) for q in (25, 75)],
                    pre_rel_median=float(np.median(R["pre_rel"][pre_ok])),
                    share_pre_above_noise_5db=float(np.mean(R["pre_db"][pre_ok] > 5)),
                    pre_coh_median=float(np.nanmedian(R["pre_coh"][m])) if np.isfinite(R["pre_coh"][m]).any() else None,
                    n_pre=int(pre_ok.sum()), cells=cells)
json.dump(S, open(a.out + ".json", "w"), indent=1)
print(json.dumps({k: v for k, v in S["late_tx"].items() if k != "cells"}, indent=1))
for tn, d in S["per_tx"].items():
    print(f"  tx {tn:6s} late {100 * d['late']:5.1f} %  trunc {100 * d['trunc']:5.1f} %  none {100 * d['none']:4.1f} %  "
          f"D_late {d['D_late_median']}  CFO {d['cfo_khz_median']:+7.2f} kHz  snr0 {d['snr0_median']:5.1f} dB")
print(f"done ({time.time() - t0:.0f}s)")
