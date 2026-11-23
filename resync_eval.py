"""Test-time L-STF re-synchronisation for plain FAN (IB-RFF stage 1, alpha 0), authors' ManyRx non-equalized
protocol (2026-11-10). Evaluation only: no training, no change to the authors' code or checkpoints.

Input of resync(): the array the model receives, i.e. load_single_dataset's output (first 100 signals per tx per
(receiver, day) unit, transposed to (N, 2, 256), authors' per-sample power normalisation); (N, 256, 2) also accepted.
WiSig is sampled at 25 Msps: the L-STF repeats every 20 samples for 200 samples, then the L-LTF (GI2 40 samples).

Detection (per packet z = I + jQ):
  c(n) = |sum_{m=n}^{n+19} z[m+20] z*[m]| / sqrt(sum |z[m]|^2 * sum |z[m+20]|^2),  n = 0..216
  run  = longest run of consecutive n with c(n) > 0.9 (start s, last n e, length e - s + 1)
  length < 60                         -> class "none" (no usable periodic preamble), unchanged
  t_end = e + 40 (estimated STF end); T = median t_end of the good packets (lag-20 SNR >= 25 dB), measured = 203,
  one global value (per-model and per-tx medians 202-204, 125 of 128 unit medians 202-204).
  Shift D (samples the packet start lies after the window start):
    D_end = t_end - T, D_start = s (95 % of good packets have s = 0)
    s == 0                                     -> D = min(D_end, 0)   the start edge is not visible, so only a
                                                  truncated STF (D < 0) can be read from the end; a late end with
                                                  s = 0 is blur of the STF->LTF edge, not a late packet
    s > 0 and (run reaches n = 216 or |D_end - D_start| <= 6)
                                               -> D = D_start          the noise->STF edge is the sharper one; the
                                                  STF end may also be cut off by the window
    s > 0 and the two edges disagree by > 6    -> D = D_end            partial run (the start of the STF is broken)
    (Changed from the plain rule D = D_end after local validation: with it 3474 of 65215 good packets got D = 3..9
     and their lag-20 SNR fell in 81 % of them; see the report of 2026-11-10.)
  |D| <= 2 -> class "aligned", unchanged (bit-identical)
  D  >  2  -> z' = z[D:] followed by D zeros
  D  < -2  -> prepend |D| samples by periodic extension of the run: position -j takes z[-j + 20k] exp(-1j phi k),
              k = smallest integer with -j + 20k >= s (= ceil(j/20) when s = 0), phi = angle of
              sum_{m=s}^{e+19} z[m+20] z*[m] (CFO phase per period); then cut to 256
  changed packets get the authors' per-sample power normalisation again.

usage:
  python3 resync_eval.py local ManyRx.pkl.zip OUT_INFO.npz OUT_VALID.json [BAD_PKTS.npz]   (Mac, numpy only)
      OUT_INFO.npz: one structured array per unit key '<rx name>|<day>' (as bad_pkts.npz), rows in the authors'
      order (tx-major, first 100 per tx); fields cls (0 aligned, 1 shifted, 2 none), D (estimated shift, applied only
      when cls == 1), D_end, D_start, t_end, run_start, run_len, phi, snr_before / snr_after (pkt_quality.py's lag-20
      SNR on samples 20..199), tx
  python resync_eval.py eval WEIGHTS_DIR DIAG_JSON OUT_JSON [--seeds ...] [--rounds ...]
      run from the IB-RFF code directory (utils/, backbones/ importable, as diag_fan_errors.py), PYTHONPATH = shims.
      Evaluates every checkpoint on CR / CRD, unchanged and re-synchronised; the unchanged accuracies must equal
      DIAG_JSON (diag_fan_errors.json) exactly per fold / seed / condition / unit, otherwise it stops.
"""
import json
import os
import sys
import time

import numpy as np

T_REF = 203            # measured on the Mac (local mode) over all 128 units; eval mode re-measures and must agree
THR, MIN_RUN, TOL, AGREE = 0.9, 60, 2, 6
NLAG = 217             # n = 0..216
CLS = ("aligned", "shifted", "none")
TX, RX, NROUND, DAYS = 10, 32, 4, (1, 2, 3, 4)
RX_NAMES = ["1-1", "1-19", "1-20", "2-1", "2-19", "3-19", "7-7", "7-14", "8-7", "8-8", "8-14", "13-7", "13-14", "14-7",
            "18-2", "18-19", "19-1", "19-2", "19-19", "19-20", "20-1", "20-19", "20-20", "23-1", "23-3", "23-5",
            "23-6", "23-7", "24-5", "24-6", "24-13", "24-16"]          # authors' receiver index order (load_data.py)
RX_MODEL = ["N210", "N210", "N210", "N210", "N210", "B210", "N210", "N210", "B210", "N210", "B210", "B210", "B210",
            "N210", "B210", "B210", "N210", "N210", "N210", "N210", "N210", "N210", "N210", "X310", "X310", "X310",
            "X310", "X310", "X310", "X310", "X310", "X310"]
INFO_DTYPE = [("cls", "i1"), ("D", "i2"), ("D_end", "i2"), ("D_start", "i2"), ("t_end", "i2"), ("run_start", "i2"),
              ("run_len", "i2"), ("phi", "f4"), ("snr_before", "f4"), ("snr_after", "f4"), ("tx", "i1"),
              ("mf_lag", "i2"), ("mf_peak", "f4")]
D_BUCKETS = (("D<=-11", -10 ** 6, -11), ("D-10..-4", -10, -4), ("D=-3", -3, -3), ("D3..10", 3, 10), ("D11..30", 11, 30),
             ("D>30", 31, 10 ** 6))
FS, DF = 25e6, 312.5e3


def preprocessing(x):   # verbatim copy of the authors' utils/load_data.preprocessing (local mode only)
    for i in range(x.shape[0]):
        power = np.sum(x[i, 0, :]**2 + x[i, 1, :]**2) / x.shape[2]
        x[i] = x[i] / np.sqrt(power)
    return x


def _channels_last(x):
    if x.ndim == 3 and x.shape[1] == 2:
        return False
    if x.ndim == 3 and x.shape[2] == 2:
        return True
    raise ValueError(f"expected (N, 2, L) or (N, L, 2), got {x.shape}")


def to_complex(x):
    last = _channels_last(x)
    return (x[..., 0] + 1j * x[..., 1]) if last else (x[:, 0, :] + 1j * x[:, 1, :])


def lag20_coherence(z):
    """c (N, 217) and the cumulative lag-20 product P (N, 237) with P[:, i] = sum_{m<i} z[m+20] z*[m]"""
    z = z.astype(np.complex128)
    N = len(z)
    P = np.concatenate([np.zeros((N, 1), complex), np.cumsum(z[:, 20:] * np.conj(z[:, :-20]), 1)], 1)
    E = np.concatenate([np.zeros((N, 1)), np.cumsum(np.abs(z) ** 2, 1)], 1)
    n = np.arange(NLAG)
    num = P[:, n + 20] - P[:, n]
    den = np.sqrt((E[:, n + 20] - E[:, n]) * (E[:, n + 40] - E[:, n + 20]))
    return np.abs(num) / np.maximum(den, 1e-300), P


def longest_run(b):
    """first longest run of True per row: start, last index, length (length 0 -> start = end = 0)"""
    N, L = b.shape
    cur, r = np.zeros(N, np.int64), np.zeros((N, L), np.int64)
    for i in range(L):
        cur = np.where(b[:, i], cur + 1, 0)
        r[:, i] = cur
    end = r.argmax(1)
    ln = r[np.arange(N), end]
    return np.where(ln > 0, end - ln + 1, 0), np.where(ln > 0, end, 0), ln


def lag20_snr(z, m0=20, m1=180, same_pairs=False):
    """lag-20 periodicity SNR (dB) from the residual of pairs (m, m+20), m = m0..m1-1 (default: samples 20..199).
    same_pairs=False: CFO phase from pairs m-20 (pkt_quality.py's "snr"); True: from the same pairs (bad_pkts.py's
    "snr0", which defines the good packets)"""
    a, b = z[:, m0:m1], z[:, m0 + 20:m1 + 20]
    ph = np.angle((b * np.conj(a)).sum(1)) if same_pairs else np.angle((a * np.conj(z[:, m0 - 20:m1 - 20])).sum(1))
    r = b - np.exp(1j * ph)[:, None] * a
    noise = (np.abs(r) ** 2).mean(1) / 2
    pw = (np.abs(z[:, m0:m1 + 20]) ** 2).mean(1)
    return 10 * np.log10(np.maximum(pw - noise, 1e-12) / np.maximum(noise, 1e-12))


def estimate(z, T=T_REF):
    """per-packet detection; returns a dict of arrays"""
    c, P = lag20_coherence(z)
    s, e, ln = longest_run(c > THR)
    t_end = e + 40
    d_end, d_start = t_end - T, s
    D = np.where(s == 0, np.minimum(d_end, 0),
                 np.where((e >= NLAG - 1) | (np.abs(d_end - d_start) <= AGREE), d_start, d_end))
    cls = np.where(ln < MIN_RUN, 2, np.where(np.abs(D) <= TOL, 0, 1))
    idx = np.arange(len(z))
    phi = np.angle(P[idx, e + 20] - P[idx, s])
    return dict(cls=cls, D=np.where(cls == 1, D, 0), D_est=D, D_end=d_end, D_start=d_start, t_end=t_end, run_start=s,
                run_len=ln, phi=phi)


def resync(x, T=T_REF, preprocess=preprocessing):
    """re-synchronised copy of x (same shape and dtype; unchanged packets bit-identical) and per-packet info"""
    z = to_complex(x).astype(np.complex128)
    info = estimate(z, T)
    out = x.copy()
    ch = np.nonzero(info["cls"] == 1)[0]
    if len(ch):
        zn = np.empty((len(ch), z.shape[1]), complex)
        for a, i in enumerate(ch):
            d, zi = int(info["D"][i]), z[i]
            if d > 0:
                zn[a] = np.concatenate([zi[d:], np.zeros(d, complex)])
            else:
                s, j = int(info["run_start"][i]), np.arange(-d, 0, -1)          # positions -j, j = |d| .. 1
                k = np.ceil((s + j) / 20).astype(int)
                pre = zi[20 * k - j] * np.exp(-1j * info["phi"][i] * k)
                zn[a] = np.concatenate([pre, zi])[:z.shape[1]]
        xn = np.stack([zn.real, zn.imag], 1).astype(x.dtype)                   # (n, 2, L) as the authors' loader
        xn = preprocess(xn)
        out[ch] = np.transpose(xn, (0, 2, 1)) if _channels_last(x) else xn
    return out, info


def estimate_T(zs):
    """median STF end over the good packets (lag-20 SNR >= 25 dB, bad_pkts.py's snr0) of all units"""
    te = []
    for z in zs:
        c, _ = lag20_coherence(z)
        s, e, ln = longest_run(c > THR)
        te.append((e + 40)[(lag20_snr(z, same_pairs=True) >= 25) & (ln >= MIN_RUN)])
    te = np.concatenate(te)
    return float(np.median(te)), te


def preamble_template():
    """ideal 802.11a L-STF (200 samples) + L-LTF (GI2 40 + 2 x 80) at 25 Msps, unit mean power (validation only)"""
    S = np.zeros(53, complex)
    for k, v in zip((-24, -20, -16, -12, -8, -4, 4, 8, 12, 16, 20, 24), (1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1)):
        S[k + 26] = v * (1 + 1j)
    L = np.array([1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0,
                  1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1], complex)
    k, n = np.arange(-26, 27), np.arange(400)
    p = np.concatenate([(S[None] * np.exp(2j * np.pi * k[None] * DF * (n[:200, None] / FS))).sum(1),
                        (L[None] * np.exp(2j * np.pi * k[None] * DF * ((n[200:, None] - 240) / FS))).sum(1)])
    return p / np.sqrt((np.abs(p) ** 2).mean())


def mf_lag(z, phi, lags=np.arange(-150, 121)):
    """independent timing check: lag L (packet start relative to window start) maximising the normalised correlation
    of the CFO-corrected packet with the ideal preamble; returns L and the peak value"""
    p = preamble_template()
    zc = z * np.exp(-1j * phi[:, None] * np.arange(z.shape[1])[None] / 20)
    best = np.zeros((len(z), len(lags)))
    for i, L in enumerate(lags):
        a, b = max(0, L), min(z.shape[1], 400 + L)
        zz, pp = zc[:, a:b], p[a - L:b - L]
        best[:, i] = np.abs(zz @ np.conj(pp)) / np.sqrt((np.abs(zz) ** 2).sum(1) * (np.abs(pp) ** 2).sum() + 1e-300)
    return lags[best.argmax(1)], best.max(1)


def bucket_masks(D, cls):
    return {nm: (cls == 1) & (D >= lo) & (D <= hi) for nm, lo, hi in D_BUCKETS}


# ---------------------------------------------------------------- local validation (Mac, numpy only)
def local(zip_path, out_npz, out_json, bad_npz=None):
    import pickle
    import zipfile
    t0 = time.time()
    ds = pickle.load(zipfile.ZipFile(zip_path).open("ManyRx.pkl"))
    rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
    units = {}
    for ri, rx in enumerate(rx_list):
        for d in range(len(ds["capture_date_list"])):
            xs, ys = [], []
            for t in range(len(ds["tx_list"])):
                a = np.transpose(ds["data"][t][ri][d][ei], (0, 2, 1))[:100]   # as load_single_dataset
                xs.append(a)
                ys.append(np.full(len(a), t))
            units[f"{rx}|{d + 1}"] = (preprocessing(np.concatenate(xs, 0)), np.concatenate(ys))
    keys = list(units)
    print(f"loaded {len(keys)} units, {sum(len(v[1]) for v in units.values())} signals, {time.time() - t0:.0f}s")
    Z = {k: to_complex(units[k][0]).astype(np.complex128) for k in keys}
    T, te_good = estimate_T([Z[k] for k in keys])
    print(f"T (median t_end of good packets) = {T}  (T_REF {T_REF}); good packets with a run: {len(te_good)}")
    assert T == T_REF, (T, T_REF)
    rec, V = {}, {"T": T, "n_good_for_T": int(len(te_good)),
                  "t_end_good_hist": {int(v): int(c) for v, c in zip(*np.unique(te_good, return_counts=True))}}
    allinfo, ident, ok_snr0, max_snr0_diff = [], True, True, 0.0
    for k in keys:
        x, y = units[k]
        xr, info = resync(x)
        z = Z[k]
        keep = info["cls"] != 1
        ident &= bool(np.array_equal(xr[keep], x[keep]))
        zr = to_complex(xr)
        snr_b, snr_a, snr0 = lag20_snr(z), lag20_snr(zr), lag20_snr(z, same_pairs=True)
        if bad_npz:     # same good set as bad_pkts.npz (computed there on the raw, unnormalised arrays)
            ref0 = np.load(bad_npz)[k][0]
            ok_snr0 &= bool(np.array_equal(snr0 >= 25, ref0 >= 25))
            m = ref0 > 0
            max_snr0_diff = max(max_snr0_diff, float(np.abs(snr0[m] - ref0[m]).max()) if m.any() else 0.0)
        # for D < -2 also an SNR that uses only real (not extended) samples: pairs m >= max(20, |D|)
        snr_real = np.full(len(z), np.nan)
        for i in np.nonzero((info["cls"] == 1) & (info["D"] < -2))[0]:
            m0 = max(20, -int(info["D"][i]))
            if m0 <= 160:
                snr_real[i] = lag20_snr(zr[i:i + 1], m0, 180, same_pairs=True)[0]
        r = np.zeros(len(z), INFO_DTYPE)
        for f in ("cls", "D_end", "D_start", "t_end", "run_start", "run_len", "phi"):
            r[f] = info[f]
        r["D"] = info["D_est"]            # estimated shift; applied only when cls == 1 (shifted)
        L, pk = mf_lag(z, info["phi"])
        r["snr_before"], r["snr_after"], r["tx"], r["mf_lag"], r["mf_peak"] = snr_b, snr_a, y, L, pk
        rec[k] = r
        allinfo.append(dict(info, snr_b=snr_b, snr_a=snr_a, snr_real=snr_real, tx=y, good=snr0 >= 25, mf=L, mfpk=pk,
                            model=np.full(len(z), RX_MODEL[RX_NAMES.index(k.split("|")[0])]),
                            day=np.full(len(z), int(k.split("|")[1]))))
    np.savez_compressed(out_npz, **rec)
    A = {f: np.concatenate([a[f] for a in allinfo]) for f in allinfo[0]}
    cls, D, Dest, good = A["cls"], A["D"], A["D_est"], A["good"]
    has = cls != 2
    V["n"], V["n_good"], V["bit_identical_unchanged"] = int(len(cls)), int(good.sum()), ident
    V["good_set_matches_bad_pkts_npz"] = ok_snr0 if bad_npz else None
    V["max_abs_snr0_diff_vs_bad_pkts_npz_where_positive"] = max_snr0_diff if bad_npz else None
    edges = [-257, -101, -51, -21, -11, -3, 2, 10, 20, 30, 50, 100, 256]
    lab = ["<=-101", "-100..-51", "-50..-21", "-20..-11", "-10..-3", "-2..2", "3..10", "11..20", "21..30", "31..50",
           "51..100", ">100"]

    def hist(v):
        h = np.histogram(v, bins=np.array(edges) + 0.5)[0]
        return dict(zip(lab, h.tolist()))
    V["D_hist_all_with_run"] = hist(Dest[has])
    V["D_hist_good_with_run"] = hist(Dest[has & good])
    V["D_exact_all_-6..6"] = {int(v): int((Dest[has] == v).sum()) for v in range(-6, 7)}
    V["D_exact_good_-6..6"] = {int(v): int((Dest[has & good] == v).sum()) for v in range(-6, 7)}
    # the plain rule D = t_end - T (before the change), for comparison
    V["plain_rule_D_hist_good"] = hist(A["D_end"][has & good])
    V["plain_rule_good_shifted"] = int((has & good & (np.abs(A["D_end"]) > TOL)).sum())

    def shares(m):
        return {c: float(np.mean(cls[m] == i)) for i, c in enumerate(CLS)} | {"n": int(m.sum())}
    V["class_share"] = {"all": shares(np.ones(len(cls), bool)), "good": shares(good), "not_good": shares(~good)}
    V["class_share_by_model"] = {m: shares(A["model"] == m) for m in ("N210", "B210", "X310")}
    V["class_share_by_tx"] = {int(t): shares(A["tx"] == t) for t in range(TX)}
    V["class_share_by_day"] = {int(d): shares(A["day"] == d) for d in DAYS}
    bm = bucket_masks(D, cls)
    V["shifted_buckets"] = {}
    for nm, m in list(bm.items()) + [("all_shifted", cls == 1), ("good_and_shifted", (cls == 1) & good)]:
        if m.any():
            dd = A["snr_a"][m] - A["snr_b"][m]
            V["shifted_buckets"][nm] = dict(n=int(m.sum()), snr_before_median=float(np.median(A["snr_b"][m])),
                                            snr_after_median=float(np.median(A["snr_a"][m])),
                                            diff_mean=float(dd.mean()), improved_share=float(np.mean(dd > 0)))
    for nm in ("D<=-11", "D-10..-4", "D=-3"):     # SNR after from real (not extended) samples only
        m = bm[nm] & np.isfinite(A["snr_real"])
        V["shifted_buckets"][nm]["snr_after_real_samples_only_median"] = float(np.median(A["snr_real"][m]))
        V["shifted_buckets"][nm]["n_real_samples_only"] = int(m.sum())
    # independent timing: matched filter against the ideal preamble, by estimated D (packets with a run, peak > 0.5)
    ok = has & (A["mfpk"] > 0.5)
    V["mf_check"] = {"n": int(ok.sum()), "n_with_run": int(has.sum()), "by_D": {}}
    for d in range(-12, 26):
        m = ok & (Dest == d)
        if m.sum() > 30:
            V["mf_check"]["by_D"][d] = dict(n=int(m.sum()), L_median=float(np.median(A["mf"][m])),
                                            L_mean=float(A["mf"][m].mean()),
                                            L_iqr=[float(np.percentile(A["mf"][m], 25)), float(np.percentile(A["mf"][m], 75))])
    for nm, m in bm.items():
        m = m & ok
        V["shifted_buckets"][nm]["mf_abs_err_le2_share"] = float(np.mean(np.abs(A["mf"][m] - D[m]) <= 2)) if m.any() else None
    V["D_buckets_by_tx"] = {int(t): {nm: int((m & (A["tx"] == t)).sum()) for nm, m in bm.items()} for t in range(TX)}
    V["D_buckets_by_model"] = {g: {nm: int((m & (A["model"] == g)).sum()) for nm, m in bm.items()}
                               for g in ("N210", "B210", "X310")}
    json.dump(V, open(out_json, "w"), indent=1)
    print(json.dumps(V, indent=1))
    print(f"saved {out_npz}, {out_json}; {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- server evaluation (torch, authors' code)
def fold_split(rd):   # main.split_receivers for 32 receivers / 4 rounds: contiguous block of 8 = test
    test = list(range(rd * 8, rd * 8 + 8))
    return [r for r in range(RX) if r not in test], test


def acc_block(ok0, ok1, m):
    n = int(m.sum())
    return dict(n=n, acc_unchanged=float(100 * ok0[m].mean()) if n else None,
                acc_resync=float(100 * ok1[m].mean()) if n else None)


def evaluate(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("diag_json")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--rounds", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--bs", type=int, default=1024)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; not overwriting")
    import torch
    sys.path.insert(0, os.getcwd())
    from utils.load_data import load_single_dataset, preprocessing as authors_pre   # noqa: E402
    t0 = time.time()
    ref = json.load(open(a.diag_json))["runs"]
    U = {(r, d): load_single_dataset("ManyRx", r, d, TX, "non_equalized") for r in range(RX) for d in DAYS}
    print(f"loaded {len(U)} units, {sum(len(v[1]) for v in U.values())} signals, shape {U[(0, 1)][0].shape}, "
          f"dtype {U[(0, 1)][0].dtype}, {time.time() - t0:.0f}s", flush=True)
    T, te = estimate_T([to_complex(U[k][0]).astype(np.complex128) for k in sorted(U)])
    print(f"T = {T} (T_REF {T_REF}), good packets with a run {len(te)}", flush=True)
    if T != T_REF:
        raise SystemExit("T differs from the local value; stop")
    RS = {k: resync(v[0], T, authors_pre) for k, v in U.items()}
    for k, v in U.items():
        keep = RS[k][1]["cls"] != 1
        assert np.array_equal(RS[k][0][keep], v[0][keep]), k
    cnt = np.bincount(np.concatenate([RS[k][1]["cls"] for k in RS]), minlength=3)
    dsum = int(sum(RS[k][1]["D"].sum() for k in RS))
    print(f"classes {dict(zip(CLS, cnt.tolist()))}, sum D {dsum}, {time.time() - t0:.0f}s", flush=True)

    def predict(model, x):
        out = []
        with torch.no_grad():
            for i in range(0, len(x), a.bs):
                _, o = model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.bs], dtype=np.float32)).cuda())
                out.append(torch.softmax(o.float(), 1).cpu().numpy())
        return np.concatenate(out).argmax(1)

    runs, mismatch = {}, []
    for rd in a.rounds:
        _, test = fold_split(rd)
        for seed in a.seeds:
            key = f"r{rd}_s{seed}"
            path = os.path.join(a.weights, f"FAN_DSCNN_16_128_2.0_0.0_0_ManyRx_[1, 2]_test_round={rd}_seed={seed}.pth")
            model = torch.load(path, map_location="cuda", weights_only=False).eval()
            runs[key] = {}
            for c, days in (("CR", (1, 2)), ("CRD", (3, 4))):
                us = [(r, d) for r in test for d in days]
                x0 = np.concatenate([U[u][0] for u in us])
                x1 = np.concatenate([RS[u][0] for u in us])
                y = np.concatenate([U[u][1] for u in us])
                uid = np.concatenate([np.full(len(U[u][1]), u[0] * 10 + u[1]) for u in us])
                inf = {f: np.concatenate([RS[u][1][f] for u in us]) for f in ("cls", "D")}
                pred0, pred1 = predict(model, x0), predict(model, x1)
                ok0, ok1 = pred0 == y, pred1 == y
                # reproduction check against diag_fan_errors.json (overall and every unit)
                acc0 = float(100 * ok0.mean())
                r_ = ref[key]["cond"][c]
                if acc0 != r_["overall"]["all"]:
                    mismatch.append((key, c, "overall", acc0, r_["overall"]["all"]))
                for u in np.unique(uid):
                    au = float(100 * ok0[uid == u].mean())
                    if au != r_["units"][str(u)]["acc"]:
                        mismatch.append((key, c, int(u), au, r_["units"][str(u)]["acc"]))
                ent = dict(acc_unchanged=acc0, acc_resync=float(100 * ok1.mean()), n=int(len(y)),
                           acc_ref_diag=r_["overall"]["all"],
                           by_class={nm: acc_block(ok0, ok1, inf["cls"] == i) for i, nm in enumerate(CLS)},
                           by_shift={nm: acc_block(ok0, ok1, m) for nm, m in bucket_masks(inf["D"], inf["cls"]).items()},
                           by_rx={})
                for r in test:
                    m = (uid // 10) == r
                    ent["by_rx"][RX_NAMES[r]] = dict(model=RX_MODEL[r], **acc_block(ok0, ok1, m),
                                                    shifted=acc_block(ok0, ok1, m & (inf["cls"] == 1)),
                                                    none=acc_block(ok0, ok1, m & (inf["cls"] == 2)))
                ent["by_tx"] = {t: dict(**acc_block(ok0, ok1, y == t), shifted=acc_block(ok0, ok1, (y == t) & (inf["cls"] == 1)),
                                        shifted_D11_30=acc_block(ok0, ok1, (y == t) & (inf["cls"] == 1) & (inf["D"] >= 11)
                                                                 & (inf["D"] <= 30)))
                                for t in range(TX)}
                p0, p1 = pred0, pred1
                ent["pred_change"] = dict(changed_packets=int((inf["cls"] == 1).sum()), pred_changed=int((p0 != p1).sum()),
                                          into_tx9_unchanged=int(((p0 == 9) & (y != 9)).sum()),
                                          into_tx9_resync=int(((p1 == 9) & (y != 9)).sum()))
                runs[key][c] = ent
            print(f"{key} " + "  ".join(f"{c} {runs[key][c]['acc_unchanged']:.2f} -> {runs[key][c]['acc_resync']:.2f}"
                                        f" (shifted {runs[key][c]['by_class']['shifted']['acc_unchanged']} -> "
                                        f"{runs[key][c]['by_class']['shifted']['acc_resync']})" for c in ("CR", "CRD"))
                  + f"  ({time.time() - t0:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
            if mismatch:
                break
        if mismatch:
            break
    S = {}
    if not mismatch:
        for c in ("CR", "CRD"):
            d = np.array([runs[k][c]["acc_resync"] - runs[k][c]["acc_unchanged"] for k in runs])
            S[c] = dict(unchanged=float(np.mean([runs[k][c]["acc_unchanged"] for k in runs])),
                        resync=float(np.mean([runs[k][c]["acc_resync"] for k in runs])),
                        diff_mean=float(d.mean()), diff_sd=float(d.std(ddof=1)) if len(d) > 1 else None,
                        n_improved=int((d > 0).sum()), n_worse=int((d < 0).sum()), n_runs=int(len(d)),
                        per_fold={rd: dict(unchanged=float(np.mean([runs[k][c]["acc_unchanged"] for k in runs
                                                                    if k.startswith(f"r{rd}_")])),
                                           resync=float(np.mean([runs[k][c]["acc_resync"] for k in runs
                                                                 if k.startswith(f"r{rd}_")])))
                                  for rd in a.rounds})
    out = dict(T=T, rule=dict(thr=THR, min_run=MIN_RUN, tol=TOL, agree=AGREE), class_counts=dict(zip(CLS, cnt.tolist())),
               sum_D=dsum, weights=a.weights, seeds=a.seeds, rounds=a.rounds, reproduced=not mismatch,
               mismatch=mismatch[:50], runs=runs, summary=S, seconds=time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1)
    if mismatch:
        print("STOP: unchanged accuracies differ from diag_fan_errors.json:", mismatch[:10], flush=True)
        raise SystemExit(2)
    print(json.dumps(S, indent=1))
    print(f"DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "local":
        local(*sys.argv[2:6])
    elif sys.argv[1] == "eval":
        evaluate(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
