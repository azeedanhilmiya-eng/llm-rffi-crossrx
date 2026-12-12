"""diag109_removal_strength.py (2026-12-09, planning only, model-free: no model is run and nothing is tested here).
What removal strength would a coverage-matched rule give, next to M6's present rule? Training windows only.
  M6 now:        lam = sig_p^2 / (sig_p^2 + sig(s)^2)     (cfo_shrink: sig_p = spread of the (unit, class) CFO medians)
  coverage rule: lam = G / (G + sig(s)^2), G = mean squared gap between a held-out training receiver's CFO and the nearest
                 CFO of the same device on the other training receivers (leave-one-receiver-out; per device and unit, unit
                 medians of the windows with s >= 3 dB); with one training receiver G is not identifiable: G = D^2 / 3 of
                 M6's drift box (D = 5 ppm x carrier).
Per environment (pooled over folds / training receivers): sig_p, tau of dmc_h (where >= 4 units), G (sqrt of the mean and
median gap), and the 10 / 50 / 90 % points of both lam over the training windows. Calibration as M6's (cfo_shrink.calibrate
on the training windows; here the whole training units, M6 itself leaves out the validation split).
Environments: WiSig ManyRx / ManySig (4 folds, training receivers x days 1-2), WiFi_RFFI wired / corridor / office with one
training receiver (authors' protocol) and with four (experiment 108's "four").
usage: python3 -E diag109_removal_strength.py <conditions_local.npz> <ManySig.pkl> <npz dir> <out.json>
"""
import json
import os
import pickle
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402
import dmc_h as DH  # noqa: E402

cond_npz, manysig_pkl, npz_dir, out = sys.argv[1:5]
assert not os.path.exists(out), f"{out} exists: not overwritten"
S_MIN = 3.0
RES = {}
_HK = {}


def H_OF_K(K):
    """E min_k (x - x_k)^2, x, x_1..x_K iid N(0, 1); Monte Carlo with a fixed seed (planning accuracy)"""
    if K not in _HK:
        g = np.random.RandomState(109)
        x = g.randn(400000, 1)
        _HK[K] = float((np.abs(x - g.randn(400000, K)).min(1) ** 2).mean())
    return _HK[K]


def loo_gap(w, s, y, rx, unit):
    """leave-one-receiver-out nearest gap (kHz) per (device, unit of the held-out receiver); None with one receiver"""
    rxs = np.unique(rx)
    if len(rxs) < 2:
        return None
    ok = s >= S_MIN
    med = {}   # (unit, class) -> median, receiver
    for u in np.unique(unit):
        mu_ = ok & (unit == u)
        for c in np.unique(y[mu_]):
            g = w[mu_ & (y == c)]
            if len(g) >= 5:
                med[int(u), int(c)] = (float(np.median(g)), int(rx[mu_][0]))
    gaps = []
    for (u, c), (m, r) in med.items():
        others = [m2 for (u2, c2), (m2, r2) in med.items() if c2 == c and r2 != r]
        if others:
            gaps.append(min(abs(m - m2) for m2 in others))
    return np.array(gaps)


def one(w, s, y, rx, unit, n_cls, D_prior):
    """one training set -> dict of scalars and the two lam vectors"""
    cal = CS.calibrate(w, s, y, unit)
    sig = np.interp(s, cal["s_b"], cal["sig_b"])
    lam_m6 = cal["sig_p"] ** 2 / (cal["sig_p"] ** 2 + sig ** 2)
    gaps = loo_gap(w, s, y, rx, unit)
    G = float(np.mean(gaps ** 2)) if gaps is not None else D_prior ** 2 / 3
    lam_cv = G / (G + sig ** 2)
    hm = DH.fit(w[s >= S_MIN], y[s >= S_MIN], unit[s >= S_MIN], n_cls)
    tau = float(np.sqrt(hm["tau_rx"] ** 2 + np.median(hm["tau_c"]) ** 2)) if hm else None
    # variants added after the first look (the mean squared gap is dominated by a few units): robust gap, and the
    # parametric form tau^2 h(K), h(K) = E min_k (x - x_k)^2 for K + 1 standard normal draws, K = training receivers
    K = len(np.unique(rx))
    G_rob = (1.4826 * float(np.median(gaps))) ** 2 if gaps is not None else D_prior ** 2 / 3
    G_par = tau ** 2 * H_OF_K(K) if (tau is not None and K >= 2) else D_prior ** 2 / 3
    return dict(sig_p=cal["sig_p"], sig_med=float(np.median(sig)), sig_good=float(np.percentile(sig, 10)), G=G,
                gap_med=float(np.median(gaps)) if gaps is not None else None, tau=tau, K=float(K), G_rob=G_rob, G_par=G_par,
                identifiable=gaps is not None), lam_m6, lam_cv, G_rob / (G_rob + sig ** 2), G_par / (G_par + sig ** 2)


def pool(name, parts):
    pc = lambda v: [round(float(np.percentile(v, q)), 3) for q in (10, 50, 90)]
    md = lambda k: (float(np.median([p[0][k] for p in parts if p[0][k] is not None])) if any(p[0][k] is not None for p in parts) else None)
    RES[name] = dict(n_sets=len(parts), K=md("K"), sig_p=md("sig_p"), sig_med=md("sig_med"), sig_good=md("sig_good"), tau=md("tau"),
                     sqrt_G_mean=float(np.sqrt(md("G"))), sqrt_G_rob=float(np.sqrt(md("G_rob"))), sqrt_G_par=float(np.sqrt(md("G_par"))),
                     gap_med=md("gap_med"), identifiable=all(p[0]["identifiable"] for p in parts),
                     lam_m6=pc(np.concatenate([p[1] for p in parts])), lam_mean=pc(np.concatenate([p[2] for p in parts])),
                     lam_rob=pc(np.concatenate([p[3] for p in parts])), lam_par=pc(np.concatenate([p[4] for p in parts])))
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in RES[name].items()}, flush=True)


# ---------------------------------------------------------------- WiSig ManyRx (carrier 2.462 GHz: D = 12.31 kHz)
D_WISIG = 5e-6 * 2.462e9 / 1e3
Z = np.load(cond_npz)
U, Y, W, SS = Z["unit"].astype(int), Z["label"].astype(int), Z["w"].astype(float), Z["s"].astype(float)
parts = []
for k in range(4):
    test_rx = list(range(8 * k, 8 * k + 8))
    m = np.isin(U // 10, [r for r in range(32) if r not in test_rx]) & np.isin(U % 10, (1, 2))
    parts.append(one(W[m], SS[m], Y[m], (U // 10)[m], U[m], 10, D_WISIG))
pool("WiSig ManyRx, 24 training receivers", parts)
# ---------------------------------------------------------------- WiSig ManySig
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(manysig_pkl, "rb"))
zrx = list(DS["rx_list"])
assert sorted(zrx) == sorted(MS_RX), "ManySig receiver names differ: stop"
EI = list(DS["equalized_list"]).index(0)
MW = {}
for ri, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
    for d in (1, 2):
        ws, ss, ys = [], [], []
        for t in range(6):
            x = np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64)
            w_, s_ = CS.feats(x[:, 0] + 1j * x[:, 1])
            ws.append(w_), ss.append(s_), ys.append(np.full(len(w_), t))
        MW[ri, d] = tuple(np.concatenate(v) for v in (ws, ss, ys))
del DS


def ms_set(rxs):
    w = np.concatenate([MW[r, d][0] for r in rxs for d in (1, 2)])
    s = np.concatenate([MW[r, d][1] for r in rxs for d in (1, 2)])
    y = np.concatenate([MW[r, d][2] for r in rxs for d in (1, 2)])
    rx = np.concatenate([np.full(len(MW[r, d][0]), r) for r in rxs for d in (1, 2)])
    un = np.concatenate([np.full(len(MW[r, d][0]), r * 10 + d) for r in rxs for d in (1, 2)])
    return w, s, y, rx, un


pool("WiSig ManySig, 9 training receivers", [one(*ms_set([r for r in range(12) if not 3 * k <= r < 3 * k + 3]), 6, D_WISIG) for k in range(4)])
pool("WiSig ManySig, 1 training receiver (experiment 108)", [one(*ms_set([r]), 6, D_WISIG) for r in range(12)])


# ---------------------------------------------------------------- WiFi_RFFI (carrier 5.745 GHz: D = 28.725 kHz)
D_WIFI = 5e-6 * 5.745e9 / 1e3


def perm(n, seed=0):
    i = list(range(n))
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


def wifi_train(path, devs):
    Zf = np.load(path)
    X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
    T = {}
    for r in range(1, 6):
        ws, ss, ys = [], [], []
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            x = X[sel].astype(np.float64)
            w_, s_ = CS.feats(x[..., 0] + 1j * x[..., 1])
            tr = perm(len(sel))[:round(len(sel) * 0.6)]
            ws.append(w_[tr]), ss.append(s_[tr]), ys.append(np.full(len(tr), ci))
        T[r] = tuple(np.concatenate(v) for v in (ws, ss, ys))
    return T


def wf_set(T, rxs):
    w = np.concatenate([T[r][0] for r in rxs])
    s = np.concatenate([T[r][1] for r in rxs])
    y = np.concatenate([T[r][2] for r in rxs])
    rx = np.concatenate([np.full(len(T[r][0]), r) for r in rxs])
    return w, s, y, rx, rx.copy()


for name, fn, devs in (("wired", "wifirffi_20240517_w256_first500.npz", [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]),
                       ("corridor", "wifirffi_20251109_w256_first500.npz", [1, 6, 7, 8, 9, 12, 13, 14]),
                       ("office", "wifirffi_20240609_w256_first500.npz", [1, 2, 3, 6, 7, 8, 9, 12, 13, 14])):
    T = wifi_train(os.path.join(npz_dir, fn), devs)
    pool(f"WiFi_RFFI {name}, 1 training receiver", [one(*wf_set(T, [r]), len(devs), D_WIFI) for r in range(1, 6)])
    pool(f"WiFi_RFFI {name}, 4 training receivers", [one(*wf_set(T, [r for r in range(1, 6) if r != t]), len(devs), D_WIFI) for t in range(1, 6)])
RES["h_of_K"] = {str(k): round(v, 4) for k, v in sorted(_HK.items())}
print("h(K)", RES["h_of_K"])
json.dump(RES, open(out, "w"), indent=1)
print("DIAG109_DONE")
