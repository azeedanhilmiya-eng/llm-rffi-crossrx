"""exp111_m7_controls.py (2026-12-10, experiment 111, registered in 千问实验记录.md before computing; user "做对照").
Three controls around the frozen module M7 (m7_inv.py is not changed), all from finished runs' saved predictions of the
main model's network (B2, raw input) and the raw data; no network is trained.
  group 1  RF-DNA + LDA baseline: time domain (instantaneous amplitude, unwrapped phase, frequency; each centred and
           divided by its largest magnitude) or spectral domain (normalised power spectrum); N_R equal sub-regions plus
           the whole; variance, skewness, kurtosis per region; features standardised on the training windows; one LDA
           (shared covariance, ridge 1e-2 x trace / p, equal priors). 12 configurations: {td, sd} x {raw, CFO removed as
           M7's front end} x N_R {8, 16, 32}. Ablation on our own model: M7 replaced by the (td, CFO removed, 16) evidence.
  group 2  equal weights against learned ones, on M7's 31 bands: (a) band weights w_j in [0, 1] minimising the
           cross-entropy on held-out windows of the TRAINING receivers (WiSig: the 30 % validation windows; WiFi_RFFI: the
           training receiver's own 20 % test windows), used normalised to sum 1 and as they are; (b) the fusion weight a
           chosen by cross-entropy on the same windows from {0} and 100 log-spaced values in [0.01, 20]; fixed a in
           {0.25, 0.5, 2, 4} for the sensitivity.
  group 3  band width W and stride: (4, 2) (8, 4) (16, 8) (32, 16) (64, 32) (128, 64) (256, -) and (16, 16), (16, 4); the
           features of a band by the module's rule (W log-magnitudes minus their mean; band mean minus in-band mean; cos
           and sin of the phase second differences, W - 2 each); ridge and the mean-of-bands rule unchanged.
Consistency (registered): (16, 8) must reproduce M7 (experiment 110's numbers within 0.02), else stop.
usage: python3 -E exp111_m7_controls.py <ManySig.pkl> <ManyRx.pkl.zip> <wifi npz dir> <out.json> <out.md> [--smoke]
       (run from pilot/baselines_run; --smoke: one fold / one cell, prints no accuracies, writes nothing)
"""
import glob
import json
import os
import pickle
import random
import re
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402
import m7_inv as M7  # noqa: E402
import resync_eval as RSE  # noqa: E402

SMOKE = "--smoke" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ms_pkl, mr_zip, npz_dir, outj, outm = ARGS[:5]
if not SMOKE:
    assert not os.path.exists(outj) and not os.path.exists(outm), "output exists: not overwritten"
BANDS = [(4, 2), (8, 4), (16, 8), (32, 16), (64, 32), (128, 64), (256, 256), (16, 16), (16, 4)]
RFCFG = [(dom, inp, nr) for dom in ("td", "sd") for inp in ("raw", "derot") for nr in (8, 16, 32)]
RFPRIM = ("td", "derot", 16)
A_FIX = (0.25, 0.5, 2.0, 4.0)
A_GRID = np.concatenate([[0.0], np.logspace(-2, np.log10(20.0), 100)])
acc = lambda s, y: float(100 * (s.argmax(1) == y).mean())
lg = lambda p: np.log(np.asarray(p, np.float64) + 1e-6)
norm = M7._norm


def ce(S, y):
    S = S - S.max(1, keepdims=True)
    return float(-(S[np.arange(len(y)), y] - np.log(np.exp(S).sum(1))).mean())


# ---------------------------------------------------------------- features
def _stats(x, nr):
    """x (n, L) -> (n, 3 (nr + 1)): variance, skewness, kurtosis of nr equal sub-regions and of the whole"""
    L = x.shape[1]
    out = []
    for r in [x[:, i * (L // nr):(i + 1) * (L // nr)] for i in range(nr)] + [x]:
        c = r - r.mean(1, keepdims=True)
        v = (c ** 2).mean(1)
        sd = np.sqrt(v) + 1e-12
        out += [v, (c ** 3).mean(1) / sd ** 3, (c ** 4).mean(1) / sd ** 4]
    return np.stack(out, 1)


def _cn(x):
    x = x - x.mean(1, keepdims=True)
    return x / (np.abs(x).max(1, keepdims=True) + 1e-12)


def rfdna(z, dom, nr):
    if dom == "td":
        ph = np.unwrap(np.angle(z), axis=1)
        f = np.diff(ph, axis=1, prepend=ph[:, :1]) / (2 * np.pi)
        f[:, 0] = f[:, 1]
        return np.concatenate([_stats(_cn(np.abs(z)), nr), _stats(_cn(ph), nr), _stats(_cn(f), nr)], 1)
    P = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2
    return _stats(_cn(P / P.sum(1, keepdims=True)), nr)


class Obj:
    """all windows of one data set with the spectral base of the band features and the RF-DNA features"""

    def __init__(self, Z):
        n = len(Z)
        self.n = n
        self.mag, self.ref = np.empty((n, 256)), np.empty(n)
        self.er, self.ei = np.empty((n, 254)), np.empty((n, 254))
        self.rf = {c: None for c in RFCFG}
        for a in range(0, n, 16000):
            z = np.asarray(Z[a:a + 16000], np.complex128)
            zd = CS.derotate(z, CS.feats(z)[0])
            zn = zd / np.sqrt((np.abs(zd) ** 2).mean(1, keepdims=True))
            S = np.fft.fftshift(np.fft.fft(zn, axis=1), axes=1) / 16.0
            m = np.log(np.abs(S) + 1e-3)
            self.mag[a:a + len(z)], self.ref[a:a + len(z)] = m, m[:, M7.INBAND].mean(1)
            d = S[:, :-1] * np.conj(S[:, 1:])
            e = d[:, :-1] * np.conj(d[:, 1:])
            e = e / (np.abs(e) + 1e-9)
            self.er[a:a + len(z)], self.ei[a:a + len(z)] = e.real, e.imag
            for c in RFCFG:
                f = rfdna(z if c[1] == "raw" else zd, c[0], c[2]).astype(np.float32)
                if self.rf[c] is None:
                    self.rf[c] = np.empty((n, f.shape[1]), np.float32)
                self.rf[c][a:a + len(z)] = f

    def band(self, idx, s, W):
        a = self.mag[idx, s:s + W]
        return np.concatenate([a - a.mean(1, keepdims=True), (a.mean(1) - self.ref[idx])[:, None], self.er[idx, s:s + W - 2], self.ei[idx, s:s + W - 2]], 1)


# ---------------------------------------------------------------- learned weights
def fit_band_w(LP, y, iters=300):
    """LP (J, n, C) band log-posteriors -> w in [0, 1]^J minimising the cross-entropy of sum_j w_j LP_j (projected
    gradient with backtracking, from equal weights 1 / J)"""
    J, n, C = LP.shape
    oh = np.zeros((n, C))
    oh[np.arange(n), y] = 1

    def fg(w):
        S = np.tensordot(w, LP, 1)
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        return float(-np.log(P[np.arange(n), y] + 1e-300).mean()), np.tensordot(LP, P - oh, axes=([1, 2], [0, 1])) / n

    w = np.full(J, 1.0 / J)
    f, g = fg(w)
    t = 1.0 / J
    for _ in range(iters):
        while True:
            w2 = np.clip(w - t * g, 0.0, 1.0)
            f2, g2 = fg(w2)
            if f2 <= f - 1e-4 * float(g @ (w - w2)) or t < 1e-14:
                break
            t *= 0.5
        done = f - f2 < 1e-10
        w, f, g = w2, f2, g2
        if done:
            break
        t *= 2.0
    return w


def fit_a(lgp, ev, y):
    return float(A_GRID[int(np.argmin([ce(lgp + a * ev, y) for a in A_GRID]))])


def lda_std_fit(X, y, n_cls):
    X = X.astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    return mu, sd, M7._lda((X - mu) / sd, y, n_cls, 1e-2)


def lda_std_logp(X, m):
    mu, sd, (W, b) = m
    return norm(((X.astype(np.float64) - mu) / sd) @ W + b)


# ---------------------------------------------------------------- one run
def compute(otr, fit_idx, y_fit, n_cls, sets, bands=BANDS, rfcfg=RFCFG):
    """sets {name: (obj, idx, y, p_net)}, 'val' = held-out windows of the training receivers.
    -> ({variant: {set: accuracy}} for the sets other than 'val', extras, the (16, 8) evidence per set)"""
    R, X, EV = {}, {}, None
    lgp = {k: lg(v[3]) for k, v in sets.items()}
    ys = {k: np.asarray(v[2]).astype(int) for k, v in sets.items()}
    y_fit = np.asarray(y_fit).astype(int)

    def put(var, sc):
        assert all(np.isfinite(s).all() for s in sc.values()), ("non-finite scores", var)
        R[var] = {k: acc(s, ys[k]) for k, s in sc.items() if k != "val"}

    put("net", lgp)
    for W, st in bands:
        starts = list(range(0, 256 - W + 1, st))
        keep = (W, st) == (16, 8)
        S = {k: 0.0 for k in sets}
        LP = {k: [] for k in sets}
        for s0 in starts:
            Wm, b = M7._lda(otr.band(fit_idx, s0, W), y_fit, n_cls, 1e-2)
            for k, (o, idx, _, _) in sets.items():
                l = norm(o.band(idx, s0, W) @ Wm + b)
                S[k] = S[k] + l
                if keep:
                    LP[k].append(l)
        ev = {k: norm(S[k] / len(starts)) for k in sets}
        nm = f"W{W}s{st}"
        put(nm + "|alone", ev)
        put(nm + "|fused", {k: lgp[k] + ev[k] for k in sets})
        if keep:
            EV = ev
            LP = {k: np.stack(v) for k, v in LP.items()}
            w = fit_band_w(LP["val"], ys["val"])
            assert (w >= 0).all() and (w <= 1).all()
            X["w_sum"], X["w_neff"], X["w_zero"] = float(w.sum()), float(w.sum() ** 2 / max(float((w ** 2).sum()), 1e-12)), int((w < 1e-6).sum())
            for tag, ww in (("wn", w / max(float(w.sum()), 1e-12)), ("wf", w)):
                e2 = {k: norm(np.tensordot(ww, LP[k], 1)) for k in sets}
                put(tag + "|alone", e2)
                put(tag + "|fused", {k: lgp[k] + e2[k] for k in sets})
            a = fit_a(lgp["val"], ev["val"], ys["val"])
            X["a"] = a
            put("a_learn|fused", {k: lgp[k] + a * ev[k] for k in sets})
            for af in A_FIX:
                put(f"a{af}|fused", {k: lgp[k] + af * ev[k] for k in sets})
    for c in rfcfg:
        m = lda_std_fit(otr.rf[c][fit_idx], y_fit, n_cls)
        e = {k: lda_std_logp(o.rf[c][idx], m) for k, (o, idx, _, _) in sets.items()}
        put("rf_" + "_".join(map(str, c)) + "|alone", e)
        if c == RFPRIM:
            put("rfprim|fused", {k: lgp[k] + e[k] for k in sets})
    return R, X, EV


RES, EXT, CONS = {}, {}, {}


def agg(test, R, X):
    for var, d in R.items():
        for k, v in d.items():
            RES.setdefault(test, {}).setdefault(var, {}).setdefault(k, []).append(v)
    for k, v in X.items():
        EXT.setdefault(test, {}).setdefault(k, []).append(v)


# ---------------------------------------------------------------- WiSig
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
SRC = {("ManySig", 2023): "runs_exp104/ManySig_s2023", ("ManySig", 2024): "runs_exp107/ManySig_s2024", ("ManySig", 2025): "runs_exp107/ManySig_s2025",
       ("ManyRx", 2023): "results/4090/night_1205/exp80w/ManyRx", ("ManyRx", 2024): "runs_exp104/ManyRx_s2024", ("ManyRx", 2025): "runs_exp107/ManyRx_s2025"}


def b2_file(ds, seed, k):
    pat = re.compile(rf"^probs_smallP_{ds}_d64_noaug_osup_pk9sr\d+-\d+_r{k}_s{seed}\.npz$")
    fs = [f for f in os.listdir(SRC[ds, seed]) if pat.match(f)]
    assert len(fs) == 1, (ds, seed, k, fs)
    return np.load(os.path.join(SRC[ds, seed], fs[0]))


def wisig(ds, DS, names, n_tx, n_rx, per, seeds, folds):
    zrx = list(DS["rx_list"])
    assert sorted(zrx) == sorted(names), "receiver names differ: stop"
    EI = list(DS["equalized_list"]).index(0)
    Zs, YL, SL, pos = [], {}, {}, 0
    for r, nm in enumerate(names):
        zi = zrx.index(nm)
        for d in (1, 2, 3, 4):
            xs = [np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64) for t in range(n_tx)]
            z = np.concatenate([x[:, 0] + 1j * x[:, 1] for x in xs])
            YL[r, d] = np.concatenate([np.full(len(x), t) for t, x in enumerate(xs)]).astype(int)
            SL[r, d] = np.arange(pos, pos + len(z))
            pos += len(z)
            Zs.append(z)
    Zall = np.concatenate(Zs)
    del Zs
    O = Obj(Zall)
    cat = lambda D, us: np.concatenate([D[u] for u in us])
    for seed in seeds:
        for k in folds:
            te = list(range(per * k, per * k + per))
            tr = [(r, d) for r in range(n_rx) if r not in te for d in (1, 2)]
            gi, y_all = cat(SL, tr), cat(YL, tr)
            u_all = np.concatenate([np.full(len(YL[u]), u[0] * 10 + u[1]) for u in tr])
            p = np.random.RandomState(seed).permutation(len(y_all))
            n_va = int(np.ceil(0.3 * len(y_all)))
            vidx, tidx = p[:n_va], p[n_va:]
            z = b2_file(ds, seed, k)
            nc = [str(v) for v in z["cond_names"]]
            ms = z["cond"] == nc.index("seen_same")
            assert np.array_equal(z["label"][ms].astype(int), y_all[vidx]) and np.array_equal(z["unit"][ms].astype(int), u_all[vidx]), ("the training split is not reproduced", ds, seed, k)
            sets = {"val": (O, gi[vidx], y_all[vidx], z["probs"][ms])}
            for cn, days in (("CR", (1, 2)), ("CRD", (3, 4))):
                order = [(r, d) for r in te for d in days]
                m = z["cond"] == nc.index(cn)
                assert np.array_equal(z["label"][m].astype(int), cat(YL, order)), ("labels differ", ds, seed, k, cn)
                sets[cn] = (O, cat(SL, order), cat(YL, order), z["probs"][m])
            if SMOKE:
                R, X, EV = compute(O, gi[tidx], y_all[tidx], n_tx, sets, bands=[(16, 8), (64, 32)], rfcfg=[RFPRIM, ("sd", "raw", 8)])
                F = M7.band_features(Zall[sets["CR"][1]])
                mdl = M7.fit(M7.band_features(Zall[gi[tidx]]), y_all[tidx], n_tx)
                e0 = M7.evidence(F, mdl)
                agree = float((e0.argmax(1) == EV["CR"].argmax(1)).mean())
                assert agree >= 0.999 and np.abs(e0 - EV["CR"]).max() < 0.05, ("(16, 8) does not reproduce m7_inv", agree, float(np.abs(e0 - EV["CR"]).max()))
                assert 0 <= X["a"] <= 20 and 0 <= X["w_sum"] <= 31 + 1e-9
                print(f"smoke {ds}: (16, 8) reproduces m7_inv (decisions agree {agree:.4f}); weights and a fitted; all scores finite", flush=True)
                return
            R, X, _ = compute(O, gi[tidx], y_all[tidx], n_tx, sets)
            agg(ds, R, X)
            for var in ("net", "W16s8|alone", "W16s8|fused"):
                CONS.setdefault(f"{ds}_{seed}", {}).setdefault(var, []).append([R[var]["CR"], R[var]["CRD"]])
            print("wisig", ds, seed, k, "done", flush=True)


# ---------------------------------------------------------------- WiFi_RFFI
def perm(n, s):
    i = list(range(n))
    random.seed(s)
    random.shuffle(i)
    return np.array(i)


def wifi_obj(path, devs):
    Zf = np.load(path)
    X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
    Zs, C, pos = [], {}, 0
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            Zs.append(X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64))
            C[r, ci] = np.arange(pos, pos + len(sel))
            pos += len(sel)
    Zall = np.concatenate(Zs)
    return Obj(Zall), C, Zall


FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CELLS = {}


def wifi(name, tr, te, nd, pat, key, same, seeds=range(5), rxs=range(1, 6)):
    (Otr, Ctr, Ztr), (Ote, Cte, _) = tr, te
    for s in seeds:
        for r in rxs:
            fi, yf, vi, yv = [], [], [], []
            for ci in range(nd):
                c = Ctr[r, ci]
                n = len(c)
                p = perm(n, s)
                a = c[p[0:round(n * 0.6)]]
                v = c[p[round(n * 0.6 + n * 0.2):round(n * 0.6 + n * 0.2 + n * 0.2)]]
                fi.append(a), yf.append(np.full(len(a), ci)), vi.append(v), yv.append(np.full(len(v), ci))
            fi, yf, vi, yv = map(np.concatenate, (fi, yf, vi, yv))
            z = np.load(pat.format(r=r, s=s))
            assert np.array_equal(z[f"y_rx{r}"].astype(int), yv), ("own-receiver labels differ", name, r, s)
            sets = {"val": (Otr, vi, yv, z[f"rx{r}"])}
            for t in range(1, 6):
                if same and t == r:
                    continue
                ti, yt = [], []
                for ci in range(nd):
                    c = Cte[t, ci]
                    n = len(c)
                    q = c[perm(n, s)[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]]
                    ti.append(q), yt.append(np.full(len(q), ci))
                ti, yt = np.concatenate(ti), np.concatenate(yt)
                assert np.array_equal(z[f"y_{key}{t}"].astype(int), yt), ("labels differ", name, r, s, t)
                sets[f"t{t}"] = (Ote, ti, yt, z[f"{key}{t}"])
            if SMOKE:
                R, X, EV = compute(Otr, fi, yf, nd, sets, bands=[(16, 8), (64, 32)], rfcfg=[RFPRIM, ("sd", "raw", 8)])
                mdl = M7.fit(M7.band_features(Ztr[fi]), yf, nd)
                chk = np.load("runs_exp110/check/probs_chk_P_tr2_pk9sr3-20_osup_cfob_s0.npz")
                own = M7.fuse(chk[f"rx{r}"].astype(np.float64), M7.evidence(M7.band_features(Ztr[vi]), mdl))
                agree_own = float((own.argmax(1) == chk[f"m7_rx{r}"].argmax(1)).mean())
                assert agree_own >= 0.999, ("the own-receiver windows are not aligned with the runner's", agree_own)
                t0 = [t for t in range(1, 6) if t != r][0]
                e0 = M7.evidence(M7.band_features(Ztr[sets[f't{t0}'][1]]), mdl)
                agree = float((e0.argmax(1) == EV[f"t{t0}"].argmax(1)).mean())
                assert agree >= 0.999, ("(16, 8) does not reproduce m7_inv", agree)
                print(f"smoke {name}: own-receiver windows aligned with the runner ({agree_own:.4f}); (16, 8) reproduces m7_inv ({agree:.4f}); all scores finite", flush=True)
                return
            R, X, _ = compute(Otr, fi, yf, nd, sets)
            for k, v in X.items():
                EXT.setdefault(name, {}).setdefault(k, []).append(v)
            for var, d in R.items():
                for t in range(1, 6):
                    if f"t{t}" in d:
                        CELLS.setdefault(name, {}).setdefault(var, {}).setdefault((r, t), []).append(d[f"t{t}"])
        print("wifi", name, "seed", s, "done", flush=True)


D8, D10w, D10o = [1, 6, 7, 8, 9, 12, 13, 14], [4, 5, 6, 7, 8, 10, 11, 12, 13, 14], [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]
if SMOKE:
    DS = pickle.load(open(ms_pkl, "rb"))
    wisig("ManySig", DS, MS_RX, 6, 12, 3, [2023], [0])
    del DS
    W = wifi_obj(os.path.join(npz_dir, "wifirffi_20240517_w256_first500.npz"), D10w)
    wifi("wired", W, W, 10, "runs_exp108/wifi/probs_x8w_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True, seeds=[0], rxs=[2])
    print("SMOKE OK")
    sys.exit(0)

W = wifi_obj(os.path.join(npz_dir, "wifirffi_20240517_w256_first500.npz"), D10w)
wifi("wired", W, W, 10, "runs_exp108/wifi/probs_x8w_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True)
del W
WC = wifi_obj(os.path.join(npz_dir, "wifirffi_20251109_w256_first500.npz"), D8)
WO8 = wifi_obj(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D8)
PC = "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_s{s}.npz"
wifi("corridor", WC, WC, 8, PC, "rx", True)
wifi("cross", WC, WO8, 8, PC, "x_rx", False)
del WC, WO8
WO = wifi_obj(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D10o)
wifi("office", WO, WO, 10, "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "rx", True)
del WO
DS = pickle.load(open(ms_pkl, "rb"))
wisig("ManySig", DS, MS_RX, 6, 12, 3, (2023, 2024, 2025), range(4))
del DS
DS = pickle.load(zipfile.ZipFile(mr_zip).open("ManyRx.pkl"))
wisig("ManyRx", DS, list(RSE.RX_NAMES), 10, 32, 8, (2023, 2024, 2025), range(4))
del DS

# ---------------------------------------------------------------- aggregate
T = {}
for ds in ("ManyRx", "ManySig"):
    T[ds] = {var: [float(np.mean(d["CR"])), float(np.mean(d["CRD"]))] for var, d in RES[ds].items()}
CROSS = [(r, t) for r in range(1, 6) for t in range(1, 6) if r != t]
for nm, cl, lab in (("wired", FIG8, "wired8"), ("corridor", FIG8, "corridor8"), ("office", FIG8, "office8"), ("cross", CROSS, "cross20")):
    T[lab] = {var: float(np.mean([np.mean(c[x]) for x in cl])) for var, c in CELLS[nm].items()}
E = {k: {x: float(np.mean(v)) for x, v in d.items()} for k, d in EXT.items()}
# consistency with experiment 110 (registered): (16, 8) reproduces M7
R110 = json.load(open("runs_exp110/exp110_m7.json"))
R23 = json.load(open("runs_exp110/exp110_manyrx2023.json"))["mean"]
TB = json.load(open("runs_exp110/exp110_b2m7_tables.json"))["wifi"]
chk = []
for ds in ("ManyRx", "ManySig"):
    for seed in (2023, 2024, 2025):
        ref = R23 if (ds, seed) == ("ManyRx", 2023) else R110["wisig"][f"{ds}_{seed}"]
        c = {v: np.mean(x, 0) for v, x in CONS[f"{ds}_{seed}"].items()}
        for i, cn in enumerate(("CR", "CRD")):
            chk += [abs(c["net"][i] - ref[cn]["B2"]), abs(c["W16s8|alone"][i] - ref[cn]["M7_alone"]), abs(c["W16s8|fused"][i] - ref[cn]["B2+M7"])]
for lab, key in (("wired8", "有线，8 格"), ("corridor8", "走廊，8 格"), ("office8", "办公室，8 格"), ("cross20", "走廊 → 办公室，20 格")):
    chk += [abs(T[lab]["net"] - TB[key]["B2"][0]), abs(T[lab]["W16s8|fused"] - TB[key]["B2"][1])]
assert max(chk) < 0.02, ("(16, 8) does not reproduce experiment 110: stop", max(chk))
json.dump({"tests": T, "extras": E, "consistency_max_abs_diff": float(max(chk))}, open(outj, "w"), indent=1, ensure_ascii=False)

# ---------------------------------------------------------------- summary (written before the results were seen)
TESTS = [("ManyRx", "WiSig ManyRx（CR / CRD）"), ("ManySig", "WiSig ManySig（CR / CRD）"), ("wired8", "WiFi_RFFI 有线 8 格"), ("corridor8", "WiFi_RFFI 走廊 8 格"),
         ("office8", "WiFi_RFFI 办公室 8 格"), ("cross20", "WiFi_RFFI 走廊 → 办公室 20 格")]
WIFI4 = ("wired8", "corridor8", "office8", "cross20")
sc = lambda t, v: float(np.mean(T[t][v]))            # one number per test (WiSig: mean of CR and CRD)
fm = lambda t, v: (f"{T[t][v][0]:.2f} / {T[t][v][1]:.2f}" if isinstance(T[t][v], list) else f"{T[t][v]:.2f}")
rfn = lambda c: f"{'时域' if c[0] == 'td' else '频域'}·{'原始' if c[1] == 'raw' else '去频偏'}·{c[2]}"
rfv = lambda c: "rf_" + "_".join(map(str, c)) + "|alone"
L = ["# 实验 111：M7 的三组对照（只报告；M7 不变）", "", f"- 一致性检查：W = 16、步长 8 复现实验 110，最大差 {max(chk):.4f}（要求 < 0.02）。", "",
     "## 第 1 组：RF-DNA + LDA 基线", "", "| 检验 | B2 | M7 单独 | RF-DNA + LDA 单独（12 种里最高，配置） | B2 + M7 | B2 + RF-DNA 证据（时域·去频偏·16） |", "|---|---|---|---|---|---|"]
best = {}
for t, nm in TESTS:
    best[t] = max(RFCFG, key=lambda c: sc(t, rfv(c)))
    L.append(f"| {nm} | {fm(t, 'net')} | {fm(t, 'W16s8|alone')} | {fm(t, rfv(best[t]))}（{rfn(best[t])}） | {fm(t, 'W16s8|fused')} | {fm(t, 'rfprim|fused')} |")
L += ["", "全部 12 种配置（单独）：", "", "| 检验 | " + " | ".join(rfn(c) for c in RFCFG) + " |", "|---|" + "---|" * len(RFCFG)]
for t, nm in TESTS:
    L.append(f"| {nm} | " + " | ".join(fm(t, rfv(c)) for c in RFCFG) + " |")
e1a = [sc(t, "W16s8|alone") - sc(t, rfv(best[t])) for t, _ in TESTS]
e1b = [sc(t, "W16s8|fused") - sc(t, "rfprim|fused") for t in WIFI4]
L += ["", "## 第 2 组：等权对学权重（31 个频带；B2 + 证据）", "",
      "| 检验 | 等权，a = 1（M7） | 学频带权重（归一） | 学频带权重（不归一） | 学 a | a = 0.25 | a = 0.5 | a = 2 | a = 4 |", "|---|---|---|---|---|---|---|---|---|"]
for t, nm in TESTS:
    L.append(f"| {nm} | {fm(t, 'W16s8|fused')} | {fm(t, 'wn|fused')} | {fm(t, 'wf|fused')} | {fm(t, 'a_learn|fused')} | " + " | ".join(fm(t, f"a{a}|fused") for a in A_FIX) + " |")
L += ["", "证据单独（不加网络）：", "", "| 检验 | 等权（M7） | 学频带权重（归一） | 学频带权重（不归一） |", "|---|---|---|---|"]
for t, nm in TESTS:
    L.append(f"| {nm} | {fm(t, 'W16s8|alone')} | {fm(t, 'wn|alone')} | {fm(t, 'wf|alone')} |")
EK = {"ManyRx": "ManyRx", "ManySig": "ManySig", "wired8": "wired", "corridor8": "corridor", "office8": "office", "cross20": "cross"}
L += ["", "学到的量（各次运行平均）：", "", "| 检验 | a | 频带权重之和（等权时是 1，全取 1 时是 31） | 等效频带数 | 权重为 0 的频带数 |", "|---|---|---|---|---|"]
for t, nm in TESTS:
    x = E[EK[t]]
    L.append(f"| {nm} | {x['a']:.2f} | {x['w_sum']:.2f} | {x['w_neff']:.1f} | {x['w_zero']:.1f} |")
e2a = {tag: [sc(t, f"{tag}|fused") - sc(t, "W16s8|fused") for t, _ in TESTS] for tag in ("wn", "wf")}
e2a_alone = {tag: [sc(t, f"{tag}|alone") - sc(t, "W16s8|alone") for t, _ in TESTS] for tag in ("wn", "wf")}
e2b = [sc(t, "a_learn|fused") - sc(t, "W16s8|fused") for t, _ in TESTS]
e2b_rng = [max(sc(t, v) for v in ("a0.5|fused", "W16s8|fused", "a2.0|fused")) - min(sc(t, v) for v in ("a0.5|fused", "W16s8|fused", "a2.0|fused")) for t, _ in TESTS]
bn = lambda b: f"W{b[0]}s{b[1]}"
bl = lambda b: f"{b[0]} 点 × {len(range(0, 256 - b[0] + 1, b[1]))} 带"
L += ["", "## 第 3 组：带宽和带数", "", "B2 + 证据：", "", "| 检验 | " + " | ".join(bl(b) for b in BANDS) + " |", "|---|" + "---|" * len(BANDS)]
for t, nm in TESTS:
    L.append(f"| {nm} | " + " | ".join(fm(t, bn(b) + "|fused") for b in BANDS) + " |")
L += ["", "证据单独：", "", "| 检验 | " + " | ".join(bl(b) for b in BANDS) + " |", "|---|" + "---|" * len(BANDS)]
for t, nm in TESTS:
    L.append(f"| {nm} | " + " | ".join(fm(t, bn(b) + "|alone") for b in BANDS) + " |")
e3a = [max(sc(t, f"W{w}s{w // 2}|fused") for w in (8, 16, 32)) - min(sc(t, f"W{w}s{w // 2}|fused") for w in (8, 16, 32)) for t, _ in TESTS]
e3b = {t: sc(t, "W16s8|fused") - sc(t, "W256s256|fused") for t in ("wired8", "corridor8", "office8", "ManyRx")}
vd = lambda ok, part=False: "**对**" if ok else ("**部分对**" if part else "**不对**")
names = [nm for _, nm in TESTS]
L += ["", "## 事先写的预期，逐条对照", "",
      f"- E1（a）RF-DNA + LDA 最高配置在六个检验上都比 M7 单独低 10 分以上：{vd(all(d >= 10 for d in e1a), any(d >= 10 for d in e1a))}。M7 − RF-DNA：" + "，".join(f"{d:+.2f}" for d in e1a) + "（顺序同上表）。",
      f"- E1（b）把 M7 换成 RF-DNA 证据后，WiFi_RFFI 四个检验的融合结果都比 B2 + M7 低 5 分以上：{vd(all(d >= 5 for d in e1b), any(d >= 5 for d in e1b))}。B2 + M7 − B2 + RF-DNA：" + "，".join(f"{d:+.2f}" for d in e1b) + "。",
      f"- E2a 学到的频带权重比等权高不超过 0.3（六个里至少五个；按 B2 + 证据算）：归一 {vd(sum(d <= 0.3 for d in e2a['wn']) >= 5)}（" + "，".join(f"{d:+.2f}" for d in e2a["wn"]) + f"）；不归一 {vd(sum(d <= 0.3 for d in e2a['wf']) >= 5)}（" + "，".join(f"{d:+.2f}" for d in e2a["wf"]) + "）。",
      "  - 登记时没写清按融合后还是按证据单独算。按证据单独算：归一 " + "，".join(f"{d:+.2f}" for d in e2a_alone["wn"]) + "；不归一 " + "，".join(f"{d:+.2f}" for d in e2a_alone["wf"]) + "。",
      f"- E2b（一）学到的 a 不比 a = 1 好（六个检验平均差 ≤ +0.3）：{vd(float(np.mean(e2b)) <= 0.3)}（平均 {float(np.mean(e2b)):+.2f}；各检验 " + "，".join(f"{d:+.2f}" for d in e2b) + "）。",
      f"- E2b（二）a 在 0.5–2 之间时每个检验的变化不超过 1 分：{vd(all(d <= 1 for d in e2b_rng), any(d <= 1 for d in e2b_rng))}（各检验最大减最小 " + "，".join(f"{d:.2f}" for d in e2b_rng) + "）。",
      f"- E3（一）W = 8、16、32 的 B2 + 证据互相相差在 0.5 以内（六个里至少五个）：{vd(sum(d <= 0.5 for d in e3a) >= 5)}（各检验最大减最小 " + "，".join(f"{d:.2f}" for d in e3a) + "）。",
      f"- E3（二）W = 256 在有线、走廊、办公室 8 格和 ManyRx 上比 W = 16 低 2 分以上：{vd(all(d >= 2 for d in e3b.values()), any(d >= 2 for d in e3b.values()))}（" + "，".join(f"{k} {d:+.2f}" for k, d in e3b.items()) + "）。"]
open(outm, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
print("EXP111_DONE")
