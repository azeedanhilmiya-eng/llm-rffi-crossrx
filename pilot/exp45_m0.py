"""Experiment 45 = M0 front-end probe (pre-registered in 千问实验记录.md, 2026-12-03, before this code was written;
user "开始吧"). Local CPU, numpy only. Regularised LDA (lambda 0.01) on fixed front-end representations, the authors'
4 ManyRx folds joined by receiver name, data / sampling exactly as diag_1120/proxy_detrend.py.
Representations (B, C, D, S standardised with training mean / std):
  A    log power spectrum, 256-point FFT, not standardised (= proxy_detrend raw; self-check S1); A_z standardised
  B    CFO removed; adjacent-bin products W(k+1)W*(k), |k| <= 84, unit-normalised (re, im) + adjacent log-power diffs
  C    B with every product rotated by exp(-j theta), theta = angle(sum of products)  (exactly invariant to roll)
  D    CFO removed; 24 blocks of 20 samples (step 10), 20-point FFT x exp(-j pi m b); L-STF tone bins (+-1..+-6)
       divided by the 802.11 L-STF symbols; template = rho_b^2-weighted mean over blocks; slope theta from adjacent tone
       products of the template, slope + global phase removed, scale = mean tone power; the same rotation / scale on
       every block; innovation = block - template, tone bins divided by the template (eps 0.05)
       D_T (78) template features, D_E (768) innovation features, D = both (846)
  S_C  f_hat (kHz), cos / sin of C's theta;  S_D  f_hat, cos / sin of D's theta, mean rho
CFO removal: lag-20 and lag-80 autocorrelation phases, weighted by their normalised correlation magnitudes, no threshold.
Test conditions: unchanged; zero-padded shift tau 4 / 8 / 16 (random sign, power renormalised); cyclic shift 4 / 8 / 16;
real window states from resync_eval.estimate and the lag-20 snr0 recomputed locally.
Self-checks (stop on failure, nothing else is printed): S1 A reproduces proxy_detrend raw 80.83 / 75.94 (|diff| <= 0.01);
S2 CR window-state shares vs fsrB 71.6 / 11.8 / 9.1 / 7.5 (|diff| <= 0.5); S3 mean |sum of the 10 unit adjacent tone
products| / 10 >= 0.5 on aligned good training windows after the L-STF symbol division; S4 C's features change
<= 1e-6 under a cyclic shift of the CFO-removed waveform.
usage: python3 exp45_m0.py --pkl ~/../ManyRx.pkl.zip --out results/4090/day_1203/exp45_m0.json
"""
import argparse
import json
import os
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import resync_eval as rse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pkl", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
T0 = time.time()
FS = 25e6
LAM = 0.01
NAT = rse.RX_NAMES            # authors' (numeric) receiver order; fold r tests NAT[8r:8r+8]
SETS = {"CR": (0, 1), "CRD": (2, 3)}
TAUS = (4, 8, 16)
L = []


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def out(msg=""):
    print(msg, flush=True)
    L.append(msg)


# ---------------------------------------------------------------- data (exactly as proxy_detrend.py)
zf = zipfile.ZipFile(os.path.expanduser(a.pkl))
ds = pickle.load(zf.open("ManyRx.pkl"))
ei = list(ds["equalized_list"]).index(0)
lex = [str(x) for x in ds["rx_list"]]
keys, Zl = [], []
for ri, name in enumerate(lex):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds["data"][t][ri][d][ei])[:100]
            if not len(x):
                continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            z /= np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
            keys.append((name, d, t))
            Zl.append(z)
del ds
OFF = np.cumsum([0] + [len(z) for z in Zl])
Z = np.concatenate(Zl)
del Zl
N = len(Z)
KN = np.concatenate([np.full(len(range(OFF[i], OFF[i + 1])), i) for i in range(len(keys))])
RXN = np.array([keys[i][0] for i in KN])
DAY = np.array([keys[i][1] for i in KN])
Y = np.array([keys[i][2] for i in KN])
log(f"loaded {len(keys)} units, {N} packets")

# training indices: same random stream and order as proxy_detrend.py
rng = np.random.default_rng(0)
TR, TE = {}, {}
for r in range(4):
    test = set(NAT[r * 8:(r + 1) * 8])
    train = [n for n in NAT if n not in test]
    idx = []
    for i, (n, d, t) in enumerate(keys):
        if n in train and d < 2:
            ln = OFF[i + 1] - OFF[i]
            k = rng.permutation(ln)[:int(round(0.7 * ln))]
            idx.append(OFF[i] + k)
    TR[r] = np.concatenate(idx)
    for st, days in SETS.items():
        TE[(r, st)] = np.where(np.isin(RXN, list(test)) & np.isin(DAY, days))[0]


# ---------------------------------------------------------------- features
def feat_A(z):
    return (10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0) ** 2 + 1e-12)).astype(np.float32)


NN = np.arange(256)


def cfo_remove(z):
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    r20 = np.abs(c20) / np.sqrt((np.abs(z[:, :-20]) ** 2).sum(1) * (np.abs(z[:, 20:]) ** 2).sum(1) + 1e-300)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    r80 = np.abs(c80) / np.sqrt((np.abs(z[:, :-80]) ** 2).sum(1) * (np.abs(z[:, 80:]) ** 2).sum(1) + 1e-300)
    om = (r20 * np.angle(c20) / 20 + r80 * np.angle(c80) / 80) / (r20 + r80 + 1e-12)
    return z * np.exp(-1j * om[:, None] * NN), om * FS / (2 * np.pi) / 1e3


IB = np.arange(128 - 84, 128 + 85)          # shifted indices of k = -84..84


def feat_spec(zc, normalize):
    W = np.fft.fftshift(np.fft.fft(zc, axis=1), axes=1)[:, IB]
    P = W[:, 1:] * np.conj(W[:, :-1])
    th = np.angle(P.sum(1))
    if normalize:
        P = P * np.exp(-1j * th)[:, None]
    U = P / (np.abs(P) + 1e-3 * np.abs(P).mean(1, keepdims=True))
    pw = np.abs(W) ** 2
    lp = np.log10(pw / pw.mean(1, keepdims=True) + 1e-6)
    return np.concatenate([U.real, U.imag, lp[:, 1:] - lp[:, :-1]], 1), th


# 802.11a L-STF: subcarrier -> sign of (1 + j) * sqrt(13/6)
STF_SIGN = {-24: 1, -20: -1, -16: 1, -12: -1, -8: -1, -4: 1, 4: -1, 8: -1, 12: 1, 16: 1, 20: 1, 24: 1}
FM = np.array([m if m < 10 else m - 20 for m in range(20)])              # frequency index of 20-point bin m
TONE = np.array([m for m in range(20) if 1 <= abs(FM[m]) <= 6])         # 12 tone bins
NONT = np.array([m for m in range(20) if m not in TONE])                # DC + 7 out-of-band bins
FAC = np.ones(20, complex)
for m in TONE:
    FAC[m] = STF_SIGN[4 * FM[m]] * (1 - 1j) / 2                         # 1 / X_m up to the common sqrt(13/6)
MB = {f: m for m, f in enumerate(FM)}
PAIRS = [(MB[f], MB[f + 1]) for f in list(range(-6, -1)) + list(range(1, 6))]   # 10 adjacent tone pairs
PA, PB = np.array([p[0] for p in PAIRS]), np.array([p[1] for p in PAIRS])
BS = 10 * np.arange(24)
BIDX = BS[:, None] + np.arange(20)
COMP = np.exp(-1j * np.pi * np.arange(20)[None, :] * np.arange(24)[:, None])   # (24, 20)
RS = np.array([s if s + 40 <= 256 else s - 20 for s in BS])


def grid_parts(zc):
    G = np.fft.fft(zc[:, BIDX], axis=2) * COMP[None]                 # (n, 24, 20)
    a0 = zc[:, RS[:, None] + np.arange(20)]
    a1 = zc[:, RS[:, None] + 20 + np.arange(20)]
    rho = np.abs((a1 * np.conj(a0)).sum(2)) / np.sqrt((np.abs(a0) ** 2).sum(2) * (np.abs(a1) ** 2).sum(2) + 1e-300)
    w = rho ** 2
    Gt = G * FAC[None, None, :]
    Tt = (w[:, :, None] * Gt).sum(1) / (w.sum(1)[:, None] + 1e-12)
    return Gt, Tt, rho


def feat_grid(zc):
    Gt, Tt, rho = grid_parts(zc)
    Q = (Tt[:, PB] * np.conj(Tt[:, PA])).sum(1)
    th = np.angle(Q)
    rot = np.exp(-1j * th[:, None] * FM[None, :])
    Th = Tt * rot
    ph0 = np.angle(Th[:, TONE].sum(1))
    sc = np.sqrt((np.abs(Th[:, TONE]) ** 2).mean(1)) + 1e-12
    g = np.exp(-1j * ph0)[:, None] / sc[:, None]
    Th = Th * g
    Gh = Gt * rot[:, None, :] * g[:, None, :]
    E = Gh - Th[:, None, :]
    pr = Th[:, PB] * np.conj(Th[:, PA])
    lr = np.log(np.abs(Th[:, PB]) ** 2 + 1e-6) - np.log(np.abs(Th[:, PA]) ** 2 + 1e-6)
    up = pr / (np.abs(pr) + 1e-6)
    FT = np.concatenate([Th.real, Th.imag, lr, up.real, up.imag, np.log(np.abs(Th[:, NONT]) ** 2 + 1e-6)], 1)   # 78
    Ec = E[:, :, TONE] * np.conj(Th[:, None, TONE]) / (np.abs(Th[:, None, TONE]) ** 2 + 0.05)
    n = len(zc)
    FE = np.concatenate([Ec.real.reshape(n, -1), Ec.imag.reshape(n, -1),
                         np.log(np.abs(E[:, :, NONT]) ** 2 + 1e-4).reshape(n, -1)], 1)                       # 768
    return FT, FE, th, rho.mean(1)


def all_feats(z, chunk=8192):
    """dict of float32 feature arrays for the packets z (n, 256)"""
    parts = {k: [] for k in ("A", "B", "C", "DT", "DE", "SC", "SD")}
    for i in range(0, len(z), chunk):
        zz = z[i:i + chunk]
        parts["A"].append(feat_A(zz))
        zc, fk = cfo_remove(zz)
        fb, _ = feat_spec(zc, False)
        fc, thc = feat_spec(zc, True)
        ft, fe, thd, rm = feat_grid(zc)
        parts["B"].append(fb.astype(np.float32))
        parts["C"].append(fc.astype(np.float32))
        parts["DT"].append(ft.astype(np.float32))
        parts["DE"].append(fe.astype(np.float32))
        parts["SC"].append(np.stack([fk, np.cos(thc), np.sin(thc)], 1).astype(np.float32))
        parts["SD"].append(np.stack([fk, np.cos(thd), np.sin(thd), rm], 1).astype(np.float32))
    F = {k: np.concatenate(v) for k, v in parts.items()}
    F["D"] = np.concatenate([F["DT"], F["DE"]], 1)
    F["C+S"] = np.concatenate([F["C"], F["SC"]], 1)
    F["D+S"] = np.concatenate([F["D"], F["SD"]], 1)
    return F


def audit_feats(z):
    zc, fk = cfo_remove(z)
    W = np.fft.fftshift(np.fft.fft(zc, axis=1), axes=1)
    pw = np.abs(W) ** 2
    pw = pw / pw.mean(1, keepdims=True)
    dc = np.log10(pw[:, [127, 128, 129]] + 1e-8)
    kk = np.arange(256) - 128
    segs = []
    for side in (1, -1):
        ks = np.arange(86, 128 + (side < 0))          # |k| 86..127 (positive), 86..128 (negative)
        for part in np.array_split(ks, 4):
            segs.append(np.log10(pw[:, np.isin(kk, side * part)].mean(1) + 1e-8))
    return {"DC": dc.astype(np.float32), "OOB": np.stack(segs, 1).astype(np.float32),
            "CFO": fk[:, None].astype(np.float32), "A": feat_A(z)}


# ---------------------------------------------------------------- LDA (as proxy_detrend.py)
def lda_fit(F, y, lam=LAM):
    # a class with no training rows (possible only in the no-L-STF audit) gets the overall mean
    mu = np.stack([F[y == c].mean(0) if (y == c).any() else F.mean(0) for c in range(10)])
    Rr = F - mu[y]
    S = Rr.T @ Rr / len(F)
    S += lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    Wt = np.linalg.solve(S, mu.T)
    return Wt, -0.5 * (mu * Wt.T).sum(1)


class Model:
    def __init__(self, F, y, std):
        self.std = std
        if std:
            F = F.astype(np.float64)
            self.m, self.s = F.mean(0), F.std(0) + 1e-8
            F = (F - self.m) / self.s
        self.W, self.b = lda_fit(F, y)

    def pred(self, F):
        if self.std:
            F = (F.astype(np.float64) - self.m) / self.s
        return (F @ self.W + self.b).argmax(1)


def zshift(z, s):
    o = np.zeros_like(z)
    for v in np.unique(s):
        m = s == v
        if v > 0:
            o[m, v:] = z[m, :-v]
        else:
            o[m, :v] = z[m, -v:]
    return o / np.sqrt((np.abs(o) ** 2).mean(1, keepdims=True))


def cshift(z, s):
    o = np.empty_like(z)
    for v in np.unique(s):
        m = s == v
        o[m] = np.roll(z[m], v, axis=1)
    return o


# ---------------------------------------------------------------- S1: A reproduces proxy_detrend raw
FA = np.concatenate([feat_A(Z[i:i + 16384]) for i in range(0, N, 16384)])
accA = {st: [] for st in SETS}
for r in range(4):
    m = Model(FA[TR[r]], Y[TR[r]], std=False)
    for st in SETS:
        accA[st].append(100 * (m.pred(FA[TE[(r, st)]]) == Y[TE[(r, st)]]).mean())
s1 = {st: float(np.mean(v)) for st, v in accA.items()}
out(f"S1  A raw 4-fold mean CR {s1['CR']:.4f} CRD {s1['CRD']:.4f} (proxy_detrend 80.83 / 75.94)")
assert abs(s1["CR"] - 80.83) <= 0.01 and abs(s1["CRD"] - 75.94) <= 0.01, "S1 failed: stop"
del FA

# ---------------------------------------------------------------- window states (all packets)
est = {"cls": [], "D": [], "snr0": []}
for i in range(0, N, 16384):
    e = rse.estimate(Z[i:i + 16384])
    est["cls"].append(e["cls"])
    est["D"].append(e["D"])
    est["snr0"].append(rse.lag20_snr(Z[i:i + 16384], same_pairs=True))
CLS, DD, SNR = (np.concatenate(est[k]) for k in ("cls", "D", "snr0"))
BAD = SNR < 10
ST4 = np.where(BAD, 3, np.where(CLS == 0, 0, np.where(DD > 0, 1, 2)))            # S2 definition (12-03 exploration)
ST5 = np.where(CLS == 2, 4, np.where(BAD, 3, np.where(CLS == 0, 0, np.where(DD > 0, 1, 2))))
S5N = ["aligned", "late", "truncated", "weak (STF found)", "no L-STF"]
cr_all = np.concatenate([TE[(r, "CR")] for r in range(4)])
sh = [100 * np.mean(ST4[cr_all] == s) for s in range(4)]
out(f"S2  CR state shares aligned {sh[0]:.2f} late {sh[1]:.2f} truncated {sh[2]:.2f} bad {sh[3]:.2f} (fsrB 71.6 / 11.8 / 9.1 / 7.5)")
assert all(abs(x - y) <= 0.5 for x, y in zip(sh, (71.6, 11.8, 9.1, 7.5))), "S2 failed: stop"

# ---------------------------------------------------------------- S3: L-STF symbol table
good = np.where((ST4 == 0) & (DAY < 2) & ~np.isin(RXN, NAT[:8]))[0][:20000]
zc, _ = cfo_remove(Z[good])
Gt, Tt, _ = grid_parts(zc)
u = Tt[:, PB] * np.conj(Tt[:, PA])
s3 = float((np.abs((u / (np.abs(u) + 1e-12)).sum(1)) / len(PAIRS)).mean())
Tn = Tt / FAC[None, :]
un = Tn[:, PB] * np.conj(Tn[:, PA])
s3n = float((np.abs((un / (np.abs(un) + 1e-12)).sum(1)) / len(PAIRS)).mean())
out(f"S3  mean |sum of unit adjacent tone products| / 10 on {len(good)} aligned good windows: {s3:.3f} with the L-STF symbol "
    f"division, {s3n:.3f} without (need >= 0.5 with)")
assert s3 >= 0.5, "S3 failed: stop"

# ---------------------------------------------------------------- S4: C exactly invariant to a cyclic shift
zc, _ = cfo_remove(Z[good[:3000]])
fc0, _ = feat_spec(zc, True)
s4 = max(float(np.abs(feat_spec(np.roll(zc, t, axis=1), True)[0] - fc0).max()) for t in (4, -8, 16))
out(f"S4  C max |feature change| under cyclic shifts 4 / -8 / 16 of the CFO-removed waveform: {s4:.2e} (need <= 1e-6)")
assert s4 <= 1e-6, "S4 failed: stop"
log("self-checks passed")

# ---------------------------------------------------------------- features of every packet
F = {}
for i in range(0, N, 16384):
    f = all_feats(Z[i:i + 16384])
    for k, v in f.items():
        F.setdefault(k, []).append(v)
F = {k: np.concatenate(v) for k, v in F.items()}
F["A_raw"] = F.pop("A")
F["A_z"] = F["A_raw"]
log("features: " + ", ".join(f"{k} {v.shape[1]}" for k, v in F.items()))
REPS = ["A_raw", "A_z", "B", "C", "D", "D_T", "D_E", "S_C", "S_D", "C+S", "D+S"]
FKEY = {"D_T": "DT", "D_E": "DE", "S_C": "SC", "S_D": "SD"}
SHIFT_REPS = ["A_raw", "B", "C", "D", "D_T", "D_E", "C+S", "D+S"]

# ---------------------------------------------------------------- fits and evaluation
R = {"self_check": dict(S1=s1, S2=sh, S3=dict(with_division=s3, without=s3n), S4=s4)}
acc = {}          # (rep, set, cond) -> list over folds
state_acc = {}    # (rep, set, state) -> [correct, total]
aud = {}
for r in range(4):
    tr = TR[r]
    M = {rep: Model(F[FKEY.get(rep, rep)][tr], Y[tr], std=(rep != "A_raw")) for rep in REPS}
    for st in SETS:
        te = TE[(r, st)]
        yt = Y[te]
        for rep in REPS:
            p = M[rep].pred(F[FKEY.get(rep, rep)][te])
            acc.setdefault((rep, st, "orig"), []).append(100 * (p == yt).mean())
            for s in range(5):
                mm = ST5[te] == s
                c = state_acc.setdefault((rep, st, s), [0, 0])
                c[0] += int((p[mm] == yt[mm]).sum())
                c[1] += int(mm.sum())
        g = np.random.default_rng(1000 + r)
        for tau in TAUS:
            sg = g.choice([-1, 1], size=len(te)) * tau
            for kind, fn in (("z", zshift), ("c", cshift)):
                Fs = all_feats(fn(Z[te], sg))
                Fs["A_raw"] = Fs.pop("A")
                for rep in SHIFT_REPS:
                    p = M[rep].pred(Fs[FKEY.get(rep, rep)])
                    acc.setdefault((rep, st, f"{kind}{tau}"), []).append(100 * (p == yt).mean())
    # audit (b): train and test on no-L-STF windows only
    trn = tr[CLS[tr] == 2]
    Atr = audit_feats(Z[trn])
    for st in SETS:
        te = TE[(r, st)]
        ten = te[CLS[te] == 2]
        Ate = audit_feats(Z[ten])
        for grp in ("DC", "OOB", "CFO", "A"):
            mdl = Model(Atr[grp], Y[trn], std=True)
            c = aud.setdefault((grp, st), [0, 0, 0])
            c[0] += int((mdl.pred(Ate[grp]) == Y[ten]).sum())
            c[1] += len(ten)
            c[2] += len(trn) if st == "CR" else 0
    log(f"fold {r} done")


def A(rep, st, cond):
    return float(np.mean(acc[(rep, st, cond)]))


# ---------------------------------------------------------------- report
out("\n== unchanged test windows, 4-fold mean accuracy (%)")
out("   rep      CR      CRD    | per fold CR / CRD")
for rep in REPS:
    out(f"   {rep:6s} {A(rep, 'CR', 'orig'):6.2f}  {A(rep, 'CRD', 'orig'):6.2f}  | "
        + " ".join(f"{x:.1f}" for x in acc[(rep, 'CR', 'orig')]) + " / " + " ".join(f"{x:.1f}" for x in acc[(rep, 'CRD', 'orig')]))
for kind, nm in (("z", "zero-padded shift"), ("c", "cyclic shift")):
    out(f"\n== {nm}: accuracy (drop from unchanged), tau = 4 / 8 / 16")
    for st in SETS:
        for rep in SHIFT_REPS:
            o = A(rep, st, "orig")
            out(f"   {st:3s} {rep:6s} " + "  ".join(f"{A(rep, st, f'{kind}{t}'):6.2f} ({o - A(rep, st, f'{kind}{t}'):+6.2f})" for t in TAUS))
drop = {(rep, st): A(rep, st, "orig") - A(rep, st, "z16") for rep in SHIFT_REPS for st in SETS}

out("\n== verdicts (registered)")
k1i = all(A("C", st, "orig") >= A("B", st, "orig") - 1.0 for st in SETS)
testable = all(drop[("B", st)] >= 5.0 for st in SETS)
k1ii = all(drop[("C", st)] <= drop[("B", st)] / 3 for st in SETS) if testable else None
out(f"   K1 (i) C >= B - 1.0: CR {A('C', 'CR', 'orig'):.2f} vs {A('B', 'CR', 'orig'):.2f}, CRD {A('C', 'CRD', 'orig'):.2f} vs "
    f"{A('B', 'CRD', 'orig'):.2f} -> {'holds' if k1i else 'fails'}")
out(f"   K1 (ii) zero-padded tau 16 drop C <= B / 3: CR {drop[('C', 'CR')]:.2f} vs {drop[('B', 'CR')]:.2f}, CRD "
    f"{drop[('C', 'CRD')]:.2f} vs {drop[('B', 'CRD')]:.2f} -> "
    + ("not testable (B drops < 5)" if k1ii is None else "holds" if k1ii else "fails"))
v1 = ("whole-window normalisation holds under the linear probe" if (k1i and k1ii) else
      "not testable" if (k1i and k1ii is None) else "whole-window normalisation not confirmed")
out(f"   K1 verdict: {v1}")
k2 = all(A("D", st, "orig") >= A("C", st, "orig") - 1.0 for st in SETS)
out(f"   K2 D >= C - 1.0: CR {A('D', 'CR', 'orig'):.2f} vs {A('C', 'CR', 'orig'):.2f}, CRD {A('D', 'CRD', 'orig'):.2f} vs "
    f"{A('C', 'CRD', 'orig'):.2f} -> {'holds: M1 input = period grid' if k2 else 'fails: M1 input = C (whole-window canonical spectrum)'}")
k3 = all(drop[("D", st)] <= drop[("B", st)] / 3 for st in SETS)
out(f"   K3 zero-padded tau 16 drop D <= B / 3: CR {drop[('D', 'CR')]:.2f} vs {drop[('B', 'CR')]:.2f}, CRD "
    f"{drop[('D', 'CRD')]:.2f} vs {drop[('B', 'CRD')]:.2f} -> {'holds' if k3 else 'fails: the grid arm of M1 gets shift augmentation'}")

out("\n== real window states (4 folds pooled), accuracy (%); n per state")
for st in SETS:
    n = [state_acc[("A_raw", st, s)][1] for s in range(5)]
    out(f"   {st}: n " + ", ".join(f"{S5N[s]} {n[s]}" for s in range(5)))
    for rep in REPS:
        out(f"     {rep:6s} " + "  ".join(f"{100 * state_acc[(rep, st, s)][0] / max(state_acc[(rep, st, s)][1], 1):6.2f}" for s in range(5)))
out("\n== audit (b): trained and tested on no-L-STF windows only (4 folds pooled)")
for grp in ("DC", "OOB", "CFO", "A"):
    out(f"   {grp:4s} CR {100 * aud[(grp, 'CR')][0] / aud[(grp, 'CR')][1]:6.2f}  CRD {100 * aud[(grp, 'CRD')][0] / aud[(grp, 'CRD')][1]:6.2f}"
        f"  (test n {aud[(grp, 'CR')][1]} / {aud[(grp, 'CRD')][1]}, train n summed over folds {aud[(grp, 'CR')][2]})")
out("   chance level 10 %")

R.update(acc={"|".join(k): v for k, v in acc.items()},
         state_acc={f"{k[0]}|{k[1]}|{S5N[k[2]]}": v for k, v in state_acc.items()},
         audit={f"{k[0]}|{k[1]}": v for k, v in aud.items()},
         verdicts=dict(K1_i=k1i, K1_ii=k1ii, K1=v1, K2=k2, K3=k3), args=vars(a),
         md5=dict(script=__import__("hashlib").md5(open(__file__, "rb").read()).hexdigest()))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(R, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
log(f"-> {a.out}")
