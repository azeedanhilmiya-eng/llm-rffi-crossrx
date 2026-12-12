"""dmc.py (2026-12-08, experiment 91): drift-marginalised CFO evidence with a heavy tail, shared by the WiFi_RFFI
(offline) and WiSig (server) evaluations. numpy only (math.erf vectorised; no scipy needed).

  l_f(c) = log[ (1 - eps) * (Phi((w - mu_c + D) / s) - Phi((w - mu_c - D) / s)) / (2 D) + eps / (2 W) ]

Rules fixed before computing (千问实验记录.md, experiment 91): W = 625 kHz, eps = 0.05, D = max(D_train, 5 ppm x carrier);
mu_c = median CFO of class c over the training windows; s = RMS over (training unit, class) groups of 1.4826 x MAD;
D_train = 95th percentile over (training unit, class) of |median_group - mu_c| (0 with one training unit).
"""
import math

import numpy as np

FS = 25e6
W_KHZ = 625.0
EPS = 0.05
PPM = 5.0

_erf = np.vectorize(math.erf, otypes=[np.float64])


def cfo_khz(z):
    """v2 CFO (kHz) of complex windows z (n, 256): coarse lag-20, fine lag-80 unwrapped by the coarse value"""
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    k = np.round((80 * np.angle(c20) / 20 - np.angle(c80)) / (2 * np.pi))
    return (np.angle(c80) + 2 * np.pi * k) / 80 * FS / (2 * np.pi) / 1e3


def fit(w, y, unit, n_cls, carrier_hz):
    """training CFOs w (kHz), labels y, training-unit ids -> dict(mu, s, D, D_train, D_prior)"""
    mu = np.array([np.median(w[y == c]) for c in range(n_cls)])
    mads, devs = [], []
    for u in np.unique(unit):
        for c in range(n_cls):
            g = w[(unit == u) & (y == c)]
            if len(g) < 5:
                continue
            m = np.median(g)
            mads.append(1.4826 * np.median(np.abs(g - m)))
            devs.append(abs(m - mu[c]))
    s = float(np.sqrt(np.mean(np.square(mads))))
    d_train = float(np.percentile(devs, 95)) if len(np.unique(unit)) > 1 else 0.0
    d_prior = PPM * 1e-6 * carrier_hz / 1e3
    return dict(mu=mu, s=max(s, 1e-3), D=max(d_train, d_prior), D_train=d_train, D_prior=d_prior)


def evidence(w, P, eps=EPS, D=None, W=W_KHZ):
    """(n,) test CFOs -> (n, C) log evidence; P from fit(); D overrides P['D'] (sensitivity only)"""
    D = P["D"] if D is None else D
    u = w[:, None] - P["mu"][None]
    a = (u + D) / (P["s"] * math.sqrt(2))
    b = (u - D) / (P["s"] * math.sqrt(2))
    box = 0.5 * (_erf(a) - _erf(b)) / (2 * D)
    return np.log((1 - eps) * box + eps / (2 * W))
