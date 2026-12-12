"""dmc2.py (2026-12-08, experiment 92): heavy-tailed DMC with a PER-WINDOW CFO noise level (dmc.py used one pooled s,
which WiSig's noisy B210 windows inflated to 57.7 kHz and made the evidence flat).

Per window i:  w_i = v2 CFO (kHz, as dmc.py);  rho_i = |c80| / sqrt(P_a P_b) over the same 176 lag-80 pairs;
  SNR_i = rho_i / (1 - rho_i);  c_i = (FS / 2 pi / 1e3) / (80 sqrt(176 SNR_i))   (Moose-type CFO std, kHz);
  s_i = kappa * c_i, kappa fitted on the TRAINING windows only: kappa = median(|w - median of its (unit, class)| / c) / 0.6745.
  l_f(c) = log[ (1 - eps) * (Phi((w - mu_c + D) / s_i) - Phi((w - mu_c - D) / s_i)) / (2 D) + eps / (2 W) ]
Other rules unchanged from experiment 91: W = 625 kHz, eps = 0.05, D = max(D_train, 5 ppm x carrier), mu_c = median
training CFO of class c, D_train = 95th percentile over (training unit, class) of |group median - mu_c| (0 with one unit).
"""
import math

import numpy as np

FS = 25e6
W_KHZ = 625.0
EPS = 0.05
PPM = 5.0
NPAIR = 176

_erf = np.vectorize(math.erf, otypes=[np.float64])


def cfo_and_crlb(z):
    """complex windows z (n, 256) -> (CFO kHz, Moose-type CFO std kHz)"""
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    k = np.round((80 * np.angle(c20) / 20 - np.angle(c80)) / (2 * np.pi))
    w = (np.angle(c80) + 2 * np.pi * k) / 80 * FS / (2 * np.pi) / 1e3
    rho = np.abs(c80) / np.sqrt((np.abs(z[:, 80:]) ** 2).sum(1) * (np.abs(z[:, :-80]) ** 2).sum(1) + 1e-300)
    rho = np.clip(rho, 1e-3, 1 - 1e-6)
    snr = rho / (1 - rho)
    c = FS / (2 * np.pi) / 1e3 / (80 * np.sqrt(NPAIR * snr))
    return w, c


def fit(w, c, y, unit, n_cls, carrier_hz):
    mu = np.array([np.median(w[y == k]) for k in range(n_cls)])
    ratios, devs = [], []
    for u in np.unique(unit):
        for k in range(n_cls):
            m = (unit == u) & (y == k)
            if m.sum() < 5:
                continue
            g = w[m]
            med = np.median(g)
            ratios.append(np.abs(g - med) / c[m])
            devs.append(abs(med - mu[k]))
    kappa = float(np.median(np.concatenate(ratios)) / 0.6745)
    d_train = float(np.percentile(devs, 95)) if len(np.unique(unit)) > 1 else 0.0
    d_prior = PPM * 1e-6 * carrier_hz / 1e3
    return dict(mu=mu, kappa=kappa, D=max(d_train, d_prior), D_train=d_train, D_prior=d_prior)


def evidence(w, c, P, eps=EPS, W=W_KHZ):
    D = P["D"]
    s = np.maximum(P["kappa"] * c, 1e-3)[:, None]
    u = w[:, None] - P["mu"][None]
    box = 0.5 * (_erf((u + D) / (s * math.sqrt(2))) - _erf((u - D) / (s * math.sqrt(2)))) / (2 * D)
    return np.log((1 - eps) * box + eps / (2 * W))
