"""dmc_h.py (2026-12-08, experiment 100; user "继续改进模型"). Hierarchical drift model for the CFO evidence.

Experiment 96 traced the remaining WiSig loss of B2 + DMC to transmitter pairs whose CFOs differ by ~5 kHz: the uniform
drift box of half-width D_train (~4.5 kHz) is too coarse to separate them. Here the drift is split into the parts the
training data can identify (empirical Bayes, robust estimates on the TRAINING windows only):

  w_i = mu_c + o_u + d_uc + e_i
    o_u  ~ N(0, tau_rx^2)   common offset of a capture unit (receiver x day: receiver LO + session), shared by all devices;
    d_uc ~ N(0, tau_c^2)    device-specific drift of class c between units;
    e_i  ~ N(0, s_i^2)      per-window estimation noise, s_i = sig(s) of cfo_shrink (window's lag-20 periodicity SNR).
  Estimates: m_uc = median CFO of (unit, class); mu_c = median_u m_uc; r_uc = m_uc - mu_c; o_u = median_c r_uc;
  d_uc = r_uc - o_u; tau_rx = 1.4826 MAD_u(o_u); tau_c = max(1.4826 MAD_u(d_uc), 0.2 kHz).
  Evidence: l_f(c) = log[ (1 - eps) N(w; mu_c, tau_rx^2 + tau_c^2 + s_i^2) + eps / (2 W) ],  eps = 0.05, W = 625 kHz.
Applies only when the training data have >= 4 units (else tau's are not identifiable): then the caller keeps experiment
93's drift box (D_prior = 5 ppm x carrier), i.e. the single-receiver protocol of WiFi_RFFI is unchanged by construction.
"""
import math

import numpy as np

EPS = 0.05
W_KHZ = 625.0
MIN_UNITS = 4
TAU_MIN = 0.2


def fit(w, y, unit, n_cls):
    """training CFO (kHz), labels, unit ids -> dict(mu, tau_rx, tau_c, n_units) or None if < MIN_UNITS units"""
    units = np.unique(unit)
    if len(units) < MIN_UNITS:
        return None
    m = np.full((len(units), n_cls), np.nan)
    for a, u in enumerate(units):
        for c in range(n_cls):
            g = w[(unit == u) & (y == c)]
            if len(g) >= 5:
                m[a, c] = np.median(g)
    mu = np.nanmedian(m, 0)
    r = m - mu[None]
    o = np.nanmedian(r, 1)
    d = r - o[:, None]
    mad = lambda v: 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))
    tau_rx = float(mad(o))
    tau_c = np.array([max(mad(d[:, c]), TAU_MIN) for c in range(n_cls)])
    return dict(mu=mu, tau_rx=tau_rx, tau_c=tau_c, n_units=len(units))


def evidence(w, s, H, eps=EPS, W=W_KHZ):
    """w, s (n,) kHz -> (n, C) log evidence"""
    var = H["tau_rx"] ** 2 + H["tau_c"][None] ** 2 + s[:, None] ** 2
    g = np.exp(-0.5 * (w[:, None] - H["mu"][None]) ** 2 / var) / np.sqrt(2 * math.pi * var)
    return np.log((1 - eps) * g + eps / (2 * W))
