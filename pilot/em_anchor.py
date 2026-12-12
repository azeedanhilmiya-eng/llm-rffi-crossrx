"""em_anchor.py (2026-12-08, experiment 98; user "做离线检验"). Session-wise re-estimation of every device's CFO anchor
from an UNLABELED batch of windows of one test session (one receiver, one capture), jointly with the waveform network's
posterior. No labels, no retraining; numpy only.

Model of one session: window i of device c has CFO estimate  w_i ~ (1 - eps) N(mu_c, s_i^2) + eps U(-W, W);
mu_c = mu0_c + delta_c with a bounded drift |delta_c| <= D (uniform prior); class prior uniform.
  s_i  = sig(s) of cfo_shrink (the estimator spread vs the window's lag-20 periodicity SNR, calibrated on training windows);
  mu0  = training anchors (median training CFO per class);  D = the drift bound of experiment 93's rule.
EM (10 iterations), started from experiment 93's evidence (box of half-width D around mu0):
  E: post_ic ∝ p_w(c | x_i) * L_c(w_i)
  M: mu_c = weighted median of w_i with weights post_ic * v_ic / s_i^2, clipped to [mu0_c - D, mu0_c + D]
     (v_ic = probability that w_i comes from the Gaussian component, not the eps tail); a class with total weight below
     1e-6 keeps its previous anchor.
  after the first M step: L_c(w) = (1 - eps) N(w; mu_c, s_i^2) + eps / (2 W).
Final score: log p_w + log L_c at the last anchors.
"""
import math

import numpy as np

EPS = 0.05
W_KHZ = 625.0
ITERS = 10
_erf = np.vectorize(math.erf, otypes=[np.float64])


def _box(w, sig, mu, D):
    u = w[:, None] - mu[None]
    s2 = sig[:, None] * math.sqrt(2)
    return np.maximum(0.5 * (_erf((u + D) / s2) - _erf((u - D) / s2)) / (2 * D), 1e-300)


def _gauss(w, sig, mu):
    u = (w[:, None] - mu[None]) / sig[:, None]
    return np.exp(-0.5 * u * u) / (math.sqrt(2 * math.pi) * sig[:, None])


def _wmedian(x, wt):
    o = np.argsort(x)
    c = np.cumsum(wt[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def _softmax(a):
    a = a - a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


def box_score(lp, w, sig, mu0, D, eps=EPS, W=W_KHZ):
    """experiment 93-style evidence (train anchors, drift box) with per-window sig; for reference"""
    return lp + np.log((1 - eps) * _box(w, sig, mu0, D) + eps / (2 * W))


def em_score(lp, w, sig, mu0, D, eps=EPS, W=W_KHZ, iters=ITERS, est_idx=None):
    """lp (n, C) log p_w, w / sig (n,) kHz -> (final scores (n, C), anchors (C,)); est_idx: windows used to estimate the
    anchors (default all); the final scores are computed for all n windows"""
    idx = np.arange(len(w)) if est_idx is None else np.asarray(est_idx)
    mu = mu0.astype(np.float64).copy()
    lik = (1 - eps) * _box(w, sig, mu0, D) + eps / (2 * W)
    for _ in range(iters):
        post = _softmax(lp[idx] + np.log(lik[idx]))
        g = (1 - eps) * _gauss(w[idx], sig[idx], mu)
        v = g / (g + eps / (2 * W))
        for c in range(len(mu)):
            wt = post[:, c] * v[:, c] / sig[idx] ** 2
            if wt.sum() > 1e-6:
                mu[c] = float(np.clip(_wmedian(w[idx], wt), mu0[c] - D, mu0[c] + D))
        lik = (1 - eps) * _gauss(w, sig, mu) + eps / (2 * W)
    return lp + np.log(np.maximum(lik, 1e-300)), mu
