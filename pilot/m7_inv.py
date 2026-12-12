"""m7_inv.py (2026-12-10, experiment 110; user "做成模块"). M7, the invariant band-evidence path. numpy only.

Frozen definition (diagnostics 114b / 115, registered before the blind test):
  front end   the window is derotated by its own CFO estimate (cfo_shrink.feats, v2; cfo_shrink.derotate) and scaled to
              unit power;
  bands       256-bin spectrum fftshift(fft(z)) / 16; 31 bands, band j = bins 8j .. 8j+15 (1.56 MHz, half overlapping);
  features    per band 45 numbers that do not change with the carrier phase or with a timing offset (a linear phase over
              the bins): 16 log-magnitudes log(|Z| + 1e-3) minus their mean; the band's mean log-magnitude minus the
              in-band (|k| <= 83) mean; cos and sin of the phase second difference of neighbouring bins (14 each);
  evidence    one linear discriminant per band (shared covariance, ridge 1e-2 x trace / p, equal priors) fitted in closed
              form on the training windows; the bands' log-posteriors are averaged and renormalised;
  fusion      log(p_net + 1e-6) + a * evidence, a = 1. The network is trained as usual and is not changed by M7.
The keyword arguments below exist for the ablations of experiment 110 only; the defaults are the module.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfo_shrink as CS  # noqa: E402

NT = 31
INBAND = np.abs(np.arange(-128, 128)) <= 83
GROUPS = {"mag": slice(0, 16), "lev": slice(16, 17), "ph2": slice(17, 45), "ph1": slice(45, 75)}


def band_features(z, derot=True):
    """complex windows (n, 256) -> (n, 31, 75) float32: columns 0..44 are the module's features (mag, lev, ph2); columns
    45..74 are the phase FIRST differences (cos, sin; 15 each), used only by an ablation"""
    z = np.asarray(z, np.complex128)
    if derot:
        z = CS.derotate(z, CS.feats(z)[0])
    z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0
    mag = np.log(np.abs(Z) + 1e-3)
    ref = mag[:, INBAND].mean(1, keepdims=True)
    d = Z[:, :-1] * np.conj(Z[:, 1:])
    e = d[:, :-1] * np.conj(d[:, 1:])
    e = e / (np.abs(e) + 1e-9)
    d1 = d / (np.abs(d) + 1e-9)
    F = np.empty((len(z), NT, 75), np.float32)
    for j in range(NT):
        a = mag[:, 8 * j:8 * j + 16]
        F[:, j, :16] = a - a.mean(1, keepdims=True)
        F[:, j, 16] = a.mean(1) - ref[:, 0]
        F[:, j, 17:31] = e[:, 8 * j:8 * j + 14].real
        F[:, j, 31:45] = e[:, 8 * j:8 * j + 14].imag
        F[:, j, 45:60] = d1[:, 8 * j:8 * j + 15].real
        F[:, j, 60:75] = d1[:, 8 * j:8 * j + 15].imag
    return F


def _cols(groups):
    return np.concatenate([np.arange(75)[GROUPS[g]] for g in groups])


def _lda(X, y, n_cls, ridge):
    X = X.astype(np.float64)
    mu = np.stack([X[y == c].mean(0) for c in range(n_cls)])
    Xc = X - mu[y]
    S = Xc.T @ Xc / len(X)
    S += ridge * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    W = np.linalg.solve(S, mu.T)
    return W, -0.5 * (mu * W.T).sum(1)


def _norm(s):
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def fit(F, y, n_cls, groups=("mag", "lev", "ph2"), joint=False):
    """F (n, 31, 75) training features, y labels -> model"""
    cols = _cols(groups)
    y = np.asarray(y).astype(int)
    if joint:
        return dict(cols=cols, joint=_lda(F[:, :, cols].reshape(len(F), -1), y, n_cls, 5e-2))
    return dict(cols=cols, bands=[_lda(F[:, j, cols], y, n_cls, 1e-2) for j in range(NT)])


def evidence(F, model):
    """-> (n, C) renormalised log-evidence"""
    cols = model["cols"]
    if "joint" in model:
        W, b = model["joint"]
        return _norm(F[:, :, cols].reshape(len(F), -1).astype(np.float64) @ W + b)
    return _norm(np.mean([_norm(F[:, j, cols].astype(np.float64) @ W + b) for j, (W, b) in enumerate(model["bands"])], 0))


def fuse(p_net, ev, a=1.0):
    """network probabilities (n, C) and M7's evidence -> fused scores (argmax = decision)"""
    return np.log(np.asarray(p_net, np.float64) + 1e-6) + a * ev


def n_parameters(n_cls, groups=("mag", "lev", "ph2")):
    return NT * (len(_cols(groups)) + 1) * n_cls
