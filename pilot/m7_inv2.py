"""m7_inv2.py (2026-12-10, experiment 114, pre-registered in 千问实验记录.md before code or computation).
Upgraded closed-form invariant band-evidence module M7' and counterfactual-stability fusion. numpy only.

Frozen M7' defaults:
  1. Continuous shrinkage CFO front-end: cfo_shrink.calibrate on training windows (z_tr, y_tr, u_tr),
     derotation by posterior mean w_used = mu_p + lam * (w - mu_p), avoiding +-625 kHz random scrambling on no-L-STF windows.
  2. Noise-floored soft phase curvature & continuous per-window band-SNR weighting:
     P_floor(x) = median_{|k| >= 108} |Z_k|^2 + 1e-4;
     2nd-order phase difference e_tilde = e / (|e| + P_floor^2);
     band weight w_j(x) = max(P_j - P_floor, 0) / (P_j + 3 P_floor + 0.02) + 1e-4.
  3. Receiver-covariance inflated discriminant (WCCN-LDA):
     S_rob = S_W + (gamma - 1) S_nuis + ridge * trace(S_W) / p * I, gamma = 4.0, ridge = 1e-2
     (reduces bit-identically to standard ridge LDA when training has 1 unit).
  4. Counterfactual CFO-stability & uniform-outlier prior fusion:
     u(x) = 1 - (1 / K_rx) * JS(p_net(x), p_cfr(x)) / ln(2) in [0, 1],
     S(y | x) = u(x) * log((1 - eps) p_net(x) + eps / C) + ev_M7'(x), eps = 0.05.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfo_shrink as CS  # noqa: E402

NT = 31
KS = np.arange(-128, 128)
INBAND = np.abs(KS) <= 83
OOB = np.abs(KS) >= 108


def calibrate_cfo(z_tr, y_tr, u_tr=None):
    z_tr = np.asarray(z_tr, np.complex128)
    y_tr = np.asarray(y_tr, np.int64)
    u_tr = np.zeros(len(z_tr), np.int64) if u_tr is None else np.asarray(u_tr, np.int64)
    w, s = CS.feats(z_tr)
    return CS.calibrate(w, s, y_tr, u_tr, nbin=max(1, min(20, len(z_tr) // 25)))


def derotate_shrink(z, cal):
    z = np.asarray(z, np.complex128)
    w, s = CS.feats(z)
    lam, w_used = CS.lam_and_w(w, s, cal)
    return CS.derotate(z, w_used), lam, w_used


def derotate_x_np(x, cal):
    """x (N, 2, 256) float32 -> shrinkage-derotated unit-power x_tilde (N, 2, 256) float32"""
    z = np.asarray(x[:, 0], np.float64) + 1j * np.asarray(x[:, 1], np.float64)
    zd, _, _ = derotate_shrink(z, cal)
    zd = zd / np.sqrt((np.abs(zd) ** 2).mean(1, keepdims=True) + 1e-30)
    return np.stack([zd.real, zd.imag], 1).astype(np.float32)


def band_features_from_spec(Z, inband_mask=INBAND, oob_mask=OOB, soft_phase=True):
    """Z (n, 256) complex128 (already scaled so unit-power windows have mean |Z|^2 = 1) -> F (n, 31, 45) float32, W_band (n, 31) float32"""
    Z = np.asarray(Z, np.complex128)
    P2 = np.abs(Z) ** 2
    p_floor = np.median(P2[:, oob_mask], axis=1, keepdims=True) + 1e-4
    mag = np.log(np.abs(Z) + 1e-3)
    ref = mag[:, inband_mask].mean(1, keepdims=True)
    d = Z[:, :-1] * np.conj(Z[:, 1:])
    e = d[:, :-1] * np.conj(d[:, 1:])
    if soft_phase:
        e = e / (np.abs(e) + p_floor ** 2)
    else:
        e = e / (np.abs(e) + 1e-9)
    F = np.empty((len(Z), NT, 45), np.float32)
    W_band = np.empty((len(Z), NT), np.float32)
    pf0 = p_floor[:, 0]
    for j in range(NT):
        a = mag[:, 8 * j:8 * j + 16]
        F[:, j, :16] = a - a.mean(1, keepdims=True)
        F[:, j, 16] = a.mean(1) - ref[:, 0]
        F[:, j, 17:31] = e[:, 8 * j:8 * j + 14].real
        F[:, j, 31:45] = e[:, 8 * j:8 * j + 14].imag
        pj = P2[:, 8 * j:8 * j + 16].mean(1)
        W_band[:, j] = np.maximum(pj - pf0, 0.0) / (pj + 3.0 * pf0 + 0.02)
    return F, W_band


def band_features(z, cal=None, derot_mode="shrink", soft_phase=True):
    """complex windows (n, 256) -> F (n, 31, 45) float32, W_band (n, 31) float32"""
    z = np.asarray(z, np.complex128)
    if derot_mode == "shrink":
        assert cal is not None, "derot_mode='shrink' requires cal from calibrate_cfo"
        z, _, _ = derotate_shrink(z, cal)
    elif derot_mode == "raw":
        z = CS.derotate(z, CS.feats(z)[0])
    elif derot_mode != "none":
        raise ValueError(f"unknown derot_mode: {derot_mode}")
    z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True) + 1e-30)
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0
    return band_features_from_spec(Z, INBAND, OOB, soft_phase=soft_phase)


def _lda_wccn(X, y, n_cls, ridge=1e-2, u=None, gamma=4.0):
    X = X.astype(np.float64)
    mu = np.stack([X[y == c].mean(0) for c in range(n_cls)])
    Xc = X - mu[y]
    S = (Xc.T @ Xc) / len(X)
    reg = ridge * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    if u is not None and gamma > 1.0:
        u = np.asarray(u, np.int64)
        uids = np.unique(u)
        if len(uids) >= 2:
            S_nuis = np.zeros_like(S)
            tot_n = 0
            for uid in uids:
                um = u == uid
                for c in range(n_cls):
                    m = um & (y == c)
                    cnt = int(m.sum())
                    if cnt >= 5:
                        df = X[m].mean(0) - mu[c]
                        S_nuis += cnt * np.outer(df, df)
                        tot_n += cnt
            if tot_n > 0:
                S = S + (gamma - 1.0) * (S_nuis / tot_n)
    S_rob = S + reg
    W = np.linalg.solve(S_rob, mu.T)
    return W, -0.5 * (mu * W.T).sum(1)


def _norm(s):
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def fit(z_tr, y_tr, n_cls, u_tr=None, derot_mode="shrink", soft_phase=True, snr_weight=True, gamma=4.0, ridge=1e-2):
    """End-to-end closed-form fit on complex training windows z_tr (n, 256)."""
    y = np.asarray(y_tr, np.int64)
    cal = calibrate_cfo(z_tr, y, u_tr) if derot_mode == "shrink" else None
    F, _ = band_features(z_tr, cal=cal, derot_mode=derot_mode, soft_phase=soft_phase)
    return fit_from_features(F, y, n_cls, u_tr=u_tr, cal=cal, derot_mode=derot_mode,
                             soft_phase=soft_phase, snr_weight=snr_weight, gamma=gamma, ridge=ridge)


def fit_from_features(F, y, n_cls, u_tr=None, cal=None, derot_mode="shrink", soft_phase=True, snr_weight=True, gamma=4.0, ridge=1e-2):
    y = np.asarray(y, np.int64)
    bands = [_lda_wccn(F[:, j, :], y, n_cls, ridge=ridge, u=u_tr, gamma=gamma) for j in range(NT)]
    return dict(bands=bands, cal=cal, derot_mode=derot_mode, soft_phase=bool(soft_phase),
                snr_weight=bool(snr_weight), gamma=float(gamma), ridge=float(ridge), n_cls=int(n_cls))


def evidence_from_features(F, W_band, model):
    L = np.stack([_norm(F[:, j, :].astype(np.float64) @ W + b) for j, (W, b) in enumerate(model["bands"])], axis=1)
    if model.get("snr_weight", True):
        w = np.asarray(W_band, np.float64) + 1e-4
        bar = (L * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)
    else:
        bar = L.mean(1)
    return _norm(bar)


def evidence(z, model):
    F, W_band = band_features(z, cal=model["cal"], derot_mode=model["derot_mode"], soft_phase=model["soft_phase"])
    return evidence_from_features(F, W_band, model)


def js_divergence(p, q):
    p = np.clip(np.asarray(p, np.float64), 0.0, 1.0)
    q = np.clip(np.asarray(q, np.float64), 0.0, 1.0)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    q = q / np.maximum(q.sum(1, keepdims=True), 1e-12)
    m = 0.5 * (p + q)
    kl_p = np.sum(np.where(p > 1e-15, p * (np.log(np.maximum(p, 1e-15)) - np.log(np.maximum(m, 1e-15))), 0.0), axis=1)
    kl_q = np.sum(np.where(q > 1e-15, q * (np.log(np.maximum(q, 1e-15)) - np.log(np.maximum(m, 1e-15))), 0.0), axis=1)
    return np.clip(0.5 * (kl_p + kl_q), 0.0, np.log(2.0))


def fuse(p_net, ev, p_cfr=None, k_rx=1, eps=0.05, a=1.0):
    p = np.clip(np.asarray(p_net, np.float64), 0.0, 1.0)
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-12)
    C = p.shape[1]
    lp = np.log(p + 1e-6) if eps <= 1e-5 else np.log((1.0 - eps) * p + eps / C)
    if p_cfr is not None:
        u = 1.0 - (1.0 / max(int(k_rx), 1)) * (js_divergence(p, p_cfr) / np.log(2.0))
        return u[:, None] * lp + a * ev
    return lp + a * ev


def n_parameters(n_cls):
    return NT * (45 + 1) * n_cls
