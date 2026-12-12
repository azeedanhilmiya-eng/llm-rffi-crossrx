"""cfo_shrink.py (2026-12-08, experiment 96; user "试收缩去频偏"). Shrinkage (empirical-Bayes MMSE) CFO removal.

Experiment 95 showed that windows without an L-STF get a random CFO estimate (up to +-625 kHz) and full derotation by it
scrambles them. Instead of a hard switch, every window is derotated by the posterior mean of its CFO:

    w_used = mu_p + lam_i (w_i - mu_p),   lam_i = sig_p^2 / (sig_p^2 + sig(s_i)^2)

  w_i  = v2 CFO estimate (kHz; coarse lag-20, fine lag-80 unwrapped), as dmc2 / wisig_cfr_run2;
  s_i  = lag-20 periodicity SNR of the window, 10 log10(rho20 / (1 - rho20)), rho20 = |c20| / sqrt(P_a P_b) over the
         same 236 pairs the coarse estimate uses;
  sig(s) = the estimator's error spread as a function of s, calibrated on TRAINING windows only: 20 quantile bins of s;
         in each bin 1.4826 x median |w - median of its (unit, class) group|; made non-increasing in s (running max from
         high to low SNR); linear interpolation in s, constant beyond the ends;
  mu_p, sig_p = median and 1.4826 x MAD of the (unit, class) group medians (the prior over true CFOs).
A window with a clear preamble has sig << sig_p, lam ~ 1 (full derotation, as experiment 88 / 89); a window without one
has sig >> sig_p, lam ~ 0 (derotated only by the constant mu_p, i.e. almost left as it is). Same computation for every
window; no random numbers.
"""
import numpy as np

FS = 25e6


def feats(z):
    """complex windows z (n, 256) -> (CFO kHz, lag-20 periodicity SNR dB)"""
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    c80 = (z[:, 80:] * np.conj(z[:, :-80])).sum(1)
    k = np.round((80 * np.angle(c20) / 20 - np.angle(c80)) / (2 * np.pi))
    w = (np.angle(c80) + 2 * np.pi * k) / 80 * FS / (2 * np.pi) / 1e3
    rho = np.abs(c20) / np.sqrt((np.abs(z[:, 20:]) ** 2).sum(1) * (np.abs(z[:, :-20]) ** 2).sum(1) + 1e-300)
    rho = np.clip(rho, 1e-6, 1 - 1e-9)
    return w, 10 * np.log10(rho / (1 - rho))


def calibrate(w, s, y, unit, nbin=20):
    keys = unit.astype(np.int64) * 1000 + y.astype(np.int64)
    gm = {k: np.median(w[keys == k]) for k in np.unique(keys)}
    resid = w - np.array([gm[k] for k in keys])
    edges = np.unique(np.quantile(s, np.linspace(0, 1, nbin + 1)))
    sb, sig = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (s >= lo) & (s <= hi)
        if m.sum() < 20:
            continue
        sb.append(float(np.median(s[m])))
        sig.append(float(1.4826 * np.median(np.abs(resid[m]))))
    sb, sig = np.array(sb), np.array(sig)
    sig = np.maximum.accumulate(sig[::-1])[::-1]   # non-increasing in s
    med = np.array(list(gm.values()))
    mu_p = float(np.median(med))
    sig_p = float(max(1.4826 * np.median(np.abs(med - mu_p)), 1e-3))
    return dict(s_b=sb, sig_b=np.maximum(sig, 1e-3), mu_p=mu_p, sig_p=sig_p)


def lam_and_w(w, s, C):
    sig = np.interp(s, C["s_b"], C["sig_b"])
    lam = C["sig_p"] ** 2 / (C["sig_p"] ** 2 + sig ** 2)
    return lam, C["mu_p"] + lam * (w - C["mu_p"])


def derotate(z, w_used_khz):
    return z * np.exp(-2j * np.pi * (w_used_khz * 1e3 / FS)[:, None] * np.arange(z.shape[1])[None])
