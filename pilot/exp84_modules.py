"""exp84_modules.py (2026-12-07 17:1x; experiment 84, pre-registered in 千问实验记录.md at 17:02; user "做窗内自校准层").
numpy reference of M5's closed-form part (period tokens with template normalisation, the L-STF periodicity r20) and of the
periodic filter used by the invariance self-check. The trainable part (embedding, one Gated DeltaNet block, LayerNorm,
gate gamma * W) lives in small_run25.py (it reuses small_run's DeltaBlock).

period tokens: the first P * L samples (P = 20, one L-STF period at 25 Msps; L = 12) cut into L periods; Y_p = P-point DFT
  of period p; template T = mean over p of Y_p; u_p = Y_p conj(T) / (|T|^2 + eps^2 mean_k |T|^2), eps = 0.05;
  token features = [Re u_p, Im u_p, ln(E_p / mean_p E_p + 1e-6)] with E_p = sum_k |Y_p(k)|^2  (2 P + 1 = 41 values).
  A per-bin response H applied to every period's spectrum (a periodic signal through a linear time-invariant system) leaves
  u_p exactly unchanged when |H| = 1 (all-pass); for |H| != 1 the eps term makes the invariance approximate (bins where
  |T|^2 >> eps^2 mean |T|^2 are unchanged to first order).
r20 = |sum_n z[n + 20] conj z[n]| / sqrt(sum |z[n]|^2 sum |z[n + 20]|^2)  (the training front end's r20).
"""
import numpy as np

P, L, EPS = 20, 12, 0.05


def wsc_tokens_np(z, p=P, n_per=L, eps=EPS):
    z = np.asarray(z, np.complex128)
    Y = np.fft.fft(z[:, :p * n_per].reshape(-1, n_per, p), axis=-1)
    T = Y.mean(1, keepdims=True)
    a2 = np.abs(T) ** 2
    u = Y * np.conj(T) / (a2 + eps ** 2 * a2.mean(-1, keepdims=True))
    e = (np.abs(Y) ** 2).sum(-1)
    le = np.log(e / np.maximum(e.mean(1, keepdims=True), 1e-30) + 1e-6)
    feats = np.concatenate([u.real, u.imag, le[..., None]], -1)
    c20 = (z[:, 20:] * np.conj(z[:, :-20])).sum(1)
    r20 = np.abs(c20) / np.sqrt((np.abs(z[:, :-20]) ** 2).sum(1) * (np.abs(z[:, 20:]) ** 2).sum(1) + 1e-300)
    return feats, r20


def periodic_filter_np(z, H, p=P, n_per=L):
    """multiply every period's p-point spectrum (samples 0 .. p * n_per - 1) by H (p,); the remaining samples unchanged"""
    z = np.asarray(z, np.complex128).copy()
    Y = np.fft.fft(z[:, :p * n_per].reshape(-1, n_per, p), axis=-1) * np.asarray(H)[None, None, :]
    z[:, :p * n_per] = np.fft.ifft(Y, axis=-1).reshape(-1, p * n_per)
    return z
