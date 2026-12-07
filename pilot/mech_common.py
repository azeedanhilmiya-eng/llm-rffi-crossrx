"""Experiment 30 (pre-registered in 千问实验记录.md, 2026-11-24): shared numerics of the mechanism analyses.
Signal tokens: Conv1d kernel 16, stride 8 over 256 samples -> 31 tokens; token i covers samples 8i .. 8i+15.
The L-STF repeats every 20 samples, so 2 periods = 40 samples = 5 tokens (lag 5) and 4 periods = lag 10.
"""
import numpy as np
import torch

NTOK, LAGS, Q0, Q1 = 31, 11, 10, 30   # queries i = 10..30, lags k = 0..10 (i - k >= 0)
OFFSETS = (0, 40, 80, 120, 160, 200)  # occlusion starts (samples); 40-160 lie inside the L-STF of an aligned window
OCC_W = 40


class Acc:
    """running weighted means of arrays"""

    def __init__(self):
        self.s, self.n = {}, {}

    def add(self, key, val, n):
        self.s[key] = self.s.get(key, 0) + np.asarray(val, np.float64) * n
        self.n[key] = self.n.get(key, 0) + n

    def mean(self, key):
        return self.s[key] / self.n[key]


def attn_lags(att, off):
    """att (B, H, L, L) attention probabilities of one layer; signal tokens at positions off .. off+30.
    Returns (H, LAGS): mean attention from query token i to key token i - k, i = Q0..Q1, averaged over the batch."""
    qs = torch.arange(Q0, Q1 + 1, device=att.device) + off
    out = np.zeros((att.shape[1], LAGS))
    for k in range(LAGS):
        out[:, k] = att[:, :, qs, qs - k].float().mean(dim=(0, 2)).cpu().numpy()
    return out


def hid_lags(h, off):
    """h (B, L, D) hidden states of one layer -> (LAGS,) mean cosine similarity of signal token i and i - k"""
    z = torch.nn.functional.normalize(h[:, off:off + NTOK].float(), dim=-1)
    qs = torch.arange(Q0, Q1 + 1, device=h.device)
    out = np.ones(LAGS)
    for k in range(1, LAGS):
        out[k] = (z[:, qs] * z[:, qs - k]).sum(-1).mean().item()
    return out


def period_index(a, k=5):
    """a (..., LAGS) -> a[k] / mean(a[k-1], a[k+1])"""
    return a[..., k] / np.maximum((a[..., k - 1] + a[..., k + 1]) / 2, 1e-12)


def occlude(x, o, w=OCC_W):
    """x (N, 2, 256) -> copy with samples [o, o + w) set to zero (no re-normalisation)"""
    y = np.array(x, copy=True)
    y[:, :, o:o + w] = 0
    return y


def pca(F, k=64):
    """F (N, D) -> (N, k) float32 projections on the top-k principal axes, and their explained-variance shares"""
    X = torch.from_numpy(np.asarray(F, np.float32)).double()
    X = X - X.mean(0, keepdim=True)
    k = min(k, X.shape[1])
    _, S, V = torch.pca_lowrank(X, q=k, center=False, niter=6)
    P = X @ V[:, :k]
    ev = (S[:k] ** 2) / X.pow(2).sum()
    return P.float().numpy(), ev.numpy()


def pick(mask, n, seed=0):
    idx = np.nonzero(mask)[0]
    if len(idx) > n:
        idx = np.sort(np.random.RandomState(seed).choice(idx, n, replace=False))
    return idx
