"""cfob3.py (2026-12-09, experiment 109; user "可以"): cfob2.py (8ee83c76) plus a coverage-matched removal strength, rm_G.
M6 derotates every window by its shrunk CFO, w_used = mu_p + lam (w - mu_p), lam = sig_p^2 / (sig_p^2 + sig(s)^2): the aim is
to remove the whole CFO, whatever the training data cover. With rm_G = G (kHz^2) the window is derotated instead by
    w_rm = mu_p + lam_rm (w - mu_p),   lam_rm = G / (G + sig(s)^2),
G = the mean squared distance between the CFO of a new capture and the nearest training capture of the same device (the drift
the training data do not cover): it minimises (1 - lam)^2 G + lam^2 sig(s)^2, the mismatch left in the window plus the
estimation error written into it. The caller supplies G: tau^2 h(K) when the training data identify the drift (tau of the
hierarchical fit, K training receivers, h_of_k below), D^2 / 3 of the drift box otherwise, 0 for "no removal" (diagnostic).
The branch is unchanged: it still reads u = (w_used - mu_p) / sig_p and lam of the shrunk CFO estimate.
rm_G = None: cfob2.py exactly. cfob2.py's docstring follows.

cfob2.py (2026-12-08, experiment 103; user "你先做吧"): cfob.py (a03edbec, experiment 102) plus a heavy tail of the drift
distribution, --cfob_tail eps (M6t). In training, each window's CFO input u is, with probability eps, replaced by the u of
another window of the same batch (a random permutation from the branch's own generator; lam stays the window's own): the
branch learns p(u | c) = (1 - eps) p_drift(u | c) + eps p(u), so a CFO far from a device's anchor no longer excludes it
(the same eps = 0.05 tail as the post-hoc evidence of experiments 91-101). Evaluation: no tail. eps = 0: cfob.py exactly.
cfob.py's docstring follows.

cfob.py (2026-12-08, experiment 102; user "做频偏分支"). M6, the drift-marginalised CFO branch, with in-model shrinkage CFO
removal. Used by small_run26.py (WiSig) and wifirffi_run5.py (WiFi_RFFI). torch; numpy references are cfo_shrink.py's.

Front end (no parameters, float64), from the RAW window z (B, N):
  w (kHz), s (dB)  = cfo_shrink.feats: v2 CFO estimate (coarse lag-20, fine lag-80 unwrapped) and lag-20 periodicity SNR;
  lam              = sig_p^2 / (sig_p^2 + sig(s)^2), sig(s) = np.interp(s, s_b, sig_b) of cfo_shrink.calibrate;
  w_used           = mu_p + lam (w - mu_p)            (the shrunk CFO of experiment 96);
  derotated window = z exp(-2 pi j w_used n / fs)     (= cfo_shrink.derotate; the backbone's input, as experiment 96).
Branch (parameters L1, L2):
  u = (w_used - mu_p) / sig_p (posterior-mean CFO, normalised) and lam (reliability of the window's CFO);
  K = 8 copies u_k = u + delta_k / sig_p, delta_k from the DRIFT distribution of a new receiver / capture:
      training: fresh draws per window and step from the branch's own generator (seed + 102; the global stream is untouched);
      evaluation: the distribution's quantiles at (k - 0.5) / 8, k = 1..8, the same for every window;
      "gauss": N(0, tau^2) (tau from the hierarchical drift fit of the training units); "box": U(-D, D) (D = 5 ppm x carrier,
      when the training data cannot identify the drift);
  g = mean_k GELU(L1([u_k, lam])), L1: 2 -> d_h;  (a, b) = L2(g), L2: d_h -> 2 d, weights and bias initialised to 0;
  FiLM on the backbone's input tokens, before the Transformer: t <- t * (1 + a) + b (the same a, b for every token and orbit
  copy). The averaging over drift copies limits how finely the model can resolve the CFO to the drift scale. With L2 = 0 the
  model is exactly the backbone on the derotated window.
"""
import math
from statistics import NormalDist

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FS = 25e6
K_DRIFT = 8
SEED_OFFSET = 102


def feats_t(z):
    """complex128 (B, N) -> w (kHz), s (dB), float64 tensors; = cfo_shrink.feats"""
    c20 = (z[:, 20:] * z[:, :-20].conj()).sum(1)
    c80 = (z[:, 80:] * z[:, :-80].conj()).sum(1)
    a20, a80 = torch.angle(c20), torch.angle(c80)
    k = torch.round((80 * a20 / 20 - a80) / (2 * math.pi))
    w = (a80 + 2 * math.pi * k) / 80 * FS / (2 * math.pi) / 1e3
    rho = c20.abs() / torch.sqrt((z[:, 20:].abs() ** 2).sum(1) * (z[:, :-20].abs() ** 2).sum(1) + 1e-300)
    rho = rho.clamp(1e-6, 1 - 1e-9)
    return w, 10 * torch.log10(rho / (1 - rho))


def interp_t(x, xp, fp):
    """np.interp(x, xp, fp) for strictly increasing xp (1-D float64 tensors): linear, constant beyond the ends"""
    i = torch.searchsorted(xp, x).clamp(1, len(xp) - 1)
    x0, x1, y0, y1 = xp[i - 1], xp[i], fp[i - 1], fp[i]
    y = y0 + (x - x0) * (y1 - y0) / (x1 - x0)
    return torch.where(x <= xp[0], fp[0].expand_as(x), torch.where(x >= xp[-1], fp[-1].expand_as(x), y))


def h_of_k(K):
    """E min_k (x - x_k)^2 for x, x_1..x_K iid N(0, 1): int phi(x) int_0^inf [1 - (Phi(x + r) - Phi(x - r))]^K 2 r dr dx
    (trapezoid rule on a fixed float64 grid; h(1) = 2, h(4) = 0.387, h(9) = 0.140, h(24) = 0.040)"""
    x = torch.linspace(-8, 8, 1601, dtype=torch.float64)
    r = torch.linspace(0, 16, 3201, dtype=torch.float64)
    cdf = lambda v: 0.5 * (1 + torch.erf(v / math.sqrt(2)))
    inner = (1 - (cdf(x[:, None] + r[None]) - cdf(x[:, None] - r[None]))).clamp_min(0) ** int(K) * 2 * r[None]
    phi = torch.exp(-0.5 * x ** 2) / math.sqrt(2 * math.pi)
    return float(torch.trapezoid(torch.trapezoid(inner, r, dim=1) * phi, x))


def drift_quantiles(kind, scale, k=K_DRIFT):
    q = (np.arange(k) + 0.5) / k
    if kind == "gauss":
        return np.array([NormalDist().inv_cdf(v) for v in q]) * scale
    if kind == "box":
        return (2 * q - 1) * scale
    raise ValueError(kind)


class CFOBranch(nn.Module):
    def __init__(self, d_out, cal, drift, d_h=32, k=K_DRIFT, seed=0, tail=0.0, rm_G=None):
        """cal: cfo_shrink.calibrate's dict (mu_p, sig_p, s_b, sig_b); drift: dict(kind="gauss", tau=kHz) or dict(kind="box", D=kHz)"""
        super().__init__()
        s_b = np.asarray(cal["s_b"], np.float64)
        assert np.all(np.diff(s_b) > 0), "s bins not strictly increasing"
        self.register_buffer("s_b", torch.as_tensor(s_b))
        self.register_buffer("sig_b", torch.as_tensor(np.asarray(cal["sig_b"], np.float64)))
        self.mu_p, self.sig_p = float(cal["mu_p"]), float(cal["sig_p"])
        self.kind = str(drift["kind"])
        self.scale = float(drift["tau"] if self.kind == "gauss" else drift["D"])
        self.k, self.d_out, self.seed, self.gen = int(k), int(d_out), int(seed), None
        self.tail = float(tail)
        self.rm_G = None if rm_G is None else float(rm_G)   # experiment 109: coverage-matched removal (None: M6's)
        assert self.rm_G is None or self.rm_G >= 0, "rm_G must be >= 0"
        self.last_tail_share = None
        self.register_buffer("eval_d", torch.as_tensor(drift_quantiles(self.kind, self.scale, self.k), dtype=torch.float64))
        self.l1 = nn.Linear(2, d_h)
        self.l2 = nn.Linear(d_h, 2 * d_out)
        nn.init.zeros_(self.l2.weight)
        nn.init.zeros_(self.l2.bias)

    def front(self, x):
        """x (B, 2, N) raw windows -> (derotated windows (B, 2, N) in x.dtype, u, lam, w, s) (the last four float64 (B,))"""
        z = torch.complex(x[:, 0].double(), x[:, 1].double())
        w, s = feats_t(z)
        sig = interp_t(s, self.s_b, self.sig_b)
        lam = self.sig_p ** 2 / (self.sig_p ** 2 + sig ** 2)
        wu = self.mu_p + lam * (w - self.mu_p)
        wr = wu if self.rm_G is None else self.mu_p + (self.rm_G / (self.rm_G + sig ** 2)) * (w - self.mu_p)   # experiment 109
        n = torch.arange(z.shape[1], dtype=torch.float64, device=z.device)
        zd = z * torch.exp(-2j * math.pi * (wr * 1e3 / FS)[:, None] * n[None])
        return torch.stack([zd.real, zd.imag], 1).to(x.dtype), (wu - self.mu_p) / self.sig_p, lam, w, s

    def drifts(self, n, device):
        if not self.training:
            return self.eval_d[None].expand(n, -1)
        if self.gen is None:
            self.gen = torch.Generator(device=device)
            self.gen.manual_seed(self.seed + SEED_OFFSET)
        if self.kind == "gauss":
            return torch.randn(n, self.k, generator=self.gen, device=device, dtype=torch.float64) * self.scale
        return (torch.rand(n, self.k, generator=self.gen, device=device, dtype=torch.float64) * 2 - 1) * self.scale

    def forward(self, u, lam):
        """u, lam (B,) float64 -> FiLM scale a and shift b, (B, d_out) float32 each"""
        dl = self.drifts(len(u), u.device)
        if self.training and self.tail > 0:   # experiment 103: heavy tail, the CFO of another window of the batch
            hit = torch.rand(len(u), generator=self.gen, device=u.device) < self.tail
            perm = torch.randperm(len(u), generator=self.gen, device=u.device)
            u = torch.where(hit, u[perm], u)
            self.last_tail_share = float(hit.double().mean())
        uk = u[:, None] + dl / self.sig_p                                                  # (B, K)
        inp = torch.stack([uk, lam[:, None].expand_as(uk)], -1).float()                    # (B, K, 2)
        ab = self.l2(F.gelu(self.l1(inp)).mean(1))
        return ab[:, :self.d_out], ab[:, self.d_out:]


def film_body(m, S, a, b):
    """TinyB / TinyP body with FiLM on the input tokens: S (n, 2, 256) spectra, a, b (n, d) -> pooled features (n, d)"""
    t = m.in_norm(m.patch(S).transpose(1, 2)) * m.gain + m.pos
    return m.out_norm(m.enc(t * (1 + a[:, None, :]) + b[:, None, :])).mean(1)
