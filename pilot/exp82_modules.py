"""exp82_modules.py (2026-12-07 15:2x; experiment 82, pre-registered in 千问实验记录.md at 15:19; user "先登记频偏漂移轨道，
跑起来"). M3, the carrier-frequency-offset (CFO) orbit, used by small_run24.py (WiSig, TinyB). numpy reference (self-checks,
local tests) and torch version (training). No trainable parameters.

M3: the same body on 9 copies of the window. Copy 0 unchanged; copies 1..8 multiplied in the time domain by the CFO ramp
  exp(j 2 pi delta (n - (N - 1) / 2) / fs), n = 0..N-1 (origin at the window centre, so the window's mean phase is unchanged),
  then the usual spectrum fftshift(fft(z)) / 16. delta ~ N(0, sd^2). Training: fresh offsets per window and step from the
  module's own generator (seed + 43); evaluation: the 8 fixed offsets sd * Phi^-1((i - 0.5) / 8), i = 1..8, the same for every
  window. Nothing is drawn from the global random streams.
sd per fold (registered 15:19): the standard deviation of experiment 81's W draws of eps (two random aligned windows of the same
  link, the fold's training receivers, days 1-2; draws W0 and W1 pooled): fold 0 4865, fold 1 3990, fold 2 5142, fold 3 4725 Hz.
"""
import math
from statistics import NormalDist

import numpy as np

FS = 25e6          # WiSig sample rate
NWIN = 256         # window length


def eval_offsets(sd, k=8):
    """the k fixed evaluation offsets (Hz): sd * Phi^-1((i - 0.5) / k), i = 1..k"""
    return np.array([float(sd) * NormalDist().inv_cdf((i - 0.5) / k) for i in range(1, k + 1)])


def cfo_phase_np(delta, n=NWIN, fs=FS):
    """delta (...) in Hz -> ramp phase (..., n) in rad, origin at the window centre"""
    t = (np.arange(n) - (n - 1) / 2.0) / fs
    return 2 * np.pi * np.asarray(delta, np.float64)[..., None] * t


def cfo_apply_np(z, delta, n=NWIN, fs=FS):
    """z (B, n) complex, delta (B, K) Hz -> (B, K, n) complex copies"""
    return np.asarray(z, np.complex128)[:, None, :] * np.exp(1j * cfo_phase_np(delta, n, fs))


try:
    import torch
    import torch.nn as nn
except ImportError:   # local numpy-only tests
    torch = None


if torch is not None:
    class CFOOrbit(nn.Module):
        """M3's offsets. sample(B) draws (B, K) offsets for training; fixed(B) gives the K evaluation offsets; phase(d) ->
        (B, K, n) ramp phases (float64)."""

        def __init__(self, sd, k_copies=8, seed=0, n=NWIN, fs=FS):
            super().__init__()
            self.sd, self.kc, self.seed = float(sd), int(k_copies), int(seed)
            self.register_buffer("t", torch.as_tensor((np.arange(n) - (n - 1) / 2.0) / fs))   # seconds, float64
            self.eval_d = eval_offsets(self.sd, self.kc)
            self.gen = None

        def sample(self, B, device):
            if self.gen is None:
                self.gen = torch.Generator(device=device)
                self.gen.manual_seed(self.seed + 43)
            return torch.randn(B, self.kc, generator=self.gen, device=device, dtype=torch.float64) * self.sd

        def fixed(self, B, device):
            return torch.as_tensor(self.eval_d, device=device, dtype=torch.float64)[None].expand(B, -1)

        def phase(self, d):
            return 2 * math.pi * d[..., None] * self.t
