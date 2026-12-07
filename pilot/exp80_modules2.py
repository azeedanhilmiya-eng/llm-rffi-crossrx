"""exp80_modules2.py (2026-12-05 19:3x, experiment 80 amendment 19:33; user "M1 只做幅度，按这个改登记重跑"): exp80_modules.py
unchanged, plus M1a = the amplitude-only M1 (LSCAmp, lsc_amp_weights_np, lsc_amp_apply_np):
  fit bins = all candidate bins (WiSig |k| <= 83); fixed weights = mean training power per fit bin (at most 20000 training
  windows, evenly spaced), normalised to mean 1; per window ln|Z| fitted with Legendre P0..P4 of v = k / kmax by weighted least
  squares with these fixed weights; H = exp(fit) at every bin (v clipped to [-1, 1]); Z' = Z / H, phase unchanged. Linear in
  ln|Z| with fixed weights: exactly invariant to any order-0..4 amplitude response and idempotent; no timing involved.
exp80_modules.py's docstring follows.

Experiment 80 (pre-registered in 千问实验记录.md, 2026-12-05 19:01; user "Register steps 1 and 2"): the two modules, shared
by small_run22.py (WiSig, TinyB) and shen_lora2.py (LoRa, Shen's backbone). numpy reference versions (self-checks, local tests)
and torch versions (training). Both modules have no trainable parameters.

M1, low-order response canonicalisation (LSC); one rule for both datasets:
  candidate bins = the bins the signal nominally occupies (WiSig: |k| <= 83 of the 256-point FFT at 25 Msps; LoRa: the preamble
  comb lines k = 0 mod 8, |k| <= 440 of the 8192-point FFT, as experiment 79 D1).
  template (training receivers' training packets only, at most 20000, evenly spaced): unit phasors U = Z / |Z| at the candidate
  bins; start = principal eigenvector of sum_n U_n U_n^H (blind to each packet's carrier phase); then 2 rounds of "per packet:
  timing tau on the grid -64..64 step 0.25 samples and common phase maximising |sum_k U_k conj(ref_k) e^{j 2 pi k tau / N}|,
  remove them, average over packets"; coherence c_k = |average|, ref = average / |average|; fit bins J = candidates with c >= 0.5.
  per packet: R = Z_J conj(ref); tau on the same grid from R / |R|; timing removed, then the common phase phi0 = angle(sum R);
  weights |R|^2 (mean 1); ln|R| and the unwrapped phase fitted with Legendre P0..P4 of v = k / kmax by weighted least squares;
  ln H(k) = amplitude fit + j (phase fit + phi0 - 2 pi k tau / N) at every bin (v clipped to [-1, 1]); Z' = Z / H.
  Experiment 79's F did not remove phi0 and did not align the template; on LoRa this changes nothing that Shen's CIS reads.

M2, phase orbit: the same body on 9 copies of the (canonicalised) spectrum, copy 0 unchanged, copies 1..8 multiplied by random
  smooth all-passes of experiment 73's TPh family: phase -A (f(u) - mean f) / rms f with f = Gaussian weights g on Legendre
  P2..P4 of u = 2 k / n over the n domain bins, A = 0.46832 |s| rad, plus the linear phase 2 pi k tbar / n that removes the
  energy-weighted mean group delay tbar (the window does not move). Outside the domain (LoRa's outer bins) u is clipped; the
  linear phase applies to every bin. |s| uniform integer in [smin, smax]. Training: fresh draws per sample and step from the
  module's own generator; evaluation: 8 fixed draws, the same for every packet.
"""
import math

import numpy as np

TAU_GRID = np.arange(-64, 64, 0.25)          # samples, as experiment 79 D1
TPH_A = 0.46832                              # rad per unit |s| (small_run19 / lora_run3)


def leg(v, deg=4):
    out = [np.ones_like(v), v, (3 * v ** 2 - 1) / 2, (5 * v ** 3 - 3 * v) / 2, (35 * v ** 4 - 30 * v ** 2 + 3) / 8]
    return np.stack(out[:deg + 1], -1)


def leg14(u):
    """Legendre P1..P4 of u and their derivatives (small_run21._leg, given u)"""
    P = np.stack([u, (3 * u ** 2 - 1) / 2, (5 * u ** 3 - 3 * u) / 2, (35 * u ** 4 - 30 * u ** 2 + 3) / 8], 1)
    dP = np.stack([np.ones_like(u), 3 * u, (15 * u ** 2 - 3) / 2, (35 * u ** 3 - 15 * u) / 2], 1)
    return P, dP


def wfit_np(P, q, w):
    """weighted least squares per row: P (J, D), q (n, J), w (n, J) -> beta (n, D) (experiment 79 D1)"""
    A = np.einsum("jd,nj,je->nde", P, w, P)
    b = np.einsum("jd,nj,nj->nd", P, w, q)
    return np.linalg.solve(A + 1e-12 * np.eye(P.shape[1]), b[..., None])[..., 0]


# ---------------------------------------------------------------- M1, numpy reference
def _grid(kJ, N):
    return np.exp(2j * np.pi * np.outer(TAU_GRID, kJ) / N)           # (T, J)


def lsc_template_np(Zc, kc, N, iters=2, thr=0.5):
    """Zc (n, Jc) complex spectra at the candidate bins kc (signed, ascending) of training packets.
    Returns ref (Jc,) unit phasors, coherence c (Jc,), keep (c >= thr), the start's eigenvalue share."""
    Zc = np.asarray(Zc, np.complex128)
    U = Zc / np.abs(Zc).clip(1e-30)
    M = U.T @ U.conj()                                                  # sum_n U_n U_n^H
    ev, V = np.linalg.eigh(M)
    v = V[:, -1]
    ref = v / np.abs(v).clip(1e-30)
    E = _grid(kc, N)
    for _ in range(iters):
        S = (U * np.conj(ref)) @ E.T                                    # (n, T)
        t = np.abs(S).argmax(1)
        tau, ph = TAU_GRID[t], np.angle(S[np.arange(len(U)), t])
        Ua = U * np.exp(2j * np.pi * np.outer(tau, kc) / N) * np.exp(-1j * ph)[:, None]
        m = Ua.mean(0)
        c = np.abs(m)
        ref = m / c.clip(1e-30)
    return ref, c, c >= thr, float(ev[-1] / ev.sum())


def lsc_apply_np(Z, cols, kJ, ref, k_all, N, kmax):
    """Z (n, M) complex spectra; cols: columns of the fit bins J; kJ their signed bins (ascending); ref (J,) unit phasors;
    k_all (M,) signed bin of every column. Returns Z / H and (tau, phi0, bm, bp)."""
    Z = np.asarray(Z, np.complex128)
    R = Z[:, cols] * np.conj(ref)
    tau = TAU_GRID[np.abs((R / np.abs(R).clip(1e-12)) @ _grid(kJ, N).T).argmax(1)]
    R = R * np.exp(2j * np.pi * np.outer(tau, kJ) / N)
    phi0 = np.angle(R.sum(1))
    R = R * np.exp(-1j * phi0)[:, None]
    w = np.abs(R) ** 2
    w = w / w.mean(1, keepdims=True).clip(1e-300)
    PL = leg(np.asarray(kJ, np.float64) / kmax)
    bm = wfit_np(PL, np.log(np.abs(R).clip(1e-12)), w)
    bp = wfit_np(PL, np.unwrap(np.angle(R), axis=1), w)
    PS = leg(np.clip(np.asarray(k_all, np.float64) / kmax, -1, 1))
    lnH = bm @ PS.T + 1j * (bp @ PS.T + phi0[:, None] - 2 * np.pi * np.outer(tau, k_all) / N)
    return Z * np.exp(-lnH), (tau, phi0, bm, bp)


# ---------------------------------------------------------------- M2, numpy reference
def tph_phase_np(kdom, n, g, s_abs, Pe, k_all=None):
    """phase (rad) of one TPh all-pass: domain bins kdom (signed, n of them), Gaussian weights g (3,), strength |s|, energy Pe
    over the domain bins (for the mean group delay); evaluated at k_all (default kdom; u clipped to the domain's range)"""
    kdom = np.asarray(kdom, np.float64)
    P, dP = leg14(2.0 * kdom / n)
    f = P[:, 1:] @ g
    fm = f.mean()
    nrm = np.sqrt(((f - fm) ** 2).mean())
    A = TPH_A * s_abs
    tau = (A / np.pi) * (dP[:, 1:] @ g) / nrm
    tbar = float((Pe * tau).sum() / max(Pe.sum(), 1e-30))
    k_all = kdom if k_all is None else np.asarray(k_all, np.float64)
    Pa, _ = leg14(2.0 * np.clip(k_all, kdom.min(), kdom.max()) / n)
    return -A * (Pa[:, 1:] @ g - fm) / nrm + 2 * np.pi * k_all * tbar / n, tau - tbar


# ---------------------------------------------------------------- M1a (amplitude only; amendment 19:33), numpy reference
def lsc_amp_weights_np(Zc):
    """fixed weights of the fit bins: mean training power at every candidate bin, normalised to mean 1"""
    w = (np.abs(np.asarray(Zc, np.complex128)) ** 2).mean(0)
    return w / w.mean()


def lsc_amp_apply_np(Z, cols, kJ, w, k_all, kmax):
    """Z (n, M) complex; cols: fit columns, kJ their signed bins; w (J,) fixed weights. Returns Z / H (phase unchanged) and the
    coefficients beta (n, 5)"""
    Z = np.asarray(Z, np.complex128)
    PL = leg(np.asarray(kJ, np.float64) / kmax)
    q = np.log(np.abs(Z[:, cols]).clip(1e-12))
    A = PL.T @ (w[:, None] * PL) + 1e-12 * np.eye(PL.shape[1])
    beta = np.linalg.solve(A, PL.T @ (w[:, None] * q.T)).T
    PS = leg(np.clip(np.asarray(k_all, np.float64) / kmax, -1, 1))
    return Z * np.exp(-(beta @ PS.T)), beta


# ---------------------------------------------------------------- torch versions
try:
    import torch
    import torch.nn as nn
except ImportError:   # local numpy-only tests
    torch = None


if torch is not None:
    def unwrap_t(p):
        """numpy.unwrap along the last axis (default discont pi, period 2 pi), float64"""
        dd = p[..., 1:] - p[..., :-1]
        ddmod = torch.remainder(dd + math.pi, 2 * math.pi) - math.pi
        ddmod = torch.where((ddmod == -math.pi) & (dd > 0), torch.full_like(ddmod, math.pi), ddmod)
        corr = torch.where(dd.abs() < math.pi, torch.zeros_like(dd), ddmod - dd)
        return torch.cat([p[..., :1], p[..., 1:] + torch.cumsum(corr, -1)], -1)

    def wfit_t(P, q, w):
        """P (J, D) float64, q, w (B, J) -> (B, D)"""
        A = torch.einsum("jd,nj,je->nde", P, w, P) + 1e-12 * torch.eye(P.shape[1], dtype=P.dtype, device=P.device)
        b = torch.einsum("jd,nj,nj->nd", P, w, q)
        return torch.linalg.solve(A, b[..., None])[..., 0]

    class LSC(nn.Module):
        """M1. k_all: signed bin of every column of the spectra it will see; cand: candidate columns (ascending bins);
        N: FFT size of the timing ramp; kmax: v = k / kmax. Call build(Zc_train) once before use (numpy, deterministic)."""

        def __init__(self, k_all, cand, N, kmax):
            super().__init__()
            self.N, self.kmax = int(N), float(kmax)
            self.register_buffer("k_all", torch.as_tensor(np.asarray(k_all, np.float64)))
            self.register_buffer("cand", torch.as_tensor(np.asarray(cand, np.int64)))
            self.register_buffer("cols", torch.zeros(0, dtype=torch.long))
            self.register_buffer("kJ", torch.zeros(0, dtype=torch.float64))
            self.register_buffer("ref", torch.zeros(0, dtype=torch.complex128))
            self.register_buffer("coh", torch.zeros(0, dtype=torch.float64))
            self.register_buffer("tau_grid", torch.as_tensor(TAU_GRID))
            self.register_buffer("PS", torch.as_tensor(leg(np.clip(np.asarray(k_all, np.float64) / kmax, -1, 1))))
            self.info = {}

        def build(self, Zc):
            kc = self.k_all.cpu().numpy()[self.cand.cpu().numpy()]
            ref, c, keep, share = lsc_template_np(Zc, kc, self.N)
            dev = self.k_all.device
            self.cols = self.cand[torch.as_tensor(np.nonzero(keep)[0], device=self.cand.device)]
            self.kJ = torch.as_tensor(kc[keep], device=dev)
            self.ref = torch.as_tensor(ref[keep], device=dev)
            self.coh = torch.as_tensor(c, device=dev)
            self.PL = torch.as_tensor(leg(kc[keep] / self.kmax), device=dev)
            self.E = torch.exp(2j * math.pi * torch.outer(self.tau_grid, self.kJ) / self.N)
            self.info = dict(n_template=int(len(Zc)), n_candidates=int(len(kc)), n_fit=int(keep.sum()),
                             coherence_pct=[float(np.percentile(c, q)) for q in (0, 10, 50, 90, 100)], start_share=share)
            return ref, c, keep

        def forward(self, Z, return_fit=False):
            """Z (B, M) complex -> Z / H, same dtype"""
            dt = Z.dtype
            Z = Z.to(torch.complex128)
            R = Z[:, self.cols] * torch.conj(self.ref)
            Rn = R / R.abs().clamp(min=1e-12)
            tau = self.tau_grid[(Rn @ self.E.T).abs().argmax(1)]
            R = R * torch.exp(2j * math.pi * torch.outer(tau, self.kJ) / self.N)
            phi0 = torch.angle(R.sum(1))
            R = R * torch.exp(-1j * phi0)[:, None]
            w = R.abs() ** 2
            w = w / w.mean(1, keepdim=True).clamp(min=1e-300)
            bm = wfit_t(self.PL, torch.log(R.abs().clamp(min=1e-12)), w)
            bp = wfit_t(self.PL, unwrap_t(torch.angle(R)), w)
            lnH = torch.complex(bm @ self.PS.T, bp @ self.PS.T + phi0[:, None] - 2 * math.pi * torch.outer(tau, self.k_all) / self.N)
            out = (Z * torch.exp(-lnH)).to(dt)
            return (out, (tau, phi0, bm, bp)) if return_fit else out


    class LSCAmp(nn.Module):
        """M1a (amplitude only). k_all: signed bin of every column; cand: fit columns; kmax: v = k / kmax. build(Zc_train) once."""

        def __init__(self, k_all, cand, kmax):
            super().__init__()
            self.kmax = float(kmax)
            k_all = np.asarray(k_all, np.float64)
            self.register_buffer("k_all", torch.as_tensor(k_all))
            self.register_buffer("cols", torch.as_tensor(np.asarray(cand, np.int64)))
            self.register_buffer("kJ", torch.as_tensor(k_all[np.asarray(cand)]))
            self.register_buffer("w", torch.zeros(len(cand), dtype=torch.float64))
            self.register_buffer("proj", torch.zeros(5, len(cand), dtype=torch.float64))
            self.register_buffer("PS", torch.as_tensor(leg(np.clip(k_all / kmax, -1, 1))))
            self.info = {}

        def build(self, Zc):
            w = lsc_amp_weights_np(Zc)
            PL = leg(self.kJ.cpu().numpy() / self.kmax)
            A = PL.T @ (w[:, None] * PL) + 1e-12 * np.eye(PL.shape[1])
            proj = np.linalg.solve(A, PL.T * w[None, :])                          # (5, J): beta = proj @ ln|Z_J|
            dev = self.k_all.device
            self.w = torch.as_tensor(w, device=dev)
            self.proj = torch.as_tensor(proj, device=dev)
            self.info = dict(n_template=int(len(Zc)), n_fit=int(len(w)), weights_finite=bool(np.isfinite(w).all()),
                             weight_pct=[float(np.percentile(w, q)) for q in (0, 10, 50, 90, 100)])
            return w

        def forward(self, Z, return_fit=False):
            dt = Z.dtype
            Z = Z.to(torch.complex128)
            beta = torch.log(Z[:, self.cols].abs().clamp(min=1e-12)) @ self.proj.T
            out = (Z * torch.exp(-(beta @ self.PS.T))).to(dt)
            return (out, beta) if return_fit else out

    class PhaseOrbit(nn.Module):
        """M2's copies. kdom: signed bins of the TPh domain (n of them, the columns dom_cols of the spectra); k_all: signed bin
        of every column. sample(B) draws (g, |s|) for B packets x 8 copies; phases(Z, g, s) -> (B, 8, M)."""

        def __init__(self, k_all, dom_cols, n, smin, smax, k_copies=8, seed=0):
            super().__init__()
            self.n, self.smin, self.smax, self.kc = int(n), int(smin), int(smax), int(k_copies)
            k_all = np.asarray(k_all, np.float64)
            kdom = k_all[np.asarray(dom_cols)]
            P, dP = leg14(2.0 * kdom / n)
            Pa, _ = leg14(2.0 * np.clip(k_all, kdom.min(), kdom.max()) / n)
            self.register_buffer("k_all", torch.as_tensor(k_all))
            self.register_buffer("dom_cols", torch.as_tensor(np.asarray(dom_cols, np.int64)))
            self.register_buffer("P", torch.as_tensor(P[:, 1:]))
            self.register_buffer("dP", torch.as_tensor(dP[:, 1:]))
            self.register_buffer("Pa", torch.as_tensor(Pa[:, 1:]))
            self.gen = None
            self.seed = int(seed)
            ge = np.random.RandomState(self.seed + 37)                      # the fixed evaluation copies
            self.eval_g = ge.randn(self.kc, 3)
            self.eval_s = ge.randint(self.smin, self.smax + 1, self.kc) if self.smax > 0 else np.zeros(self.kc, int)

        def sample(self, B, device):
            if self.gen is None:
                self.gen = torch.Generator(device=device)
                self.gen.manual_seed(self.seed + 31)
            g = torch.randn(B, self.kc, 3, generator=self.gen, device=device, dtype=torch.float64)
            s = (torch.randint(self.smin, self.smax + 1, (B, self.kc), generator=self.gen, device=device).double()
                 if self.smax > 0 else torch.zeros(B, self.kc, dtype=torch.float64, device=device))
            return g, s

        def fixed(self, B, device):
            g = torch.as_tensor(self.eval_g, device=device)[None].expand(B, -1, -1)
            s = torch.as_tensor(self.eval_s.astype(np.float64), device=device)[None].expand(B, -1)
            return g, s

        def phases(self, Z, g, s):
            """Z (B, M) complex (energy over the domain bins sets tbar); g (B, K, 3); s (B, K) -> phase (B, K, M) float64"""
            Pe = (Z[:, self.dom_cols].abs() ** 2).double()                  # (B, n)
            f = g @ self.P.T                                                # (B, K, n)
            fm = f.mean(-1, keepdim=True)
            nrm = torch.sqrt(((f - fm) ** 2).mean(-1, keepdim=True)).clamp(min=1e-30)
            A = TPH_A * s[..., None]
            tau = (A / math.pi) * (g @ self.dP.T) / nrm
            tbar = (Pe[:, None, :] * tau).sum(-1) / Pe.sum(-1)[:, None].clamp(min=1e-30)
            return -A * ((g @ self.Pa.T) - fm) / nrm + 2 * math.pi * self.k_all * tbar[..., None] / self.n
