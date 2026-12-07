"""exp81_dirs.py (2026-12-05 21:2x; experiment 81, pre-registered in 千问实验记录.md at 21:16, user "Register it").
Per-window estimators and parametric transformations of the seven directions; numpy only (no torch), used by
exp81_measure.py on the server and by the local tests.

Windows: complex z (n, 256) at 25 Msps (WiSig ManyRx, non_equalized). Estimation only on aligned L-STF windows: the first
200 samples (10 L-STF periods of 20 samples), 200-point DFT, the 12 L-STF tones (bins +-10 ... +-60 = +-1.25 ... +-7.5 MHz);
a window is kept when the tones hold >= 60 % of the 200-sample energy (as the 12-04 exploration).

The tones are first divided by the standard 802.11 L-STF symbols (subcarriers -24..24 step 4; checked at 21:3x on the local
cache: the adjacent-tone phase differences drop from 1.77 to 0.10 rad rms, so the phase is smooth and unwraps reliably; the
12-04 exploration had not divided, so its phase rows carried the sequence's own +-pi pattern).
Parameters, 15 per window (column order PNAMES):
  A1..A4    ln|tone|, Legendre P1..P4 of v = k / 83 (k = the tone's frequency in 256-point bins = 12.8 m, m = +-1..+-6),
            fitted jointly with P0 (ordinary least squares over the 12 tones);
  Ph2..Ph4  tone phase after the timing grid and the common phase are removed, Legendre P2..P4 of the same v (P0, P1 fitted too);
  tau       fine timing in samples, period 20 (one L-STF period), wrapped to [-10, 10): grid value + the residual P1 slope;
  E1..E3    ln|c_p| with c_p = sum_n z[20 p + n] conj(m[n]) (m = the window's mean period), Legendre P1..P3 of t_p = (2p - 9) / 9;
  eps       carrier frequency offset in cycles per sample: the P1 coefficient c1 of unwrap(angle c_p) is 2 pi 90 eps;
  Ps2, Ps3  P2, P3 of the same phase trajectory;
  snr       10 log10(Ps / (P - Ps)) from periods 4..7 only, capped at 40 dB: Ps = |sum_{80 <= n < 140} z[n + 20] conj z[n]| / 60,
            P = the mean of the powers of z[80:140] and z[100:160] (so P >= Ps) (amendment 21:5x: period 3, samples 60..79, is
            about 40 % weaker in almost every window and the last periods are cut in slightly late windows, so the 10-period
            version is capped near 13 dB).
  q         (not a parameter) the same periodicity measure over all 10 periods; Ph2..Ph4 and tau are kept only where
            q >= 10 dB (amendment 21:5x: below it the phase estimator does not follow applied changes, V2 slope 0.4-0.8,
            correlation 0.1-0.6; at q >= 10 dB slope 0.99, correlation 1.00; local cache, 8 receivers, day 0).
Directions (DIRS): A = A1..A4, Ph = Ph2..Ph4, T = tau, F = eps, Ps = Ps2, Ps3, E = E1..E3, N = snr.

Transformations (apply_dirs), parameter changes d (n, 14):
  frequency domain, on the 256-point spectrum in fftshift order (k = -128..127):
    A:  exp(sum_j dA_j P_j(clip(k / 83, -1, 1)))      (M1a's basis: M1a removes it exactly)
    Ph: exp(j sum_j dPh_j P_j(clip(k / 83, -1, 1)))
    T:  exp(-j 2 pi k dtau / 256)                     (circular delay by dtau samples)
  time domain, n = 0..255, t(n) = clip((n - 99.5) / 90, -1.1, 1.1):
    E:  exp(sum_j dE_j P_j(t));  Ps: exp(j sum_j dPs_j P_j(t));  F: exp(j 2 pi deps n)
  N: when dsnr < 0, complex Gaussian noise is added so that a window at the link's mean SNR s goes to s + dsnr
     (relative noise power (10^(-(s + dsnr) / 10) - 10^(-s / 10)) / (1 + 10^(-s / 10))); nothing when dsnr >= 0.
  Order: E, Ps, F -> FFT -> A, Ph, T -> inverse FFT -> N; every window's power is restored at the end.
"""
import numpy as np

PNAMES = ["A1", "A2", "A3", "A4", "Ph2", "Ph3", "Ph4", "tau", "E1", "E2", "E3", "eps", "Ps2", "Ps3", "snr"]
NP = len(PNAMES)
IX = {n: i for i, n in enumerate(PNAMES)}
DIRS = {"A": ["A1", "A2", "A3", "A4"], "Ph": ["Ph2", "Ph3", "Ph4"], "T": ["tau"], "F": ["eps"], "Ps": ["Ps2", "Ps3"],
        "E": ["E1", "E2", "E3"], "N": ["snr"]}
DIR_ORDER = ["A", "Ph", "T", "F", "Ps", "E", "N"]
# Legendre degree of every Legendre coefficient (for the 1 / (2 j + 1) mean-square weights); scalars get weight 1
DEG = {"A1": 1, "A2": 2, "A3": 3, "A4": 4, "Ph2": 2, "Ph3": 3, "Ph4": 4, "E1": 1, "E2": 2, "E3": 3, "Ps2": 2, "Ps3": 3}
PERIOD = 20.0                                  # L-STF period in samples at 25 Msps
QMIN = 10.0                                    # dB; periodicity over the 10 periods needed by the phase-type parameters
SNR_CAP = 40.0                                 # dB; the 60-sample SNR estimate is not resolved above this
PHASE_TYPE = ["Ph2", "Ph3", "Ph4", "tau"]
TONES = np.array([-60, -50, -40, -30, -20, -10, 10, 20, 30, 40, 50, 60])
S_LSTF = np.array([1 + 1j, -1 - 1j, 1 + 1j, -1 - 1j, -1 - 1j, 1 + 1j, -1 - 1j, -1 - 1j, 1 + 1j, 1 + 1j, 1 + 1j, 1 + 1j])
VT = (TONES / 10.0) * 12.8 / 83.0              # tone positions on v = k / 83
TAU_GRID = np.arange(-10, 10, 0.05)
SLOPE_V = np.pi * (83.0 / 12.8) / 10.0          # a delay d gives tone phase -SLOPE_V * d * v
K256 = np.arange(-128, 128)
TP = (2 * np.arange(10) - 9) / 9.0              # period centres on t
TN = np.clip((np.arange(256) - 99.5) / 90.0, -1.1, 1.1)


def leg(v, deg=4):
    out = [np.ones_like(v), v, (3 * v ** 2 - 1) / 2, (5 * v ** 3 - 3 * v) / 2, (35 * v ** 4 - 30 * v ** 2 + 3) / 8]
    return np.stack(out[:deg + 1], -1)


PV = leg(VT)                                   # (12, 5)
PINV_V = np.linalg.pinv(PV)                    # (5, 12)
PTP = leg(TP, 3)                               # (10, 4)
PINV_T = np.linalg.pinv(PTP)                   # (4, 10)
PK = leg(np.clip(K256 / 83.0, -1, 1))          # (256, 5)
PTN = leg(TN, 3)                               # (256, 4)
EGRID = np.exp(2j * np.pi * np.outer(TAU_GRID, TONES) / 200)   # (n_tau, 12): undoes a delay tau


def wrap(tau):
    """wrap a timing (difference) to [-10, 10)"""
    return (np.asarray(tau) + PERIOD / 2) % PERIOD - PERIOD / 2


def estimate(z, chunk=4096):
    """z (n, 256) complex -> theta (n, 15) float64, kept (n,) bool, share (n,), q (n,) (theta is nan where not kept; the
    phase-type parameters Ph2..Ph4 and tau are nan also where q < 10 dB)"""
    z = np.asarray(z)
    n = len(z)
    th = np.full((n, NP), np.nan)
    share = np.zeros(n)
    qual = np.full(n, -np.inf)
    for i in range(0, n, chunk):
        x = z[i:i + chunk, :200].astype(np.complex128)
        X = np.fft.fft(x, axis=1)
        T = X[:, TONES % 200]
        sh = (np.abs(T) ** 2).sum(1) / np.maximum((np.abs(X) ** 2).sum(1), 1e-30)
        share[i:i + len(x)] = sh
        T = T / S_LSTF[None, :]
        # frequency domain: timing grid, common phase, Legendre fits
        g = np.abs(T @ EGRID.T)
        tau0 = TAU_GRID[g.argmax(1)]
        R = T * np.exp(2j * np.pi * np.outer(tau0, TONES) / 200)
        R = R * np.exp(-1j * np.angle(R.sum(1, keepdims=True)))
        ph = np.unwrap(np.angle(R), axis=1)
        cph = ph @ PINV_V.T                                    # (m, 5)
        cam = np.log(np.maximum(np.abs(R), 1e-30)) @ PINV_V.T  # (m, 5)
        tau = wrap(tau0 - cph[:, 1] / SLOPE_V)
        # time domain: per-period correlation with the mean period
        Zp = x.reshape(len(x), 10, 20)
        m = Zp.mean(1)
        c = (Zp * np.conj(m)[:, None, :]).sum(2)                # (m, 10)
        ce = np.log(np.maximum(np.abs(c), 1e-30)) @ PINV_T.T     # (m, 4)
        cp = np.unwrap(np.angle(c), axis=1) @ PINV_T.T          # (m, 4)
        eps = cp[:, 1] / (2 * np.pi * 90.0)
        Ps = np.abs((x[:, 20:200] * np.conj(x[:, :180])).sum(1)) / 180.0          # periodicity over all 10 periods
        P = (np.abs(x) ** 2).mean(1)
        qual[i:i + len(x)] = 10 * np.log10(np.maximum(Ps, 1e-30) / np.maximum(P - Ps, 1e-6 * P))
        Ps4 = np.abs((x[:, 100:160] * np.conj(x[:, 80:140])).sum(1)) / 60.0        # SNR from periods 4..7 only
        P4 = 0.5 * ((np.abs(x[:, 80:140]) ** 2).mean(1) + (np.abs(x[:, 100:160]) ** 2).mean(1))   # >= Ps4 (Cauchy-Schwarz)
        snr = np.minimum(10 * np.log10(np.maximum(Ps4, 1e-30) / np.maximum(P4 - Ps4, 1e-12 * P4)), SNR_CAP)
        blk = np.column_stack([cam[:, 1:5], cph[:, 2:5], tau, ce[:, 1:4], eps, cp[:, 2:4], snr])
        th[i:i + len(x)] = blk
    kept = share >= 0.6
    th[~kept] = np.nan
    weak = kept & ~(qual >= QMIN)                 # amendment 21:5x: phase-type parameters need q >= 10 dB
    th[np.ix_(weak, [IX[p] for p in PHASE_TYPE])] = np.nan
    return th, kept, share, qual


def diff(a, b):
    """parameter differences a - b (tau wrapped)"""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    d[..., IX["tau"]] = wrap(d[..., IX["tau"]])
    return d


def pair_table(th, rx, tx, n_rx, n_tx):
    """link means M (n_rx, n_tx, 15) (nan where a link has no kept window; tau = circular mean), counts, tau resultant"""
    M = np.full((n_rx, n_tx, NP), np.nan)
    cnt = np.zeros((n_rx, n_tx), int)
    res = np.full((n_rx, n_tx), np.nan)
    ok = np.isfinite(th[:, 0])
    j = IX["tau"]
    for r in range(n_rx):
        for t in range(n_tx):
            s = ok & (rx == r) & (tx == t)
            cnt[r, t] = int(s.sum())
            if cnt[r, t] == 0:
                continue
            v = th[s]
            with np.errstate(all="ignore"):
                M[r, t] = np.nanmean(v, 0) if np.isfinite(v).any() else np.nan
            vt = v[np.isfinite(v[:, j]), j]
            if len(vt):
                u = np.exp(2j * np.pi * vt / PERIOD).mean()
                M[r, t, j] = np.angle(u) * PERIOD / (2 * np.pi)
                res[r, t] = float(np.abs(u))
            else:
                M[r, t, j] = np.nan
    return M, cnt, res


def decompose(M, rows):
    """two-way decomposition of the link means over the receivers `rows`: per parameter sd_rx, sd_tx, sd_inter (tau: about
    the grand circular mean, wrapped)"""
    A = M[rows].copy()                                  # (R, T, 15)
    j = IX["tau"]
    ang = np.exp(2j * np.pi * A[..., j] / PERIOD)
    g = np.angle(np.nanmean(ang)) * PERIOD / (2 * np.pi)
    A[..., j] = wrap(A[..., j] - g)
    out = {}
    for k, name in enumerate(PNAMES):
        X = A[..., k]
        mu = np.nanmean(X)
        a = np.nanmean(X, 1) - mu
        b = np.nanmean(X, 0) - mu
        e = X - mu - a[:, None] - b[None, :]
        out[name] = dict(mu=float(mu), sd_rx=float(np.nanstd(a, ddof=1)), sd_tx=float(np.nanstd(b, ddof=1)),
                         sd_inter=float(np.nanstd(e, ddof=1)), cells=int(np.isfinite(X).sum()))
    return out


def direction_summary(dec):
    """per direction: gap g = sqrt(sum w (sd_rx^2 + sd_inter^2)), device d = sqrt(sum w sd_tx^2), rho = d^2 / g^2"""
    out = {}
    for D in DIR_ORDER:
        w = np.array([1.0 / (2 * DEG[p] + 1) if p in DEG else 1.0 for p in DIRS[D]])
        g2 = sum(wi * (dec[p]["sd_rx"] ** 2 + dec[p]["sd_inter"] ** 2) for wi, p in zip(w, DIRS[D]))
        d2 = sum(wi * dec[p]["sd_tx"] ** 2 for wi, p in zip(w, DIRS[D]))
        out[D] = dict(gap=float(np.sqrt(g2)), device=float(np.sqrt(d2)), rho=float(d2 / g2) if g2 > 0 else float("nan"))
    return out


def apply_dirs(z, d, which, snr_base=None, rng=None):
    """z (n, 256) complex, d (n, 15) parameter changes (nan rows: window left unchanged), which: iterable of direction
    names. snr_base (n,) link mean SNR (dB), needed for N; rng: numpy RandomState for N. Returns complex128 (n, 256)."""
    which = set(which)
    z = np.asarray(z, np.complex128).copy()
    d = np.nan_to_num(np.asarray(d, np.float64), nan=0.0)
    p0 = (np.abs(z) ** 2).sum(1)
    if "E" in which:
        z *= np.exp(d[:, [IX["E1"], IX["E2"], IX["E3"]]] @ PTN[:, 1:4].T)
    if "Ps" in which:
        z *= np.exp(1j * (d[:, [IX["Ps2"], IX["Ps3"]]] @ PTN[:, 2:4].T))
    if "F" in which:
        z *= np.exp(2j * np.pi * d[:, [IX["eps"]]] * np.arange(256)[None, :])
    if which & {"A", "Ph", "T"}:
        Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
        if "A" in which:
            Z *= np.exp(d[:, [IX["A1"], IX["A2"], IX["A3"], IX["A4"]]] @ PK[:, 1:5].T)
        if "Ph" in which:
            Z *= np.exp(1j * (d[:, [IX["Ph2"], IX["Ph3"], IX["Ph4"]]] @ PK[:, 2:5].T))
        if "T" in which:
            Z *= np.exp(-2j * np.pi * np.outer(d[:, IX["tau"]], K256) / 256.0)
        z = np.fft.ifft(np.fft.ifftshift(Z, axes=1), axis=1)
    if "N" in which:
        assert snr_base is not None and rng is not None
        s = np.asarray(snr_base, np.float64)
        ds = d[:, IX["snr"]]
        rel = (10 ** (-(s + ds) / 10) - 10 ** (-s / 10)) / (1 + 10 ** (-s / 10))
        rel = np.where((ds < 0) & np.isfinite(rel), rel, 0.0)
        pw = (np.abs(z) ** 2).mean(1)
        sd = np.sqrt(rel * pw / 2)
        noise = rng.randn(*z.shape) + 1j * rng.randn(*z.shape)   # drawn for every window: same stream for any subset
        z = z + sd[:, None] * noise
    z *= np.sqrt(p0 / np.maximum((np.abs(z) ** 2).sum(1), 1e-30))[:, None]
    return z


def draws_R(rx, tx, M, train_rows, rng):
    """scale R: for every window (rx, tx) another training receiver r' with the same transmitter's link mean;
    returns d (n, 15) = M[r', t] - M[r, t] (nan rows when not available) and r' (-1 when not available)"""
    n = len(rx)
    d = np.full((n, NP), np.nan)
    rp = np.full(n, -1)
    valid = np.isfinite(M[..., 0])                    # the link has at least one kept window (A1 is never phase-type)
    for i in range(n):
        r, t = int(rx[i]), int(tx[i])
        cand = [q for q in train_rows if q != r and valid[q, t]]
        u = rng.randint(len(cand)) if cand else -1     # deterministic given the data; same draws for every model
        if not valid[r, t] or u < 0:
            continue
        rp[i] = cand[u]
        d[i] = diff(M[cand[u], t], M[r, t])
    return d, rp


def draws_W(rx, tx, th_pool, rx_pool, tx_pool, rng):
    """scale W: for every window and every direction, two random windows w1 != w2 of its own link (rx, tx) among those
    where the direction's parameters exist; d[:, S] = theta[w1, S] - theta[w2, S] (nan where the link has < 2 of them)"""
    n = len(rx)
    d = np.full((n, NP), np.nan)
    for Dn in DIR_ORDER:
        cols = [IX[p] for p in DIRS[Dn]]
        ok = np.isfinite(th_pool[:, cols]).all(1)
        index = {}
        for i in np.nonzero(ok)[0]:
            index.setdefault((int(rx_pool[i]), int(tx_pool[i])), []).append(i)
        for i in range(n):
            lst = index.get((int(rx[i]), int(tx[i])), [])
            a, b = rng.randint(max(len(lst), 1)), rng.randint(max(len(lst), 1))   # two draws per window and direction
            if len(lst) < 2:
                continue
            if a == b:
                b = (b + 1) % len(lst)
            d[i, cols] = diff(th_pool[lst[a]], th_pool[lst[b]])[cols]
    return d


def check_v2(z, th, d, which):
    """V2: apply d along `which` to the kept windows z, re-estimate, regress the estimated change on the applied change for
    every coefficient of the direction: slope (with intercept) and correlation"""
    cols = [IX[p] for p in DIRS[which]]
    rows = np.isfinite(th[:, cols]).all(1) & np.isfinite(d[:, cols]).all(1)
    z2 = apply_dirs(z[rows], d[rows], [which])
    th2 = estimate(z2)[0]
    ok = np.isfinite(th2[:, cols]).all(1)
    out = {}
    for p in DIRS[which]:
        k = IX[p]
        a = d[rows][ok, k]
        e = (wrap(th2[ok, k] - th[rows][ok, k]) if p == "tau" else th2[ok, k] - th[rows][ok, k])
        if len(a) < 10 or np.std(a) == 0:
            out[p] = dict(n=int(len(a)), slope=float("nan"), corr=float("nan"))
            continue
        C = np.cov(a, e)
        out[p] = dict(n=int(len(a)), slope=float(C[0, 1] / C[0, 0]), corr=float(C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])),
                      applied_sd=float(np.std(a)))
    return out


def check_v2_noise(z, th, rng, drop=3.0):
    """V2 for N: windows with estimated SNR in [10, 25] dB get noise for -3 dB; median of the estimated drop"""
    s = th[:, IX["snr"]]
    rows = np.isfinite(s) & (s >= 10) & (s <= 25)
    d = np.zeros((int(rows.sum()), NP))
    d[:, IX["snr"]] = -drop
    z2 = apply_dirs(z[rows], d, ["N"], snr_base=s[rows], rng=rng)
    th2, kept2 = estimate(z2)[:2]
    est = s[rows] - th2[:, IX["snr"]]
    return dict(n=int(rows.sum()), kept_after=float(kept2.mean()) if rows.any() else float("nan"),
                median_drop=float(np.nanmedian(est)) if rows.any() else float("nan"))
