"""Builds small_run18.py from small_run16.py (md5 932761eb...) by exact string replacements; every old string must occur
exactly once. Experiment 68 (pre-registered in 千问实验记录.md, 2026-12-04): --shift_mode quad (zero-mean dispersion) and a
TAG suffix for a non-default shift range. small_run18 = small_run17 with the dispersion centred on each window's spectral
energy centroid (amended before any training: real windows have their centroid ~22 bins off DC, which made the
uncentred dispersion move them by ~3.5 samples on average and failed the registered self-check)."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run16.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("932761eb"), "small_run16.py changed"
out = os.path.join(here, "small_run18.py")
assert not os.path.exists(out), "small_run18.py exists: not overwritten"
R = [
    ('"""Experiment 66 (pre-registered',
     '''"""Experiment 68 (pre-registered in 千问实验记录.md, 2026-12-04; user "一直帮我找机制跑验证，直到有效为止"):
  --shift_mode quad: with probability --shift_aug, the window's spectrum is multiplied by exp(-j 2 pi s (k - kc)^2 / N^2)
                     (k signed bin, N = 256, kc = the window's spectral energy centroid, so the mean group delay is 0), s = +-uniform integer in [--shift_min, --shift_max]: zero-mean dispersion,
                     group delay 2 s k / N samples (+-s at the band edges, 0 at the centre); the window as a whole does not
                     move. Same random draws as the other shift modes. Self-check (registered, amended before launch): with s = 20 the energy-weighted mean
                     group delay sum |Z_k|^2 2 s k / N / sum |Z_k|^2 is within +-1 sample for >= 90 % of 64 windows
                     (the cross-correlation peak lag is logged only: a periodic L-STF moves it without moving the window).
  TAG gets "_sr<min>-<max>" when the shift range is not the default [3, 20].
All other behaviour: small_run16.py's code, unchanged. small_run16.py's docstring follows.

Experiment 66 (pre-registered'''),
    ('choices=["zero", "circ", "trunc"], help="kind of --shift_aug")',
     'choices=["zero", "circ", "trunc", "quad"], help="kind of --shift_aug")'),
    ("{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}",
     "{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}{f'_sr{a.shift_min}-{a.shift_max}' if (a.shift_aug and (a.shift_min, a.shift_max) != (3, 20)) else ''}"),
    ('''    """qwen_run_v5's shift_batch, unchanged"""
    x = xb.numpy().copy()
    n = x.shape[-1]
''',
     '''    """qwen_run_v5's shift_batch, unchanged (experiment 68 adds the quad mode)"""
    x = xb.numpy().copy()
    n = x.shape[-1]
    QK = np.fft.fftfreq(n) * n
'''),
    ('        elif a.shift_mode == "trunc":   # experiment 60 diagnostics: no shift, one end zeroed\n',
     '''        elif a.shift_mode == "quad":    # experiment 68: zero-mean dispersion, group delay 2 s k / N
            Zi = np.fft.fft(x[i, 0].astype(np.float64) + 1j * x[i, 1].astype(np.float64))
            Pi = np.abs(Zi) ** 2
            kc = float((Pi * QK).sum() / max(Pi.sum(), 1e-30))   # spectral energy centroid: zero mean group delay
            zq = np.fft.ifft(Zi * np.exp(-2j * np.pi * s_ * (QK - kc) ** 2 / n ** 2))
            y_ = np.stack([zq.real, zq.imag]).astype(x.dtype)
        elif a.shift_mode == "trunc":   # experiment 60 diagnostics: no shift, one end zeroed
'''),
    ('if a.arm == "O":   # experiment 61 self-checks (registered)\n',
     '''if a.shift_aug and a.shift_mode == "quad":   # experiment 68 self-check (registered): dispersion keeps the window in place
    _z = xs[:64, 0].astype(np.float64) + 1j * xs[:64, 1].astype(np.float64)
    _nq = _z.shape[-1]
    _k = np.fft.fftfreq(_nq) * _nq
    _Z = np.fft.fft(_z, axis=1)
    _P = np.abs(_Z) ** 2
    _kc = (_P * _k).sum(1, keepdims=True) / _P.sum(1, keepdims=True)
    _zq = np.fft.ifft(_Z * np.exp(-2j * np.pi * 20 * (_k - _kc) ** 2 / _nq ** 2), axis=1)
    _gd = (_P * (2 * 20 * (_k - _kc) / _nq)).sum(1) / _P.sum(1)   # energy-weighted mean group delay (samples)
    _lag0 = float(np.mean(np.abs(np.fft.ifft(np.fft.fft(_zq, axis=1) * np.conj(_Z), axis=1)).argmax(1) == 0))
    chk["exp68_quad"] = dict(mean_group_delay_within_1=float(np.mean(np.abs(_gd) <= 1)), mean_abs_group_delay=float(np.abs(_gd).mean()),
                             xcorr_lag0_share_logged_only=_lag0)
    log(f"self-check exp68 (dispersion keeps the window in place: |mean group delay| <= 1 sample for >= 90 % of windows): {chk['exp68_quad']}")
    assert chk["exp68_quad"]["mean_group_delay_within_1"] >= 0.9, "exp68: the dispersion moves the window: stop"
if a.arm == "O":   # experiment 61 self-checks (registered)
'''),
]
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:90])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
