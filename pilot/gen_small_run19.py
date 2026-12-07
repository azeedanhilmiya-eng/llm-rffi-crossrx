"""Builds small_run19.py from small_run18.py (md5 59bada87...) by exact string replacements; every old string must occur
exactly once. Experiment 73 (pre-registered in 千问实验记录.md, 2026-12-04; user "你尽量把九小时跑满，把我们需要的验证都跑上"):
two more kinds of --shift_aug that change only the spectrum's phase or only its magnitude, never moving the window."""
import hashlib
import os

HELPERS = '''def _leg(n):   # experiment 73: Legendre P1..P4 and their derivatives on u = 2 k / n (k signed bin)
    u = 2.0 * (np.fft.fftfreq(n) * n) / n
    P = np.stack([u, (3 * u ** 2 - 1) / 2, (5 * u ** 3 - 3 * u) / 2, (35 * u ** 4 - 30 * u ** 2 + 3) / 8], 1)
    dP = np.stack([np.ones_like(u), 3 * u, (15 * u ** 2 - 3) / 2, (35 * u ** 3 - 15 * u) / 2], 1)
    return P, dP


def pert_phs(Zi, s_, rng):
    """experiment 73: random smooth all-pass. Phase -A f(u), f = Gaussian-weighted P2..P4, mean removed, unit RMS over the
    bins; A = 0.46832 |s| rad (the RMS of quad's phase at the same |s|). The energy-weighted mean group delay is removed with a
    linear phase, so the window does not move. Returns the new spectrum and the group delay (samples) of every bin."""
    n = len(Zi)
    P, dP = _leg(n)
    g = rng.randn(3)
    f = P[:, 1:] @ g
    fm = f.mean()
    nrm = np.sqrt(((f - fm) ** 2).mean())
    A = 0.46832 * abs(s_)
    tau = (A / np.pi) * (dP[:, 1:] @ g) / nrm            # group delay of exp(-j A f): -(n / 2 pi) d phase / dk
    Pi = np.abs(Zi) ** 2
    tbar = float((Pi * tau).sum() / max(Pi.sum(), 1e-30))
    k = np.fft.fftfreq(n) * n
    return Zi * np.exp(1j * (-A * (f - fm) / nrm + 2 * np.pi * k * tbar / n)), tau - tbar


def pert_mag(Zi, rng, db):
    """experiment 73: random smooth gain. 20 log10 |H| = db x h(u), h = Gaussian-weighted P1..P4, mean removed, unit RMS over
    the bins (so the RMS gain ripple is db dB); |H| real and positive: the phase is unchanged. Returns the new spectrum and
    the gain in dB of every bin."""
    n = len(Zi)
    P, _ = _leg(n)
    h = P @ rng.randn(4)
    h = (h - h.mean()) / np.sqrt(((h - h.mean()) ** 2).mean())
    return Zi * 10 ** (db * h / 20), db * h


'''

SELFCHECK = '''if a.shift_aug and a.shift_mode in ("phs", "mag"):   # experiment 73 self-checks (registered)
    _rng = np.random.RandomState(73)
    _Z = np.fft.fft(xs[:64, 0].astype(np.float64) + 1j * xs[:64, 1].astype(np.float64), axis=1)
    _nq = _Z.shape[1]
    _o = np.argsort(np.fft.fftfreq(_nq))
    _res = dict(mean_group_delay_within_1=[], num_vs_formula=[], mag_change=[], phase_change=[], rms_db=[])
    for _j in range(len(_Z)):
        _P = np.abs(_Z[_j]) ** 2
        if a.shift_mode == "phs":
            _Zp, _tau = pert_phs(_Z[_j], 20, _rng)
            _res["mean_group_delay_within_1"].append(abs(float((_P * _tau).sum() / _P.sum())) <= 1)
            _phd = np.unwrap(np.angle(_Zp / np.where(np.abs(_Z[_j]) > 0, _Z[_j], 1))[_o])
            _num = -(_nq / (2 * np.pi)) * np.diff(_phd)                       # numerical group delay between sorted bins
            _res["num_vs_formula"].append(float(np.abs(_num - 0.5 * (_tau[_o][1:] + _tau[_o][:-1])).max()))
            _res["mag_change"].append(float(np.abs(np.abs(_Zp) - np.abs(_Z[_j])).max() / np.abs(_Z[_j]).max()))
        else:
            _Zp, _hdb = pert_mag(_Z[_j], _rng, a.mag_db)
            _ok = np.abs(_Z[_j]) > 1e-9 * np.abs(_Z[_j]).max()
            _res["phase_change"].append(float(np.abs(np.angle(_Zp[_ok] / _Z[_j][_ok])).max()))
            _res["rms_db"].append(float(np.sqrt((_hdb ** 2).mean())))
    chk["exp73"] = {k_: (float(np.mean(v_)) if k_ == "mean_group_delay_within_1" else float(np.max(np.abs(np.array(v_) - (a.mag_db if k_ == "rms_db" else 0)))))
                    for k_, v_ in _res.items() if v_}
    log(f"self-check exp73 ({a.shift_mode}): {chk['exp73']}")
    if a.shift_mode == "phs":
        assert chk["exp73"]["mean_group_delay_within_1"] >= 0.9, "exp73: the all-pass moves the window: stop"
        assert chk["exp73"]["num_vs_formula"] <= 0.5, "exp73: group delay formula differs from the numerical one: stop"
        assert chk["exp73"]["mag_change"] <= 1e-9, "exp73: the all-pass changes the magnitude: stop"
    else:
        assert chk["exp73"]["phase_change"] <= 1e-9, "exp73: the gain changes the phase: stop"
        assert chk["exp73"]["rms_db"] <= 1e-6, "exp73: RMS gain ripple differs from --mag_db: stop"
'''

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "small_run18.py"), encoding="utf-8").read()
    assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("59bada87"), "small_run18.py changed"
    out = os.path.join(here, "small_run19.py")
    assert not os.path.exists(out), "small_run19.py exists: not overwritten"
    R = [
        ('"""Experiment 68 (pre-registered',
         '''"""Experiment 73 (pre-registered in 千问实验记录.md, 2026-12-04; user "你尽量把九小时跑满，把我们需要的验证都跑上"):
  --shift_mode phs: with probability --shift_aug, the spectrum gets a random smooth all-pass exp(-j A f(u)) (f = Gaussian
                    weights on Legendre P2..P4 of u = 2 k / N, mean removed, unit RMS; A = 0.46832 |s| rad = the RMS of the
                    quad phase at the same |s|, |s| uniform integer in [--shift_min, --shift_max]); the energy-weighted mean
                    group delay is removed with a linear phase, so the window does not move.
  --shift_mode mag: with probability --shift_aug, the spectrum is multiplied by a random smooth gain 10^(--mag_db h(u) / 20)
                    (h = Gaussian weights on P1..P4, mean removed, unit RMS): only the magnitude changes, never the phase.
  Power is restored afterwards as in every mode. TAG gets "_mag<db>" for --shift_mode mag.
  Self-checks (registered): phs with |s| = 20 on 64 windows: |energy-weighted mean group delay| <= 1 sample for >= 90 %,
  the group-delay formula within 0.5 sample of the numerical one, magnitude unchanged (<= 1e-9 relative); mag: phase
  unchanged (<= 1e-9 rad), RMS gain ripple = --mag_db (<= 1e-6 dB).
All other behaviour: small_run18.py's code, unchanged. small_run18.py's docstring follows.

Experiment 68 (pre-registered'''),
        ('choices=["zero", "circ", "trunc", "quad"], help="kind of --shift_aug")',
         'choices=["zero", "circ", "trunc", "quad", "phs", "mag"], help="kind of --shift_aug")\n'
         'p.add_argument("--mag_db", type=float, default=3.0, help="experiment 73, --shift_mode mag: RMS gain ripple (dB)")'),
        ("{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}",
         "{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}{f'{a.mag_db:g}' if a.shift_mode == 'mag' else ''}"),
        ('        elif a.shift_mode == "trunc":   # experiment 60 diagnostics: no shift, one end zeroed\n',
         '''        elif a.shift_mode in ("phs", "mag"):   # experiment 73: random smooth all-pass / random smooth gain
            Zi = np.fft.fft(x[i, 0].astype(np.float64) + 1j * x[i, 1].astype(np.float64))
            zq = np.fft.ifft(pert_phs(Zi, s_, SA_RNG)[0] if a.shift_mode == "phs" else pert_mag(Zi, SA_RNG, a.mag_db)[0])
            y_ = np.stack([zq.real, zq.imag]).astype(x.dtype)
        elif a.shift_mode == "trunc":   # experiment 60 diagnostics: no shift, one end zeroed
'''),
        ('if a.shift_aug and a.shift_mode == "quad":   # experiment 68 self-check (registered): dispersion keeps the window in place\n',
         HELPERS + SELFCHECK +
         'if a.shift_aug and a.shift_mode == "quad":   # experiment 68 self-check (registered): dispersion keeps the window in place\n'),
    ]
    for old, new in R:
        assert src.count(old) == 1, (src.count(old), old[:90])
        src = src.replace(old, new)
    open(out, "w", encoding="utf-8").write(src)
    print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
