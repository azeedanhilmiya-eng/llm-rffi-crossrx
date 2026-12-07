"""Builds small_run9.py from small_run8.py (md5 8bbb52db...) by exact string replacements; every old string must occur
exactly once. Experiment 59 (pre-registered in 千问实验记录.md, 2026-12-04 01:16): --canon acorr (fixed lag-L
autocorrelation timing metric, L = 20) and the registered tracking pre-check."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run8.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("8bbb52db"), "small_run8.py changed"
out = os.path.join(here, "small_run9.py")
assert not os.path.exists(out), "small_run9.py exists: not overwritten"

R = []
R.append(('"""Experiment 58 (pre-registered',
          '''"""Experiment 59 (pre-registered in 千问实验记录.md, 2026-12-04 01:16; user "继续跑你说的"): arm K with --canon acorr =
TinyK whose timing score is the fixed Schmidl-Cox-type metric
  s[n] = |sum_{m<L} z[n+m] z*[n+m+L]| / sqrt(sum_{m<L} |z[n+m]|^2 * sum_{m<L} |z[n+m+L]|^2), circular indices,
L = --canon_lag (20 = L-STF period at 25 Msps), window = L; no learned score parameters (204,811 parameters).
Registered pre-check at start-up (arm K, acorr): on the first 2000 validation windows, aligned (cls 0, snr0 >= 10) and
late (cls 1, D > 0, snr0 >= 10) windows: corr(tau, D) >= 0.8 and slope in [0.8, 1.25], tau centred on the circular mean
over aligned windows. TKP = --arm K --canon acorr --shift_aug 0 --warmup 200; TKPA = the same with --shift_aug 0.5.
All other arms: small_run8.py's code, unchanged. small_run8.py's docstring follows.

Experiment 58 (pre-registered'''))
R.append(('p.add_argument("--canon", default="learned", choices=["learned", "fixed"], help="arm K: timing score")',
          'p.add_argument("--canon", default="learned", choices=["learned", "fixed", "acorr"], help="arm K: timing score")\n'
          'p.add_argument("--canon_lag", type=int, default=20, help="arm K, --canon acorr: preamble repetition period (samples)")'))
R.append(("{'_cf' if (a.arm == 'K' and a.canon == 'fixed') else ''}",
          "{'_cf' if (a.arm == 'K' and a.canon == 'fixed') else ''}{'_ac' if (a.arm == 'K' and a.canon == 'acorr') else ''}"
          "{f'L{a.canon_lag}' if (a.arm == 'K' and a.canon == 'acorr' and a.canon_lag != 20) else ''}"))
R.append(('class TimingCanon(nn.Module):',
          '''def _csum(f, W):
    """experiment 59: circular sums f[n] + ... + f[n + W - 1] along the last axis"""
    c = torch.cumsum(torch.cat([f, f[..., :W - 1]], -1), -1)
    c = torch.cat([torch.zeros_like(c[..., :1]), c], -1)
    return c[..., W:] - c[..., :-W]


def acorr_score(x, L):
    """experiment 59: |sum_{m<L} z[n+m] z*[n+m+L]| / sqrt(P1 P2), circular; phase- and CFO-invariant, shift-equivariant"""
    zr, zi = x[:, 0], x[:, 1]
    zr2, zi2 = torch.roll(zr, -L, -1), torch.roll(zi, -L, -1)
    cr, ci = _csum(zr * zr2 + zi * zi2, L), _csum(zi * zr2 - zr * zi2, L)
    p1, p2 = _csum(zr ** 2 + zi ** 2, L), _csum(zr2 ** 2 + zi2 ** 2, L)
    return torch.sqrt(cr ** 2 + ci ** 2) / (torch.sqrt(p1 * p2) + 1e-6)


class TimingCanon(nn.Module):'''))
R.append(('    def __init__(self, fixed=False):\n        super().__init__()\n        self.fixed = fixed\n',
          '    def __init__(self, fixed=False, lag=0):\n        super().__init__()\n        self.fixed, self.lag = fixed, lag\n'))
R.append(('    def score(self, x):\n        if self.fixed:\n',
          '    def score(self, x):\n        if self.lag:\n            return acorr_score(x, self.lag)\n        if self.fixed:\n'))
R.append(('    def __init__(self, d, layers, heads, ff, dr, n_cls, fixed=False):',
          '    def __init__(self, d, layers, heads, ff, dr, n_cls, fixed=False, lag=0):'))
R.append(('        self.canon = TimingCanon(fixed)', '        self.canon = TimingCanon(fixed or lag > 0, lag)'))
R.append(('TinyK(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.canon == "fixed") if a.arm == "K"',
          'TinyK(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.canon == "fixed", a.canon_lag if a.canon == "acorr" else 0) if a.arm == "K"'))
R.append(('    _exp = chk["params"]["T"] + (0 if a.canon == "fixed" else 2 * CANON_C * CANON_L + CANON_C)',
          '    _exp = chk["params"]["T"] + (0 if a.canon in ("fixed", "acorr") else 2 * CANON_C * CANON_L + CANON_C)'))
R.append(('    assert n_par == (204811 if a.canon == "fixed" else 205347)',
          '    assert n_par == (204811 if a.canon in ("fixed", "acorr") else 205347)'))
R.append(('    assert _cnp <= 1e-4, "arm K canonical spectrum differs from numpy: stop"\n',
          '''    assert _cnp <= 1e-4, "arm K canonical spectrum differs from numpy: stop"
if a.arm == "K" and a.canon == "acorr":   # experiment 59 registered pre-check: tau follows the packet start
    import resync_eval as rse  # noqa: E402
    import fresh_data2 as fdat  # noqa: E402
    _info = rse.estimate(rse.to_complex(xs).astype(np.complex128), rse.T_REF)
    _cls, _D, _s0 = _info["cls"].astype(int), _info["D"].astype(int), fdat.snr0(xs)
    model.eval()
    with torch.no_grad():
        _tt = np.concatenate([model.canon(torch.from_numpy(np.ascontiguousarray(xs[i:i + 500])).to(DEV))[0].double().cpu().numpy()
                              for i in range(0, len(xs), 500)])
    model.train()
    _al = (_cls == 0) & (_s0 >= 10)
    _sel = _al | ((_cls == 1) & (_D > 0) & (_s0 >= 10))
    _mu = np.angle(np.exp(2j * np.pi * _tt[_al] / 256).mean()) * 256 / (2 * np.pi)
    _dd = (_tt - _mu + 128) % 256 - 128
    _corr = float(np.corrcoef(_dd[_sel], _D[_sel])[0, 1])
    _slope = float(np.polyfit(_D[_sel], _dd[_sel], 1)[0])
    chk["exp59_track"] = dict(n_aligned=int(_al.sum()), n_late=int((_sel & ~_al).sum()), corr=_corr, slope=_slope,
                              spread_aligned_p90=float(np.percentile(np.abs(_dd[_al]), 90)))
    log(f"self-check exp59 tracking (corr >= 0.8, slope in [0.8, 1.25]): {chk['exp59_track']}")
    assert _corr >= 0.8 and 0.8 <= _slope <= 1.25, "arm K acorr: tau does not follow the packet start: stop"
'''))
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
