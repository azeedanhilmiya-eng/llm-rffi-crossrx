"""Builds small_run8.py from small_run7.py (md5 793231b2...) by exact string replacements; every old string must occur
exactly once. Experiment 58 (pre-registered in 千问实验记录.md, 2026-12-04 00:39, supplement 00:43): arm K = TinyK."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run7.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("793231b2"), "small_run7.py changed"
out = os.path.join(here, "small_run8.py")
assert not os.path.exists(out), "small_run8.py exists: not overwritten"

R = []
R.append(('"""Experiment 57 (pre-registered',
          '''"""Experiment 58 (pre-registered in 千问实验记录.md, 2026-12-04 00:39, supplement 00:43; user "先写登记", "开始写代码"):
arm K = TinyK = a learned timing canonicaliser in front of TinyB (arm T's model, unchanged).
  canonicaliser: 8 complex filters of length 33, circular cross-correlation with the complex window z, log(1 + |.|^2),
                 a learned weighted sum over the 8 outputs -> score s[n]; tau = N / (2 pi) * arg(sum_n s[n] e^{j 2 pi n / N}).
                 --canon fixed: s[n] = |z[n]|^2 (no parameters).
  spectrum     : Z_c[k] = fftshift(fft(z))[k] / 16 * e^{j 2 pi k tau / N}, k = -N/2 .. N/2 - 1, then TinyB's body.
  A circular shift by s moves the scores by s, so tau -> tau + s and Z_c is unchanged: the whole model is exactly
  invariant to circular shifts (any weights); a carrier phase leaves tau unchanged. Zero-padded shifts: approximate.
  Self-checks at start-up (registered): parameters (205,347; fixed 204,811), circular invariance of logits and tau
  (float64, s = 7, -13, 100, <= 1e-6), phase invariance of tau (<= 1e-6), canonical spectrum vs numpy (<= 1e-4).
  The body is built first from the same RNG state as arm T, so TK's body starts from T0's / TA's initial weights.
  tau and |v| of every evaluated window are saved in probs_<tag>.npz.
  TK = --arm K --shift_aug 0 --warmup 200; TKA = --arm K --shift_aug 0.5 --warmup 200; TKF = TK with --canon fixed.
All other arms: small_run7.py's code, unchanged. small_run7.py's docstring follows.

Experiment 57 (pre-registered'''))
R.append(('p.add_argument("--arm", required=True, choices=["B", "A", "R", "T", "D", "F", "E"])',
          'p.add_argument("--arm", required=True, choices=["B", "A", "R", "T", "D", "F", "E", "K"])'))
R.append(('p.add_argument("--tok_kernel", type=int, default=32, help="arm E: length of the stride-1 token filters")',
          'p.add_argument("--tok_kernel", type=int, default=32, help="arm E: length of the stride-1 token filters")\n'
          'p.add_argument("--canon", default="learned", choices=["learned", "fixed"], help="arm K: timing score")'))
R.append(("if a.arm in ('T', 'D', 'F', 'E') else", "if a.arm in ('T', 'D', 'F', 'E', 'K') else"))
R.append(("{f'_k{a.tok_kernel}' if (a.arm == 'E' and a.tok_kernel != 32) else ''}_r{a.round}",
          "{f'_k{a.tok_kernel}' if (a.arm == 'E' and a.tok_kernel != 32) else ''}"
          "{'_cf' if (a.arm == 'K' and a.canon == 'fixed') else ''}_r{a.round}"))
R.append(('def delta_rule(q, k, v, g, beta):',
          '''CANON_C, CANON_L = 8, 33


class TimingCanon(nn.Module):
    """experiment 58: timing score s[n] by a circularly shift-equivariant, carrier-phase-invariant map; tau from the
    angle of the score's first circular harmonic (tau -> tau + s under a circular shift by s)"""

    def __init__(self, fixed=False):
        super().__init__()
        self.fixed = fixed
        if not fixed:
            self.hr = nn.Parameter(torch.randn(CANON_C, 1, CANON_L) / math.sqrt(2 * CANON_L))
            self.hi = nn.Parameter(torch.randn(CANON_C, 1, CANON_L) / math.sqrt(2 * CANON_L))
            self.mix = nn.Parameter(torch.randn(CANON_C) / math.sqrt(CANON_C))

    def score(self, x):
        if self.fixed:
            return (x ** 2).sum(1)
        p = CANON_L // 2
        xp = torch.cat([x[..., -p:], x, x[..., :p]], -1)   # circular padding
        zr, zi = xp[:, :1], xp[:, 1:]
        yr = F.conv1d(zr, self.hr) - F.conv1d(zi, self.hi)  # complex cross-correlation, (n, C, N)
        yi = F.conv1d(zi, self.hr) + F.conv1d(zr, self.hi)
        return torch.einsum("bcn,c->bn", torch.log1p(yr ** 2 + yi ** 2), self.mix)

    def forward(self, x):
        s = self.score(x)
        N = x.shape[-1]
        ang = 2 * math.pi * torch.arange(N, device=x.device, dtype=s.dtype) / N
        vr, vi = (s * torch.cos(ang)).sum(-1), (s * torch.sin(ang)).sum(-1)
        return N / (2 * math.pi) * torch.atan2(vi, vr), torch.sqrt(vr ** 2 + vi ** 2)


def canon_spec(x, tau):
    """experiment 58: fftshift(fft(z)) / 16 * e^{j 2 pi k tau / N}, k = -N/2 .. N/2 - 1; re / im (n, 2, N), x's dtype"""
    N = x.shape[-1]
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0
    k = torch.arange(N, device=x.device, dtype=torch.float64) - N // 2
    ph = 2 * math.pi * k[None, :] * tau.double()[:, None] / N
    Zc = Z * torch.polar(torch.ones_like(ph), ph)
    return torch.stack([Zc.real, Zc.imag], 1).to(x.dtype)


class TinyK(TinyB):
    """experiment 58: TinyB on the timing-canonicalised spectrum"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, fixed=False):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # body first: same initial weights as arm T
        self.canon = TimingCanon(fixed)

    def forward(self, x):
        tau, _ = self.canon(x)
        t = self.in_norm(self.patch(canon_spec(x, tau)).transpose(1, 2)) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


def delta_rule(q, k, v, g, beta):'''))
R.append(('         else TinyE(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.tok_kernel) if a.arm == "E"\n',
          '         else TinyE(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.tok_kernel) if a.arm == "E"\n'
          '         else TinyK(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.canon == "fixed") if a.arm == "K"\n'))
R.append(('    assert _e64 <= 1e-5, "arm E token shift self-check failed: stop"\n',
          '''    assert _e64 <= 1e-5, "arm E token shift self-check failed: stop"
if a.arm == "K":   # experiment 58 self-checks (registered)
    import copy  # noqa: E402
    _exp = chk["params"]["T"] + (0 if a.canon == "fixed" else 2 * CANON_C * CANON_L + CANON_C)
    _mha = getattr(torch.backends, "mha", None)
    _fp_old = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
    if _fp_old is not None:   # float64 copy: keep the reference attention path
        _mha.set_fastpath_enabled(False)
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:256]).to(DEV).double()
    _N = _x.shape[-1]
    _wrap = lambda d_: torch.remainder(d_ + _N / 2, _N) - _N / 2  # noqa: E731
    model.eval()
    with torch.no_grad():
        _l0 = _m64(_x)[1]
        _t0, _ = _m64.canon(_x)
        _inv = {}
        for _s in (7, -13, 100):
            _xs = torch.roll(_x, _s, -1)
            _inv[str(_s)] = dict(logit=float((_m64(_xs)[1] - _l0).abs().max()), tau=float(_wrap(_m64.canon(_xs)[0] - _t0 - _s).abs().max()))
        _xr = torch.stack([_x[:, 0] * math.cos(1.0) - _x[:, 1] * math.sin(1.0), _x[:, 0] * math.sin(1.0) + _x[:, 1] * math.cos(1.0)], 1)
        _ph = float(_wrap(_m64.canon(_xr)[0] - _t0).abs().max())
        _cs = canon_spec(_x, _t0).cpu().numpy()
        _xn = xs[:256].astype(np.float64)
        _Zn = np.fft.fftshift(np.fft.fft(_xn[:, 0] + 1j * _xn[:, 1], axis=1), axes=1) / 16.0
        _Zc = _Zn * np.exp(2j * np.pi * (np.arange(_N) - _N // 2)[None, :] * _t0.cpu().numpy()[:, None] / _N)
        _cnp = float(np.abs(_cs - np.stack([_Zc.real, _Zc.imag], 1)).max())
        _x32 = torch.from_numpy(xs[:256]).to(DEV)
        _xz = torch.zeros_like(_x32)
        _xz[:, :, 7:] = _x32[:, :, :-7]
        _lz = float((model(_xz)[1] - model(_x32)[1]).abs().max())
        _t32, _v32 = model.canon(_x32)
    model.train()
    if _fp_old is not None:
        _mha.set_fastpath_enabled(_fp_old)
    del _m64
    chk["exp58"] = dict(params=int(n_par), params_expected=int(_exp), circular=_inv, phase_tau=_ph, canon_vs_numpy=_cnp,
                        logit_maxdiff_zshift7_untrained=_lz, fastpath_was=_fp_old,
                        vabs_init=dict(min=float(_v32.min()), median=float(_v32.median()), max=float(_v32.max())),
                        tau_init=dict(min=float(_t32.min()), median=float(_t32.median()), max=float(_t32.max())))
    log(f"self-check exp58 (parameters 205347 learned / 204811 fixed; circular shifts: logits and tau <= 1e-6; phase: tau "
        f"<= 1e-6; canonical spectrum vs numpy <= 1e-4; zero-padded shift, |v|, tau: report only): {chk['exp58']}")
    assert n_par == _exp, "arm K parameter count differs from the formula: stop"
    assert n_par == (204811 if a.canon == "fixed" else 205347) or (a.dataset, a.d_model, a.layers, a.heads, a.ff) != ("ManyRx", 64, 4, 4, 256), \\
        "arm K parameter count differs from the registration: stop"
    assert all(v_["logit"] <= 1e-6 and v_["tau"] <= 1e-6 for v_ in _inv.values()), "arm K circular-shift invariance failed: stop"
    assert _ph <= 1e-6, "arm K phase invariance of tau failed: stop"
    assert _cnp <= 1e-4, "arm K canonical spectrum differs from numpy: stop"
'''))
R.append(('\n\nU = {(r, d): load_single_dataset(',
          '''


def predict_tau(x):
    """experiment 58: tau and |v| of every window (arm K)"""
    t_, v_ = [], []
    with torch.no_grad():
        for i in range(0, len(x), a.eval_bs):
            tt, vv = model.canon(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).to(DEV))
            t_.append(tt.float().cpu().numpy()), v_.append(vv.float().cpu().numpy())
    return np.concatenate(t_), np.concatenate(v_)


U = {(r, d): load_single_dataset('''))
R.append(('P, Y, UI, CI = [], [], [], []\n', 'P, Y, UI, CI = [], [], [], []\nTAU, VAB = [], []\n'))
R.append(('    pr = predict_probs(x)\n',
          '    pr = predict_probs(x)\n'
          '    if a.arm == "K":\n'
          '        _tv = predict_tau(x)\n'
          '        TAU.append(_tv[0]), VAB.append(_tv[1])\n'))
R.append(('cond_names=np.array(dfe.CONDS))\n',
          'cond_names=np.array(dfe.CONDS),\n'
          '                    **(dict(tau=np.concatenate(TAU), vabs=np.concatenate(VAB)) if a.arm == "K" else {}))\n'
          'if a.arm == "K":\n'
          '    _cr = np.concatenate(CI) == dfe.CONDS.index("CR")\n'
          '    _vv = np.concatenate(VAB)[_cr]\n'
          '    chk["exp58_trained"] = dict(vabs_pct=[float(np.percentile(_vv, q_)) for q_ in (0, 1, 10, 50, 90)],\n'
          '                                tau_pct=[float(np.percentile(np.concatenate(TAU)[_cr], q_)) for q_ in (0, 10, 50, 90, 100)])\n'
          '    log(f"trained canonicaliser on CR windows (|v| percentiles 0/1/10/50/90; tau percentiles 0/10/50/90/100): {chk[\'exp58_trained\']}")\n'))
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
