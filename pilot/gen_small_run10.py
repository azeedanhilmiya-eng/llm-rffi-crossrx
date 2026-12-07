"""Builds small_run10.py from small_run9.py (md5 03030f59...) by exact string replacements; every old string must occur
exactly once. Experiment 60 (pre-registered in 千问实验记录.md, 2026-12-04 10:11): arm S (spectral self-reference:
--ref lin | sym | mag) and --shift_mode zero | circ | trunc (augmentation diagnostics)."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run9.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("03030f59"), "small_run9.py changed"
out = os.path.join(here, "small_run10.py")
assert not os.path.exists(out), "small_run10.py exists: not overwritten"

R = []
R.append(('"""Experiment 59 (pre-registered',
          '''"""Experiment 60 (pre-registered in 千问实验记录.md, 2026-12-04 10:11; user "你去接着跑"): arm S = TinyS = TinyB (arm T's
model, unchanged, same initial weights) reading a phase-referenced spectrum Y instead of Z = fftshift(fft(z)) / 16:
  --ref lin (RL): R[k] = sum_m v[m] Z[k + m - K//2] (K = --ref_taps = 5 learned complex taps, zero-padded in k; initial
                  value: uniform over the neighbours, centre 0), Y[k] = Z[k] conj(R[k]) / |R[k]|.
                  Exactly invariant to the carrier phase; approximately to time shifts.
  --ref sym (RX): Q[k] = sum_{m=1..K//2} w[m] Z[k+m] Z[k-m] (learned complex weights, circular in k),
                  Y[k] = Z[k]^2 conj(Q[k]) / (|Z[k]| |Q[k]|). Exactly invariant to the carrier phase and circular shifts.
  --ref mag (RM): Y[k] = |Z[k]|.
Self-checks at start-up (registered): parameters (204,821 / 204,815 / 204,811 on ManyRx), carrier phase 1 rad -> logits
(float64, <= 1e-6), circular shifts 7 / -13 / 100 -> logits (<= 1e-6 for sym and mag; lin: report only), Y vs numpy
(<= 1e-4). Augmentation diagnostics for arm T: --shift_mode circ (circular shift) | trunc (no shift, one end zeroed);
zero = the zero-padded shift of all earlier experiments (default, unchanged).
  RL / RX / RM = --arm S --ref lin | sym | mag --shift_aug 0 --warmup 200
  TAc / TAt    = --arm T --shift_aug 0.5 --shift_mode circ | trunc --warmup 200
All other arms: small_run9.py's code, unchanged. small_run9.py's docstring follows.

Experiment 59 (pre-registered'''))
R.append(('choices=["B", "A", "R", "T", "D", "F", "E", "K"])',
          'choices=["B", "A", "R", "T", "D", "F", "E", "K", "S"])\n'
          'p.add_argument("--ref", default="lin", choices=["lin", "sym", "mag"], help="arm S: spectral self-reference")\n'
          'p.add_argument("--ref_taps", type=int, default=5, help="arm S: K (lin: K taps; sym: lags 1..K//2)")\n'
          'p.add_argument("--shift_mode", default="zero", choices=["zero", "circ", "trunc"], help="kind of --shift_aug")'))
R.append(("if a.arm in ('T', 'D', 'F', 'E', 'K') else", "if a.arm in ('T', 'D', 'F', 'E', 'K', 'S') else"))
R.append(("{f'L{a.canon_lag}' if (a.arm == 'K' and a.canon == 'acorr' and a.canon_lag != 20) else ''}",
          "{f'L{a.canon_lag}' if (a.arm == 'K' and a.canon == 'acorr' and a.canon_lag != 20) else ''}"
          "{f'_{a.ref}' if a.arm == 'S' else ''}{f'K{a.ref_taps}' if (a.arm == 'S' and a.ref_taps != 5) else ''}"
          "{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}"))
R.append(('def delta_rule(q, k, v, g, beta):',
          '''def spec_keep(x):
    """experiment 60: rawspec with x's dtype kept (float64 self-checks); float32 input -> identical to rawspec"""
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    Z = torch.fft.fftshift(torch.fft.fft(z, dim=1), dim=1) / 16.0
    return torch.stack([Z.real, Z.imag], 1).to(x.dtype)


REF_EPS_LIN, REF_EPS_SYM = 1e-8, 1e-10


class SpecRef(nn.Module):
    """experiment 60: phase-referenced spectrum, S (n, 2, N) = re / im of Z -> Y (n, 2, N); see the file docstring"""

    def __init__(self, mode, K):
        super().__init__()
        self.mode, self.K = mode, K
        if mode == "lin":
            v = torch.zeros(2, 1, K)            # v[0] real taps, v[1] imaginary taps
            v[0, 0, :] = 1.0 / (K - 1)
            v[0, 0, K // 2] = 0.0
            self.v = nn.Parameter(v)
        elif mode == "sym":
            w = torch.zeros(2, K // 2)          # w[0] real, w[1] imaginary; lags 1 .. K//2
            w[0] = 1.0 / (K // 2)
            self.w = nn.Parameter(w)

    def forward(self, S):
        zr, zi = S[:, 0], S[:, 1]
        if self.mode == "mag":
            return torch.stack([torch.sqrt(zr ** 2 + zi ** 2 + 1e-12), torch.zeros_like(zr)], 1)
        if self.mode == "lin":
            p = self.K // 2
            a_, b_ = F.conv1d(S[:, :1], self.v[:1], padding=p)[:, 0], F.conv1d(S[:, :1], self.v[1:], padding=p)[:, 0]   # zr*vr, zr*vi
            c_, d_ = F.conv1d(S[:, 1:], self.v[:1], padding=p)[:, 0], F.conv1d(S[:, 1:], self.v[1:], padding=p)[:, 0]   # zi*vr, zi*vi
            rr, ri = a_ - d_, c_ + b_
            n = torch.sqrt(rr ** 2 + ri ** 2 + REF_EPS_LIN)
            return torch.stack([(zr * rr + zi * ri) / n, (zi * rr - zr * ri) / n], 1)
        qr, qi = 0.0, 0.0
        for m in range(1, self.K // 2 + 1):
            ar, ai = torch.roll(zr, -m, -1), torch.roll(zi, -m, -1)   # Z[k+m]
            br, bi = torch.roll(zr, m, -1), torch.roll(zi, m, -1)     # Z[k-m]
            pr, pi_ = ar * br - ai * bi, ar * bi + ai * br
            qr = qr + self.w[0, m - 1] * pr - self.w[1, m - 1] * pi_
            qi = qi + self.w[0, m - 1] * pi_ + self.w[1, m - 1] * pr
        sr, si = zr ** 2 - zi ** 2, 2 * zr * zi                       # Z^2
        n = torch.sqrt((zr ** 2 + zi ** 2) * (qr ** 2 + qi ** 2) + REF_EPS_SYM)
        return torch.stack([(sr * qr + si * qi) / n, (si * qr - sr * qi) / n], 1)


class TinyS(TinyB):
    """experiment 60: TinyB on the phase-referenced spectrum"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, mode, K):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # body first: same initial weights as arm T (SpecRef draws nothing)
        self.ref = SpecRef(mode, K)

    def forward(self, x):
        t = self.in_norm(self.patch(self.ref(spec_keep(x))).transpose(1, 2)) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


def delta_rule(q, k, v, g, beta):'''))
_k_line = ('         else TinyK(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.canon == "fixed", '
           'a.canon_lag if a.canon == "acorr" else 0) if a.arm == "K"\n')
R.append((_k_line, _k_line + '         else TinyS(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.ref, a.ref_taps) if a.arm == "S"\n'))
_tr = '    assert _corr >= 0.8 and 0.8 <= _slope <= 1.25, "arm K acorr: tau does not follow the packet start: stop"\n'
R.append((_tr, _tr + '''if a.arm == "S":   # experiment 60 self-checks (registered)
    import copy  # noqa: E402
    _exp = chk["params"]["T"] + {"lin": 2 * a.ref_taps, "sym": 2 * (a.ref_taps // 2), "mag": 0}[a.ref]
    _mha = getattr(torch.backends, "mha", None)
    _fp_old = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
    if _fp_old is not None:   # float64 copy: keep the reference attention path
        _mha.set_fastpath_enabled(False)
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:256]).to(DEV).double()
    model.eval()
    with torch.no_grad():
        _l0 = _m64(_x)[1]
        _xr = torch.stack([_x[:, 0] * math.cos(1.0) - _x[:, 1] * math.sin(1.0), _x[:, 0] * math.sin(1.0) + _x[:, 1] * math.cos(1.0)], 1)
        _ph = float((_m64(_xr)[1] - _l0).abs().max())
        _circ = {str(_s): float((_m64(torch.roll(_x, _s, -1))[1] - _l0).abs().max()) for _s in (7, -13, 100)}
        _y = _m64.ref(spec_keep(_x)).cpu().numpy()
        _xn = xs[:256].astype(np.float64)
        _Zn = np.fft.fftshift(np.fft.fft(_xn[:, 0] + 1j * _xn[:, 1], axis=1), axes=1) / 16.0
        if a.ref == "mag":
            _Yn = np.sqrt(np.abs(_Zn) ** 2 + 1e-12) + 0j
        elif a.ref == "lin":
            _v = _m64.ref.v.detach().cpu().numpy()
            _vc = _v[0, 0] + 1j * _v[1, 0]
            _p = a.ref_taps // 2
            _Zp = np.pad(_Zn, ((0, 0), (_p, _p)))
            _Rn = sum(_vc[m_] * _Zp[:, m_:m_ + 256] for m_ in range(a.ref_taps))
            _Yn = _Zn * np.conj(_Rn) / np.sqrt(np.abs(_Rn) ** 2 + REF_EPS_LIN)
        else:
            _w = _m64.ref.w.detach().cpu().numpy()
            _wc = _w[0] + 1j * _w[1]
            _Qn = sum(_wc[m_ - 1] * np.roll(_Zn, -m_, -1) * np.roll(_Zn, m_, -1) for m_ in range(1, a.ref_taps // 2 + 1))
            _Yn = _Zn ** 2 * np.conj(_Qn) / np.sqrt(np.abs(_Zn) ** 2 * np.abs(_Qn) ** 2 + REF_EPS_SYM)
        _cnp = float(np.abs(_y - np.stack([_Yn.real, _Yn.imag], 1)).max())
        _x32 = torch.from_numpy(xs[:256]).to(DEV)
        _xz = torch.zeros_like(_x32)
        _xz[:, :, 7:] = _x32[:, :, :-7]
        _lz = float((model(_xz)[1] - model(_x32)[1]).abs().max())
    model.train()
    if _fp_old is not None:
        _mha.set_fastpath_enabled(_fp_old)
    del _m64
    chk["exp60"] = dict(ref=a.ref, params=int(n_par), params_expected=int(_exp), phase_logit=_ph, circular_logit=_circ,
                        ref_vs_numpy=_cnp, logit_maxdiff_zshift7_untrained=_lz)
    log(f"self-check exp60 (parameters lin 204821 / sym 204815 / mag 204811; phase: logits <= 1e-6; circular shifts: logits "
        f"<= 1e-6 for sym and mag, lin report only; Y vs numpy <= 1e-4; zero-padded shift: report only): {chk['exp60']}")
    assert n_par == _exp, "arm S parameter count differs from the formula: stop"
    assert n_par == {"lin": 204821, "sym": 204815, "mag": 204811}[a.ref] or (a.dataset, a.d_model, a.layers, a.heads, a.ff, a.ref_taps) != ("ManyRx", 64, 4, 4, 256, 5), \\
        "arm S parameter count differs from the registration: stop"
    assert _ph <= 1e-6, "arm S carrier-phase invariance failed: stop"
    assert a.ref == "lin" or all(v_ <= 1e-6 for v_ in _circ.values()), "arm S circular-shift invariance failed: stop"
    assert _cnp <= 1e-4, "arm S reference layer differs from numpy: stop"
'''))
R.append(('''        y_ = np.zeros_like(x[i])
        if s_ > 0:
            y_[:, s_:] = x[i, :, :n - s_]
        else:
            y_[:, :n + s_] = x[i, :, -s_:]
''', '''        if a.shift_mode == "circ":      # experiment 60 diagnostics: circular shift (phase ramp, no zeros)
            y_ = np.roll(x[i], s_, -1)
        elif a.shift_mode == "trunc":   # experiment 60 diagnostics: no shift, one end zeroed
            y_ = x[i].copy()
            if s_ > 0:
                y_[:, :s_] = 0
            else:
                y_[:, n + s_:] = 0
        else:
            y_ = np.zeros_like(x[i])
            if s_ > 0:
                y_[:, s_:] = x[i, :, :n - s_]
            else:
                y_[:, :n + s_] = x[i, :, -s_:]
'''))
_ev = '''log("eval " + " ".join(f"{c} {entry['cond'][c]['overall']['all']:.2f}" for c in dfe.CONDS))\n'''
R.append((_ev, _ev + '''if a.arm == "S" and a.ref != "mag":   # report only: the learned reference taps / weights
    _tp = (model.ref.v if a.ref == "lin" else model.ref.w).detach().cpu().numpy().reshape(2, -1)
    chk["exp60_taps"] = dict(real=[float(v_) for v_ in _tp[0]], imag=[float(v_) for v_ in _tp[1]])
    log(f"learned reference ({a.ref}): {chk['exp60_taps']}")
'''))
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
