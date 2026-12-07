"""Builds small_run13.py from small_run12.py (md5 2f9ae170...) by exact string replacements; every old string must occur
exactly once. Experiment 61 (pre-registered in 千问实验记录.md, 2026-12-04 10:47): arm O = orbit pooling."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run12.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("2f9ae170"), "small_run12.py changed"
out = os.path.join(here, "small_run13.py")
assert not os.path.exists(out), "small_run13.py exists: not overwritten"
R = []
R.append(('"""Experiment 60 (pre-registered',
          '''"""Experiment 61 (pre-registered in 千问实验记录.md, 2026-12-04 10:47; user "你去接着跑", "启动吧"): arm O = TinyO =
orbit pooling over circular time shifts, written into the forward pass (no augmentation): for every s in
S = {-orbit_max, -orbit_max + orbit_step, ..., orbit_max}, Z_s[k] = Z[k] e^{-j 2 pi k s / N} (= the window circularly
shifted by s), h_s = TinyB's body (same weights) on Z_s, h = mean_s h_s, logits = head(h). Same computation in training
and test; 204,811 parameters (= arm T). Self-check at start-up (registered): h(x) equals the mean over s of the body
features of the truly rolled windows (float64, <= 1e-6); parameters 204,811.
  OP41 = --arm O --orbit_max 20 --orbit_step 1 --shift_aug 0 --warmup 200;  OP9 = --orbit_step 5
All other arms: small_run12.py's code, unchanged. small_run12.py's docstring follows.

Experiment 60 (pre-registered'''))
R.append(('choices=["B", "A", "R", "T", "D", "F", "E", "K", "S"])',
          'choices=["B", "A", "R", "T", "D", "F", "E", "K", "S", "O"])\n'
          'p.add_argument("--orbit_max", type=int, default=20, help="arm O: largest circular shift in the orbit set")\n'
          'p.add_argument("--orbit_step", type=int, default=1, help="arm O: spacing of the orbit set")'))
R.append(("'K', 'S') else", "'K', 'S', 'O') else"))
R.append(("{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}",
          "{f'_{a.shift_mode}' if a.shift_mode != 'zero' else ''}{f'_m{a.orbit_max}s{a.orbit_step}' if a.arm == 'O' else ''}"))
R.append(('def delta_rule(q, k, v, g, beta):',
          '''class TinyO(TinyB):
    """experiment 61: orbit pooling of TinyB's pooled features over circular shifts S (phase ramps on the spectrum)"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, shifts):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # same initial weights as arm T (nothing else is drawn)
        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)

    def body(self, S):
        t = self.in_norm(self.patch(S).transpose(1, 2)) * self.gain + self.pos
        return self.out_norm(self.enc(t)).mean(1)

    def forward(self, x):
        Z = spec_keep(x)
        n, _, N = Z.shape
        k = torch.arange(N, device=x.device, dtype=torch.float64) - N // 2          # fftshift order (signed bins)
        ph = -2 * math.pi * self.shifts[:, None] * k[None, :] / N                    # (m, N): circular shift by s
        c, s_ = torch.cos(ph).to(Z.dtype), torch.sin(ph).to(Z.dtype)
        zr, zi = Z[:, 0:1], Z[:, 1:2]                                               # (n, 1, N)
        Sm = torch.stack([zr * c[None] - zi * s_[None], zr * s_[None] + zi * c[None]], 2)   # (n, m, 2, N)
        m = Sm.shape[1]
        h = self.body(Sm.reshape(n * m, 2, N)).reshape(n, m, -1).mean(1)
        return h, self.head(self.drop(h))


def delta_rule(q, k, v, g, beta):'''))
_s_line = '         else TinyS(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.ref, a.ref_taps) if a.arm == "S"\n'
R.append((_s_line, _s_line + '         else TinyO(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, '
                              'list(range(-a.orbit_max, a.orbit_max + 1, a.orbit_step))) if a.arm == "O"\n'))
_a = '    assert _cnp <= 1e-4, "arm S reference layer differs from numpy: stop"\n'
R.append((_a, _a + '''if a.arm == "O":   # experiment 61 self-checks (registered)
    import copy  # noqa: E402
    assert list(range(-a.orbit_max, a.orbit_max + 1, a.orbit_step))[-1] == a.orbit_max, "orbit set must be symmetric"
    _mha = getattr(torch.backends, "mha", None)
    _fp_old = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
    if _fp_old is not None:
        _mha.set_fastpath_enabled(False)
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:64]).to(DEV).double()
    model.eval()
    with torch.no_grad():
        _h = _m64(_x)[0]
        _ref = torch.stack([_m64.body(spec_keep(torch.roll(_x, int(_s), -1))) for _s in _m64.shifts.tolist()]).mean(0)
        _eq = float((_h - _ref).abs().max())
        _x32 = torch.from_numpy(xs[:64]).to(DEV)
        _l0 = model(_x32)[1]
        _lc = float((model(torch.roll(_x32, 7, -1))[1] - _l0).abs().max())
        _xz = torch.zeros_like(_x32)
        _xz[:, :, 7:] = _x32[:, :, :-7]
        _lz = float((model(_xz)[1] - _l0).abs().max())
    model.train()
    if _fp_old is not None:
        _mha.set_fastpath_enabled(_fp_old)
    del _m64
    chk["exp61"] = dict(params=int(n_par), n_shifts=int(model.shifts.numel()), orbit_vs_rolled_f64=_eq,
                        logit_maxdiff_circ7_untrained=_lc, logit_maxdiff_zshift7_untrained=_lz)
    log(f"self-check exp61 (parameters 204811 on ManyRx; orbit vs truly rolled windows <= 1e-6; shift 7: report only): {chk['exp61']}")
    assert n_par == chk["params"]["T"], "arm O parameter count differs from arm T: stop"
    assert _eq <= 1e-6, "arm O orbit implementation differs from rolled windows: stop"
'''))
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:80])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
