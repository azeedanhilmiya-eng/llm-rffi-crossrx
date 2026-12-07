"""Builds small_run16.py from small_run15.py (md5 759964a4...) by exact string replacements; every old string must occur
exactly once. Experiment 66 (pre-registered in 千问实验记录.md, 2026-12-04 18:25): posterior-weighted orbit pooling
(--orbit_weight none | feat | mix)."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run15.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("759964a4"), "small_run15.py changed"
out = os.path.join(here, "small_run16.py")
assert not os.path.exists(out), "small_run16.py exists: not overwritten"
R = [
    ('"""Experiment 63 (pre-registered',
     '''"""Experiment 66 (pre-registered in 千问实验记录.md, 2026-12-04 18:25; user "登记检验实验", "写代码并排队"):
  --orbit_weight feat | mix (arm O): posterior-weighted orbit. A score layer a_s = w . h_s + b (64 + 1 parameters,
                   zero-initialised, created without drawing random numbers) gives w = softmax_s(a_s) over the branches.
                   feat (OPW): h = sum_s w_s h_s, then the head (with zero scores identical to the uniform mean).
                   mix (OPM / OPMS): p(y|x) = sum_s w_s softmax(head(h_s)); the model returns log p as its logits, so
                   log_softmax leaves it unchanged and the cross-entropy is the marginal likelihood. With
                   --orbit_loss sup the per-branch logits are the same head(h_s) used in the mixture.
                   The weights of every evaluated window are saved in probs_<tag>.npz (orbit_w, float16). Tag "_w<mode>".
All other behaviour: small_run15.py's code, unchanged. small_run15.py's docstring follows.

Experiment 63 (pre-registered'''),
    ('p.add_argument("--eval_from", default="", help="experiment 63: evaluate these weights ({r}, {seed}) without training")',
     'p.add_argument("--eval_from", default="", help="experiment 63: evaluate these weights ({r}, {seed}) without training")\n'
     'p.add_argument("--orbit_weight", default="none", choices=["none", "feat", "mix"], help="experiment 66: posterior-weighted orbit")'),
    ("{f'_d{a.orbit_drop}' if (a.arm == 'O' and a.orbit_drop) else ''}",
     "{f'_d{a.orbit_drop}' if (a.arm == 'O' and a.orbit_drop) else ''}{f'_w{a.orbit_weight}' if (a.arm == 'O' and a.orbit_weight != 'none') else ''}"),
    ('''    def __init__(self, d, layers, heads, ff, dr, n_cls, shifts):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # same initial weights as arm T (nothing else is drawn)
        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)
        self.drop_k, self.keep_branches, self.gen, self.branch_logits, self.last_w = 0, False, None, None, None   # experiment 62
''',
     '''    def __init__(self, d, layers, heads, ff, dr, n_cls, shifts, wmode="none"):
        super().__init__(d, layers, heads, ff, dr, n_cls)   # same initial weights as arm T (nothing else is drawn)
        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)
        self.drop_k, self.keep_branches, self.gen, self.branch_logits, self.last_w = 0, False, None, None, None   # experiment 62
        self.wmode, self.last_wts, self.last_scores = wmode, None, None   # experiment 66
        if wmode != "none":   # zero-initialised score layer, no random numbers drawn
            self.score_w = nn.Parameter(torch.zeros(d))
            self.score_b = nn.Parameter(torch.zeros(1))
'''),
    ('''        else:
            h = H.mean(1)
        if self.training and self.keep_branches:   # experiment 62 OPS / OPC: per-branch logits for the orbit loss
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))
''',
     '''        elif self.wmode != "none":   # experiment 66: posterior-weighted orbit
            sc = H @ self.score_w + self.score_b                                   # (n, m)
            lw = torch.log_softmax(sc, 1)
            self.last_scores, self.last_wts = sc.detach(), lw.exp().detach()
            h = (H * lw.exp()[..., None]).sum(1)
            if self.wmode == "mix":
                z = self.head(self.drop(H))                                        # (n, m, C)
                if self.training and self.keep_branches:
                    self.branch_logits = z
                return h, torch.logsumexp(lw[..., None] + torch.log_softmax(z, -1), 1)
        else:
            h = H.mean(1)
        if self.training and self.keep_branches:   # experiment 62 OPS / OPC: per-branch logits for the orbit loss
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))
'''),
    ('else TinyO(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, list(range(-a.orbit_max, a.orbit_max + 1, a.orbit_step))) if a.arm == "O"',
     'else TinyO(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, list(range(-a.orbit_max, a.orbit_max + 1, a.orbit_step)), a.orbit_weight) if a.arm == "O"'),
    ('    assert n_par == chk["params"]["T"], "arm O parameter count differs from arm T: stop"\n',
     '    assert n_par == chk["params"]["T"] + (a.d_model + 1 if a.orbit_weight != "none" else 0), "arm O parameter count differs: stop"\n'),
    ('    chk["exp62"] = dict(orbit_loss=a.orbit_loss, orbit_lambda=a.orbit_lambda, orbit_drop=a.orbit_drop, wd=a.wd, label_smooth=a.label_smooth)\n',
     '''    chk["exp62"] = dict(orbit_loss=a.orbit_loss, orbit_lambda=a.orbit_lambda, orbit_drop=a.orbit_drop, wd=a.wd, label_smooth=a.label_smooth)
    if a.orbit_weight != "none":   # experiment 66 self-checks (registered)
        assert not a.orbit_drop, "--orbit_weight with --orbit_drop: not defined"
        _fp6 = _mha.get_fastpath_enabled() if hasattr(_mha, "get_fastpath_enabled") else None
        if _fp6 is not None:
            _mha.set_fastpath_enabled(False)
        model.eval()
        with torch.no_grad():
            _x6 = torch.from_numpy(xs[:64]).to(DEV)
            _o6 = model(_x6)[1]
            _w_uni = float((model.last_wts - 1.0 / model.shifts.numel()).abs().max())
            model.wmode = "none"
            _o_ops = model(_x6)[1]
            model.wmode = a.orbit_weight
            _eq_ops = float((_o6 - _o_ops).abs().max()) if a.orbit_weight == "feat" else None
            _psum = float((_o6.exp().sum(1) - 1).abs().max()) if a.orbit_weight == "mix" else None
            _m6 = copy.deepcopy(model).double().eval()
            _g6 = torch.Generator(device="cpu").manual_seed(66)
            _m6.score_w.copy_(torch.randn(a.d_model, generator=_g6, dtype=torch.float64).to(DEV))
            _m6.score_b.fill_(0.3)
            _x6d = _x6.double()
            _m6(_x6d)
            _sc0 = _m6.last_scores.clone()
            _m6(torch.roll(_x6d, a.orbit_step, -1))
            _eqv = float((_m6.last_scores[:, :-1] - _sc0[:, 1:]).abs().max())
            del _m6
        model.train()
        if _fp6 is not None:
            _mha.set_fastpath_enabled(_fp6)
        chk["exp66"] = dict(orbit_weight=a.orbit_weight, params=int(n_par), zero_scores_weight_maxdev=_w_uni, feat_vs_ops=_eq_ops,
                            mix_prob_sum_maxerr=_psum, scores_shift_equivariance=_eqv)
        log(f"self-check exp66 (params {chk['params']['T'] + a.d_model + 1}; uniform weights; feat == OPS <= 1e-6; "
            f"mixture sums to 1 <= 1e-5; scores shift by one slot <= 1e-5): {chk['exp66']}")
        assert _w_uni <= 1e-7, "exp66: zero scores do not give uniform weights: stop"
        assert _eq_ops is None or _eq_ops <= 1e-6, "exp66: feat with zero scores differs from OPS: stop"
        assert _psum is None or _psum <= 1e-5, "exp66: mixture does not sum to 1: stop"
        assert _eqv <= 1e-5, "exp66: scores not shift-equivariant: stop"
'''),
    ('''            _, o = model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).to(DEV))
            out.append(torch.softmax(o, 1).cpu().numpy())
''',
     '''            _, o = model(torch.from_numpy(np.ascontiguousarray(x[i:i + a.eval_bs], dtype=np.float32)).to(DEV))
            out.append(torch.softmax(o, 1).cpu().numpy())
            if a.arm == "O" and a.orbit_weight != "none":   # experiment 66
                WBUF.append(model.last_wts.float().cpu().numpy())
'''),
    ('    pr = predict_probs(x)\n',
     '    WBUF.clear()\n    pr = predict_probs(x)\n    if WBUF:   # experiment 66\n        WL.append(np.concatenate(WBUF).astype(np.float16))\n'),
    ('P, Y, UI, CI = [], [], [], []\n', 'P, Y, UI, CI = [], [], [], []\nWL = []   # experiment 66\n'),
    ("                    **(dict(tau=np.concatenate(TAU), vabs=np.concatenate(VAB)) if a.arm == \"K\" else {}))",
     "                    **(dict(tau=np.concatenate(TAU), vabs=np.concatenate(VAB)) if a.arm == \"K\" else {}),\n"
     "                    **(dict(orbit_w=np.concatenate(WL)) if WL else {}))"),
    ('\ndef predict_probs(x):\n', '\nWBUF = []   # experiment 66: orbit weights of the current predict_probs call\n\n\ndef predict_probs(x):\n'),
]
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:90])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
