"""Builds small_run7.py from small_run6.py (md5 b4be8306...) by exact string replacements; every old string must occur
exactly once. Experiment 57 (pre-registered in 千问实验记录.md, 2026-12-04 ~00:17): arm E = TinyE."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "small_run6.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("b4be8306"), "small_run6.py changed"
out = os.path.join(here, "small_run7.py")
assert not os.path.exists(out), "small_run7.py exists: not overwritten"

R = []
R.append(('"""Experiment 55, part B (pre-registered',
          '''"""Experiment 57 (pre-registered in 千问实验记录.md, 2026-12-04 ~00:17; user: "把平移增强的效果融入到网络架构中去",
"先跑"): arm E = TinyE, a Transformer whose structure is (up to window edges) invariant to time shifts.
  tokens : Conv1d(2 -> d, kernel --tok_kernel (32), stride 1, no padding) on the raw IQ window -> 225 tokens, one per
           sample position; LayerNorm without affine x learnable gain (as TinyB). No absolute position embedding.
  trunk  : --layers pre-norm Transformer layers (d 64, 4 heads, FF 256, GELU, dropout 0.1, as TinyB); position enters
           only through a learned attention bias per head and relative offset (2 * 225 - 1 = 449 values per head).
  readout: LayerNorm -> mean over tokens -> dropout -> Linear (as TinyB).
  A zero-padded shift by s samples moves the tokens by s positions (tokens[s:] of the shifted window = tokens[:-s] of
  the original); the relative bias and the mean do not see a common move. Self-check at start-up (registered): this
  token equality for s = 7 (float64, <= 1e-5) and the parameter count (212,059 for ManyRx).
  TE  = --arm E --shift_aug 0 --warmup 200      TEA = --arm E --shift_aug 0.5 --warmup 200
All other arms: small_run6.py's code, unchanged. small_run6.py's docstring follows.

Experiment 55, part B (pre-registered'''))
R.append(('p.add_argument("--arm", required=True, choices=["B", "A", "R", "T", "D", "F"])',
          'p.add_argument("--arm", required=True, choices=["B", "A", "R", "T", "D", "F", "E"])\n'
          'p.add_argument("--tok_kernel", type=int, default=32, help="arm E: length of the stride-1 token filters")'))
R.append(("if a.arm in ('T', 'D', 'F') else", "if a.arm in ('T', 'D', 'F', 'E') else"))
R.append(("{f'_bd{round(a.band_drop * 10):02d}' if a.band_drop else ''}_r{a.round}_s{a.seed}\")",
          "{f'_bd{round(a.band_drop * 10):02d}' if a.band_drop else ''}"
          "{f'_k{a.tok_kernel}' if (a.arm == 'E' and a.tok_kernel != 32) else ''}_r{a.round}_s{a.seed}\")"))
R.append(('def delta_rule(q, k, v, g, beta):',
          '''class RelLayer(nn.Module):
    """experiment 57: pre-norm Transformer layer; position enters only through a learned bias on the attention score,
    one value per head and relative offset (j - i). Dropout places as nn.TransformerEncoderLayer."""

    def __init__(self, d, heads, ff, dr, n_tok):
        super().__init__()
        assert d % heads == 0
        self.h, self.dr = heads, dr
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.qkv.weight)   # as nn.MultiheadAttention
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.proj.bias)
        self.rel = nn.Parameter(torch.zeros(heads, 2 * n_tok - 1))
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dr), nn.Linear(ff, d))
        self.drop1, self.drop2 = nn.Dropout(dr), nn.Dropout(dr)
        idx = torch.arange(n_tok)
        self.register_buffer("ridx", idx[None, :] - idx[:, None] + n_tok - 1, persistent=False)

    def forward(self, t):
        n, L, d = t.shape
        q, k, v = self.qkv(self.ln1(t)).reshape(n, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)   # (n, h, L, d/h)
        att = q @ k.transpose(-2, -1) / math.sqrt(d // self.h) + self.rel[:, self.ridx[:L, :L]]         # (n, h, L, L)
        att = F.dropout(att.softmax(-1), self.dr, self.training)
        t = t + self.drop1(self.proj((att @ v).transpose(1, 2).reshape(n, L, d)))
        return t + self.drop2(self.ff(self.ln2(t)))


class TinyE(nn.Module):
    """experiment 57: shift-equivariant tokens (stride-1 filters on raw IQ), relative-position attention, mean readout"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, K):
        super().__init__()
        self.n_tok = 256 - K + 1
        self.patch = nn.Conv1d(2, d, kernel_size=K, stride=1)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.blocks = nn.ModuleList([RelLayer(d, heads, ff, dr, self.n_tok) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)

    def tokens(self, x):
        return self.in_norm(self.patch(x).transpose(1, 2)) * self.gain

    def forward(self, x):
        t = self.tokens(x)
        for blk in self.blocks:
            t = blk(t)
        h = self.out_norm(t).mean(1)
        return h, self.head(self.drop(h))


def delta_rule(q, k, v, g, beta):'''))
R.append(('         else DeltaB(a.d_model, a.layers, a.n_delta, a.heads, a.ff, a.dropout, TX) if a.arm == "D"\n',
          '         else DeltaB(a.d_model, a.layers, a.n_delta, a.heads, a.ff, a.dropout, TX) if a.arm == "D"\n'
          '         else TinyE(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.tok_kernel) if a.arm == "E"\n'))
R.append(('log(f"{type(model).__name__} arm {a.arm} classes {TX} shift_aug {a.shift_aug} warmup {a.warmup}: {n_par} parameters, torch {torch.__version__}")\n',
          'log(f"{type(model).__name__} arm {a.arm} classes {TX} shift_aug {a.shift_aug} warmup {a.warmup}: {n_par} parameters, torch {torch.__version__}")\n'
          '''if a.arm == "E":   # experiment 57 self-checks (registered): parameter count; tokens move with a zero-padded shift
    import copy  # noqa: E402
    _d, _nt = a.d_model, 256 - a.tok_kernel + 1
    _exp = ((2 * a.tok_kernel * _d + _d) + 1 + 2 * _d + (_d * TX + TX)
            + a.layers * (4 * _d + (3 * _d * _d + 3 * _d) + (_d * _d + _d) + a.heads * (2 * _nt - 1) + (_d * a.ff + a.ff) + (a.ff * _d + _d)))
    _m64 = copy.deepcopy(model).double().eval()
    _x = torch.from_numpy(xs[:256]).to(DEV)
    _xz = torch.zeros_like(_x)
    _xz[:, :, 7:] = _x[:, :, :-7]
    model.eval()
    with torch.no_grad():
        _t0, _t1 = _m64.tokens(_x.double()), _m64.tokens(_xz.double())
        _e64 = float((_t1[:, 7:] - _t0[:, :-7]).abs().max())
        _e32 = float((model.tokens(_xz)[:, 7:] - model.tokens(_x)[:, :-7]).abs().max())
        _edge = float((_t1[:, :7] - _t0[:, :7]).abs().max())
        _lg = float((model(_xz)[1] - model(_x)[1]).abs().max())
    model.train()
    del _m64
    chk["exp57"] = dict(params=int(n_par), params_expected=int(_exp), n_tok=int(_nt), token_shift_maxdiff_f64=_e64,
                        token_shift_maxdiff_f32=_e32, edge_token_maxdiff=_edge, logit_maxdiff_shift7_untrained=_lg)
    log(f"self-check exp57 (parameters as expected, 212059 for the registered ManyRx setting; shifted tokens equal in "
        f"float64, <= 1e-5; float32, edge tokens and untrained logits: report only): {chk['exp57']}")
    assert n_par == _exp, "arm E parameter count differs from the formula: stop"
    assert n_par == 212059 or (a.dataset, _d, a.layers, a.heads, a.ff, a.tok_kernel) != ("ManyRx", 64, 4, 4, 256, 32), \\
        "arm E parameter count differs from the registration: stop"
    assert _e64 <= 1e-5, "arm E token shift self-check failed: stop"
'''))
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
