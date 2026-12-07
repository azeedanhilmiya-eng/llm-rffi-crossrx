"""Builds small_run20.py from small_run19.py (md5 0e27aee6...) by exact string replacements; every old string must occur
exactly once. Experiment 77 (pre-registered in 千问实验记录.md, 2026-12-05; user "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"):
the two LoRa ingredients of experiment 76 on WiSig: AWGN on every training window, and arm C (channel-independent
spectrogram input, TinyB's Transformer body)."""
import hashlib
import os

CLS = '''def cis_feat(x, win):
    """experiment 77: channel-independent spectrogram (Shen et al.'s CIS) of windows x (B, 2, n) (time-domain re / im):
    boxcar frames of `win` samples, hop win // 2, |FFT|^2 per frame, log10 of the ratio of adjacent frames ->
    (B, frames - 1, win); eps = 1e-6 x the mean frame power, so a complex gain of the window leaves it unchanged"""
    re, im = x[:, 0].double(), x[:, 1].double()
    fr = torch.complex(re.unfold(1, win, win // 2), im.unfold(1, win, win // 2))
    P = torch.fft.fft(fr, dim=-1).abs().pow(2)
    eps = 1e-6 * P.mean(dim=(1, 2), keepdim=True)
    return torch.log10((P[:, 1:] + eps) / (P[:, :-1] + eps)).float()


class TinyC(nn.Module):
    """experiment 77, arm C: TinyB's Transformer body on CIS tokens (one token per adjacent-frame pair, Linear(win, d));
    window 256, --cis_win 16 -> 30 tokens"""

    def __init__(self, d, layers, heads, ff, dr, n_cls, win, n=256):
        super().__init__()
        self.win = win
        nt = (n - win) // (win // 2)
        self.embed = nn.Linear(win, d)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, nt, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)

    def forward(self, x):
        t = self.in_norm(self.embed(cis_feat(x, self.win))) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


'''

AWGN = '''AW_RNG = np.random.RandomState(a.seed + 11)
AW = [float(v) for v in a.awgn.split(",")] if a.awgn else None


def awgn_batch(xb):
    """experiment 77: Shen et al.'s AWGN on every training window: SNR ~ U(lo, hi) dB relative to the window's mean power,
    complex white Gaussian noise, then unit mean power restored (as every --shift_aug mode); own RNG (seed + 11), so the
    other random draws are unchanged"""
    x = xb.numpy().astype(np.float64)
    n = x.shape[-1]
    p0 = (x ** 2).sum((1, 2)) / n
    snr = AW_RNG.uniform(AW[0], AW[1], len(x))
    x = x + AW_RNG.randn(*x.shape) * np.sqrt(p0 / 10 ** (snr / 10) / 2)[:, None, None]
    x = x / np.sqrt((x ** 2).sum((1, 2), keepdims=True) / n)
    return torch.from_numpy(x.astype(np.float32))


'''

CHECK = '''if a.arm == "C" or a.awgn:   # experiment 77 self-checks (registered)
    _c = {}
    if a.arm == "C":
        _x = torch.from_numpy(np.ascontiguousarray(xs[:64])).float()
        _z = torch.complex(_x[:, 0].double(), _x[:, 1].double()) * complex(0.7 * math.cos(1.1), 0.7 * math.sin(1.1))
        _xg = torch.stack([_z.real, _z.imag], 1).float()
        _f0, _f1 = cis_feat(_x, a.cis_win), cis_feat(_xg, a.cis_win)
        _c["gain_invariance"] = float((_f1 - _f0).abs().max())
        _c["tokens"] = list(_f0.shape[1:])
    if a.awgn:
        _x = np.ascontiguousarray(xs[:64]).astype(np.float64)
        _p0 = (_x ** 2).sum((1, 2)) / _x.shape[-1]
        _nz = np.random.RandomState(77).randn(*_x.shape) * np.sqrt(_p0 / 10 ** (10 / 10) / 2)[:, None, None]
        _c["awgn_snr_db_at_10"] = float(np.mean(10 * np.log10(_p0 / ((_nz ** 2).sum((1, 2)) / _x.shape[-1]))))
    chk["exp77"] = _c
    log(f"self-check exp77: {_c}")
    assert a.arm != "C" or _c["gain_invariance"] <= 1e-3, "exp77: CIS changes under a complex gain: stop"
    assert not a.awgn or abs(_c["awgn_snr_db_at_10"] - 10) <= 0.5, "exp77: AWGN level wrong: stop"
'''

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "small_run19.py"), encoding="utf-8").read()
    assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("0e27aee6"), "small_run19.py changed"
    out = os.path.join(here, "small_run20.py")
    assert not os.path.exists(out), "small_run20.py exists: not overwritten"
    R = [
        ('"""Experiment 73 (pre-registered',
         '''"""Experiment 77 (pre-registered in 千问实验记录.md, 2026-12-05; user "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"):
  --awgn lo,hi  Shen et al.'s AWGN on every training window (SNR ~ U(lo, hi) dB of the window's power, own RNG
                RandomState(seed + 11)), unit power restored; validation and test windows clean. Tag "_awgn<lo>-<hi>".
  --arm C       channel-independent spectrogram input (Shen et al.'s CIS: boxcar frames of --cis_win = 16 samples, hop 8,
                log10 ratio of adjacent frame powers -> 30 tokens of 16 values), TinyB's Transformer body (model TinyC).
  Self-checks (registered): the CIS is unchanged by a complex gain of the window (<= 1e-3); AWGN drawn at 10 dB has a
  measured SNR within 0.5 dB of 10.
All other behaviour: small_run19.py's code, unchanged. small_run19.py's docstring follows.

Experiment 73 (pre-registered'''),
        ('choices=["B", "A", "R", "T", "D", "F", "E", "K", "S", "O"])',
         'choices=["B", "A", "R", "T", "D", "F", "E", "K", "S", "O", "C"])\n'
         'p.add_argument("--awgn", default="", help="experiment 77: lo,hi SNR range (dB) of AWGN on every training window")\n'
         'p.add_argument("--cis_win", type=int, default=16, help="experiment 77, arm C: CIS frame length (samples)")'),
        ("a.arm in ('T', 'D', 'F', 'E', 'K', 'S', 'O')", "a.arm in ('T', 'D', 'F', 'E', 'K', 'S', 'O', 'C')"),
        ('TAG = (f"small{a.arm}_', 'AWGN_TAG = ("_awgn" + a.awgn.replace(",", "-")) if a.awgn else ""\nTAG = (f"small{a.arm}_'),
        ("{'_reg' if (a.wd or a.label_smooth) else ''}",
         "{AWGN_TAG}{f'_cw{a.cis_win}' if (a.arm == 'C' and a.cis_win != 16) else ''}{'_reg' if (a.wd or a.label_smooth) else ''}"),
        ('class TinyO(TinyB):\n', CLS + 'class TinyO(TinyB):\n'),
        ('         else TinyF(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX) if a.arm == "F"\n',
         '         else TinyF(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX) if a.arm == "F"\n'
         '         else TinyC(a.d_model, a.layers, a.heads, a.ff, a.dropout, TX, a.cis_win) if a.arm == "C"\n'),
        ('if a.shift_aug and a.shift_mode in ("phs", "mag"):   # experiment 73 self-checks (registered)\n',
         CHECK + 'if a.shift_aug and a.shift_mode in ("phs", "mag"):   # experiment 73 self-checks (registered)\n'),
        ('def shift_batch(xb):\n', AWGN + 'def shift_batch(xb):\n'),
        ('        if a.shift_aug:\n            xb = shift_batch(xb)\n        xb, yb = xb.to(DEV), yb.long().to(DEV)\n',
         '        if a.shift_aug:\n            xb = shift_batch(xb)\n        if a.awgn:   # experiment 77\n            xb = awgn_batch(xb)\n'
         '        xb, yb = xb.to(DEV), yb.long().to(DEV)\n'),
    ]
    for old, new in R:
        assert src.count(old) == 1, (src.count(old), old[:90])
        src = src.replace(old, new)
    open(out, "w", encoding="utf-8").write(src)
    print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
