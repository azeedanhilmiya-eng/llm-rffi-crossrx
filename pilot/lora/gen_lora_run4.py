"""Builds lora_run4.py from lora_run3.py (md5 e86ff80b...) by exact string replacements; every old string must occur
exactly once. Experiment 76 (pre-registered in 千问实验记录.md, 2026-12-05; user "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"):
two of Shen et al.'s ingredients on our LoRa model, one at a time and together: AWGN on every training packet, and the
channel-independent spectrogram (CIS) as input."""
import hashlib
import os

CIS = '''def cis_c(z, win):
    """experiment 76: channel-independent spectrogram (Shen et al.'s CIS) of a complex signal z (B, n): boxcar frames of
    `win` samples, hop win // 2, |FFT|^2 per frame, log10 of the ratio of adjacent frames -> (B, frames - 1, win); eps =
    1e-6 x the mean frame power, so a complex gain of the whole signal leaves it unchanged"""
    fr = torch.complex(z.real.unfold(1, win, win // 2), z.imag.unfold(1, win, win // 2))
    P = torch.fft.fft(fr, dim=-1).abs().pow(2)
    eps = 1e-6 * P.mean(dim=(1, 2), keepdim=True)
    return torch.log10((P[:, 1:] + eps) / (P[:, :-1] + eps)).float()


def kept_to_time(S):
    """(B, 2, K) kept bins (k = -1024..1023) -> the band-limited complex signal at 250 kHz (B, K), complex128"""
    X = torch.complex(S[:, 0].double(), S[:, 1].double())
    return torch.fft.ifft(torch.fft.ifftshift(X, dim=1), dim=1)


class TinyLC(nn.Module):
    """experiment 76: TinyL's Transformer body on CIS tokens. The kept 2048 bins are turned back into the 250 kHz
    signal; frames of --cis_win samples (32 = Shen's 128 at 1 MHz), hop half a frame -> 126 tokens of win values;
    Linear(win, d) per token, then TinyL's normalisation, positions, 4 layers, mean pooling and head."""

    def __init__(self, win, d=64, layers=4, heads=4, ff=256, dr=0.1, n_cls=10):
        super().__init__()
        self.win = win
        nt = (K - win) // (win // 2)
        self.embed = nn.Linear(win, d)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, nt, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)
        self.branch_logits = None

    def forward(self, S):
        t = self.in_norm(self.embed(cis_c(kept_to_time(S), self.win))) * self.gain + self.pos
        h = self.out_norm(self.enc(t)).mean(1)
        return h, self.head(self.drop(h))


'''

AWGN = '''AW_RNG = np.random.RandomState(a.seed + 11)
AW = [float(v) for v in a.awgn.split(",")] if a.awgn else None


def awgn_batch(xb):
    """experiment 76: Shen et al.'s AWGN on every training packet, SNR ~ U(lo, hi) dB. The rms-normalised packet has unit
    power per sample; the noise variance per (scaled) bin is P / 10^(SNR / 10) with P = sum of |X_k|^2 over the kept
    bins / 8192 (the packet power in the kept band); complex Gaussian noise on the kept bins; own RNG (seed + 11)."""
    n = xb.shape[0]
    P = (xb.double() ** 2).sum((1, 2)) / N
    snr = torch.from_numpy(AW_RNG.uniform(AW[0], AW[1], n)).to(DEV)
    sd = (P / 10 ** (snr / 10) / 2).sqrt()
    g = torch.from_numpy(AW_RNG.randn(n, 2, K)).to(DEV)
    return (xb.double() + g * sd[:, None, None]).float()


'''

CHECK = '''if a.front == "cis" or a.awgn:   # experiment 76 self-checks (registered), on 64 training packets
    _S = X[:64].float()
    _c = {}
    if a.front == "cis":
        _g = complex(0.7 * math.cos(1.1), 0.7 * math.sin(1.1))
        _Sg = torch.stack([_S[:, 0] * _g.real - _S[:, 1] * _g.imag, _S[:, 0] * _g.imag + _S[:, 1] * _g.real], 1)
        _f0, _f1 = cis_c(kept_to_time(_S), a.cis_win), cis_c(kept_to_time(_Sg), a.cis_win)
        _c["gain_invariance"] = float((_f1 - _f0).abs().max())
        _c["tokens"] = list(_f0.shape[1:])
    if a.awgn:
        _snr = 10.0
        _P = (_S.double() ** 2).sum((1, 2)) / N
        _gn = torch.from_numpy(np.random.RandomState(76).randn(64, 2, K)).to(DEV) * (_P / 10 ** (_snr / 10) / 2).sqrt()[:, None, None]
        _c["awgn_snr_db_at_10"] = float(10 * torch.log10(_P / ((_gn ** 2).sum((1, 2)) / N)).mean())
    chk["exp76"] = _c
    log(f"self-check exp76: {_c}")
    assert a.front != "cis" or _c["gain_invariance"] <= 1e-3, "exp76: CIS changes under a complex gain: stop"
    assert not a.awgn or abs(_c["awgn_snr_db_at_10"] - 10) <= 0.5, "exp76: AWGN level wrong: stop"
'''

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(here, "lora_run3.py"), encoding="utf-8").read()
    assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("e86ff80b"), "lora_run3.py changed"
    out = os.path.join(here, "lora_run4.py")
    assert not os.path.exists(out), "lora_run4.py exists: not overwritten"
    R = [
        ('"""Experiment 71 (pre-registered',
         '''"""Experiment 76 (pre-registered in 千问实验记录.md, 2026-12-05; user "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"):
  --awgn lo,hi    Shen et al.'s AWGN on every training packet (SNR ~ U(lo, hi) dB, own RNG); validation and test clean.
  --front cis     input = channel-independent spectrogram of the band-limited 250 kHz signal (frames of --cis_win = 32
                  samples = Shen's 128 at 1 MHz, hop half a frame, log10 ratio of adjacent frame powers; 126 tokens),
                  TinyL's Transformer body (model TinyLC). Tag gets "_cis" / "_awgn<lo>-<hi>".
  Self-checks (registered): the CIS is unchanged by a complex gain of the packet (<= 1e-3); AWGN drawn at 10 dB has a
  measured SNR within 0.5 dB of 10.
All other behaviour: lora_run3.py's code, unchanged. lora_run3.py's docstring follows.

Experiment 71 (pre-registered'''),
        ('p.add_argument("--mag_db", type=float, default=6.0, help="experiment 71: RMS gain ripple of TMag (dB)")',
         'p.add_argument("--mag_db", type=float, default=6.0, help="experiment 71: RMS gain ripple of TMag (dB)")\n'
         'p.add_argument("--awgn", default="", help="experiment 76: lo,hi SNR range (dB) of AWGN on every training packet")\n'
         'p.add_argument("--front", default="spec", choices=["spec", "cis"], help="experiment 76: input representation")\n'
         'p.add_argument("--cis_win", type=int, default=32, help="experiment 76: CIS frame length (samples at 250 kHz)")'),
        ('SUF = str(a.pmax) if a.arm in ("TQ", "TPh") else (f"{a.mag_db:g}" if a.arm == "TMag" else "")\n',
         'SUF = str(a.pmax) if a.arm in ("TQ", "TPh") else (f"{a.mag_db:g}" if a.arm == "TMag" else "")\n'
         'SUF += ("_cis" if a.front == "cis" else "") + (("_awgn" + a.awgn.replace(",", "-")) if a.awgn else "")\n'),
        ('class TinyLO(TinyL):\n', CIS + 'class TinyLO(TinyL):\n'),
        ('model = (TinyLO(ORBIT) if a.arm == "O" else TinyL()).to(DEV)',
         'model = (TinyLO(ORBIT) if a.arm == "O" else TinyLC(a.cis_win) if a.front == "cis" else TinyL()).to(DEV)'),
        ('assert chk["ramp_vs_roll"] <= 1e-4 and n_par == 219147, "self-check failed: stop"',
         'assert chk["ramp_vs_roll"] <= 1e-4 and (n_par == 219147 or a.front == "cis"), "self-check failed: stop"'),
        ('if a.selfcheck_only:\n    log("self-check only: done")\n',
         CHECK + 'if a.selfcheck_only:\n    log("self-check only: done")\n'),
        ('def run_eval(Xe, ye, bs=256):\n', AWGN + 'def run_eval(Xe, ye, bs=256):\n'),
        ('        elif a.arm in ("TQ", "TPh", "TMag"):   # experiment 71\n            xb = pert_batch(xb)\n',
         '        elif a.arm in ("TQ", "TPh", "TMag"):   # experiment 71\n            xb = pert_batch(xb)\n'
         '        if a.awgn:   # experiment 76\n            xb = awgn_batch(xb)\n'),
    ]
    for old, new in R:
        assert src.count(old) == 1, (src.count(old), old[:90])
        src = src.replace(old, new)
    open(out, "w", encoding="utf-8").write(src)
    print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
