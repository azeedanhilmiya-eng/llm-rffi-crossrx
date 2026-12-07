"""Experiment 78 (pre-registered in 千问实验记录.md, 2026-12-05; user "数据定强度的方法"):
  --holdout RX  RX (one of the five training receivers) is left out of training and is the only receiver evaluated;
                the 15 unseen receivers are not evaluated. Tag gets "_ho<RX>".
All other behaviour: lora_run4.py's code, unchanged. lora_run4.py's docstring follows.

Experiment 76 (pre-registered in 千问实验记录.md, 2026-12-05; user "我想要的是找到一种通用的方法，在 Shen 的数据上也不会太低"):
  --awgn lo,hi    Shen et al.'s AWGN on every training packet (SNR ~ U(lo, hi) dB, own RNG); validation and test clean.
  --front cis     input = channel-independent spectrogram of the band-limited 250 kHz signal (frames of --cis_win = 32
                  samples = Shen's 128 at 1 MHz, hop half a frame, log10 ratio of adjacent frame powers; 126 tokens),
                  TinyL's Transformer body (model TinyLC). Tag gets "_cis" / "_awgn<lo>-<hi>".
  Self-checks (registered): the CIS is unchanged by a complex gain of the packet (<= 1e-3); AWGN drawn at 10 dB has a
  measured SNR within 0.5 dB of 10.
All other behaviour: lora_run3.py's code, unchanged. lora_run3.py's docstring follows.

Experiment 71 (pre-registered in 千问实验记录.md, 2026-12-04; user "你尽量把九小时跑满，把我们需要的验证都跑上"):
  arms TQ, TPh, TMag (TinyL, as T0) train with small_run18 / small_run19's phase-only and magnitude-only perturbations,
  applied to the 2048 kept bins as if they were the window (N = K = 2048, signed bins k = -1024..1023, group delay in
  samples at 250 kHz): probability 0.5, |s| uniform integer in [--pmin, --pmax] with random sign (RandomState(seed + 7)),
  TMag with RMS gain ripple --mag_db; the kept-band power of every packet is restored. Tags: lora_TQ<pmax>, lora_TPh<pmax>,
  lora_TMag<db>. Self-checks (registered) on 64 training packets with |s| = 20: TQ / TPh keep the magnitude (<= 1e-9
  relative), |energy-weighted mean group delay| <= 1 sample for >= 90 %, group-delay formula within 0.5 sample of the
  numerical one; TMag keeps the phase (<= 1e-9 rad) and has RMS ripple --mag_db (<= 1e-6 dB).
All other behaviour: lora_run2.py's code, unchanged. lora_run2.py's docstring follows.

Experiment 67 (pre-registered in 千问实验记录.md, 2026-12-04 19:47; user "登记并做实验"): synthetic acquisition offsets.
  The kept 2048 bins are the baseband signal sampled at 250 kHz (2048 samples). acq_shift(): inverse FFT, zero-padded shift
  by s / 4 samples (s in samples at 1 MHz, a multiple of 4; s > 0 delays the content), power restored, FFT back.
  Every packet gets one fixed offset (RandomState(6700 + 37 * receiver index) for training files, RandomState(6800 + 37 *
  receiver index + 3 lo + 11 hi) for test levels, so a level gets the same offsets in every run; independent of the training seed): |s| uniform over the multiples of 4
  in [lo, hi], random sign; lo = hi = 0 means no offset.
  --train_off lo,hi   offsets of the training packets (default none).
  --test_levels "0|8,80|80,320|320,640"   the model is evaluated on every level; acc_levels in the json.
  Self-checks (registered): offset 0 returns the spectrum (<= 1e-3 of its maximum); the power after a shift equals the power
  before (<= 1e-4 relative). The tag gets "_tr<lo>-<hi>" when the training packets are shifted.
All other behaviour: lora_run.py's code, unchanged. lora_run.py's docstring follows.

Experiment 65 (pre-registered in 千问实验记录.md, 2026-12-04 18:0x; user "去lora上测一下"): OPS on Shen's LoRa dataset,
heterogeneous protocol. Derived from tl_lora.py (experiment 56, never run); differences are listed here.
Data: lora_spec_pack.py's arrays (front end of tl_lora.py done offline in float64, stored float16): (n, 2, 2048) = re / im of
the central 2048 bins of fftshift(fft(rms-normalised 8192-sample preamble)) / sqrt(8192); signed bins k = -1024..1023.
Protocol (as tl_lora.py): train rtl_1, pluto_1, b200_1, b200_mini_1, b210_1 (40,000 packets); np.random.seed(seed) +
permutation, 90 / 10 train / validation; test the 20 receivers (100 packets per device).
Model TinyL (tl_lora.py's, front end removed because the input is already the spectrum): Conv1d(2, 64, 128, stride 64) ->
31 tokens; LayerNorm (no affine) x gain + learnable positions; 4 pre-norm Transformer layers (d 64, 4 heads, FF 256, GELU,
dropout 0.1); final LayerNorm, mean over tokens, Linear -> 10. 219,147 parameters.
Arms (all with --wd 1e-4 --label_smooth 0.1 in experiment 65):
  T0  no augmentation.
  TA  circular-shift augmentation: p 0.5, |s| uniform integer 96-625, random sign, RandomState(seed + 7); applied as the
      linear phase exp(-j 2 pi k s / 8192) on the kept bins (= np.roll(z, s) of the 8192-sample packet).
  O   orbit pooling (OPS): the same body on the 9 phase-ramped copies, S = {-640, -480, ..., 640}, features averaged, then
      the head; per-branch cross-entropy of head(h_s) added with weight --orbit_lambda (1.0); no augmentation.
Label smoothing: (1 - e) NLL + e x uniform cross-entropy on the pooled output (small_run15.py's orbit_extra).
Training (TA's rule): Adam 1e-3 (weight decay --wd), batch 128, linear warm-up 200 steps, ReduceLROnPlateau(0.1, patience 5,
min 1e-6) on the validation loss after the warm-up, early stopping 10 epochs, at most 200 epochs, best validation loss kept.
Self-checks (stop if one fails): 219,147 parameters; phase ramp == spectrum of the circularly shifted packet (random complex
signals, s = 160, -480, 625, <= 1e-4); 800 packets per device in every train file and 100 in every test file.
Output (never overwritten): <out>/lora_<arm>R_hetero_s<seed>.json (per-receiver accuracy, history) and probs_....npz.
usage: python lora_run.py --arm O --seed 0 --data DATA --out runs/exp65 --wd 1e-4 --label_smooth 0.1
"""
import argparse
import json
import math
import os
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["T0", "TA", "O", "TQ", "TPh", "TMag"], required=True)
p.add_argument("--pmin", type=int, default=3, help="experiment 71: smallest |s| of TQ / TPh")
p.add_argument("--pmax", type=int, default=20, help="experiment 71: largest |s| of TQ / TPh")
p.add_argument("--mag_db", type=float, default=6.0, help="experiment 71: RMS gain ripple of TMag (dB)")
p.add_argument("--awgn", default="", help="experiment 76: lo,hi SNR range (dB) of AWGN on every training packet")
p.add_argument("--front", default="spec", choices=["spec", "cis"], help="experiment 76: input representation")
p.add_argument("--cis_win", type=int, default=32, help="experiment 76: CIS frame length (samples at 250 kHz)")
p.add_argument("--holdout", default="", help="experiment 78: training receiver left out and evaluated alone")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--label_smooth", type=float, default=0.0)
p.add_argument("--orbit_lambda", type=float, default=1.0)
p.add_argument("--max_steps", type=int, default=0, help="smoke test: stop after this many steps")
p.add_argument("--max_epochs", type=int, default=200)
p.add_argument("--selfcheck_only", action="store_true")
p.add_argument("--train_off", default="", help="experiment 67: lo,hi offsets of the training packets")
p.add_argument("--test_levels", default="0", help="experiment 67: test offset levels, e.g. 0|8,80|80,320|320,640")
a = p.parse_args()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]
if a.holdout:   # experiment 78: leave one training receiver out; only it is evaluated
    assert a.holdout in TRAIN, a.holdout
    TRAIN = [r for r in TRAIN if r != a.holdout]
    TEST = [a.holdout]
N, K0, K = 8192, 3072, 2048
ORBIT = [-640, -480, -320, -160, 0, 160, 320, 480, 640]
SUF = str(a.pmax) if a.arm in ("TQ", "TPh") else (f"{a.mag_db:g}" if a.arm == "TMag" else "")
SUF += ("_cis" if a.front == "cis" else "") + (("_awgn" + a.awgn.replace(",", "-")) if a.awgn else "")
SUF += ("_ho" + a.holdout) if a.holdout else ""
TAG = f"lora_{a.arm}{SUF}{'R' if (a.wd or a.label_smooth) else ''}_hetero{'_tr' + a.train_off.replace(',', '-') if a.train_off else ''}_s{a.seed}{'_smoke' if a.max_steps else ''}"
os.makedirs(a.out, exist_ok=True)
assert not os.path.exists(os.path.join(a.out, TAG + ".json")) or a.selfcheck_only, "json exists: not overwritten"
t0 = time.time()
KB = torch.arange(K, device=DEV, dtype=torch.float64) - K // 2        # signed bins -1024..1023


def log(msg):
    print(f"[lora_run {TAG} {time.time() - t0:6.0f}s] {msg}", flush=True)


def load(stem):
    return np.load(os.path.join(a.data, stem + ".npy")), np.load(os.path.join(a.data, stem + "_y.npy")).astype(np.int64)


def rotate(S, s):
    """S (n, 2, K) float32, s (n,) or (m,) shifts in samples -> circular shift by s as a linear phase on the kept bins"""
    ph = -2 * math.pi * s.to(torch.float64)[:, None] * KB[None, :] / N
    c, s_ = torch.cos(ph).float(), torch.sin(ph).float()
    re, im = S[..., 0, :], S[..., 1, :]
    return torch.stack([re * c - im * s_, re * s_ + im * c], -2)


def parse_lv(t):
    lo, hi = (0, 0) if t.strip() in ("", "0") else (int(v) for v in t.split(","))
    assert lo % 4 == 0 and hi % 4 == 0 and 0 <= lo <= hi, t
    return lo, hi


def draw_off(n, lo, hi, seed):
    """fixed per-packet offsets (samples at 1 MHz, multiples of 4)"""
    rs = np.random.RandomState(seed)
    if hi == 0:
        return np.zeros(n, np.int64)
    mag = rs.randint(lo // 4, hi // 4 + 1, size=n) * 4
    return mag * np.where(rs.rand(n) < 0.5, 1, -1)


def acq_shift(S, s):
    """S (n, 2, K) tensor, s (n,) numpy ints -> zero-padded shift of the 250 kHz band-limited signal by s / 4 samples,
    power restored; returns float32 (n, 2, K)"""
    X = torch.complex(S[:, 0].float(), S[:, 1].float())
    x = torch.fft.ifft(torch.fft.ifftshift(X, dim=1), dim=1)
    p0 = (x.abs() ** 2).mean(1, keepdim=True)
    y = torch.zeros_like(x)
    d_all = s // 4
    for d in np.unique(d_all):
        m = torch.from_numpy(d_all == d).to(S.device)
        d = int(d)
        if d > 0:
            y[m, d:] = x[m, :-d]
        elif d < 0:
            y[m, :d] = x[m, -d:]
        else:
            y[m] = x[m]
    y = y * torch.sqrt(p0 / (y.abs() ** 2).mean(1, keepdim=True).clamp_min(1e-30))
    Y = torch.fft.fftshift(torch.fft.fft(y, dim=1), dim=1)
    return torch.stack([Y.real, Y.imag], 1).float()


class TinyL(nn.Module):
    """tl_lora.py's TinyL without the front end (the input is the spectrum)"""

    def __init__(self, d=64, layers=4, heads=4, ff=256, dr=0.1, n_cls=10):
        super().__init__()
        self.patch = nn.Conv1d(2, d, kernel_size=128, stride=64)
        self.in_norm = nn.LayerNorm(d, elementwise_affine=False)
        self.gain = nn.Parameter(torch.tensor(1.0))
        self.pos = nn.Parameter(torch.randn(1, 31, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=dr, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dr)
        self.head = nn.Linear(d, n_cls)
        self.branch_logits = None

    def body(self, S):
        t = self.in_norm(self.patch(S).transpose(1, 2)) * self.gain + self.pos
        return self.out_norm(self.enc(t)).mean(1)

    def forward(self, S):
        h = self.body(S)
        return h, self.head(self.drop(h))


def cis_c(z, win):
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


class TinyLO(TinyL):
    """orbit pooling over circular shifts (same initial weights as TinyL: nothing else is drawn)"""

    def __init__(self, shifts, **kw):
        super().__init__(**kw)
        self.register_buffer("shifts", torch.tensor(shifts, dtype=torch.float64), persistent=False)

    def forward(self, S):
        n, m = S.shape[0], len(self.shifts)
        ph = -2 * math.pi * self.shifts[:, None] * KB[None, :] / N                    # (m, K)
        c, s_ = torch.cos(ph).float()[None], torch.sin(ph).float()[None]
        re, im = S[:, 0:1], S[:, 1:2]                                               # (n, 1, K)
        Sm = torch.stack([re * c - im * s_, re * s_ + im * c], 2)                    # (n, m, 2, K)
        H = self.body(Sm.reshape(n * m, 2, K)).reshape(n, m, -1)
        h = H.mean(1)
        if self.training:
            self.branch_logits = self.head(self.drop(H))
        return h, self.head(self.drop(h))


# ---------------------------------------------------------------- self-checks that need no data
chk = {}
g = torch.Generator(device="cpu").manual_seed(1234)
z = torch.complex(torch.randn(3, N, generator=g, dtype=torch.float64), torch.randn(3, N, generator=g, dtype=torch.float64)).to(DEV)


def spec(z_):
    X = torch.fft.fftshift(torch.fft.fft(z_, dim=1), dim=1)[:, K0:K0 + K] / math.sqrt(N)
    return torch.stack([X.real, X.imag], 1).float()


S0 = spec(z)
chk["ramp_vs_roll"] = max(float((rotate(S0, torch.full((3,), float(s), device=DEV)) - spec(torch.roll(z, s, 1))).abs().max())
                          for s in (160, -480, 625))
torch.manual_seed(a.seed)
model = (TinyLO(ORBIT) if a.arm == "O" else TinyLC(a.cis_win) if a.front == "cis" else TinyL()).to(DEV)
n_par = sum(q.numel() for q in model.parameters())
chk["params"] = n_par
log(f"device {DEV}, torch {torch.__version__}; self-check ramp vs roll (<= 1e-4): {chk['ramp_vs_roll']:.2e}; parameters (219147): {n_par}")
assert chk["ramp_vs_roll"] <= 1e-4 and (n_par == 219147 or a.front == "cis"), "self-check failed: stop"
_A0 = acq_shift(S0, np.zeros(3, np.int64))
chk["exp67_identity"] = float((_A0 - S0).abs().max() / S0.abs().max())
_A1 = acq_shift(S0, np.array([160, -480, 640]))
_P = lambda T_: torch.fft.ifft(torch.fft.ifftshift(torch.complex(T_[:, 0], T_[:, 1]), dim=1), dim=1).abs().pow(2).mean(1)  # noqa: E731
chk["exp67_power"] = float(((_P(_A1) - _P(S0)) / _P(S0)).abs().max())
LEVELS = [parse_lv(t) for t in a.test_levels.split("|")]
TROFF = parse_lv(a.train_off) if a.train_off else (0, 0)
chk["exp67"] = dict(train_off=list(TROFF), test_levels=[list(v) for v in LEVELS])
log(f"self-check exp67 (offset 0 == spectrum <= 1e-3; power kept <= 1e-4): {chk['exp67_identity']:.2e}, {chk['exp67_power']:.2e}; "
    f"train offsets {TROFF}, test levels {LEVELS}")
assert chk["exp67_identity"] <= 1e-3 and chk["exp67_power"] <= 1e-4, "exp67 self-check failed: stop"

# ---------------------------------------------------------------- data (same order of random draws as tl_lora.py)
np.random.seed(a.seed)
tr = [load(f"{rx}_train") for rx in TRAIN]
for (x_, y_), rx in zip(tr, TRAIN):
    assert x_.shape == (8000, 2, K) and np.array_equal(np.bincount(y_, minlength=10), np.full(10, 800)), (rx, x_.shape)
X = torch.from_numpy(np.concatenate([t[0] for t in tr])).to(DEV)          # float16 on the GPU
if TROFF[1]:   # experiment 67: fixed offsets of the training packets, per receiver file
    _off = np.concatenate([draw_off(8000, TROFF[0], TROFF[1], 6700 + 37 * TEST.index(rx)) for rx in TRAIN])
    for _i in range(0, len(_off), 2000):
        X[_i:_i + 2000] = acq_shift(X[_i:_i + 2000], _off[_i:_i + 2000]).half()
    chk["exp67_train_off_abs_mean"] = float(np.abs(_off).mean())
    log(f"exp67: training packets shifted, mean |s| {chk['exp67_train_off_abs_mean']:.1f}")
Y = np.concatenate([t[1] for t in tr])
del tr
perm = np.random.permutation(len(Y))
n_tr = round(0.9 * len(Y))
i_tr, i_va = perm[:n_tr], perm[n_tr:]
chk["split"] = [int(n_tr), int(len(i_va))]
log(f"train {TRAIN}: {n_tr} train / {len(i_va)} val packets")
UK = KB / (K // 2)   # experiment 71: u in [-1, 1) on the kept bins
LEG = torch.stack([UK, (3 * UK ** 2 - 1) / 2, (5 * UK ** 3 - 3 * UK) / 2, (35 * UK ** 4 - 30 * UK ** 2 + 3) / 8], 1)
DLEG = torch.stack([torch.ones_like(UK), 3 * UK, (15 * UK ** 2 - 3) / 2, (35 * UK ** 3 - 15 * UK) / 2], 1)


def pert_apply(Xc, s, rng):
    """experiment 71: Xc (m, K) complex128 kept bins (k = -1024..1023), s (m,) float64 tensor of signed doses ->
    (perturbed spectra, aux); power is not restored here.
      TQ:   exp(-j 2 pi s (k - kc)^2 / K^2), kc = energy centroid; aux = group delay 2 s (k - kc) / K (samples at 250 kHz);
      TPh:  small_run19's random smooth all-pass (Gaussian weights on P2..P4, RMS phase 0.46832 |s| rad, energy-weighted
            mean group delay removed); aux = group delay;
      TMag: small_run19's random smooth gain (Gaussian weights on P1..P4, RMS --mag_db dB); aux = gain in dB."""
    P = Xc.abs() ** 2
    Ps = P.sum(1, keepdim=True).clamp_min(1e-30)
    if a.arm == "TQ":
        kc = (P * KB).sum(1, keepdim=True) / Ps
        return Xc * torch.exp(-2j * math.pi * s[:, None] * (KB[None] - kc) ** 2 / K ** 2), 2 * s[:, None] * (KB[None] - kc) / K
    if a.arm == "TPh":
        g = torch.from_numpy(rng.randn(len(s), 3)).to(DEV)
        f = g @ LEG[:, 1:].T
        fm = f.mean(1, keepdim=True)
        nrm = ((f - fm) ** 2).mean(1, keepdim=True).sqrt()
        A = 0.46832 * s.abs()[:, None]
        tau = (A / math.pi) * (g @ DLEG[:, 1:].T) / nrm
        tbar = (P * tau).sum(1, keepdim=True) / Ps
        return Xc * torch.exp(1j * (-A * (f - fm) / nrm + 2 * math.pi * KB[None] * tbar / K)), tau - tbar
    h = torch.from_numpy(rng.randn(len(s), 4)).to(DEV) @ LEG.T
    h = (h - h.mean(1, keepdim=True)) / ((h - h.mean(1, keepdim=True)) ** 2).mean(1, keepdim=True).sqrt()
    return Xc * 10 ** (a.mag_db * h / 20), a.mag_db * h


if a.arm in ("TQ", "TPh", "TMag"):   # experiment 71 self-checks (registered), on 64 training packets with |s| = 20
    _Xc = torch.complex(X[:64, 0].double(), X[:64, 1].double())
    _Y, _aux = pert_apply(_Xc, torch.full((64,), 20.0, dtype=torch.float64, device=DEV), np.random.RandomState(71))
    _P = _Xc.abs() ** 2
    _c = {}
    if a.arm in ("TQ", "TPh"):
        _c["mean_group_delay_within_1"] = float((((_P * _aux).sum(1) / _P.sum(1)).abs() <= 1).double().mean())
        _c["mag_change"] = float(((_Y.abs() - _Xc.abs()).abs().max(1).values / _Xc.abs().max(1).values).max())
        _rows = (_Xc.abs().min(1).values > 1e-12).cpu().numpy()
        _ph = torch.angle(_Y * torch.conj(_Xc)).cpu().numpy()[_rows]
        _num = -(K / (2 * np.pi)) * np.diff(np.unwrap(_ph, axis=1), axis=1)
        _tau = _aux.cpu().numpy()[_rows]
        _c["rows_checked"] = int(_rows.sum())
        _c["num_vs_formula"] = float(np.abs(_num - 0.5 * (_tau[:, 1:] + _tau[:, :-1])).max()) if _rows.any() else float("nan")
    else:
        _ok = _Xc.abs() > 1e-9 * _Xc.abs().max(1, keepdim=True).values
        _c["phase_change"] = float(torch.angle(_Y * torch.conj(_Xc))[_ok].abs().max())
        _c["rms_db"] = float(((_aux ** 2).mean(1).sqrt() - a.mag_db).abs().max())
    chk["exp71"] = _c
    log(f"self-check exp71 ({a.arm}): {_c}")
    if a.arm in ("TQ", "TPh"):
        assert _c["mean_group_delay_within_1"] >= 0.9 and _c["mag_change"] <= 1e-9 and _c["rows_checked"] >= 32 \
            and _c["num_vs_formula"] <= 0.5, "exp71 self-check failed: stop"
    else:
        assert _c["phase_change"] <= 1e-9 and _c["rms_db"] <= 1e-6, "exp71 self-check failed: stop"
if a.front == "cis" or a.awgn:   # experiment 76 self-checks (registered), on 64 training packets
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
if a.selfcheck_only:
    log("self-check only: done")
    raise SystemExit(0)

SA_RNG = np.random.RandomState(a.seed + 7)
SA = {"seen": 0, "shifted": 0}


def shift_batch(xb):
    """TA: circular shift with probability 0.5, |s| in 96-625, random sign (linear phase on the kept bins)"""
    n = xb.shape[0]
    pick = SA_RNG.rand(n) < 0.5
    s = np.zeros(n)
    for i in np.nonzero(pick)[0]:
        s[i] = int(SA_RNG.randint(96, 626)) * (1 if SA_RNG.rand() < 0.5 else -1)
    SA["seen"] += n
    SA["shifted"] += int(pick.sum())
    return rotate(xb, torch.from_numpy(s).to(DEV))


def pert_batch(xb):
    """experiment 71: TQ / TPh / TMag with probability 0.5, |s| uniform integer in [--pmin, --pmax], random sign
    (RandomState(seed + 7), as TA); the kept-band power of every packet is restored"""
    n = xb.shape[0]
    pick = np.nonzero(SA_RNG.rand(n) < 0.5)[0]
    SA["seen"] += n
    SA["shifted"] += len(pick)
    if len(pick) == 0:
        return xb
    s = torch.from_numpy(np.array([SA_RNG.randint(a.pmin, a.pmax + 1) * (1 if SA_RNG.rand() < 0.5 else -1) for _ in pick], np.float64)).to(DEV)
    it = torch.from_numpy(pick).to(DEV)
    Xc = torch.complex(xb[it, 0].double(), xb[it, 1].double())
    Y, _ = pert_apply(Xc, s, SA_RNG)
    Y = Y * ((Xc.abs() ** 2).sum(1, keepdim=True) / (Y.abs() ** 2).sum(1, keepdim=True).clamp_min(1e-30)).sqrt()
    out = xb.clone()
    out[it] = torch.stack([Y.real, Y.imag], 1).float()
    return out


AW_RNG = np.random.RandomState(a.seed + 11)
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


def run_eval(Xe, ye, bs=256):
    model.eval()
    tot, cor, probs = 0.0, 0, []
    with torch.no_grad():
        for i in range(0, len(ye), bs):
            xb = Xe[i:i + bs].float()
            yb = torch.from_numpy(ye[i:i + bs]).to(DEV)
            lo = F.log_softmax(model(xb)[1], 1)
            tot += F.nll_loss(lo, yb, reduction="sum").item()
            cor += (lo.argmax(1) == yb).sum().item()
            probs.append(lo.exp().cpu().numpy())
    return tot / len(ye), 100.0 * cor / len(ye), np.concatenate(probs)


opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=a.wd)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.1, patience=5, min_lr=1e-6)
x_va, y_va = X[torch.from_numpy(i_va).to(DEV)], Y[i_va]
hist, best, bad, step, stop, best_state, best_ep, OL = [], float("inf"), 0, 0, False, None, 0, []
for ep in range(1, a.max_epochs + 1):
    model.train()
    te = time.time()
    order = i_tr[np.random.permutation(len(i_tr))]
    tl, tc, tn = 0.0, 0, 0
    for i in range(0, len(order), 128):
        idx = np.sort(order[i:i + 128])
        xb = X[torch.from_numpy(idx).to(DEV)].float()
        if a.arm == "TA":
            xb = shift_batch(xb)
        elif a.arm in ("TQ", "TPh", "TMag"):   # experiment 71
            xb = pert_batch(xb)
        if a.awgn:   # experiment 76
            xb = awgn_batch(xb)
        yb = torch.from_numpy(Y[idx]).to(DEV)
        if step < 200:
            for g_ in opt.param_groups:
                g_["lr"] = 1e-3 * (step + 1) / 200
        opt.zero_grad(set_to_none=True)
        out = F.log_softmax(model(xb)[1], 1)
        loss = F.nll_loss(out, yb)
        if a.label_smooth:
            loss = loss + a.label_smooth * (-(out.mean(1)).mean() - F.nll_loss(out, yb))
        if a.arm == "O":
            lb = F.log_softmax(model.branch_logits, -1)
            reg = -lb.gather(2, yb[:, None, None].expand(-1, lb.shape[1], 1)).mean()
            OL.append(float(reg))
            loss = loss + a.orbit_lambda * reg
        loss.backward()
        opt.step()
        step += 1
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite loss at step {step}")
        tl += loss.item() * len(yb)
        tc += (out.argmax(1) == yb).sum().item()
        tn += len(yb)
        if a.max_steps and step >= a.max_steps:
            stop = True
            break
    vl, va, _ = run_eval(x_va, y_va)
    lr_now = opt.param_groups[0]["lr"]
    if step >= 200:
        sched.step(vl)
    hist.append(dict(epoch=ep, train_loss=tl / tn, train_acc=100 * tc / tn, val_loss=vl, val_acc=va, lr=lr_now, sec=time.time() - te,
                     orbit_loss=float(np.mean(OL)) if OL else None))
    OL = []
    msg = f"ep {ep} train {tl / tn:.4f} / {100 * tc / tn:.2f}%  val {vl:.4f} / {va:.2f}%  lr {lr_now:.2e}  {time.time() - te:.1f}s"
    if vl < best:
        best, bad, best_ep = vl, 0, ep
        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        msg += "  * best"
    else:
        bad += 1
    log(msg)
    if stop or bad >= 10:
        log(f"stop at epoch {ep} ({'max_steps' if stop else 'early stopping'}), best val loss {best:.4f}")
        break
if a.arm == "TA":
    log(f"shift augmentation: {SA['shifted']} of {SA['seen']} shifted")

# ---------------------------------------------------------------- evaluation on the 20 receivers
model.load_state_dict(best_state)
del X
acc, P, acc_levels = {}, {}, {}
for li, (lo, hi) in enumerate(LEVELS):   # experiment 67: every test level
    al = acc_levels[f"{lo},{hi}"] = {}
    for rx in TEST:
        xt, yt = load(f"{rx}_test")
        assert xt.shape == (1000, 2, K) and np.array_equal(np.bincount(yt, minlength=10), np.full(10, 100)), (rx, xt.shape)
        xs = torch.from_numpy(xt).to(DEV)
        if hi:
            xs = acq_shift(xs, draw_off(1000, lo, hi, 6800 + 37 * TEST.index(rx) + 3 * lo + 11 * hi))
        _, ac, pr = run_eval(xs, yt)
        al[rx] = dict(acc=ac, train=rx in TRAIN)
        P[f"L{lo}-{hi}_{rx}_probs"] = pr.astype(np.float16)
        if li == 0:
            P[f"{rx}_y"] = yt.astype(np.int8)
    log(f"level {lo},{hi}: unseen mean {np.mean([v['acc'] for v in al.values() if not v['train']]):.2f}")
acc = acc_levels[f"{LEVELS[0][0]},{LEVELS[0][1]}"]
un = [v["acc"] for v in acc.values() if not v["train"]]
log("test: " + " ".join(f"{k} {v['acc']:.1f}{'*' if v['train'] else ''}" for k, v in acc.items()) + f" | unseen mean {np.mean(un):.2f}")
np.savez_compressed(os.path.join(a.out, f"probs_{TAG}.npz"), **P)
json.dump(dict(args=vars(a), device=DEV, torch=torch.__version__, params=n_par, selfcheck=chk, history=hist, best_epoch=best_ep,
               shift_aug=SA, orbit=ORBIT if a.arm == "O" else None, acc=acc, acc_levels=acc_levels, unseen_mean=float(np.mean(un)),
               minutes=(time.time() - t0) / 60), open(os.path.join(a.out, TAG + ".json"), "w"), indent=1)
log("DONE")
