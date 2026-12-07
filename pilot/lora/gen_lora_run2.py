"""Builds lora_run2.py from lora_run.py (md5 00bf8017...) by exact string replacements; every old string must occur exactly
once. Experiment 67 (pre-registered in 千问实验记录.md, 2026-12-04 19:47): synthetic acquisition offsets on Shen's LoRa
data (zero-padded shifts of the band-limited signal) for the training set (--train_off) and several test levels
(--test_levels)."""
import hashlib
import os

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "lora_run.py"), encoding="utf-8").read()
assert hashlib.md5(src.encode("utf-8")).hexdigest().startswith("00bf8017"), "lora_run.py changed"
out = os.path.join(here, "lora_run2.py")
assert not os.path.exists(out), "lora_run2.py exists: not overwritten"
R = [
    ('"""Experiment 65 (pre-registered',
     '''"""Experiment 67 (pre-registered in 千问实验记录.md, 2026-12-04 19:47; user "登记并做实验"): synthetic acquisition offsets.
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

Experiment 65 (pre-registered'''),
    ('p.add_argument("--selfcheck_only", action="store_true")\n',
     'p.add_argument("--selfcheck_only", action="store_true")\n'
     'p.add_argument("--train_off", default="", help="experiment 67: lo,hi offsets of the training packets")\n'
     'p.add_argument("--test_levels", default="0", help="experiment 67: test offset levels, e.g. 0|8,80|80,320|320,640")\n'),
    ("TAG = f\"lora_{a.arm}{'R' if (a.wd or a.label_smooth) else ''}_hetero_s{a.seed}{'_smoke' if a.max_steps else ''}\"",
     "TAG = f\"lora_{a.arm}{'R' if (a.wd or a.label_smooth) else ''}_hetero{'_tr' + a.train_off.replace(',', '-') if a.train_off else ''}_s{a.seed}{'_smoke' if a.max_steps else ''}\""),
    ('''class TinyL(nn.Module):''',
     '''def parse_lv(t):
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


class TinyL(nn.Module):'''),
    ('''log(f"device {DEV}, torch {torch.__version__}; self-check ramp vs roll (<= 1e-4): {chk['ramp_vs_roll']:.2e}; parameters (219147): {n_par}")
assert chk["ramp_vs_roll"] <= 1e-4 and n_par == 219147, "self-check failed: stop"
''',
     '''log(f"device {DEV}, torch {torch.__version__}; self-check ramp vs roll (<= 1e-4): {chk['ramp_vs_roll']:.2e}; parameters (219147): {n_par}")
assert chk["ramp_vs_roll"] <= 1e-4 and n_par == 219147, "self-check failed: stop"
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
'''),
    ('''X = torch.from_numpy(np.concatenate([t[0] for t in tr])).to(DEV)          # float16 on the GPU
''',
     '''X = torch.from_numpy(np.concatenate([t[0] for t in tr])).to(DEV)          # float16 on the GPU
if TROFF[1]:   # experiment 67: fixed offsets of the training packets, per receiver file
    _off = np.concatenate([draw_off(8000, TROFF[0], TROFF[1], 6700 + 37 * TEST.index(rx)) for rx in TRAIN])
    for _i in range(0, len(_off), 2000):
        X[_i:_i + 2000] = acq_shift(X[_i:_i + 2000], _off[_i:_i + 2000]).half()
    chk["exp67_train_off_abs_mean"] = float(np.abs(_off).mean())
    log(f"exp67: training packets shifted, mean |s| {chk['exp67_train_off_abs_mean']:.1f}")
'''),
    ('''acc, P = {}, {}
for rx in TEST:
    xt, yt = load(f"{rx}_test")
    assert xt.shape == (1000, 2, K) and np.array_equal(np.bincount(yt, minlength=10), np.full(10, 100)), (rx, xt.shape)
    _, ac, pr = run_eval(torch.from_numpy(xt).to(DEV), yt)
    acc[rx] = dict(acc=ac, train=rx in TRAIN)
    P[f"{rx}_probs"], P[f"{rx}_y"] = pr.astype(np.float16), yt.astype(np.int8)
un = [v["acc"] for v in acc.values() if not v["train"]]
''',
     '''acc, P, acc_levels = {}, {}, {}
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
'''),
    ('acc=acc, unseen_mean=float(np.mean(un)),', 'acc=acc, acc_levels=acc_levels, unseen_mean=float(np.mean(un)),'),
]
for old, new in R:
    assert src.count(old) == 1, (src.count(old), old[:90])
    src = src.replace(old, new)
open(out, "w", encoding="utf-8").write(src)
print("written", out, hashlib.md5(src.encode("utf-8")).hexdigest())
