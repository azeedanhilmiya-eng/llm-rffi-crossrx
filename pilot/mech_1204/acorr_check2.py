# local check before registering experiment 59 (report only; uses raw windows and the detector offset D, no labels for design):
# does a fixed lag-16 autocorrelation score give a tau that follows the packet start?
import sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
def load(rx, day):
    ri = rx_list.index(rse.RX_NAMES[rx]); xs, ys = [], []
    for t in range(10):
        a = np.transpose(ds["data"][t][ri][day - 1][ei], (0, 2, 1))[:100].astype(np.float32); xs.append(a); ys.append(np.full(len(a), t))
    return rse.preprocessing(np.concatenate(xs, 0)), np.concatenate(ys)
N = 256
def score_acorr(x, L=16, W=32):
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
    z2 = np.roll(z, -L, -1)
    def msum(f):   # circular sum over f[n .. n+W-1]
        fp = np.concatenate([f, f[:, :W - 1]], -1); c = np.cumsum(np.concatenate([np.zeros((len(f), 1)), fp], -1), -1)
        return c[:, W:] - c[:, :-W]
    c = msum(z * np.conj(z2)); p1 = msum(np.abs(z) ** 2); p2 = msum(np.abs(z2) ** 2)
    return np.abs(c) / (np.sqrt(p1 * p2) + 1e-6)
def tau_of(s):
    v = (s * np.exp(2j * np.pi * np.arange(N) / N)).sum(-1)
    return N / (2 * np.pi) * np.angle(v), np.abs(v)
wrap = lambda d: (d + N / 2) % N - N / 2
import itertools
for (L, W), r in itertools.product(((20, 40), (20, 20), (20, 80)), (0, 2)):
    B = np.load(f"results/4090/fsrB/fresh_B_r{r}.npz")
    unit = B["CR_unit"].astype(int); y = B["CR_y"].astype(int)
    X = []
    for u in dict.fromkeys(unit.tolist()):
        x, yy = load(u // 10, u % 10); assert np.array_equal(yy, y[unit == u]); X.append(x)
    X = np.concatenate(X)
    cls, D, s0 = B["CR_cls"].astype(int), B["CR_D"].astype(int), B["CR_snr0"]
    S = np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2))))
    t, v = tau_of(score_acorr(X, L, W))
    mu = np.angle(np.exp(2j * np.pi * t[S == 0] / N).mean()) * N / (2 * np.pi)
    d = wrap(t - mu); sel = (S == 0) | (S == 1)
    Xz = np.zeros_like(X); Xz[:, :, 16:] = X[:, :, :-16]
    tz, _ = tau_of(score_acorr(Xz, L, W))
    dz = wrap(tz - t)
    print(f"L {L} W {W} fold {r} CR (n {len(X)}): aligned+late corr(tau, D) {np.corrcoef(d[sel], D[sel])[0, 1]:.3f}, slope {np.polyfit(D[sel], d[sel], 1)[0]:.3f}; "
          f"|tau| spread on aligned (90 %) {np.percentile(np.abs(d[S == 0]), 90):.1f}; |v| pct 1/10/50 {np.percentile(v, [1, 10, 50]).round(2)}; "
          f"zero-padded shift 16 -> tau change median {np.median(dz[S <= 1]):.2f} (10-90 %: {np.percentile(dz[S <= 1], 10):.1f}..{np.percentile(dz[S <= 1], 90):.1f}); "
          f"by state, |tau| 90 %: " + " ".join(f"{k}:{np.percentile(np.abs(d[S == k]), 90):.0f}" for k in range(5)))
