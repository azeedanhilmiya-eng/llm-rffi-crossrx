# CPU proxy (same as proxy_detrend.py, authors' folds): training-time augmentation with a random SMOOTH gain curve in dB
# over the in-band bins (white noise smoothed over frequency, scaled to a target SD) = a synthetic link channel.
# One augmented copy per training packet. Tests whether forcing invariance to the smooth spectral shape helps.
import pickle, sys, zipfile, numpy as np
from scipy.ndimage import gaussian_filter1d
R = '/Volumes/Untitled/科研/北航开题/03_experiments/pilot/baselines_run/'
src = open(R + 'diag_fan_errors.py', encoding='utf-8').read(); ns = {}
exec(src[src.index('RX_NAMES ='):src.index('MODELS =')], ns); NAT = ns['RX_NAMES']
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl')); ei = list(ds['equalized_list']).index(0)
lex = [str(x) for x in ds['rx_list']]
X = {}
for ri, name in enumerate(lex):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]; z /= np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
            X[(name, d, t)] = (10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0) ** 2 + 1e-12)).astype(np.float32)
f = (np.arange(256) - 128) * 25 / 256; INB = np.abs(f) <= 8.3
def lda_fit(F, y, lam=0.01):
    mu = np.stack([F[y == c].mean(0) for c in range(10)]); Rr = F - mu[y]
    S = Rr.T @ Rr / len(F); S += lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0]); Wt = np.linalg.solve(S, mu.T)
    return Wt, -0.5 * (mu * Wt.T).sum(1)
rng = np.random.default_rng(0)
def smooth_curves(n, sd, width):
    g = gaussian_filter1d(rng.standard_normal((n, 256)), width, axis=1, mode='wrap')
    g = g / g[:, INB].std(1, keepdims=True) * sd; g[:, ~INB] = 0
    return g.astype(np.float32)
settings = [('none', 0, 0), ('sd3_w5', 3, 5), ('sd6_w5', 6, 5), ('sd3_w10', 3, 10), ('sd6_w10', 6, 10), ('sd6_w20', 6, 20)]
res = {}
for r in range(4):
    test = set(NAT[r * 8:(r + 1) * 8]); train = [n for n in NAT if n not in test]
    Ftr, ytr = [], []
    for (n, d, t), v in X.items():
        if n in train and d < 2:
            k = rng.permutation(len(v))[:int(round(0.7 * len(v)))]; Ftr.append(v[k]); ytr += [t] * len(k)
    Ftr = np.concatenate(Ftr); ytr = np.array(ytr)
    tests = {c: [k for k in X if k[0] in test and k[1] in days] for c, days in (('CR', (0, 1)), ('CRD', (2, 3)))}
    for name, sd, width in settings:
        F, y = (Ftr, ytr) if sd == 0 else (np.concatenate([Ftr, Ftr + smooth_curves(len(Ftr), sd, width)]), np.concatenate([ytr, ytr]))
        m = lda_fit(F, y)
        for c, ks in tests.items():
            FF = np.concatenate([X[k] for k in ks]); yy = np.concatenate([[k[2]] * len(X[k]) for k in ks])
            res.setdefault((name, c), []).append(((FF @ m[0] + m[1]).argmax(1) == yy).mean() * 100)
for name, *_ in settings:
    print(f"{name:8s} CR {np.mean(res[(name, 'CR')]):.2f} [" + " ".join(f"{v:.1f}" for v in res[(name, 'CR')]) + f"]  CRD {np.mean(res[(name, 'CRD')]):.2f} [" + " ".join(f"{v:.1f}" for v in res[(name, 'CRD')]) + "]")
