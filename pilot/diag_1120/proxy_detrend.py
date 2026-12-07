# CPU proxy: regularised LDA on per-packet log power spectra, the AUTHORS' 4 folds (receivers joined by name),
# train = training receivers, days 1-2, random 70 %; test CR (test rx, days 1-2) and CRD (days 3-4).
# Variants: raw log spectrum; detrended (minus a moving average over frequency = local smooth trend); raw + detrended.
import pickle, sys, zipfile, numpy as np
from scipy.ndimage import uniform_filter1d
R = '/Volumes/Untitled/科研/北航开题/03_experiments/pilot/baselines_run/'
src = open(R + 'diag_fan_errors.py', encoding='utf-8').read(); ns = {}
exec(src[src.index('RX_NAMES ='):src.index('MODELS =')], ns); NAT = ns['RX_NAMES']
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl')); ei = list(ds['equalized_list']).index(0)
lex = [str(x) for x in ds['rx_list']]
DEF = {'3-19', '13-14', '18-19', '13-7', '8-7', '8-14', '18-2'}
X = {}
for ri, name in enumerate(lex):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]; z /= np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
            X[(name, d, t)] = (10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0) ** 2 + 1e-12)).astype(np.float32)
def lda_fit(F, y, lam=0.01):
    mu = np.stack([F[y == c].mean(0) for c in range(10)]); Rr = F - mu[y]
    S = Rr.T @ Rr / len(F); S += lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0]); Wt = np.linalg.solve(S, mu.T)
    return Wt, -0.5 * (mu * Wt.T).sum(1)
def feat(L, kind):
    if kind == 'raw': return L
    win = int(kind.split('_')[1]); fine = L - uniform_filter1d(L, win, axis=1, mode='nearest')
    return fine if kind.startswith('fine') else np.concatenate([L, fine], 1)
kinds = ['raw', 'fine_5', 'fine_11', 'fine_21', 'both_11']
rng = np.random.default_rng(0); res = {}
for r in range(4):
    test = set(NAT[r * 8:(r + 1) * 8]); train = [n for n in NAT if n not in test]
    Ftr, ytr = [], []
    for (n, d, t), v in X.items():
        if n in train and d < 2:
            k = rng.permutation(len(v))[:int(round(0.7 * len(v)))]; Ftr.append(v[k]); ytr += [t] * len(k)
    Ftr = np.concatenate(Ftr); ytr = np.array(ytr)
    for kind in kinds:
        m = lda_fit(feat(Ftr, kind), ytr)
        for cond, days in (('CR', (0, 1)), ('CRD', (2, 3))):
            for grp in ('all', 'normal'):
                ks = [k for k in X if k[0] in test and k[1] in days and (grp == 'all' or k[0] not in DEF)]
                if not ks: continue
                FF = np.concatenate([X[k] for k in ks]); yy = np.concatenate([[k[2]] * len(X[k]) for k in ks])
                acc = ((feat(FF, kind) @ m[0] + m[1]).argmax(1) == yy).mean() * 100
                res.setdefault((kind, cond, grp), []).append(acc)
for kind in kinds:
    print(f"{kind:8s} " + "  ".join(f"{c}-{g} {np.mean(res[(kind, c, g)]):.2f} [" + " ".join(f"{v:.1f}" for v in res[(kind, c, g)]) + "]" for c in ('CR', 'CRD') for g in ('all', 'normal')))
