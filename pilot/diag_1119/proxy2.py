# CPU proxy 2: LDA on log-power spectra; augmentation = make normal-receiver packets look like the 7 receivers whose
# -8.3..-3 MHz band is missing (replace those bins by noise-floor level), or random SpecAugment-style band masks.
import pickle, sys, zipfile, json, numpy as np
rng = np.random.default_rng(0)
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl')); ei = list(ds['equalized_list']).index(0)
X = {}
for ri in range(32):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            X[(ri, d, t)] = 10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0) ** 2 + 1e-12)
G = {26, 3, 6, 4, 30, 29, 7}
f = (np.arange(256) - 128) * 25 / 256; LOW = (f >= -8.3) & (f <= -3); OOB = np.abs(f) > 8.3
J = '/Volumes/Untitled/科研/北航开题/03_experiments/pilot/baselines_run/results/4090/qwen_lm_v5/lm_freq_sft_selacc_r{}_s2023.json'
def lda_fit(F, y, lam=0.01):
    mu = np.stack([F[y == c].mean(0) for c in range(10)]); R = F - mu[y]
    S = R.T @ R / len(F); S += lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0]); Wt = np.linalg.solve(S, mu.T)
    return Wt, -0.5 * (mu * Wt.T).sum(1)
def pred(m, F): return (F @ m[0] + m[1]).argmax(1)
def halfband(V):
    V = V.copy(); fl = V[:, OOB].mean(1, keepdims=True)
    V[:, LOW] = fl + rng.normal(0, 5.6, (len(V), LOW.sum()))     # noise-floor level, Rayleigh-like dB spread
    return V
def specmask(V):
    V = V.copy(); fl = V[:, OOB].mean(1, keepdims=True)
    for i in range(len(V)):
        w = rng.integers(10, 50); s = rng.integers(0, 256 - w); V[i, s:s + w] = fl[i] + rng.normal(0, 5.6, w)
    return V
res = {}
for r in range(4):
    tr = json.load(open(J.format(r)))['units']; tr = tr['rxA'] + tr['rxB']; te = [i for i in range(32) if i not in tr]
    F, y, Fa, ya, Fb, yb = [], [], [], [], [], []
    for (ri, d, t), v in X.items():
        if ri in tr and d < 2:
            v = v[rng.permutation(len(v))[:int(round(0.7 * len(v)))]]
            F.append(v); y += [t] * len(v)
            if ri not in G: Fa.append(halfband(v)); ya += [t] * len(v)
            Fb.append(specmask(v)); yb += [t] * len(v)
    F = np.concatenate(F); y = np.array(y)
    models = {'none': lda_fit(F, y), 'halfband': lda_fit(np.concatenate([F] + Fa), np.concatenate([y, ya])),
              'specmask': lda_fit(np.concatenate([F] + Fb), np.concatenate([y, yb]))}
    for name, days in (('CR', (0, 1)), ('CRD', (2, 3))):
        for grp, sel in (('G7', lambda a: a in G), ('other', lambda a: a not in G)):
            ks = [k for k in X if k[0] in te and k[1] in days and sel(k[0])]
            if not ks: continue
            FF = np.concatenate([X[k] for k in ks]); yy = np.concatenate([[k[2]] * len(X[k]) for k in ks])
            for mn, m in models.items():
                c = (pred(m, FF) == yy); res.setdefault((name, grp, mn), [0, 0]); res[(name, grp, mn)][0] += c.sum(); res[(name, grp, mn)][1] += len(c)
for k in sorted(res): print(k, round(res[k][0] / res[k][1] * 100, 2), 'n', res[k][1])
