# CPU proxy: regularized LDA on per-packet log-power spectra (256 bins), IB-RFF folds, with / without
# same-transmitter link-transplant augmentation (training receivers only). Not the Qwen model; a sanity indicator.
import pickle, sys, zipfile, json, numpy as np
rng = np.random.default_rng(0)
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl'))
ei = list(ds['equalized_list']).index(0)
X = {}; 
for ri in range(32):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0
            X[(ri, d, t)] = 10 * np.log10(np.abs(Z) ** 2 + 1e-12)
P = {k: v.mean(0) for k, v in X.items()}
def smooth(p, w=2): return np.convolve(np.pad(p, w, mode='edge'), np.ones(2 * w + 1) / (2 * w + 1), 'valid')
SP = {k: smooth(v) for k, v in P.items()}
J = '/Volumes/Untitled/科研/北航开题/03_experiments/pilot/baselines_run/results/4090/qwen_lm_v5/lm_freq_sft_selacc_r{}_s2023.json'
def lda_fit(F, y, lam):
    mu = np.stack([F[y == c].mean(0) for c in range(10)]); R = F - mu[y]
    S = R.T @ R / len(F); S += lam * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    Wt = np.linalg.solve(S, mu.T); b = -0.5 * (mu * Wt.T).sum(1)
    return Wt, b
def acc(Wt, b, F, y): return ((F @ Wt + b).argmax(1) == y).mean() * 100
out = {}
for r in range(4):
    tr = json.load(open(J.format(r)))['units']; tr = tr['rxA'] + tr['rxB']; te = [i for i in range(32) if i not in tr]
    Ftr, ytr, Fva, yva, Faug, yaug = [], [], [], [], [], []
    for (ri, d, t), v in X.items():
        if ri in tr and d < 2:
            idx = rng.permutation(len(v)); ntr = int(round(0.7 * len(v)))
            Ftr.append(v[idx[:ntr]]); ytr += [t] * ntr; Fva.append(v[idx[ntr:]]); yva += [t] * (len(v) - ntr)
            cands = [o for o in tr if o != ri and (o, d, t) in SP]
            for _ in range(3):                      # 3 transplanted copies per packet
                o = rng.choice(cands, size=ntr)
                D = np.stack([SP[(oo, d, t)] for oo in o]) - SP[(ri, d, t)]
                Faug.append(v[idx[:ntr]] + D); yaug += [t] * ntr
    Ftr = np.concatenate(Ftr); ytr = np.array(ytr); Fva = np.concatenate(Fva); yva = np.array(yva)
    Faug = np.concatenate([Ftr] + Faug); yaug = np.concatenate([ytr, np.array(yaug)])
    tests = {}
    for name, days in (('CR', (0, 1)), ('CRD', (2, 3))):
        F = [X[k] for k in X if k[0] in te and k[1] in days]; y = [k[2] for k in X if k[0] in te and k[1] in days for _ in range(len(X[k]))]
        tests[name] = (np.concatenate(F), np.array(y))
    for lam in (0.01, 0.1):
        for tag, (F, y) in (('none', (Ftr, ytr)), ('transplant', (Faug, yaug))):
            Wt, b = lda_fit(F, y, lam)
            res = (acc(Wt, b, Fva, yva), acc(Wt, b, *tests['CR']), acc(Wt, b, *tests['CRD']))
            out.setdefault((lam, tag), []).append(res); print(r, lam, tag, np.round(res, 2), flush=True)
for k, v in out.items(): print('mean', k, 'seen/CR/CRD', np.round(np.mean(v, 0), 2))
