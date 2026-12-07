# Per (rx, day, tx) mean and within-cell variance of the per-packet power-normalised log power spectrum (the Qwen
# freq input in dB), plus the mean of the complex spectrum after removing each packet's common phase.
# Local WiSig ManyRx non-equalized, first 100 packets per cell. Index = pickle (string) order; names saved.
import pickle, sys, zipfile, numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl')); ei = list(ds['equalized_list']).index(0)
M = np.full((32, 4, 10, 256), np.nan); W = np.full((32, 4, 10, 256), np.nan); N = np.zeros((32, 4, 10), int)
for ri in range(32):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            z /= np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))          # per-packet power normalisation
            L = 10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0) ** 2 + 1e-12)
            M[ri, d, t] = L.mean(0); W[ri, d, t] = L.var(0); N[ri, d, t] = len(x)
np.savez_compressed('pair_cells.npz', M=M, W=W, N=N, rx=np.array([str(r) for r in ds['rx_list']]))
print('done')
