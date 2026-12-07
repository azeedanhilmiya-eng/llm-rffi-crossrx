# Per-FFT-bin variance decomposition of the Qwen freq input (log power), WiSig ManyRx non-equalized, author view
# (first 100 packets per tx per (rx, day)). Saves cell means to cells.npz.
import pickle, sys, zipfile, numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl'))
ei = list(ds['equalized_list']).index(0); nrx, nd, ntx = len(ds['rx_list']), len(ds['capture_date_list']), len(ds['tx_list'])
M = np.full((nrx, nd, ntx, 256), np.nan); W = np.full((nrx, nd, ntx, 256), np.nan)   # mean / within-cell var of log power
C = np.full((nrx, nd, ntx, 256), np.nan, complex)                                       # mean phase-aligned complex
for ri in range(nrx):
    for d in range(nd):
        for t in range(ntx):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0
            L = 10 * np.log10(np.abs(Z) ** 2 + 1e-12)
            M[ri, d, t] = L.mean(0); W[ri, d, t] = L.var(0)
np.savez_compressed('cells.npz', M=M, W=W, rx=np.array(ds['rx_list']), tx=np.array(ds['tx_list']))
print('done')
