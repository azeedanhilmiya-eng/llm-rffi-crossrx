# Where does the low "L-STF periodicity SNR" of some receivers come from? Per packet (CFO removed, periods 1..8 of 20
# samples): per-period complex gain vs the mean period -> phase jitter (rad, linear trend removed), amplitude jitter
# (relative SD), and the residual after removing per-period gains (shape-level non-periodicity, dB re signal).
import pickle, sys, zipfile, json, numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl')); ei = list(ds['equalized_list']).index(0)
out = np.full((32, 4, 10, 5), np.nan)   # phase jitter, amp jitter, total periodicity SNR, SNR after gain removal, tone/floor
f = (np.arange(256) - 128) * 25 / 256
for ri in range(32):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            ph = np.angle((z[:, 20:180] * np.conj(z[:, :160])).sum(1)); n = np.arange(256)
            zc = z * np.exp(-1j * ph[:, None] * n[None] / 20)
            P = zc[:, 20:180].reshape(len(z), 8, 20); m = P.mean(1, keepdims=True)
            g = (P * np.conj(m)).sum(2) / (np.abs(m) ** 2).sum(2)                # (N, 8) per-period gain
            ang = np.unwrap(np.angle(g), axis=1); k = np.arange(8) - 3.5
            ang = ang - ang.mean(1, keepdims=True) - np.outer((ang * k).sum(1) / (k ** 2).sum(), k)
            pj = np.sqrt((ang ** 2).mean(1)); aj = np.abs(g).std(1) / np.abs(g).mean(1)
            sig = (np.abs(m) ** 2).sum((1, 2)) / 20
            r0 = P - m; r1 = P - g[..., None] * m
            snr0 = 10 * np.log10(sig / ((np.abs(r0) ** 2).mean((1, 2)) * 8 / 7)); snr1 = 10 * np.log10(sig / ((np.abs(r1) ** 2).mean((1, 2)) * 8 / 7))
            Z = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2
            up = [int(round(128 + 12.8 * mm)) for mm in range(1, 7)]
            tf = 10 * np.log10(Z[:, up].mean(1) / Z[:, np.abs(f) > 9].mean(1))
            out[ri, d, t] = [np.median(pj), np.median(aj), np.median(snr0), np.median(snr1), np.median(tf)]
np.save('jitter.npy', out); print('done')
