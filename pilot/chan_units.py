"""Channel signature of every (receiver, day, transmitter) link in WiSig ManyRx NON-equalized signals, the authors'
protocol view (first 100 signals per tx per unit) (2026-11-10).
The L-STF repeats every 0.8 us = 20 samples at 25 Msps and carries 12 tones at +-1.25 ... +-7.5 MHz, all with the same
magnitude. Per packet: remove the CFO (lag-20 phase), average the 20-sample periods 1..8 (samples 20..179), DFT of one
period -> 12 tones Y[k]; |Y[k]| is proportional to |H_total(f_k)| = transmitter x channel x receiver response.
Shape = 20 log10 |Y[k]| minus its mean over k (dB, 12 values; independent of gain and power normalization).
Per link: median shape over packets and the packet-to-packet spread (RMS dB of shapes around the median).
usage: python chan_units.py ManyRx.pkl.zip OUT.npz
"""
import pickle, sys, zipfile
import numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl'))
rx_list, ei = list(ds['rx_list']), list(ds['equalized_list']).index(0)
nd, ntx = len(ds['capture_date_list']), len(ds['tx_list'])
BINS = [14, 15, 16, 17, 18, 19, 1, 2, 3, 4, 5, 6]          # -7.5 ... -1.25, +1.25 ... +7.5 MHz
shape = np.full((len(rx_list), nd, ntx, 12), np.nan)
spread = np.full((len(rx_list), nd, ntx), np.nan)
pkt_shapes = {}
for ri in range(len(rx_list)):
    for d in range(nd):
        for t in range(ntx):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x):
                continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            ph = np.angle((z[:, 20:180] * np.conj(z[:, :160])).sum(1))           # phase advance per 20 samples
            n = np.arange(256)
            zc = z * np.exp(-1j * ph[:, None] * n[None] / 20)
            per = zc[:, 20:180].reshape(len(z), 8, 20).mean(1)
            Y = np.fft.fft(per, axis=1)[:, BINS]
            s = 20 * np.log10(np.abs(Y) + 1e-12); s -= s.mean(1, keepdims=True)
            med = np.median(s, 0)
            shape[ri, d, t] = med
            spread[ri, d, t] = np.sqrt(((s - med) ** 2).mean())
np.savez_compressed(sys.argv[2], shape=shape, spread=spread, rx_list=np.array(rx_list), tx_list=np.array(ds['tx_list']))
print('done', np.isnan(spread).sum(), 'missing links')
