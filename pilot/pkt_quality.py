"""Per-packet quality of WiSig ManyRx non-equalized signals (authors' view: first 100 per tx per unit), 2026-11-10:
  dev   RMS (dB) of the packet's 12-tone L-STF magnitude shape around its link's median shape (chan_units.py method)
  snr   L-STF periodicity SNR over samples 20..179 (snr_units.py method)
  cfo   per-packet CFO (lag 20, kHz) minus the link median
Saved per (receiver name, day) in tx-major order, matching the rows of probs_r*_s*.npz.
usage: python pkt_quality.py ManyRx.pkl.zip OUT.npz
"""
import pickle, sys, zipfile
import numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl'))
rx_list, ei = list(ds['rx_list']), list(ds['equalized_list']).index(0)
BINS = [14, 15, 16, 17, 18, 19, 1, 2, 3, 4, 5, 6]
out = {}
for ri, rx in enumerate(rx_list):
    for d in range(len(ds['capture_date_list'])):
        D, S, C, Y = [], [], [], []
        for t in range(len(ds['tx_list'])):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x):
                continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            c = (z[:, 20:180] * np.conj(z[:, :160])).sum(1); ph = np.angle(c)
            zc = z * np.exp(-1j * ph[:, None] * np.arange(256)[None] / 20)
            Yk = np.fft.fft(zc[:, 20:180].reshape(len(z), 8, 20).mean(1), axis=1)[:, BINS]
            s = 20 * np.log10(np.abs(Yk) + 1e-12); s -= s.mean(1, keepdims=True)
            D.append(np.sqrt(((s - np.median(s, 0)) ** 2).mean(1)))
            r = z[:, 40:200] - np.exp(1j * ph)[:, None] * z[:, 20:180]
            noise = (np.abs(r) ** 2).mean(1) / 2; pw = (np.abs(z[:, 20:200]) ** 2).mean(1)
            S.append(10 * np.log10(np.maximum(pw - noise, 1e-12) / np.maximum(noise, 1e-12)))
            f = ph / (2 * np.pi * 20) * 25e6 / 1e3; C.append(f - np.median(f)); Y.append(np.full(len(z), t))
        out[f'{rx}|{d + 1}'] = np.stack([np.concatenate(D), np.concatenate(S), np.concatenate(C), np.concatenate(Y)])
np.savez_compressed(sys.argv[2], **out); print('done', len(out))
