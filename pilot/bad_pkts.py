"""What are the 'broken' packets (low L-STF periodicity SNR or wild CFO) in WiSig ManyRx non-equalized? (2026-11-10)
Per packet (authors' view, first 100 per tx per unit):
  snr0      periodicity SNR on samples 20..179 (as pkt_quality.py)
  best_off  offset o in 0..160 (step 4) maximising the lag-20 coherence of samples [o, o+60) ; best_coh its value
  coh0      that coherence at o = 20
  p_early   mean power of samples 0..19 / mean power of samples 20..255 (a late packet start makes this small)
  p_cv      coefficient of variation of the power in 16 blocks of 16 samples (bursts / collisions make it large)
usage: python bad_pkts.py ManyRx.pkl.zip OUT.npz
"""
import pickle, sys, zipfile
import numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl'))
rx_list, ei = list(ds['rx_list']), list(ds['equalized_list']).index(0)


def coh(z, o, L=60):
    s0, s1 = z[:, o:o + L], z[:, o + 20:o + 20 + L]
    return np.abs((s1 * np.conj(s0)).sum(1)) / np.sqrt((np.abs(s0) ** 2).sum(1) * (np.abs(s1) ** 2).sum(1) + 1e-30)


out = {}
for ri, rx in enumerate(rx_list):
    for d in range(len(ds['capture_date_list'])):
        rows = []
        for t in range(len(ds['tx_list'])):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x):
                continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            ph = np.angle((z[:, 40:200] * np.conj(z[:, 20:180])).sum(1))
            r = z[:, 40:200] - np.exp(1j * ph)[:, None] * z[:, 20:180]
            noise = (np.abs(r) ** 2).mean(1) / 2; pw = (np.abs(z[:, 20:200]) ** 2).mean(1)
            snr0 = 10 * np.log10(np.maximum(pw - noise, 1e-12) / np.maximum(noise, 1e-12))
            offs = np.arange(0, 161, 4); C = np.stack([coh(z, o) for o in offs], 1)
            p = np.abs(z) ** 2; blocks = p.reshape(len(z), 16, 16).mean(2)
            rows.append(np.stack([snr0, offs[C.argmax(1)], C.max(1), coh(z, 20), p[:, :20].mean(1) / p[:, 20:].mean(1),
                                  blocks.std(1) / blocks.mean(1), np.full(len(z), t)]))
        out[f'{rx}|{d + 1}'] = np.concatenate(rows, 1)
np.savez_compressed(sys.argv[2], **out); print('done', len(out))
