"""Per-packet SNR of WiSig ManyRx NON-equalized signals, the authors' protocol view (first 100 signals per tx per
(receiver, day) unit), from the L-STF periodicity (2026-11-10).
At 25 Msps the L-STF repeats every 20 samples. For a block of lags n..n+L: r = z[n+20] - e^{j phi} z[n] with phi the
angle of sum z[n+20] conj z[n] (removes CFO); noise power = mean|r|^2 / 2; SNR = (mean|z|^2 - noise) / noise.
Also a timing profile: the periodicity coherence of each 20-sample block over the first 240 samples (where the STF sits
in the 256-sample window). Output: per unit and per (unit, tx) median SNR (dB) over packets, for 3 regions.
usage: python snr_units.py ManyRx.pkl.zip OUT.json
"""
import json, pickle, sys, zipfile
import numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl'))
rx_list, ei = list(ds['rx_list']), list(ds['equalized_list']).index(0)
P = 20


def snr_db(z, a, b):
    s0, s1 = z[:, a:b], z[:, a + P:b + P]
    c = (s1 * np.conj(s0)).sum(1)
    r = s1 - np.exp(1j * np.angle(c))[:, None] * s0
    noise = (np.abs(r) ** 2).mean(1) / 2
    pw = 0.5 * ((np.abs(s0) ** 2).mean(1) + (np.abs(s1) ** 2).mean(1))
    return 10 * np.log10(np.maximum(pw - noise, 1e-12) / np.maximum(noise, 1e-12))


def block_coh(z):
    out = []
    for a in range(0, 220, 20):
        s0, s1 = z[:, a:a + 20], z[:, a + 20:a + 40]
        out.append(float(np.median(np.abs((s1 * np.conj(s0)).sum(1)) / np.sqrt((np.abs(s0) ** 2).sum(1) * (np.abs(s1) ** 2).sum(1)))))
    return out


out = {}
for ri, rx in enumerate(rx_list):
    for d in range(len(ds['capture_date_list'])):
        unit = {'rx': rx, 'day': d + 1, 'per_tx': {}}
        allz = []
        for ti in range(len(ds['tx_list'])):
            x = np.asarray(ds['data'][ti][ri][d][ei])[:100]
            if not len(x):
                continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            allz.append(z)
            unit['per_tx'][ti] = dict(n=int(len(z)), snr_20_100=float(np.median(snr_db(z, 20, 100))),
                                      snr_100_160=float(np.median(snr_db(z, 100, 160))),
                                      snr_20_160=float(np.median(snr_db(z, 20, 160))))
        z = np.concatenate(allz)
        s = snr_db(z, 20, 160)
        unit.update(n=int(len(z)), snr_20_160=float(np.median(s)), snr_p10=float(np.percentile(s, 10)),
                    snr_20_100=float(np.median(snr_db(z, 20, 100))), snr_100_160=float(np.median(snr_db(z, 100, 160))),
                    block_coh=block_coh(z))
        out[f'{ri}_{d + 1}'] = unit
json.dump(out, open(sys.argv[2], 'w'), indent=1); print('done', len(out))
