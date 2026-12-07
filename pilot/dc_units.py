"""Per (receiver, day) unit of WiSig ManyRx, NON-equalized, the authors' protocol view (first 100 signals per tx,
per-sample power normalization): how large is the receiver's DC offset? (2026-11-10)
  dc_unit  = |mean over all samples of all packets| (complex): the part that survives averaging over packets with random
             carrier phase, i.e. a fixed receiver offset (transmitter leakage and preamble average out across packets)
  dc_pkt   = median over packets of |mean of the packet| (per-packet DC, includes transmitter leakage)
usage: python -I dc_units.py ManyRx.pkl.zip OUT.json
"""
import json, pickle, sys, zipfile
import numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl'))
rx_list, eql = list(ds['rx_list']), list(ds['equalized_list']); ei = eql.index(0)
out = {}
for ri, rx in enumerate(rx_list):
    for d in range(len(ds['capture_date_list'])):
        xs = [np.asarray(ds['data'][ti][ri][d][ei])[:100] for ti in range(len(ds['tx_list']))]
        xs = [x for x in xs if len(x)]
        x = np.concatenate(xs).astype(np.float64)              # (N, 256, 2)
        z = x[..., 0] + 1j * x[..., 1]
        z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))  # authors' per-sample power normalization
        m = z.mean(1)
        out[f'{rx}_{d+1}'] = dict(n=int(len(z)), dc_unit=float(np.abs(m.mean())), dc_unit_phase=float(np.angle(m.mean())),
                                  dc_pkt=float(np.median(np.abs(m))))
json.dump(out, open(sys.argv[2], 'w'), indent=1); print('done', len(out))
