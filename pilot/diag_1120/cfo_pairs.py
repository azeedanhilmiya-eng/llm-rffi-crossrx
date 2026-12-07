# Are the transmitter pairs that Qwen confuses across receivers the ones with the closest CFO?
# Local WiSig ManyRx (non-equalized, first 100 packets per (rx, day, tx)); CFO from the L-STF lag-20 autocorrelation.
# Receivers are joined BY NAME (pickle = string order, results = numeric order; see memory wisig-receiver-order).
import pickle, sys, zipfile, numpy as np
zf = zipfile.ZipFile(sys.argv[1]); ds = pickle.load(zf.open('ManyRx.pkl')); ei = list(ds['equalized_list']).index(0)
lex = [str(x) for x in ds['rx_list']]
cfo = np.full((32, 4, 10), np.nan)        # median CFO per (rx in lex order, day, tx), Hz
for ri in range(32):
    for d in range(4):
        for t in range(10):
            x = np.asarray(ds['data'][t][ri][d][ei])[:100]
            if not len(x): continue
            z = x[..., 0].astype(np.float64) + 1j * x[..., 1]
            ph = np.angle((z[:, 20:180] * np.conj(z[:, :160])).sum(1))
            cfo[ri, d, t] = np.median(ph) * 25e6 / (2 * np.pi * 20)
np.save('cfo_cells.npy', cfo)
rx_lo = np.nanmean(cfo, axis=2, keepdims=True)                 # common offset per (rx, day) = mostly the receiver LO
rel = cfo - rx_lo                                                # transmitter CFO relative to the other 9 tx at that rx/day
tx_rel = np.nanmedian(rel, axis=(0, 1))
print("tx relative CFO (kHz):", np.round(tx_rel / 1e3, 2))
print("spread of a tx's relative CFO across rx/day (SD, kHz):", np.round(np.nanstd(rel, axis=(0, 1)) / 1e3, 2))
print("receiver LO offset across receivers, days 1-2 (SD, kHz): %.2f" % (np.nanstd(np.nanmean(rx_lo[:, :2, 0], 1)) / 1e3))
pairs = sorted(((abs(tx_rel[a] - tx_rel[b]), a, b) for a in range(10) for b in range(a + 1, 10)))
rank = {(a, b): i + 1 for i, (_, a, b) in enumerate(pairs)}
for a, b in ((4, 5), (2, 3), (0, 2), (2, 6), (1, 2), (2, 9)):
    print(f"confused pair {a}-{b}: |dCFO| {abs(tx_rel[a]-tx_rel[b])/1e3:.2f} kHz, rank {rank[(a, b)]} of 45 (closest = 1)")
