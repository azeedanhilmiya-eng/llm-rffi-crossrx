# local, report only: is there a WiFi signal left in the windows dominated by the narrowband emission (B210, bins 48-63)?
import sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
FAR = np.r_[0:27, 230:256]
res = {"dom": [], "clean": []}
for rx in (8, 10, 11, 12, 15):
    ri = rx_list.index(rse.RX_NAMES[rx])
    for d in (1, 2, 3, 4):
        for t in range(10):
            x = np.transpose(ds["data"][t][ri][d - 1][ei], (0, 2, 1))[:100].astype(np.float64); z = x[:, 0] + 1j * x[:, 1]
            Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1); P = np.abs(Z) ** 2
            share = P[:, 48:64].sum(1) / P.sum(1)
            up = 10 * np.log10(P[:, 129:213].mean(1) / P[:, FAR].mean(1))            # upper half of the WiFi band vs far out-of-band
            Zc = Z.copy(); Zc[:, 27:101] = 0                                           # remove the whole lower region (no signal there on a B210)
            zc = np.fft.ifft(np.fft.ifftshift(Zc, axes=1), axis=1)
            c, _ = rse.lag20_coherence(zc); s, e, ln = rse.longest_run(c > rse.THR)   # STF detector on the cleaned window
            r20 = np.abs((zc[:, 20:] * np.conj(zc[:, :-20])).sum(1)) / np.sqrt((np.abs(zc[:, 20:]) ** 2).sum(1) * (np.abs(zc[:, :-20]) ** 2).sum(1))
            for nm, m in (("dom", share >= 0.5), ("clean", share < 0.05)):
                if m.any():
                    res[nm].append(np.stack([up[m], ln[m], r20[m]], 1))
for nm in ("dom", "clean"):
    A = np.concatenate(res[nm])
    print(f"{nm:5s} windows of B210 rx 8/10/11/12/15 (n {len(A)}): upper-band power over far out-of-band, dB, percentiles 10/50/90: " + " ".join(f"{v:+.1f}" for v in np.percentile(A[:, 0], [10, 50, 90]))
          + f" | after removing the lower region: STF run >= 60 found in {100*np.mean(A[:, 1] >= 60):.1f} %, lag-20 correlation median {np.median(A[:, 2]):.2f}")
