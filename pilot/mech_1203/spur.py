# local look (report only): what is in the -7 MHz sub-band (bins 48-63) of the B210 windows?
import sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
F = np.load(sys.argv[3])
def load(rx, day):
    ri = rx_list.index(rse.RX_NAMES[rx]); xs, ys = [], []
    for t in range(10):
        a = np.transpose(ds["data"][t][ri][day - 1][ei], (0, 2, 1))[:100].astype(np.float32); xs.append(a); ys.append(np.full(len(a), t))
    x = rse.preprocessing(np.concatenate(xs, 0)); return x[:, 0].astype(np.float64) + 1j * x[:, 1], np.concatenate(ys)
for rx in (10, 11, 8, 15, 12, 14, 5, 9):
    z, y = load(rx, 1)
    P = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2 / 256 ** 2      # sums to mean power 1 per window / 256
    frac = P[:, 48:64].sum(1) / P.sum(1)
    pk = P[:, 40:72].mean(0); top = 40 + np.argsort(pk)[::-1][:4]
    line = P[:, 48:64].max(1) / P[:, 48:64].sum(1)          # share of the band's power in its strongest bin (1 = a single line)
    arg = 48 + P[:, 48:64].argmax(1)
    print(f"rx {rx:2d} ({rse.RX_MODEL[rx]}): share of window power in bins 48-63, percentiles 10/50/90: " + " ".join(f"{100*v:5.1f}" for v in np.percentile(frac, [10, 50, 90]))
          + f" % | strongest bins of the mean spectrum in 40-71: {top.tolist()} | strongest bin holds {100*np.median(line):.0f} % of the band (median); its position 10/50/90 %: " + " ".join(str(int(v)) for v in np.percentile(arg, [10, 50, 90])))
    if rx in (10, 5, 9):
        print("      per transmitter, median share of window power in bins 48-63 (%): " + " ".join(f"tx{t}:{100*np.median(frac[y == t]):.0f}" for t in range(10)))
        print("      mean spectrum, bins 44-66 (dB rel. to the in-band mean): " + " ".join(f"{v:+.0f}" for v in 10 * np.log10(P[:, 44:67].mean(0) / P[:, 44:213].mean())))
# does the share relate to TA's errors on rx 10 (CR, day 1-2)?
rxa = F["CR_unit"] // 10; day = F["CR_unit"] % 10; ok = F["CR_pred"] == F["CR_y"]
for rx in (10, 11, 8):
    fr = []
    for d in (1, 2):
        z, y = load(rx, d); P = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2; fr.append(P[:, 48:64].sum(1) / P.sum(1))
    fr = np.concatenate(fr); m = rxa == rx; assert m.sum() == len(fr) and np.array_equal(F["CR_y"][m], np.concatenate([load(rx, d)[1] for d in (1, 2)]))
    o = ok[m]; q = np.percentile(fr, [33, 67])
    print(f"rx {rx}: TA accuracy by share of power in bins 48-63: low third {100*o[fr <= q[0]].mean():.1f}, middle {100*o[(fr > q[0]) & (fr <= q[1])].mean():.1f}, high third {100*o[fr > q[1]].mean():.1f} (thresholds {100*q[0]:.0f} % / {100*q[1]:.0f} %)")
