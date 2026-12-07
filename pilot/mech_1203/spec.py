# report only: mean power spectrum of aligned windows (days 1-2) per receiver, in 16 sub-bands of 1.56 MHz (TA's token width)
import sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
F = np.load(sys.argv[2]); MODEL = np.array(rse.RX_MODEL)
ds = pickle.load(zipfile.ZipFile(sys.argv[3]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
st_cr = F["CR_state"]; pos = 0; S = np.zeros((32, 256)); N = np.zeros(32)
for r in range(4):
    for rx in rse.fold_split(r)[1]:
        ri = rx_list.index(rse.RX_NAMES[rx])
        for d in (1, 2):
            for t in range(10):
                x = np.transpose(ds["data"][t][ri][d - 1][ei], (0, 2, 1))[:100].astype(np.float64); n = len(x)
                al = st_cr[pos:pos + n] == 0; pos += n
                if al.any():
                    z = x[al, 0] + 1j * x[al, 1]; z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
                    S[rx] += (np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2).sum(0); N[rx] += al.sum()
S = S / N[:, None] / 256
band = 10 * np.log10(S.reshape(32, 16, 16).mean(2)); band = band - band.max(1, keepdims=True)
print("sub-band centre (MHz):      " + " ".join(f"{(i - 7.5) * 1.5625:+5.1f}" for i in range(16)))
for mm in ("N210", "X310", "B210"):
    print(f"{mm} mean (dB rel. to max):  " + " ".join(f"{v:+5.1f}" for v in band[MODEL == mm].mean(0)))
ok = F["CR_pred"] == F["CR_y"]; rxa = F["CR_unit"] // 10; al = F["CR_state"] == 0
for i in np.nonzero(MODEL == "B210")[0]:
    print(f"B210 rx {i:2d} (aligned acc {100*ok[(rxa == i) & al].mean():5.1f}): " + " ".join(f"{v:+5.1f}" for v in band[i]))
for i in (9, 13, 23, 28):
    print(f"{MODEL[i]} rx {i:2d} (aligned acc {100*ok[(rxa == i) & al].mean():5.1f}): " + " ".join(f"{v:+5.1f}" for v in band[i]))
