# mechanism analysis, step 4 (rule written 12-03 23:20): does a receiver hardware model that is rare in training lose accuracy?
import sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
F = np.load(sys.argv[2]); MODEL = np.array(rse.RX_MODEL)
ask = {st: np.concatenate([(lambda Z: Z[st + "_probs"].argmax(1) == Z[st + "_y"])(np.load(f"night_1124/manyrx_s2023/asknet_s2023_r{r}.npz")) for r in range(4)]) for st in ("CR", "CRD")}
GROUPS = [("N210 (>= 11 in training)", lambda rx, fo: MODEL[rx] == "N210"),
          ("B210 rx 5 (6 B210 in training)", lambda rx, fo: rx == 5),
          ("B210 fold 1 (1 B210 in training)", lambda rx, fo: (MODEL[rx] == "B210") & (fo == 1)),
          ("X310 rx 23 (8 X310 in training)", lambda rx, fo: rx == 23),
          ("X310 fold 3 (1 X310 in training)", lambda rx, fo: (MODEL[rx] == "X310") & (fo == 3))]
ver = {}
for st in ("CR", "CRD"):
    y, pred, state, rx, fo = F[st + "_y"], F[st + "_pred"], F[st + "_state"], F[st + "_unit"] // 10, F[st + "_fold"]
    ok = pred == y; al = state == 0; a = {}
    print(f"=== {st}: accuracy all windows / aligned windows (TA | ASKNet own method), receivers, share of TA's errors")
    for nm, fn in GROUPS:
        m = fn(rx, fo); a[nm] = 100 * ok[m & al].mean()
        print(f"   {nm:34s} TA {100*ok[m].mean():5.1f} / {a[nm]:5.1f} | ASKNet {100*ask[st][m].mean():5.1f} / {100*ask[st][m & al].mean():5.1f} | "
              f"{len(np.unique(rx[m])):2d} rx, {100*m.mean():4.1f} % of windows, {100*(~ok[m]).sum()/(~ok).sum():4.1f} % of TA's errors; no-L-STF share {100*(state[m] == 4).mean():4.1f} %")
    k = list(a)
    ver[st] = (a[k[1]] - a[k[2]] >= 3) and (a[k[3]] - a[k[4]] >= 3)
    print(f"   T1 parts (aligned): B210 well - rare = {a[k[1]] - a[k[2]]:+.1f}; X310 well - rare = {a[k[3]] - a[k[4]]:+.1f}")
    per = {i: 100 * ok[(rx == i) & al].mean() for i in range(32)}
    print("   per receiver, aligned windows (model: rx acc): " + "; ".join(f"{mm}: " + " ".join(f"{i}:{per[i]:.0f}" for i in range(32) if MODEL[i] == mm) for mm in ("N210", "B210", "X310")))
print("=== reading (registered): T1", all(ver.values()), ver)
# report only: mean STF tone profile per receiver (aligned windows, days 1-2), by hardware model
ds = pickle.load(zipfile.ZipFile(sys.argv[3]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
tones = np.array([10 * m_ for m_ in range(-6, 7) if m_ != 0]) % 200
prof = np.full((32, 10, 12), np.nan)
st_cr, y_cr, rx_cr = F["CR_state"], F["CR_y"], F["CR_unit"] // 10
pos = 0
for r in range(4):
    for rx in rse.fold_split(r)[1]:
        ri = rx_list.index(rse.RX_NAMES[rx])
        for d in (1, 2):
            for t in range(10):
                x = np.transpose(ds["data"][t][ri][d - 1][ei], (0, 2, 1))[:100].astype(np.float64); n = len(x)
                al = st_cr[pos:pos + n] == 0; assert np.all(y_cr[pos:pos + n] == t) and np.all(rx_cr[pos:pos + n] == rx); pos += n
                if al.sum() >= 20:
                    z = x[al, 0, :200] + 1j * x[al, 1, :200]
                    L = 20 * np.log10(np.abs(np.fft.fft(z, axis=1)[:, tones]) + 1e-12)
                    p_ = (L - L.mean(1, keepdims=True)).mean(0)
                    prof[rx, t] = p_ if np.isnan(prof[rx, t, 0]) else 0.5 * (prof[rx, t] + p_)
assert pos == len(y_cr)
txmean = np.nanmean(prof, 0, keepdims=True)                 # transmitter's own profile (mean over receivers)
R = np.nanmean(prof - txmean, 1)                            # receiver profile after removing the transmitter part, (32, 12)
dist = np.sqrt(((R[:, None] - R[None]) ** 2).mean(2)); iu = np.triu_indices(32, 1); same = MODEL[iu[0]] == MODEL[iu[1]]
print(f"=== STF tone profile per receiver (dB, 12 tones, transmitter part removed): RMS distance within model {dist[iu][same].mean():.2f} dB, between models {dist[iu][~same].mean():.2f} dB")
for mm in ("N210", "B210", "X310"):
    print(f"   {mm} mean profile (tones -7.5 .. +7.5 MHz): " + " ".join(f"{v:+.1f}" for v in R[MODEL == mm].mean(0)) + f" | spread within model (RMS) {np.sqrt(((R[MODEL == mm] - R[MODEL == mm].mean(0)) ** 2).mean()):.2f} dB")
