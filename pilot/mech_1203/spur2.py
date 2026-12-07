# local, report only: windows dominated by the narrowband emission in bins 48-63, all 32 receivers, CR and CRD
import sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
F = np.load(sys.argv[3]); MODEL = np.array(rse.RX_MODEL)
out = {}
for st, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    sh, pkw = [], []
    for r in range(4):
        for rx in rse.fold_split(r)[1]:
            ri = rx_list.index(rse.RX_NAMES[rx])
            for d in days:
                for t in range(10):
                    x = np.transpose(ds["data"][t][ri][d - 1][ei], (0, 2, 1))[:100].astype(np.float64)
                    P = np.abs(np.fft.fftshift(np.fft.fft(x[:, 0] + 1j * x[:, 1], axis=1), axes=1)) ** 2
                    sh.append(P[:, 48:64].sum(1) / P.sum(1))
                    # generic narrowband measure: largest share of the window power in any 8 adjacent bins
                    c = np.concatenate([np.zeros((len(P), 1)), np.cumsum(P, 1)], 1); pkw.append(((c[:, 8:] - c[:, :-8]).max(1)) / P.sum(1))
    out[st] = (np.concatenate(sh), np.concatenate(pkw))
    assert len(out[st][0]) == len(F[st + "_y"])
np.savez_compressed(sys.argv[4], **{f"{st}_share7": out[st][0] for st in out}, **{f"{st}_nb8": out[st][1] for st in out})
for st in ("CR", "CRD"):
    sh, nb = out[st]; y, pred, state, rx, fo = F[st + "_y"], F[st + "_pred"], F[st + "_state"], F[st + "_unit"] // 10, F[st + "_fold"]
    ok = pred == y; dom = sh >= 0.5
    print(f"=== {st}: windows with >= 50 % of their power in bins 48-63: {int(dom.sum())} ({100*dom.mean():.2f} % of all); TA acc on them {100*ok[dom].mean():.1f}; they hold {100*(~ok[dom]).sum()/(~ok).sum():.1f} % of TA's errors")
    print("   their window state (aligned/late/trunc/weak/noSTF %): " + " ".join(f"{100*np.mean(state[dom] == s):.0f}" for s in range(5)) + f"; snr0 median {np.median(F[st + '_snr0'][dom]):.1f} dB")
    print("   by receiver model: " + "; ".join(f"{m} {int((dom & (MODEL[rx] == m)).sum())} ({100*(dom & (MODEL[rx] == m)).sum()/(MODEL[rx] == m).sum():.2f} %)" for m in ("N210", "B210", "X310")))
    print("   B210 units (rx: dominated %, TA acc dominated / other aligned): " + "; ".join(
        f"{i}: {100*dom[rx == i].mean():.1f}, {100*ok[dom & (rx == i)].mean() if (dom & (rx == i)).any() else float('nan'):.0f} / {100*ok[~dom & (rx == i) & (state == 0)].mean():.1f}" for i in np.nonzero(MODEL == "B210")[0]))
    g = (MODEL[rx] == "B210") & (fo == 1)
    print(f"   fold-1 B210 group: TA errors {int((~ok[g]).sum())}; in dominated windows {100*(~ok[g & dom]).sum()/(~ok[g]).sum():.1f} %; aligned acc without the dominated windows {100*ok[g & ~dom & (state == 0)].mean():.1f} (with: {100*ok[g & (state == 0)].mean():.1f})")
    th = nb >= 0.5
    print(f"   generic narrowband measure (>= 50 % of the power in any 8 adjacent bins = 0.78 MHz): {100*th.mean():.2f} % of windows; by model: " + "; ".join(f"{m} {100*th[MODEL[rx] == m].mean():.2f} %" for m in ("N210", "B210", "X310"))
          + f"; TA acc on them {100*ok[th].mean():.1f}; share of TA's errors {100*(~ok[th]).sum()/(~ok).sum():.1f} %; overlap with the bins 48-63 definition {100*np.mean(dom[th]):.0f} %")
    print("      their states (aligned/late/trunc/weak/noSTF %): " + " ".join(f"{100*np.mean(state[th] == s):.0f}" for s in range(5)))
