# mechanism analysis, step 2 (signatures written 12-03 23:17): what signal is in the no-L-STF windows?
import sys, pickle, zipfile, time
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl"))
rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
F = np.load(sys.argv[3])
def slide(z, lag, L):
    """normalised sliding correlation |sum_{m=n}^{n+L-1} z[m+lag] z*[m]| / sqrt(E E'), n = 0 .. 256-lag-L"""
    N = z.shape[1]
    P = np.concatenate([np.zeros((len(z), 1), complex), np.cumsum(z[:, lag:] * np.conj(z[:, :-lag]), 1)], 1)
    E = np.concatenate([np.zeros((len(z), 1)), np.cumsum(np.abs(z) ** 2, 1)], 1)
    n = np.arange(N - lag - L + 1)
    return np.abs(P[:, n + L] - P[:, n]) / np.sqrt((E[:, n + L] - E[:, n]) * (E[:, n + L + lag] - E[:, n + lag]) + 1e-300)
out = {}
for r in range(4):
    for st, days in (("CR", (1, 2)), ("CRD", (3, 4))):
        xs = []
        for rx in rse.fold_split(r)[1]:
            ri = rx_list.index(rse.RX_NAMES[rx])
            for d in days:
                for t in range(10):
                    xs.append(np.transpose(ds["data"][t][ri][d - 1][ei], (0, 2, 1))[:100].astype(np.float32))
        x = np.concatenate(xs, 0); z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
        P = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2
        ak = np.abs(np.arange(256) - 128)
        band = lambda lo, hi: P[:, (ak >= lo) & (ak <= hi)].mean(1)
        cen, edge, gap, far = band(10, 41), band(61, 82), band(88, 95), band(102, 127)
        for k, v in (("c80", slide(z, 80, 20).max(1)), ("c25", slide(z, 25, 25).mean(1)), ("c20", slide(z, 20, 20).mean(1)),
                     ("edge_db", 10 * np.log10(edge / cen)), ("gap_db", 10 * np.log10(gap / cen)), ("far_db", 10 * np.log10(far / cen))):
            out.setdefault(f"{st}_{k}", []).append(v)
out = {k: np.concatenate(v) for k, v in out.items()}
GRP = np.array([0, 1, 1, 2, 2, 2, 2, 0, 0, 2])
for st in ("CR", "CRD"):
    g = lambda k: out[f"{st}_{k}"] if f"{st}_{k}" in out else F[f"{st}_{k}"]
    assert len(g("c80")) == len(g("y"))
    y, pred, state, rx = g("y"), g("pred"), g("state"), g("unit") // 10
    ok = pred == y; no = state == 4; al = state == 0
    pc = lambda v, m: " ".join(f"{q:+.2f}" for q in np.percentile(v[m], [10, 50, 90]))
    print(f"=== {st} (percentiles 10/50/90)")
    for nm, m in (("aligned ", al), ("no-L-STF", no)):
        print(f"   {nm}: c80 {pc(g('c80'), m)} | c25 {pc(g('c25'), m)} | c20 {pc(g('c20'), m)} | edge/centre dB {pc(g('edge_db'), m)} | gap/centre dB {pc(g('gap_db'), m)} | far/centre dB {pc(g('far_db'), m)}")
    ofdm = no & (g("c80") >= 0.8) & (g("edge_db") >= -3); dsss = no & (g("c25") >= 0.45) & (g("edge_db") <= -3); unk = no & ~ofdm & ~dsss
    for nm, m in (("OFDM-like", ofdm), ("DSSS-like", dsss), ("unknown", unk)):
        if m.any():
            print(f"   no-L-STF {nm:9s}: n {int(m.sum()):5d} ({100*m.sum()/no.sum():4.1f} %), TA acc {100*ok[m].mean():5.1f}, share of TA's no-L-STF errors {100*(~ok[m]).sum()/(~ok[no]).sum():4.1f} %, "
                  f"medians c80 {np.median(g('c80')[m]):.2f} c25 {np.median(g('c25')[m]):.2f} edge {np.median(g('edge_db')[m]):+.1f} gap {np.median(g('gap_db')[m]):+.1f}")
    cnt = np.bincount(y[no], minlength=10); acc = [100 * ok[no & (y == t)].mean() if cnt[t] else float("nan") for t in range(10)]
    print("   no-L-STF windows per transmitter (n, TA acc, most frequent wrong prediction): " + "; ".join(
        f"tx{t}: {cnt[t]}, {acc[t]:.0f}, ->tx{np.bincount(pred[no & (y == t) & ~ok], minlength=10).argmax()}" for t in range(10)))
    print("   TA's predictions on no-L-STF windows (share per predicted transmitter %): " + " ".join(f"{100*v/no.sum():.0f}" for v in np.bincount(pred[no], minlength=10)))
np.savez_compressed(sys.argv[4], **out)
