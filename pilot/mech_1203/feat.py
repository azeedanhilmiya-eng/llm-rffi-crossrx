# mechanism analysis, step 1: per-window physical features of the ManyRx CR / CRD windows (rule registered 12-03 23:15)
import sys, pickle, zipfile, time
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
t0 = time.time()
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl"))
rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
ltf = rse.preamble_template()[240:320]; LF = np.conj(np.fft.fft(ltf, 512)); le = (np.abs(ltf) ** 2).sum()
CN = ["seen_same", "seen_d34", "CR", "CRD"]
out = {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz"); T = np.load(f"day_1203/exp50/ManyRx/probs_smallT_ManyRx_d64_saug_r{r}_s2023.npz")
    for st, days in (("CR", (1, 2)), ("CRD", (3, 4))):
        xs, ys, us = [], [], []
        for rx in rse.fold_split(r)[1]:
            ri = rx_list.index(rse.RX_NAMES[rx])
            for d in days:
                for t in range(10):
                    a = np.transpose(ds["data"][t][ri][d - 1][ei], (0, 2, 1))[:100].astype(np.float32)
                    xs.append(a); ys.append(np.full(len(a), t)); us.append(np.full(len(a), rx * 10 + d))
        x = rse.preprocessing(np.concatenate(xs, 0)); y = np.concatenate(ys); u = np.concatenate(us)
        assert np.array_equal(y, B[st + "_y"].astype(int)) and np.array_equal(u, B[st + "_unit"].astype(int)), (r, st)
        z = x[:, 0].astype(np.float64) + 1j * x[:, 1]
        P = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2
        pin = P[:, 128 - 84:128 + 85].mean(1); pout = np.concatenate([P[:, :33], P[:, 224:]], 1).mean(1)
        snrp = 10 * np.log10(np.maximum(pin - pout, 1e-12) / np.maximum(pout, 1e-12))
        c = np.fft.ifft(np.fft.fft(z, 512, axis=1) * LF[None], axis=1)[:, :177]
        E = np.concatenate([np.zeros((len(z), 1)), np.cumsum(np.abs(z) ** 2, 1)], 1); en = E[:, 80:257] - E[:, :177]
        cn = np.abs(c) / np.sqrt(en * le + 1e-300)
        q = (np.abs(z) ** 2).reshape(len(z), 4, 64).mean(2)
        m = T["cond"] == CN.index(st); assert np.array_equal(T["label"][m].astype(int), y)
        pred = T["probs"][m].astype(np.float32).argmax(1)
        cls = B[st + "_cls"].astype(int); s0 = B[st + "_snr0"].astype(np.float64); D = B[st + "_D"].astype(int)
        state = np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2))))
        for k, v in (("y", y), ("unit", u), ("fold", np.full(len(y), r)), ("snrp", snrp), ("snr0", s0), ("state", state), ("D", D), ("pred", pred),
                     ("ltf_pk", cn.max(1)), ("ltf_at", cn.argmax(1)), ("q0", q[:, 0]), ("q3", q[:, 3]), ("qmin", q.min(1)), ("qmax", q.max(1))):
            out.setdefault(f"{st}_{k}", []).append(v)
    print(f"fold {r} done, {time.time() - t0:.0f}s", flush=True)
np.savez_compressed(sys.argv[3], **{k: np.concatenate(v) for k, v in out.items()})
