"""Local check before the receiver-swap augmentation idea (2026-11-23; user: "我希望你改完后的方法不要降低我Manyrx的准确率").
Question 1: do WiSig receivers have a stable, receiver-specific average spectral shape (between-receiver differences
  larger than the day-to-day differences of one receiver)?
Question 2: is a test receiver whose shape is far from every training receiver of its fold read worse by B?
Data: non-equalized, authors' protocol (first 100 packets per tx, per-packet power normalisation), days 1-2 for the
shapes. Shape of a unit = mean over its packets of |FFT_256|^2 in dB, minus its mean over bins. Receivers are joined
by NAME (authors' order = diag_fan_errors.RX_NAMES / rx_indexes_of_manysig), never by pickle position.
B's per-receiver accuracy: plain B (no frame-structure reading), CR set: ManyRx from fsrB/fresh_B_r<r>.npz, ManySig
from the v10 json unit tables. usage: python3 rx_spectra.py OUT.json
"""
import glob
import importlib.util
import json
import os
import pickle
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "4090")
DATA = "/Volumes/Untitled/科研/rffi_data/wisig"
spec = importlib.util.spec_from_file_location("dfe", os.path.join(HERE, "diag_fan_errors.py"))
dfe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dfe)
SIG_NAMES = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']   # authors' order
MODEL_OF = dict(zip(dfe.RX_NAMES, dfe.RX_MODEL))


def prep(a):   # authors' preprocessing: per-packet unit power; a (N, 2, L)
    p = (a[:, 0] ** 2 + a[:, 1] ** 2).sum(1) / a.shape[2]
    return a / np.sqrt(p)[:, None, None]


def shape_db(z):   # z (N, L) complex
    s = 10 * np.log10(np.mean(np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2, 0) + 1e-12)
    return s - s.mean()


def manyrx_units():
    ds = pickle.load(zipfile.ZipFile(os.path.join(DATA, "ManyRx.pkl.zip")).open("ManyRx.pkl"))
    rx_list, ei = [str(r) for r in ds["rx_list"]], list(ds["equalized_list"]).index(0)
    U = {}
    for name in dfe.RX_NAMES:
        ri = rx_list.index(name)
        for d in range(4):
            a = np.concatenate([np.transpose(ds["data"][t][ri][d][ei], (0, 2, 1))[:100] for t in range(len(ds["tx_list"]))])
            a = prep(a.astype(np.float64))
            U[(name, d + 1)] = a[:, 0] + 1j * a[:, 1]
    return U


def manysig_units():
    U = {}
    for name in SIG_NAMES:
        for d in range(1, 5):
            f = os.path.join(DATA, "lab_ManySig", "ManySig", "non_equalized", f"date{d}", f"rx_{name}_data.pkl")
            data = pickle.load(open(f, "rb"))
            a = np.concatenate([np.transpose(data["data"][t], (0, 2, 1))[:100] for t in range(6)])
            a = prep(a.astype(np.float64))
            U[(name, d)] = a[:, 0] + 1j * a[:, 1]
    return U


def rms(a, b, band):
    return float(np.sqrt(np.mean((a[band] - b[band]) ** 2)))


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def acc_manyrx():
    A = {}
    for r in range(4):
        z = np.load(os.path.join(RES, "fsrB", f"fresh_B_r{r}.npz"))
        y, u, p = z["CR_y"].astype(int), z["CR_unit"].astype(int), z["CR_probs"]
        ok = p.argmax(1) == y
        for q in np.unique(u // 10):
            A[dfe.RX_NAMES[q]] = float(100 * ok[u // 10 == q].mean())
    return A


def acc_manysig():
    A = {}
    for f in sorted(glob.glob(os.path.join(RES, "night_1121", "qwen_lm_v10_manysig", "lm_freq_sft_selacc_r?_s2023.json"))):
        d = json.load(open(f))
        units = d["res"][list(d["res"])[0]]["cond"]["CR"]["units"]
        per = {}
        for k, v in units.items():
            per.setdefault(int(k) // 10, []).append((v["n"], v["acc"] * v["n"] / 100))
        for q, l in per.items():
            A[SIG_NAMES[q]] = float(100 * sum(c for _, c in l) / sum(n for n, _ in l))
    return A


def analyse(name, U, names, per_fold, acc):
    S = {k: shape_db(v) for k, v in U.items()}
    L = len(next(iter(S.values())))
    f = np.arange(L) - L // 2
    bands = {"all": np.ones(L, bool), "in-band (|f| <= 0.39 fs)": np.abs(f) <= 0.39 * L, "edges (|f| > 0.39 fs)": np.abs(f) > 0.39 * L}
    R = {"dataset": name, "bands": {}}
    for bn, band in bands.items():
        within = [rms(S[(n, 1)], S[(n, 2)], band) for n in names]
        sh = {n: (S[(n, 1)] + S[(n, 2)]) / 2 for n in names}
        between = [rms(sh[a], sh[b], band) for i, a in enumerate(names) for b in names[i + 1:]]
        dist, accs, models = [], [], []
        for rd in range(4):
            test = names[per_fold * rd: per_fold * (rd + 1)]
            train = [n for n in names if n not in test]
            for t in test:
                dist.append(min(rms(sh[t], sh[q], band) for q in train))
                accs.append(acc[t])
                models.append(MODEL_OF.get(t, "?"))
        R["bands"][bn] = dict(within_day1_vs_day2_median_db=float(np.median(within)),
                              between_receivers_median_db=float(np.median(between)),
                              spearman_dist_vs_acc=spearman(np.array(dist), np.array(accs)), n_rx=len(dist),
                              per_rx=[dict(rx=t, model=m, dist=d, acc=a) for t, m, d, a in
                                      zip([n for rd in range(4) for n in names[per_fold * rd: per_fold * (rd + 1)]], models, dist, accs)])
        b = R["bands"][bn]
        print(f"{name:7s} {bn:26s} within-rx (day1 vs 2) {b['within_day1_vs_day2_median_db']:.2f} dB | between rx "
              f"{b['between_receivers_median_db']:.2f} dB | Spearman(dist to nearest training rx, B acc) "
              f"{b['spearman_dist_vs_acc']:+.2f} over {b['n_rx']} test rx")
    pr = sorted(R["bands"]["all"]["per_rx"], key=lambda e: -e["dist"])
    print("   farthest test receivers (all bins): " + "  ".join(f"{e['rx']}({e['model']}) d {e['dist']:.2f} acc {e['acc']:.1f}" for e in pr[:6]))
    print("   nearest:                            " + "  ".join(f"{e['rx']}({e['model']}) d {e['dist']:.2f} acc {e['acc']:.1f}" for e in pr[-4:]))
    return R


if __name__ == "__main__":
    out = {}
    out["ManySig"] = analyse("ManySig", manysig_units(), SIG_NAMES, 3, acc_manysig())
    out["ManyRx"] = analyse("ManyRx", manyrx_units(), list(dfe.RX_NAMES), 8, acc_manyrx())
    json.dump(out, open(sys.argv[1], "w"), indent=1)
