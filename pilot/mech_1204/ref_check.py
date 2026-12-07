# local look before experiment 60 runs (no labels used): how much does each front end change under shifts, on real windows?
import sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
def load(rx, day):
    ri = rx_list.index(rse.RX_NAMES[rx]); xs = []
    for t in range(10):
        xs.append(np.transpose(ds["data"][t][ri][day - 1][ei], (0, 2, 1))[:100].astype(np.float32))
    return rse.preprocessing(np.concatenate(xs, 0)).astype(np.float64)
N, K = 256, 5
def spec(x):
    return np.fft.fftshift(np.fft.fft(x[:, 0] + 1j * x[:, 1], axis=1), axes=1) / 16
def ref_lin(Z, v=np.array([1, 1, 0, 1, 1]) / 4.0):
    p = K // 2; Zp = np.pad(Z, ((0, 0), (p, p))); R = sum(v[m] * Zp[:, m:m + N] for m in range(K))
    return Z * np.conj(R) / np.sqrt(np.abs(R) ** 2 + 1e-8)
def ref_sym(Z, w=np.array([0.5, 0.5])):
    Q = sum(w[m - 1] * np.roll(Z, -m, -1) * np.roll(Z, m, -1) for m in range(1, K // 2 + 1))
    return Z ** 2 * np.conj(Q) / np.sqrt(np.abs(Z) ** 2 * np.abs(Q) ** 2 + 1e-10)
def zshift(x, s):
    y = np.zeros_like(x)
    if s > 0: y[:, :, s:] = x[:, :, :-s]
    else: y[:, :, :s] = x[:, :, -s:]
    return y / np.sqrt((y ** 2).sum((1, 2), keepdims=True) / N)
X = np.concatenate([load(rx, 1) for rx in (0, 9, 20)])
info = rse.estimate(rse.to_complex(X.astype(np.float32)).astype(np.complex128), rse.T_REF)
X = X[(info["cls"] == 0)][:1500]
print("aligned windows:", len(X))
F = {"raw": lambda Z: Z, "lin": ref_lin, "sym": ref_sym, "mag": np.abs}
def rel(a, b):   # energy-weighted relative change, median over windows
    return float(np.median((np.abs(a - b) ** 2).sum(1) / (np.abs(b) ** 2).sum(1)))
print("median over windows of |Y(shifted) - Y|^2 / |Y|^2")
for name, f in F.items():
    Y = f(spec(X))
    print(f"  {name:4s} circular " + " ".join(f"{s}:{rel(f(spec(np.roll(X, s, -1))), Y):.3f}" for s in (1, 2, 4, 8, 16))
          + "   zero-padded " + " ".join(f"{s}:{rel(f(spec(zshift(X, s))), Y):.3f}" for s in (1, 2, 4, 8, 16, -8, -16)))
# how often is the linear reference weak?  |R| relative to the local rms of Z
Z = spec(X); p = K // 2; Zp = np.pad(Z, ((0, 0), (p, p))); v = np.array([1, 1, 0, 1, 1]) / 4.0
R = sum(v[m] * Zp[:, m:m + N] for m in range(K)); loc = np.sqrt(sum(np.abs(Zp[:, m:m + N]) ** 2 for m in (0, 1, 3, 4)) / 4)
w = np.abs(Z) ** 2
print("share of spectral energy at bins where |R| < 0.2 x local rms:", round(float((w * (np.abs(R) < 0.2 * loc)).sum() / w.sum()), 3))
Q = sum(0.5 * np.roll(Z, -m, -1) * np.roll(Z, m, -1) for m in (1, 2)); locq = sum(0.5 * np.abs(np.roll(Z, -m, -1) * np.roll(Z, m, -1)) for m in (1, 2))
print("share of spectral energy at bins where |Q| < 0.2 x mean |pair product|:", round(float((w * (np.abs(Q) < 0.2 * locq)).sum() / w.sum()), 3))
