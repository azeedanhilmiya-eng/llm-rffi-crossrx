# local checks (no torch): diag55.py's intervention (verbatim, via ast) and a numpy twin of small_run6.py's band_drop, on real windows
import ast, sys, pickle, zipfile
import numpy as np
sys.path.insert(0, sys.argv[1])
import resync_eval as rse
src = open(sys.argv[1] + "/diag55.py", encoding="utf-8").read()
defs = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ("cplx", "real", "suppress")]
ns = {"np": np, "FAR": np.r_[0:27, 230:256]}
exec(compile(ast.Module(defs, []), "diag55", "exec"), ns)
ds = pickle.load(zipfile.ZipFile(sys.argv[2]).open("ManyRx.pkl")); rx_list, ei = list(ds["rx_list"]), list(ds["equalized_list"]).index(0)
def load(rx):
    ri = rx_list.index(rse.RX_NAMES[rx])
    return rse.preprocessing(np.concatenate([np.transpose(ds["data"][t][ri][0][ei], (0, 2, 1))[:100].astype(np.float32) for t in range(10)], 0))
FAR = ns["FAR"]; rs = np.random.RandomState(1)
band = lambda z: 10 * np.log10((np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)) ** 2).reshape(len(z), 16, 16).mean(2).mean(0))
for rx in (10, 5, 9):
    x = load(rx); z = ns["cplx"](x); w = rs.randn(*z.shape) + 1j * rs.randn(*z.shape)
    ident = np.abs(ns["suppress"](z, 48, 63, 0.0, np.zeros_like(z)) - z).max()
    out = {"clean": z}
    for nm, (lo, hi, att) in {"kill7": (48, 63, None), "att16": (48, 63, 16.0), "kill54": (64, 95, None), "kill754": (48, 95, None)}.items():
        out[nm] = ns["suppress"](z, lo, hi, att, w)
    P = np.abs(np.fft.fftshift(np.fft.fft(out["kill7"], axis=1), axes=1)) ** 2
    print(f"rx {rx} ({rse.RX_MODEL[rx]}), {len(z)} windows: identity {ident:.1e}; kill7 band/floor median {np.median(10*np.log10(P[:, 48:64].mean(1) / P[:, FAR].mean(1))):+.2f} dB; "
          f"power dev {np.abs((np.abs(out['kill7'])**2).mean(1) - 1).max():.1e}; float32 round trip {np.abs(ns['cplx'](ns['real'](out['kill7'])) - out['kill7']).max():.1e}")
    for nm, v in out.items():
        b = band(v); b = b - b.max()
        print(f"     {nm:8s} sub-bands -8.6 .. +0.8 MHz (dB rel. max): " + " ".join(f"{q:+6.1f}" for q in b[2:9]))
# numpy twin of band_drop with p = 1 (same distributions, numpy RNG) on N210 and B210 windows: the registered self-check statistics
def band_drop_np(x, r, nmax=3, wmin=1.0, wmax=3.5, amin=15.0, amax=30.0):
    z = x[:, 0].astype(np.float64) + 1j * x[:, 1]; B = len(z)
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1); P = np.abs(Z) ** 2
    floor = P[:, FAR].mean(1, keepdims=True); fk = (np.arange(256) - 128) * 25e6 / 256 / 1e6
    nb = r.randint(1, nmax + 1, B); gain = np.ones((B, 256)); mask = np.zeros((B, 256), bool)
    for j in range(nmax):
        c = (r.rand(B) * 2 - 1) * 8.3; w = wmin + r.rand(B) * (wmax - wmin); at = amin + r.rand(B) * (amax - amin)
        m = (nb > j)[:, None] & (np.abs(fk[None] - c[:, None]) <= w[:, None] / 2)
        gain = np.where(m, np.minimum(gain, 10 ** (-at[:, None] / 20)), gain); mask |= m
    Z2 = Z * gain + (r.randn(B, 256) + 1j * r.randn(B, 256)) * np.sqrt(floor / 2) * mask
    nm_ = np.maximum(mask.sum(1), 1)
    return 10 * np.log10(((np.abs(Z2) ** 2 * mask).sum(1) / nm_) / ((P * mask).sum(1) / nm_)), mask
for rx in (9, 10):
    d, m = band_drop_np(load(rx), np.random.RandomState(0))
    print(f"band-drop twin, rx {rx}: median drop over masked bins {np.median(d[m.any(1)]):+.1f} dB (need <= -10), 10/90 % {np.percentile(d[m.any(1)], 10):+.1f} / {np.percentile(d[m.any(1)], 90):+.1f}; "
          f"bins masked mean {m.sum(1).mean():.1f} of 256; share of in-band bins masked {m[:, 44:213].mean():.3f}")
# reliability input e_i (numpy twin of TinyBR.rel_in) for an N210 and the B210 receivers
for rx in (9, 5, 10):
    x = load(rx); z = x[:, 0].astype(np.float64) + 1j * x[:, 1]; S2 = np.abs(np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16) ** 2
    pw = np.stack([S2[:, 8 * i:8 * i + 16].mean(1) for i in range(31)], 1); e = np.clip(10 * np.log10(pw / pw.max(1, keepdims=True) + 1e-12), -40, 0)
    print(f"rel_in twin, rx {rx}: median e (dB) of tokens 3..12: " + " ".join(f"{v:+.0f}" for v in np.median(e, 0)[3:13]))
