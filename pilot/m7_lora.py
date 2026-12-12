"""m7_lora.py (2026-12-10, experiment 113; registered in 千问实验记录.md before any code): M7 on Shen's LoRa packets.
Rule: the same module (m7_inv.py, frozen), only the 256 frequency samples it reads change.
  input       the packet as the network sees it: rebuilt from the stored spectra (lora_spec + lora_ring, signed bins
              -2048..2047 of the 8192-point FFT, +-250 kHz, zeros elsewhere), unit power;
  front end   remove the residual CFO estimated from the packet's own periodicity (the preamble = 8 identical up-chirps,
              period 1024 samples at 1 MHz): df = angle(sum z[n + 1024] conj(z[n])) * 1e6 / (2 pi 1024), unambiguous
              within +-488 Hz (the data provider already compensated the CFO, so no coarse stage);
  samples     the 8192-point FFT (fftshift) of the derotated packet at the comb lines k = 8 m, m = -128..127 (+-125 kHz;
              = the central 256 bins of the 1024-point DFT of one chirp period), / 512 (mean |Z|^2 = 1 for a unit-power
              periodic packet, the convention of WiFi's / 16);
  the rest    exactly m7_inv.py: 31 bands of 16 samples, stride 8; 16 log-magnitudes minus their mean, the band mean minus
              the in-band mean, cos and sin of the phase second differences (14 each); one LDA per band; in-band = the
              nominal bandwidth |m| <= 64 (+-62.5 kHz; WiFi |k| <= 83); fit / evidence / fuse of m7_inv.py.
selftest (no labels, no accuracies): python3 -E m7_lora.py selftest <lora_spec dir> <lora_ring dir> <wifi npz>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402

N, L, FS = 8192, 1024, 1e6
M = np.arange(-128, 128)
COLS = N // 2 + 8 * M                            # fftshift index of the comb lines
INBAND_LORA = np.abs(M) <= 64
TRAIN = ["rtl_1", "pluto_1", "b200_1", "b200_mini_1", "b210_1"]
TEST = [f"rtl_{i}" for i in range(1, 10)] + ["pluto_1", "pluto_2", "b200_1", "b200_2", "b200_mini_1", "b200_mini_2",
                                             "b210_1", "b210_2", "n210_1", "n210_2", "n210_3"]


def load_spec(spec_dir, ring_dir, stem):
    """-> (n, 4096) complex128 spectrum at signed bins -2048..2047, labels (as shen_lora2.load_spec)"""
    c = np.load(os.path.join(spec_dir, stem + ".npy"))
    r = np.load(os.path.join(ring_dir, stem + "_ring.npy"))
    z = np.concatenate([r[:, :, :1024], c, r[:, :, 1024:]], 2).astype(np.float64)
    return z[:, 0] + 1j * z[:, 1], np.load(os.path.join(spec_dir, stem + "_y.npy")).astype(np.int64)


def rebuild(Z):
    full = np.zeros(Z.shape[:-1] + (N,), np.complex128)
    full[..., 2048:6144] = Z
    return np.fft.ifft(np.fft.ifftshift(full, axes=-1), axis=-1) * np.sqrt(N)


def cfo_hz(z):
    c = (z[:, L:] * np.conj(z[:, :-L])).sum(1)
    return np.angle(c) * FS / (2 * np.pi * L)


def samples(Zspec, derot=True, return_extra=False):
    """stored spectra (n, 4096) -> the 256 comb-line samples (n, 256) [, (cfo Hz, share of the +-125 kHz power on the lines)]"""
    z = rebuild(np.asarray(Zspec, np.complex128))
    z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
    df = cfo_hz(z)
    if derot:
        z = z * np.exp(-2j * np.pi * df[:, None] * np.arange(N)[None] / FS)
    Fz = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1)
    S = Fz[:, COLS] / 512.0
    if not return_extra:
        return S
    band = (np.abs(Fz[:, 3072:5120]) ** 2).sum(1)
    share = (np.abs(Fz[:, COLS]) ** 2).sum(1) / band
    return S, df, share


def spectrum_features(Z, inband):
    """(n, 256) frequency samples -> (n, 31, 45) float32: m7_inv.band_features after its FFT, line by line"""
    Z = np.asarray(Z, np.complex128)
    mag = np.log(np.abs(Z) + 1e-3)
    ref = mag[:, inband].mean(1, keepdims=True)
    d = Z[:, :-1] * np.conj(Z[:, 1:])
    e = d[:, :-1] * np.conj(d[:, 1:])
    e = e / (np.abs(e) + 1e-9)
    F = np.empty((len(Z), M7.NT, 45), np.float32)
    for j in range(M7.NT):
        a = mag[:, 8 * j:8 * j + 16]
        F[:, j, :16] = a - a.mean(1, keepdims=True)
        F[:, j, 16] = a.mean(1) - ref[:, 0]
        F[:, j, 17:31] = e[:, 8 * j:8 * j + 14].real
        F[:, j, 31:45] = e[:, 8 * j:8 * j + 14].imag
    return F


def band_features(Zspec, derot=True):
    return spectrum_features(samples(Zspec, derot), INBAND_LORA)


def features_in_chunks(Zspec, chunk=2000):
    return np.concatenate([band_features(Zspec[i:i + chunk]) for i in range(0, len(Zspec), chunk)])


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "selftest":
    spec_dir, ring_dir, wifi_npz = sys.argv[2:5]
    rng = np.random.RandomState(0)
    # (a) the feature code is m7_inv's
    W = np.load(wifi_npz)["x"][:500].astype(np.float64)
    zw = W[:, :, 0] + 1j * W[:, :, 1]
    a_ref = M7.band_features(zw, derot=False)[:, :, :45]
    zn = zw / np.sqrt((np.abs(zw) ** 2).mean(1, keepdims=True))
    a_new = spectrum_features(np.fft.fftshift(np.fft.fft(zn, axis=1), axes=1) / 16.0, M7.INBAND)
    ea = float(np.abs(a_ref - a_new).max())
    print(f"(a) feature code vs m7_inv.band_features: max diff {ea:.2e}")
    assert ea <= 1e-5, "(a) failed: stop"
    # (b), (c) on all training packets of the five training receivers (no labels used)
    dfs, shares = [], []
    for rx in TRAIN:
        Z, _ = load_spec(spec_dir, ring_dir, f"{rx}_train")
        for i in range(0, len(Z), 2000):
            _, df, sh = samples(Z[i:i + 2000], return_extra=True)
            dfs.append(df), shares.append(sh)
        print(f"   {rx}: {len(Z)} packets", flush=True)
    dfs, shares = np.concatenate(dfs), np.concatenate(shares)
    q = np.percentile(dfs, [0.5, 5, 25, 50, 75, 95, 99.5])
    print(f"(b) share of the +-125 kHz power on the comb lines: median {np.median(shares):.4f}, 5 % {np.percentile(shares, 5):.4f}, min {shares.min():.4f}")
    print(f"(c) residual CFO (Hz) quantiles 0.5/5/25/50/75/95/99.5 %: {np.round(q, 1).tolist()}; |df| > 400 Hz: {100 * np.mean(np.abs(dfs) > 400):.3f} %")
    assert np.median(shares) >= 0.9, "(b) failed: stop"
    assert np.mean(np.abs(dfs) > 400) <= 0.01, "(c) failed: stop"
    # (d) invariance to a carrier phase and an integer cyclic shift (exact effect on the comb lines: e^{j theta} e^{-j 2 pi m tau / 1024})
    Z, _ = load_spec(spec_dir, ring_dir, "rtl_1_train")
    S = samples(Z[:300])
    th, tau = rng.uniform(0, 2 * np.pi, 300), rng.randint(-512, 512, 300)
    S2 = S * np.exp(1j * th[:, None]) * np.exp(-2j * np.pi * M[None] * tau[:, None] / L)
    ed = float(np.abs(spectrum_features(S, INBAND_LORA) - spectrum_features(S2, INBAND_LORA)).max())
    zt = rebuild(Z[:300]) * np.exp(1j * th[:, None])
    zt = np.stack([np.roll(zt[i], tau[i]) for i in range(300)])
    Zt = np.fft.fftshift(np.fft.fft(zt, axis=1), axes=1)[:, 2048:6144] / np.sqrt(N)
    ep = float(np.abs(band_features(Z[:300]) - band_features(Zt)).max())
    print(f"(d) invariance on the samples: max diff {ed:.2e}; whole pipeline (time-domain phase + cyclic shift, CFO re-estimated): max diff {ep:.2e} (reported only)")
    assert ed <= 1e-4, "(d) failed: stop"
    print("M7 LORA SELFTEST PASSED")
