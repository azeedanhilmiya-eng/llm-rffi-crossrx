"""diag104_hw.py (2026-12-08, diagnostic 104, written down in 千问实验记录.md before computing; user "先查硬件畸变"). numpy only.
Which hardware distortion separates Rx1 (USRP N210) from Rx2-Rx5 (B2xx family) on WiFi_RFFI 20240517 (first500)?
Per window: derotate by its own v2 CFO (cfo_shrink.feats; origin at sample 0), 200-point FFT of samples 0..199 (the L-STF,
10 periods of 20 at 25 Msps): 125 kHz bins, the 12 L-STF tones on bins +-10, +-20, ..., +-60.
Checks: L-STF periodicity of samples 0..199 (lag-20 coherence) and per-(device, receiver) phase concentration of the tones.
Tone vector T(d, r) = complex mean over packets of the 12 tones (unit-power windows).
Fits across ALL 14 devices for a receiver pair (target t, reference q), per tone m, with a per-device unit phase u_d:
  L  (H1): T_t(d, m) = a_m u_d T_q(d, m)
  WL (H2): T_t(d, m) = a_m u_d T_q(d, m) + b_m conj(u_d) conj(T_q(d, -m))      (receiver IQ imbalance: image of tone -m)
  alternating least squares (u_d by a 720-point phase grid). Relative residual = sum |T_t - fit|^2 / sum |T_t|^2.
Power spectra (mean |FFT|^2 over packets, relative to the mean tone power): out-of-band grid bins +-70, +-80, +-90 (H3),
near-tone bins (tone +-1..3) and mid bins (tone +-5) (H4), DC bin 0.
usage: python3 -E diag104_hw.py <first500 npz> <out md>
"""
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import cfo_shrink as CS  # noqa: E402

npz, out = sys.argv[1:3]
Z = np.load(npz)
X, RXa, DEVa, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int)
RXS, ALLD = [1, 2, 3, 4, 5], sorted(np.unique(DEVa).tolist())
CLS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
N = 200
TONES = np.array([b for b in range(-60, 61, 10) if b != 0])
TI = TONES % N
PAIR = {m: int(np.nonzero(TONES == -TONES[i])[0][0]) for i, m in enumerate(range(len(TONES)))}
T, P, COH, CONC = {}, {}, {}, {}
for r in RXS:
    for d in ALLD:
        sel = np.nonzero((RXa == r) & (DEVa == d))[0]
        sel = sel[np.argsort(IDX[sel], kind="stable")]
        x = X[sel].astype(np.float64)
        z = x[..., 0] + 1j * x[..., 1]
        w, _ = CS.feats(z)
        zd = z * np.exp(-2j * np.pi * (w * 1e3 / 25e6)[:, None] * np.arange(z.shape[1])[None])
        s = zd[:, :N]
        c = (s[:, 20:] * np.conj(s[:, :-20])).sum(1)
        COH[r, d] = np.median(np.abs(c) / np.sqrt((np.abs(s[:, 20:]) ** 2).sum(1) * (np.abs(s[:, :-20]) ** 2).sum(1)))
        F = np.fft.fft(s, axis=1) / N
        tn = F[:, TI]
        CONC[r, d] = np.abs(np.mean(tn / np.abs(tn), 0)).mean()
        T[r, d] = tn.mean(0)
        P[r, d] = (np.abs(F) ** 2).mean(0)
L = ["# 诊断 104：Rx1（N210）与 B2xx 之间的硬件畸变（WiFi_RFFI 20240517 first500，14 台设备）", ""]
L += [f"- L-STF 周期性（前 200 采样 lag-20 相干度，各格中位数）：最小 {min(COH.values()):.4f}，中位 {np.median(list(COH.values())):.4f}",
      f"- 音的相位集中度（各格对 12 个音的平均）：最小 {min(CONC.values()):.4f}，中位 {np.median(list(CONC.values())):.4f}"
      + "（接近 1 才能对包做复数平均）", ""]
GRID = np.exp(2j * np.pi * np.arange(720) / 720)


def fit(tt, tq, wl, iters=30):
    """tt, tq (D, 12) -> relative residual, a (12,), b (12,), u (D,)"""
    D = len(tt)
    u = np.ones(D, complex)
    a, b = np.ones(12, complex), np.zeros(12, complex)
    img = np.conj(tq[:, [PAIR[m] for m in range(12)]])
    for _ in range(iters):
        for m in range(12):
            A = np.stack([u * tq[:, m]] + ([np.conj(u) * img[:, m]] if wl else []), 1)
            sol = np.linalg.lstsq(A, tt[:, m], rcond=None)[0]
            a[m] = sol[0]
            b[m] = sol[1] if wl else 0
        for k in range(D):
            pred = GRID[:, None] * (a * tq[k])[None] + np.conj(GRID)[:, None] * (b * img[k])[None]
            u[k] = GRID[np.argmin((np.abs(pred - tt[k][None]) ** 2).sum(1))]
    res = tt - (u[:, None] * a[None] * tq + np.conj(u)[:, None] * b[None] * img)
    return float((np.abs(res) ** 2).sum() / (np.abs(tt) ** 2).sum()), a, b, u, (np.abs(res) ** 2).sum(1) / (np.abs(tt) ** 2).sum(1)


rows, per_dev = [], {}
for t in RXS:
    for q in RXS:
        if t == q:
            continue
        tt = np.stack([T[t, d] for d in ALLD])
        tq = np.stack([T[q, d] for d in ALLD])
        rl, al, _, _, _ = fit(tt, tq, False)
        rw, aw, bw, uw, pdv = fit(tt, tq, True)
        irr = 20 * np.log10(np.median(np.abs(bw) / np.abs(aw)))
        rows.append((t, q, rl, rw, rw / rl, irr))
        per_dev[t, q] = (pdv, fit(tt, tq, False)[4])
L += ["## 音向量的跨接收机拟合（目标 ← 参照；全部 14 台设备）", "",
      "| 目标 | 参照 | 线性模型剩余 | 加镜像项后剩余 | 剩余比 | 拟合的 |b|/|a| 中位（dB） |", "|---|---|---|---|---|---|"]
for t, q, rl, rw, ratio, irr in rows:
    L.append(f"| Rx{t} | Rx{q} | {100 * rl:.2f} % | {100 * rw:.2f} % | {ratio:.2f} | {irr:.1f} |")
g1 = [x for x in rows if x[0] == 1 and x[1] != 1]
gb = [x for x in rows if x[0] != 1 and x[1] != 1]
L += ["", f"- 目标 Rx1（参照 B2xx）：线性剩余中位 {100 * np.median([x[2] for x in g1]):.2f} %，剩余比中位 {np.median([x[4] for x in g1]):.2f}，"
      f"|b|/|a| 中位 {np.median([x[5] for x in g1]):.1f} dB",
      f"- B2xx 对 B2xx：线性剩余中位 {100 * np.median([x[2] for x in gb]):.2f} %，剩余比中位 {np.median([x[4] for x in gb]):.2f}，"
      f"|b|/|a| 中位 {np.median([x[5] for x in gb]):.1f} dB", ""]
L += ["## 因设备而异的剩余（线性模型，目标 Rx1，对 4 台 B2xx 参照取中位；对照：B2xx 之间）", "",
      "| 设备 | 目标 Rx1 线性剩余 | 目标 Rx1 加镜像后剩余 | B2xx 之间线性剩余（中位） |", "|---|---|---|---|"]
for k, d in enumerate(ALLD):
    r1l = np.median([per_dev[1, q][1][k] for q in RXS if q != 1])
    r1w = np.median([per_dev[1, q][0][k] for q in RXS if q != 1])
    rbl = np.median([per_dev[t, q][1][k] for t in RXS for q in RXS if t != q and 1 not in (t, q)])
    L.append(f"| dev{d}{'（分类）' if d in CLS else ''} | {100 * r1l:.2f} % | {100 * r1w:.2f} % | {100 * rbl:.2f} % |")
L += ["", "## 功率谱特征（相对音的平均功率，dB；各设备中位数）", "",
      "| 接收机 | 带外栅格 ±70/80/90 | 近音 ±1–3 | 音间中点 ±5 | 直流 |", "|---|---|---|---|---|"]
near = np.array(sorted({(tb + o) % N for tb in TONES for o in (-3, -2, -1, 1, 2, 3)}))
mid = np.array(sorted({(tb + o) % N for tb in TONES for o in (-5, 5)}))
oob = np.array([b % N for b in (-90, -80, -70, 70, 80, 90)])
for r in RXS:
    v = {k: [] for k in ("oob", "near", "mid", "dc")}
    for d in ALLD:
        p = P[r, d]
        tp = p[TI].mean()
        v["oob"].append(10 * np.log10(p[oob].mean() / tp)), v["near"].append(10 * np.log10(p[near].mean() / tp))
        v["mid"].append(10 * np.log10(p[mid].mean() / tp)), v["dc"].append(10 * np.log10(p[0] / tp))
    L.append(f"| Rx{r} | {np.median(v['oob']):.1f} | {np.median(v['near']):.1f} | {np.median(v['mid']):.1f} | {np.median(v['dc']):.1f} |")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
