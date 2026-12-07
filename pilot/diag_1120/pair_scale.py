# Split each pair's spectral difference into a smooth part (moving average over frequency) and a fine part (residual):
# which part is consistent across receivers, and which part separates the pairs Qwen confuses?
import numpy as np
from scipy.stats import spearmanr
from scipy.ndimage import uniform_filter1d
rows = np.load('pair_rows.npy')
DEF = ['3-19', '13-14', '18-19', '13-7', '8-7', '8-14', '18-2']
c = np.load('pair_cells.npz'); lex = [str(x) for x in c['rx']]
keep = [i for i, n in enumerate(lex) if n not in DEF]
import warnings; warnings.filterwarnings('ignore')
M = np.nanmean(c['M'][keep][:, :2], 1); W = np.nanmean(c['W'][keep][:, :2], 1)
f = (np.arange(256) - 128) * 25 / 256; INB = np.abs(f) <= 8.3
for win in (5, 11, 21):
    out = []
    for a, b, rate, *_ in rows:
        a, b = int(a), int(b)
        ok = ~np.isnan(M[:, a, 0]) & ~np.isnan(M[:, b, 0])
        d = M[ok, a] - M[ok, b]; w = ((W[ok, a] + W[ok, b]) / 2).mean(0)
        sm = uniform_filter1d(d, win, axis=1, mode='nearest'); fi = d - sm
        res = [rate]
        for part in (sm, fi):
            share = (part.mean(0) ** 2)[INB].sum() / (part ** 2).mean(0)[INB].sum()       # common share of the energy
            cons = (part.mean(0) ** 2 / (part.var(0) + w))[INB].sum()                       # consistent separability
            rmsc = np.sqrt((part.mean(0) ** 2)[INB].mean())
            res += [share, cons, rmsc]
        out.append(res)
    o = np.array(out)
    print(f"window {win} bins ({win*25/256:.2f} MHz):")
    print(f"   smooth part: common share {o[:,1].mean()*100:5.1f}%  consistent RMS {o[:,3].mean():.2f} dB | rho(conf, consistent sep) {spearmanr(o[:,0], o[:,2])[0]:+.2f}")
    print(f"   fine part  : common share {o[:,4].mean()*100:5.1f}%  consistent RMS {o[:,6].mean():.2f} dB | rho(conf, consistent sep) {spearmanr(o[:,0], o[:,5])[0]:+.2f}")
# where (in frequency) is the receiver-consistent transmitter information? average over all pairs
prof = np.zeros(256); profin = np.zeros(256)
for a, b, *_ in rows:
    a, b = int(a), int(b); ok = ~np.isnan(M[:, a, 0]) & ~np.isnan(M[:, b, 0])
    d = M[ok, a] - M[ok, b]; w = (W[ok, a] + W[ok, b]) / 2
    prof += d.mean(0) ** 2 / (d.var(0) + w.mean(0)); profin += (d ** 2).mean(0) / w.mean(0)
prof /= len(rows); profin /= len(rows)
for lo, hi in [(-12.5, -8.3), (-8.3, -5), (-5, -1), (-1, -0.2), (-0.2, 0.2), (0.2, 1), (1, 5), (5, 8.3), (8.3, 12.5)]:
    m = (f >= lo) & (f < hi)
    print(f"{lo:6.1f}..{hi:5.1f} MHz  consistent sep per bin {prof[m].mean():6.3f}   within-rx sep per bin {profin[m].mean():7.2f}   ratio {prof[m].mean()/profin[m].mean():.4f}")
