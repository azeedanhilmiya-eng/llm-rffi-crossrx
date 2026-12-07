# Which transmitter pairs does Qwen confuse across receivers, and is it because their spectral difference is not
# consistent from one receiver to the next? Normal receivers only (the 7 half-band B210s excluded), days 1-2.
import numpy as np
from scipy.stats import spearmanr
R = '/Volumes/Untitled/科研/北航开题/03_experiments/pilot/baselines_run/'
src = open(R + 'diag_fan_errors.py', encoding='utf-8').read(); ns = {}
exec(src[src.index('RX_NAMES ='):src.index('MODELS =')], ns); NAT, MOD = ns['RX_NAMES'], ns['RX_MODEL']
DEF = ['3-19', '13-14', '18-19', '13-7', '8-7', '8-14', '18-2']
c = np.load('pair_cells.npz'); lex = [str(x) for x in c['rx']]
keep = [i for i, n in enumerate(lex) if n not in DEF]
M = np.nanmean(c['M'][keep][:, :2], 1); W = np.nanmean(c['W'][keep][:, :2], 1)       # (25 rx, 10 tx, 256)
f = (np.arange(256) - 128) * 25 / 256; INB = np.abs(f) <= 8.3
# Qwen confusions (B = v5 freq SFT, CR, normal receivers, 4 folds)
cnt = np.zeros((10, 10)); ntrue = np.zeros(10)
for r in range(4):
    z = np.load(R + f'results/4090/qwen_lm_v5/probs_lm_freq_sft_selacc_r{r}_s2023.npz'); nm = [str(x) for x in z['cond_names']]
    rxn = np.array([NAT[u // 10] for u in z['unit']]); m = (z['cond'] == nm.index('CR')) & ~np.isin(rxn, DEF)
    y = z['label'][m]; p = z['probs'][m].argmax(1)
    np.add.at(cnt, (y, p), 1); np.add.at(ntrue, y, 1)
rows = []
for a in range(10):
    for b in range(a + 1, 10):
        rate = (cnt[a, b] + cnt[b, a]) / (ntrue[a] + ntrue[b]) * 100
        ok = ~np.isnan(M[:, a, 0]) & ~np.isnan(M[:, b, 0])                      # receivers with both tx present
        d = M[ok, a] - M[ok, b]; w = (W[ok, a] + W[ok, b]) / 2                  # (rx, bin)
        s_in = (d ** 2).mean(0) / w.mean(0)                                     # separable at a known receiver
        s_cons = d.mean(0) ** 2 / (d.var(0) + w.mean(0))                        # separable with one template for all rx
        cons = d.mean(0) ** 2 / (d ** 2).mean(0)                                # share of the difference that is common
        rows.append((a, b, rate, s_in[INB].sum(), s_cons[INB].sum(), np.nanmean(cons[INB]), np.sqrt((d.mean(0) ** 2)[INB].mean()), d.std(0)[INB].mean(), ok.sum()))
A = np.array([r[2:-1] for r in rows])
names = ['within-rx separability', 'cross-rx consistent separability', 'consistent share', 'mean diff RMS (dB)', 'diff SD across rx (dB)']
print("Spearman with Qwen confusion rate over 45 pairs:")
for i, n in enumerate(names):
    rho, pv = spearmanr(A[:, 0], A[:, i + 1]); print(f"  {n:34s} rho {rho:+.2f} (p {pv:.3f})")
order = np.argsort(-A[:, 0])
print("pair  conf%   within  consistent  share  diffRMS  diffSD")
for i in list(order[:8]) + list(order[-5:]):
    a, b = rows[i][:2]; v = A[i]
    print(f"{a}-{b}  {v[0]:5.2f}  {v[1]:7.1f}  {v[2]:9.2f}  {v[3]:5.2f}  {v[4]:6.2f}  {v[5]:6.2f}   n_rx {rows[i][-1]}")
np.save('pair_rows.npy', np.array(rows, dtype=float))
