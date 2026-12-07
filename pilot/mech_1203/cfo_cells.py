# mechanism analysis, step 3 (rule written 12-03 23:19): are TA's aligned-window errors explained by per-cell CFO offsets?
import sys
import numpy as np
F = np.load(sys.argv[1])
cfo = {st: np.concatenate([np.load(f"day_1203/exp53/cfo53_ManyRx_r{r}.npz")[st + "_cfo"] for r in range(4)]) for st in ("CR", "CRD")}
for st in ("CR", "CRD"):
    yy = np.concatenate([np.load(f"day_1203/exp53/cfo53_ManyRx_r{r}.npz")[st + "_y"] for r in range(4)]).astype(int)
    assert np.array_equal(yy, F[st + "_y"])
# training CFO per fold and transmitter: aligned windows, days 1-2 (= the CR sets), receivers outside the fold
al_cr = F["CR_state"] == 0
A = np.array([[np.median(cfo["CR"][al_cr & (F["CR_fold"] != r) & (F["CR_y"] == t)]) for t in range(10)] for r in range(4)])
print("training CFO per transmitter (kHz), fold 0:", " ".join(f"{v:+.1f}" for v in A[0]))
ver = {}
def spearman(x, y):
    return float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
for st in ("CR", "CRD"):
    y, pred, state, unit, fold = F[st + "_y"], F[st + "_pred"], F[st + "_state"], F[st + "_unit"], F[st + "_fold"]
    al = state == 0; ok = pred == y
    key = (unit.astype(np.int64) * 16 + y)[al]; f, okc, c, yv, pv, fo = cfo[st][al], ok[al], None, y[al], pred[al], fold[al]
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    good = cnt >= 20
    m = np.array([np.median(f[inv == i]) for i in range(len(uk))])
    cy = np.array([yv[inv == i][0] for i in range(len(uk))]); cf = np.array([fo[inv == i][0] for i in range(len(uk))])
    delta = m - A[cf, cy]; acc = np.array([okc[inv == i].mean() for i in range(len(uk))])
    dwin = np.abs(delta[inv]); keep = good[inv]
    print(f"=== {st}: {int(good.sum())} cells with >= 20 aligned windows; |delta| percentiles 25/50/75/90/99: " + " ".join(f"{v:.2f}" for v in np.percentile(np.abs(delta[good]), [25, 50, 75, 90, 99])))
    tot_err = (~okc[keep]).sum()
    res = {}
    for nm, lo, hi in (("<1.5", 0, 1.5), ("1.5-3", 1.5, 3), ("3-5", 3, 5), (">=5", 5, np.inf)):
        w = keep & (dwin >= lo) & (dwin < hi)
        res[nm] = (100 * okc[w].mean() if w.any() else float("nan"), (~okc[w]).sum() / tot_err)
        print(f"   |delta| {nm:6s} kHz: cells {int((good & (np.abs(delta) >= lo) & (np.abs(delta) < hi)).sum()):4d}, windows {int(w.sum()):6d} ({100*w.sum()/keep.sum():4.1f} %), TA acc {res[nm][0]:5.1f}, share of TA's aligned errors {100*res[nm][1]:5.1f} %")
    big = keep & (dwin >= 3)
    acc_big, acc_small, share_big = 100 * okc[big].mean(), res["<1.5"][0], (~okc[big]).sum() / tot_err
    e = keep & ~okc
    near = np.abs(m[inv][:, None] - A[fo]).argmin(1)   # transmitter whose training CFO is nearest to the cell's CFO
    print(f"   errors: predicted = CFO-nearest transmitter in {100*np.mean(pv[e] == near[e]):.1f} % (chance ~11 %); in cells with |delta| >= 3: {100*np.mean(pv[e & big] == near[e & big]) if (e & big).any() else float('nan'):.1f} %")
    print(f"   Spearman(cell accuracy, |delta|) over cells: {spearman(acc[good], np.abs(delta[good])):+.2f}")
    rxc = (uk // 16) // 10
    worst = sorted(((100 * okc[keep & ((unit[al] // 10) == i)].mean(), i) for i in range(32)))[:5]
    print("   5 worst receivers on aligned windows (rx: acc, median |delta| of its cells, cells with |delta| >= 3): " + "; ".join(
        f"{i}: {a_:.1f}, {np.median(np.abs(delta[good & (rxc == i)])):.2f}, {int((good & (rxc == i) & (np.abs(delta) >= 3)).sum())}/{int((good & (rxc == i)).sum())}" for a_, i in worst))
    ver[st] = (acc_small - acc_big >= 5) and (share_big >= 0.5)
    print(f"   C1 parts: acc(|delta|<1.5) - acc(|delta|>=3) = {acc_small - acc_big:+.1f}; share of errors in |delta|>=3 cells = {100*share_big:.1f} %")
print("=== reading (registered): C1", all(ver.values()), ver)
