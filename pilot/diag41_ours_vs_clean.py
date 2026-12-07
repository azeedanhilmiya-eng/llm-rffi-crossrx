"""Why clean > ours on ManyRx CRD fold 4: decompose ours - clean by window category (read-only, local files)."""
import numpy as np
THR, TAU, SEEDS, FOLDS = 0.5, 10.0, [2023, 2024, 2025], [0, 1, 2, 3]
QDEF = "night_1129/exp38/fresh/fresh_paug_{ds}_s{s}_r{r}.npz"
PATHS = {("ManyRx", 2023): dict(B="fsrB/fresh_B_r{r}.npz", Q="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz"),
         ("ManyRx", 2024): dict(B="fair_1123/s2024/fresh_B_r{r}.npz"),
         ("ManyRx", 2025): dict(B="fair_1123/s2025/fresh_B_r{r}.npz"),
         ("ManySig", 2023): dict(B="fair_1123/manysig/fresh_B_r{r}.npz"),
         ("ManySig", 2024): dict(B="night_1124/manysig/fresh_B_s2024_r{r}.npz"),
         ("ManySig", 2025): dict(B="night_1124/manysig/fresh_B_s2025_r{r}.npz")}
lg = lambda p: np.log(np.maximum(p.astype(np.float64), 1e-30))
def lsm(z):
    z = z.astype(np.float64); z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
def f_of(B):
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    return np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
CATS = ["A misaligned, read twice (ours: x+x'; clean: x' only)",
        "B no L-STF run, SNR0<10 (ours: B+P; clean: P only)",
        "C no L-STF run, SNR0>=10 (ours: B only; clean: P only)",
        "D misaligned+SNR0<10 (ours: x+x'+P; clean: x' only)",
        "E has run, SNR0<10, not realigned (ours: B+P; clean: B)",
        "F identical (aligned/exempt, SNR0>=10)"]
def load(ds, s, r, st):
    P = PATHS[(ds, s)]
    B = np.load(P["B"].format(r=r)); Q = np.load(P.get("Q", QDEF.replace("{ds}", ds).replace("{s}", str(s))).format(r=r))
    f = f_of(B); y = B[f"{st}_y"].astype(int)
    LX = lg(B[f"{st}_probs"]); ri = B[f"{st}_rs_idx"].astype(int); LR = np.zeros_like(LX); LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(y), bool); sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR); use = sh & ~skip
    fl = B[f"{st}_snr0"] < TAU; none = B[f"{st}_cls"].astype(int) == 2; LP = lsm(Q[f"{st}_logits"])
    ours = (LX + np.where(use[:, None], LR, 0) + np.where(fl[:, None], LP, 0)).argmax(1)
    clean = np.where(none[:, None], LP, np.where(use[:, None], LR, LX)).argmax(1)
    cat = np.full(len(y), 5)
    cat[use & ~fl & ~none] = 0; cat[none & fl] = 1; cat[none & ~fl] = 2; cat[use & fl & ~none] = 3
    cat[~use & ~none & fl] = 4
    assert not (use & none).any()
    return y, ours == y, clean == y, cat, B[f"{st}_unit"].astype(int) // 10
def boot(rows):   # rows: per receiver [n, diff_count], diff already averaged over seeds
    d = np.array(rows, float); rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return 100 * d[:, 1].sum() / d[:, 0].sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (d[:, 1] > 1e-9).sum(), (d[:, 1] < -1e-9).sum()

for ds, st, r in [("ManyRx", "CRD", 3), ("ManyRx", "CR", 3), ("ManyRx", "CRD", None)]:
    tag = f"{ds} {st} " + (f"fold {r+1}" if r is not None else "all folds")
    print(f"\n==== {tag}: ours - clean, decomposed (counts of windows; +n = ours right & clean wrong)")
    folds = FOLDS if r is None else [r]
    for s in SEEDS:
        tot = np.zeros((6, 4), int); N = 0
        for rr in folds:
            y, o, c, cat, rx = load(ds, s, rr, st); N += len(y)
            for k in range(6):
                m = cat == k
                tot[k] += [m.sum(), (o & ~c & m).sum(), (c & ~o & m).sum(), 0]
        net = tot[:, 1] - tot[:, 2]
        print(f"  seed {s}: N={N}, net ours-clean = {net.sum():+d} windows = {100*net.sum()/N:+.2f} pts (pooled)")
        for k in range(5):
            n, p, q = tot[k, :3]
            print(f"    {CATS[k][:60]:60s} n={n:5d} ({100*n/N:4.1f}%)  +{p:3d} -{q:3d} net {p-q:+4d}")
# per fold, 3 seeds, bootstrap over receivers of that fold
print("\n==== ours - clean per fold (3 seeds averaged per receiver; paired bootstrap over that fold's receivers)")
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        for r in FOLDS:
            D = {}
            for s in SEEDS:
                y, o, c, cat, rx = load(ds, s, r, st)
                for u in np.unique(rx):
                    m = rx == u; D.setdefault(u, [m.sum(), []])[1].append((o[m].sum() - c[m].sum()))
            rows = [[v[0], np.mean(v[1])] for v in D.values()]
            g, lo, hi, b, w = boot(rows)
            print(f"  {ds:7s} {st:3s} fold {r+1}: {g:+.2f} [{lo:+.2f}, {hi:+.2f}]  rx +{b}/-{w} of {len(rows)}")
# fold 4 CRD per receiver
print("\n==== ManyRx CRD fold 4, per test receiver (3-seed mean accuracy)")
D = {}
for s in SEEDS:
    y, o, c, cat, rx = load("ManyRx", s, 3, "CRD")
    for u in np.unique(rx):
        m = rx == u
        D.setdefault(u, []).append((m.sum(), 100*o[m].mean(), 100*c[m].mean(),
                                   *[((cat == k) & m).sum() for k in (0, 1, 2, 3, 4)],
                                   *[int(((o & ~c) | (c & ~o))[m & (cat == k)].sum()) and int((o & ~c)[m & (cat == k)].sum() - (c & ~o)[m & (cat == k)].sum()) for k in (0, 1, 2, 3, 4)]))
for u, v in D.items():
    v = np.array(v, float)
    print(f"  rx {u:2d}: n={int(v[0,0])}  ours {v[:,1].mean():6.2f}  clean {v[:,2].mean():6.2f}  diff {v[:,1].mean()-v[:,2].mean():+.2f}"
          f" | windows A/B/C/D/E = {'/'.join(str(int(x)) for x in v[0,3:8])} | net by cat (sum 3 seeds) = {'/'.join(f'{int(x):+d}' for x in v[:,8:13].sum(0))}")
