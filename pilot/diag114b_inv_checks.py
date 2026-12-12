"""diag114b_inv_checks.py (2026-12-10, exploratory, existing predictions only; follow-up of diagnostic 114).
Two checks of the invariant band reader INV next to B2 + M6 ("M"): (1) on ManySig, INV reading the window with the CFO
removed (as it does on WiFi_RFFI) instead of the raw window; (2) the weight of INV in the sum, log p_M + a * INV.
usage: python3 -E diag114b_inv_checks.py <ManySig.pkl> <wifirffi 20240517 npz> <out.md>  (run from pilot/baselines_run)
"""
import glob, os, pickle, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cfo_shrink as CS  # noqa: E402
pkl, npz, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
NT = 31
INBAND = np.abs(np.arange(-128, 128)) <= 83
lg = lambda p: np.log(p + 1e-6)
WT = (0.25, 0.5, 1.0, 2.0, 4.0)


def feats(z):
    z = z / np.sqrt((np.abs(z) ** 2).mean(1, keepdims=True))
    Z = np.fft.fftshift(np.fft.fft(z, axis=1), axes=1) / 16.0
    mag = np.log(np.abs(Z) + 1e-3)
    ref = mag[:, INBAND].mean(1, keepdims=True)
    d = Z[:, :-1] * np.conj(Z[:, 1:])
    e = d[:, :-1] * np.conj(d[:, 1:])
    e = e / (np.abs(e) + 1e-9)
    F = np.empty((len(z), NT, 45))
    for j in range(NT):
        a = mag[:, 8 * j:8 * j + 16]
        F[:, j, :16] = a - a.mean(1, keepdims=True)
        F[:, j, 16] = a.mean(1) - ref[:, 0]
        F[:, j, 17:31] = e[:, 8 * j:8 * j + 14].real
        F[:, j, 31:45] = e[:, 8 * j:8 * j + 14].imag
    return F


def lda_fit(X, y, n_cls, ridge=1e-2):
    mu = np.stack([X[y == c].mean(0) for c in range(n_cls)])
    Xc = X - mu[y]
    S = Xc.T @ Xc / len(X)
    S += ridge * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    W = np.linalg.solve(S, mu.T)
    return W, -0.5 * (mu * W.T).sum(1)


def norm(s):
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def inv_reader(Ftr, ytr, n_cls):
    ms = [lda_fit(Ftr[:, j], ytr, n_cls) for j in range(NT)]
    return lambda F: norm(np.mean([norm(F[:, j] @ ms[j][0] + ms[j][1]) for j in range(NT)], 0))


L = ["# 诊断 114b（探索）：按频带读法的两项检查", ""]
# ---------------------------------------------------------------- ManySig: raw vs CFO-removed input of INV
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(pkl, "rb"))
zrx = list(DS["rx_list"])
EI = list(DS["equalized_list"]).index(0)
U = {"raw": {}, "cfr": {}}
for ri, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
    for d in (1, 2, 3, 4):
        zs = [(lambda x: x[:, 0] + 1j * x[:, 1])(np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64)) for t in range(6)]
        z = np.concatenate(zs)
        U["raw"][ri, d] = feats(z)
        U["cfr"][ri, d] = feats(CS.derotate(z, CS.feats(z)[0]))
del DS
YU = np.repeat(np.arange(6), 100)
D = {2023: "runs_exp104/ManySig_s2023", 2024: "runs_exp107/ManySig_s2024", 2025: "runs_exp107/ManySig_s2025"}
res = {}
for mode in ("raw", "cfr"):
    for k in range(4):
        te = list(range(3 * k, 3 * k + 3))
        F = np.concatenate([U[mode][r, d] for r in range(12) if r not in te for d in (1, 2)])
        y = np.tile(YU, 18)
        g = np.random.RandomState(113 + k).permutation(len(y))[:int(0.7 * len(y))]
        rd = inv_reader(F[g], y[g], 6)
        INV = {(r, d): rd(U[mode][r, d]) for r in te for d in (1, 2, 3, 4)}
        for seed in (2023, 2024, 2025):
            fs = [f for f in glob.glob(os.path.join(D[seed], f"probs_smallP_ManySig_d64_noaug*_r{k}_s{seed}.npz")) if "_cfobt" not in f]
            A = np.load([f for f in fs if "_cfob_" not in f][0])
            B = np.load([f for f in fs if "_cfob_" in f][0])
            names = [str(v) for v in A["cond_names"]]
            for ci, (cn, days) in enumerate((("CR", (1, 2)), ("CRD", (3, 4)))):
                m = A["cond"] == names.index(cn)
                ya = A["label"][m].astype(int)
                inv = np.concatenate([INV[r, d] for r in te for d in days])
                a, b = lg(A["probs"][m].astype(float)), lg(B["probs"][m].astype(float))
                acc = lambda v: 100 * (v.argmax(1) == ya).mean()
                res.setdefault((mode, "INV", ci), []).append(acc(inv))
                res.setdefault((mode, "B2", ci), []).append(acc(a))
                res.setdefault((mode, "M", ci), []).append(acc(b))
                for wv in WT:
                    res.setdefault((mode, f"B2+{wv}", ci), []).append(acc(a + wv * inv))
                    res.setdefault((mode, f"M+{wv}", ci), []).append(acc(b + wv * inv))
f2 = lambda mode, key: f"{np.mean(res[mode, key, 0]):.2f} / {np.mean(res[mode, key, 1]):.2f}"
L += ["## (1) WiSig ManySig（4 折 × 三个种子；CR / CRD）", "", "| 读法 | 按频带读法读原始窗口 | 按频带读法读去掉频偏后的窗口 |", "|---|---|---|",
      f"| 按频带读法单独 | {f2('raw', 'INV')} | {f2('cfr', 'INV')} |", f"| B2 | {f2('raw', 'B2')} | 同左 |", f"| B2 + M6 | {f2('raw', 'M')} | 同左 |"]
for wv in WT:
    L.append(f"| B2 ⊕ {wv} × 按频带读法 | {f2('raw', f'B2+{wv}')} | {f2('cfr', f'B2+{wv}')} |")
for wv in WT:
    L.append(f"| (B2 + M6) ⊕ {wv} × 按频带读法 | {f2('raw', f'M+{wv}')} | {f2('cfr', f'M+{wv}')} |")
# ---------------------------------------------------------------- WiFi_RFFI wired: weight of INV
Zf = np.load(npz)
X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CF = {}
for r in range(1, 6):
    for ci, dv in enumerate(DEVS):
        sel = np.nonzero((RX == r) & (DEV == dv))[0]
        sel = sel[np.argsort(IDX[sel], kind="stable")]
        z = X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64)
        CF[r, ci] = feats(CS.derotate(z, CS.feats(z)[0]))


def perm(n, seed):
    i = list(range(n))
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


cells = {}
for s in range(5):
    P = perm(500, s)
    for r in range(1, 6):
        rd = inv_reader(np.concatenate([CF[r, ci][P[:300]] for ci in range(10)]), np.repeat(np.arange(10), 300), 10)
        B = np.load(f"runs_exp102/exp102w/probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz")
        for t in range(1, 6):
            if t != r:
                y = np.repeat(np.arange(10), 450)
                inv = rd(np.concatenate([CF[t, ci][P[50:]] for ci in range(10)]))
                b = lg(B[f"rx{t}"].astype(float))
                for wv in WT:
                    cells.setdefault(wv, {}).setdefault((r, t), []).append(100 * ((b + wv * inv).argmax(1) == y).mean())
L += ["", "## (2) WiFi_RFFI 有线：(B2 + M6) ⊕ a × 按频带读法（5 个种子）", "", "| a | 20 格 | 图 8 的 8 格 |", "|---|---|---|"]
for wv in WT:
    L.append(f"| {wv} | {np.mean([np.mean(v) for v in cells[wv].values()]):.2f} | {np.mean([np.mean(cells[wv][c]) for c in FIG8]):.2f} |")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
