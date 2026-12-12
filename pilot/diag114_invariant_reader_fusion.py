"""diag114_invariant_reader_fusion.py (2026-12-10, exploratory emulation: no network is trained, no criterion; the
combination was chosen after looking at diagnostic 113). An exactly phase- and timing-free band reader (diagnostic 113's
per-token linear discriminants on hand-made band features; "INV") next to the trained networks, combined by adding
log-probabilities per window.
  INV       mean over the 31 tokens of the token log-posteriors, renormalised (the tokens vote one by one)
  INVJ      one discriminant on all tokens' features (ManySig only)
WiFi_RFFI wired, authors' split, 5 training receivers x 5 seeds, CFO removed before the band features: networks B2 with
CFO removal only (experiment 88) and B2 + M6 (experiment 102). WiSig ManySig, 4 folds x seeds 2023-2025: networks B2 and
B2 + M6 (experiments 104 / 107); INV is fitted on 70 % of the fold's training units (its own split, seed 113 + fold).
The test windows are matched to the networks' by construction (same order; labels asserted equal).
usage: python3 -E diag114_invariant_reader_fusion.py <ManySig.pkl> <wifirffi 20240517 npz> <out.md>  (run from pilot/baselines_run)
"""
import glob
import os
import pickle
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402

pkl, npz, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
NT = 31
INBAND = np.abs(np.arange(-128, 128)) <= 83
lg = lambda p: np.log(p + 1e-6)


def feats(z):
    """as diag113_band_map.feats"""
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


def logp(X, m):
    s = X @ m[0] + m[1]
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def norm(s):
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def inv_reader(Ftr, ytr, n_cls):
    models = [lda_fit(Ftr[:, j], ytr, n_cls) for j in range(NT)]
    joint = lda_fit(Ftr.reshape(len(Ftr), -1), ytr, n_cls, ridge=5e-2)
    return lambda F: (norm(np.mean([logp(F[:, j], models[j]) for j in range(NT)], 0)), logp(F.reshape(len(F), -1), joint))


L = ["# 诊断 114（探索，用已有预测模拟）：在网络旁边加一条严格不随相位、定时变化的按频带读法", ""]
# ---------------------------------------------------------------- WiFi_RFFI wired, 5 receivers x 5 seeds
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
        w, _ = CS.feats(z)
        CF[r, ci] = feats(CS.derotate(z, w))


def perm(n, seed):
    i = list(range(n))
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


KEYS = ["INV", "B2 只去频偏", "B2 + M6", "INV ⊕ B2 只去频偏", "INV ⊕ (B2 + M6)", "B2 只去频偏 ⊕ (B2 + M6)", "三个一起"]
cells = {k: {} for k in KEYS}
for s in range(5):
    P = {ci: perm(500, s) for ci in range(10)}
    for r in range(1, 6):
        rd = inv_reader(np.concatenate([CF[r, ci][P[ci][:300]] for ci in range(10)]), np.repeat(np.arange(10), 300), 10)
        A = np.load(f"runs_exp88/runs/exp88/probs_wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}.npz")
        B = np.load(f"runs_exp102/exp102w/probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz")
        for t in range(1, 6):
            if t == r:
                continue
            y = np.repeat(np.arange(10), 450)
            assert np.array_equal(A[f"y_rx{t}"].astype(int), y) and np.array_equal(B[f"y_rx{t}"].astype(int), y)
            inv = rd(np.concatenate([CF[t, ci][P[ci][50:]] for ci in range(10)]))[0]
            a, b = lg(A[f"rx{t}"].astype(float)), lg(B[f"rx{t}"].astype(float))
            for k, v in zip(KEYS, (inv, a, b, inv + a, inv + b, a + b, inv + a + b)):
                cells[k].setdefault((r, t), []).append(100 * (v.argmax(1) == y).mean())
L += ["## WiFi_RFFI 有线（作者协议，5 个种子平均；按频带读法读的是去掉频偏后的窗口）", "", "| 读法 | 20 格 | 图 8 的 8 格 |", "|---|---|---|"]
for k in KEYS:
    L.append(f"| {k} | {np.mean([np.mean(v) for v in cells[k].values()]):.2f} | {np.mean([np.mean(cells[k][c]) for c in FIG8]):.2f} |")
# ---------------------------------------------------------------- WiSig ManySig
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(pkl, "rb"))
zrx = list(DS["rx_list"])
EI = list(DS["equalized_list"]).index(0)
U = {}
for ri, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
    for d in (1, 2, 3, 4):
        fs = [feats((lambda x: x[:, 0] + 1j * x[:, 1])(np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64))) for t in range(6)]
        U[ri, d] = np.concatenate(fs)
del DS
YU = np.repeat(np.arange(6), 100)
D = {2023: "runs_exp104/ManySig_s2023", 2024: "runs_exp107/ManySig_s2024", 2025: "runs_exp107/ManySig_s2025"}
KW = ["INV（各 token 相加）", "INVJ（合在一起）", "B2", "B2 + M6", "INV ⊕ B2", "INVJ ⊕ B2", "INV ⊕ INVJ ⊕ B2", "INV ⊕ (B2 + M6)", "INV ⊕ INVJ ⊕ B2 ⊕ (B2 + M6)"]
rows = {k: [] for k in KW}
for k in range(4):
    te = list(range(3 * k, 3 * k + 3))
    F = np.concatenate([U[r, d] for r in range(12) if r not in te for d in (1, 2)])
    y = np.tile(YU, 18)
    g = np.random.RandomState(113 + k).permutation(len(y))[:int(0.7 * len(y))]
    rd = inv_reader(F[g], y[g], 6)
    INV = {(r, d): rd(U[r, d]) for r in te for d in (1, 2, 3, 4)}
    for seed in (2023, 2024, 2025):
        fs = [f for f in glob.glob(os.path.join(D[seed], f"probs_smallP_ManySig_d64_noaug*_r{k}_s{seed}.npz")) if "_cfobt" not in f]
        A = np.load([f for f in fs if "_cfob_" not in f][0])
        B = np.load([f for f in fs if "_cfob_" in f][0])
        names = [str(v) for v in A["cond_names"]]
        acc = {q: [] for q in KW}
        for cn, days in (("CR", (1, 2)), ("CRD", (3, 4))):
            m = A["cond"] == names.index(cn)
            ya, ua = A["label"][m].astype(int), A["unit"][m].astype(int)
            order = [(r, d) for r in te for d in days]
            assert np.array_equal(ua, np.concatenate([np.full(600, r * 10 + d) for r, d in order])) and np.array_equal(ya, np.tile(YU, len(order)))
            inv = np.concatenate([INV[u][0] for u in order])
            invj = np.concatenate([INV[u][1] for u in order])
            a, b = lg(A["probs"][m].astype(float)), lg(B["probs"][m].astype(float))
            for q, v in zip(KW, (inv, invj, a, b, inv + a, invj + a, inv + invj + a, inv + b, inv + invj + a + b)):
                acc[q].append(100 * (v.argmax(1) == ya).mean())
        for q in KW:
            rows[q].append(acc[q])
L += ["", "## WiSig ManySig（4 折 × 种子 2023–2025 平均；CR / CRD）", "", "| 读法 | CR | CRD |", "|---|---|---|"]
for q in KW:
    v = np.mean(rows[q], 0)
    L.append(f"| {q} | {v[0]:.2f} | {v[1]:.2f} |")
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
