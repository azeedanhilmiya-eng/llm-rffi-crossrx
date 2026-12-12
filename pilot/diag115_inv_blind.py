"""diag115_inv_blind.py (2026-12-10, diagnostic 115, registered in 千问实验记录.md before computing; user "做盲测").
Blind test of the invariant band-evidence reader INV (frozen as in diag114b_inv_checks.py) next to B2 + M6:
score = log(p_net + 1e-6) + a * INV, a = 1 (registered); a = 0.5 and 2 are reported only. No network is trained.
Order: (0) the wired scenario already looked at: the numbers of diagnostic 114b must come out again (20 cells 96.53, Fig. 8's
8 cells 95.30), else stop; (1) WiFi_RFFI corridor 20251109 (T2), office 20240609 (T1), corridor -> office (T3 different
receivers, T3b same receiver) with experiment 106's B2 + M6; (2) WiSig ManyRx seeds 2024, 2025 (4 folds, CR / CRD) with
experiments 104 / 107's B2 and B2 + M6, and seed 2023 (B2 + M6 only; report).
Registered verdicts. Q1: D = fused - (B2 + M6) on T1's 8 cells, T2's 8 cells and T3's 20 cells; holds if all three >= +1.0;
partly if at least two >= +1.0 and none < -0.5. Q2: on ManyRx (mean of the two seeds) (B2 + M6) + INV >= B2 - 0.5 on CR and CRD.
usage: python3 -E diag115_inv_blind.py <wifi npz dir> <ManyRx.pkl.zip> <out.md>   (run from pilot/baselines_run)
"""
import glob
import os
import pickle
import random
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402
import resync_eval as RSE  # noqa: E402

npz_dir, mr_zip, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten (the blind sets are computed once)"
NT = 31
INBAND = np.abs(np.arange(-128, 128)) <= 83
WT = (1.0, 0.5, 2.0)
lg = lambda p: np.log(p + 1e-6)
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]


def feats(z):
    """frozen: diag114b_inv_checks.feats, on the window derotated by its own CFO estimate"""
    z = CS.derotate(z, CS.feats(z)[0])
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
    X = X.astype(np.float64)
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
    return lambda F: norm(np.mean([norm(F[:, j].astype(np.float64) @ ms[j][0] + ms[j][1]) for j in range(NT)], 0))


def perm(n, seed):
    """the authors' per-cell shuffle"""
    i = list(range(n))
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


def wifi_cells(path, devs):
    Zf = np.load(path)
    X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
    C = {}
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            C[r, ci] = feats(X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64))
    return C


def tr_part(C, r, nd, s):
    F = [C[r, ci][perm(len(C[r, ci]), s)[:round(len(C[r, ci]) * 0.6)]] for ci in range(nd)]
    return np.concatenate(F), np.concatenate([np.full(len(f), ci) for ci, f in enumerate(F)])


def te_part(C, t, nd, s):
    F = []
    for ci in range(nd):
        n = len(C[t, ci])
        F.append(C[t, ci][perm(n, s)[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]])
    return np.concatenate(F), np.concatenate([np.full(len(f), ci) for ci, f in enumerate(F)])


def wifi_eval(Ctr, Cte, nd, probs_pat, key, same_scenario):
    """-> {name: {(r, t): [acc per seed]}}; key "rx" (same scenario) or "x_rx" (the other scenario, every receiver)"""
    cells = {}
    for s in range(5):
        for r in range(1, 6):
            rd = inv_reader(*tr_part(Ctr, r, nd, s), nd)
            B = np.load(probs_pat.format(r=r, s=s))
            for t in range(1, 6):
                if same_scenario and t == r:
                    continue
                F, y = te_part(Cte, t, nd, s)
                assert np.array_equal(B[f"y_{key}{t}"].astype(int), y), ("labels differ", probs_pat, r, s, t)
                inv, b = rd(F), lg(B[f"{key}{t}"].astype(np.float64))
                for nm, v in [("INV", inv), ("M", b)] + [(f"F{a}", b + a * inv) for a in WT]:
                    cells.setdefault(nm, {}).setdefault((r, t), []).append(100 * (v.argmax(1) == y).mean())
    return cells


cm = lambda cells, nm, cl: float(np.mean([np.mean(cells[nm][c]) for c in cl]))
CROSS = [(r, t) for r in range(1, 6) for t in range(1, 6) if r != t]
SAME = [(r, r) for r in range(1, 6)]
L = ["# 诊断 115：按频带的不变证据通路（INV）的盲测（定义和判据已登记；a = 1）", ""]
# ---------------------------------------------------------------- (0) the wired scenario: must reproduce diagnostic 114b
W17 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240517_w256_first500.npz"), [4, 5, 6, 7, 8, 10, 11, 12, 13, 14])
c0 = wifi_eval(W17, W17, 10, "runs_exp102/exp102w/probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz", "rx", True)
chk = (cm(c0, "F1.0", CROSS), cm(c0, "F1.0", FIG8))
print("wired check (need 96.53 / 95.30):", [round(v, 2) for v in chk], flush=True)
assert abs(chk[0] - 96.53) < 0.02 and abs(chk[1] - 95.30) < 0.02, "the wired numbers of diagnostic 114b do not come out again: stop before the blind sets"
del W17
L += [f"- 核对：有线数据上复算 a = 1，20 格 {chk[0]:.2f}、8 格 {chk[1]:.2f}，和诊断 114b 的 96.53 / 95.30 一致，之后才算下面的数据。", ""]
# ---------------------------------------------------------------- (1) WiFi_RFFI blind scenarios
D8 = [1, 6, 7, 8, 9, 12, 13, 14]
D10 = [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]
WC = wifi_cells(os.path.join(npz_dir, "wifirffi_20251109_w256_first500.npz"), D8)
WO8 = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D8)
PC = "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz"
t2 = wifi_eval(WC, WC, 8, PC, "rx", True)
t3 = wifi_eval(WC, WO8, 8, PC, "x_rx", False)
del WC, WO8
WO = wifi_cells(os.path.join(npz_dir, "wifirffi_20240609_w256_first500.npz"), D10)
t1 = wifi_eval(WO, WO, 10, "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz", "rx", True)
del WO
L += ["## WiFi_RFFI（5 个种子平均）", "", "| 检验 | 格子 | INV 单独 | B2 + M6 | 合并（a = 1） | 差 | a = 0.5 | a = 2 |", "|---|---|---|---|---|---|---|---|"]
D = {}
for nm, cells, sets in (("T1 办公室同场景", t1, (("20 格", CROSS), ("8 格", FIG8))), ("T2 走廊同场景", t2, (("20 格", CROSS), ("8 格", FIG8))),
                        ("T3 走廊 → 办公室", t3, (("不同接收机 20 格", CROSS), ("同一接收机 5 格", SAME)))):
    for sn, cl in sets:
        m, f = cm(cells, "M", cl), cm(cells, "F1.0", cl)
        D[nm, sn] = f - m
        L.append(f"| {nm} | {sn} | {cm(cells, 'INV', cl):.2f} | {m:.2f} | {f:.2f} | {f - m:+.2f} | {cm(cells, 'F0.5', cl):.2f} | {cm(cells, 'F2.0', cl):.2f} |")
q1 = [D["T1 办公室同场景", "8 格"], D["T2 走廊同场景", "8 格"], D["T3 走廊 → 办公室", "不同接收机 20 格"]]
v1 = "成立" if all(v >= 1.0 for v in q1) else "部分成立" if (sum(v >= 1.0 for v in q1) >= 2 and all(v >= -0.5 for v in q1)) else "不成立"
L += ["", f"- Q1：T1 的 8 格 {q1[0]:+.2f}，T2 的 8 格 {q1[1]:+.2f}，T3 的 20 格 {q1[2]:+.2f} → **{v1}**", ""]
print("\n".join(L), flush=True)
# ---------------------------------------------------------------- (2) WiSig ManyRx
DS = pickle.load(zipfile.ZipFile(mr_zip).open("ManyRx.pkl"))
ZRX = list(DS["rx_list"])
assert sorted(ZRX) == sorted(RSE.RX_NAMES), "receiver names differ: stop"
EI = list(DS["equalized_list"]).index(0)
U, YL = {}, {}
for r in range(32):
    ri = ZRX.index(RSE.RX_NAMES[r])
    for d in (1, 2, 3, 4):
        xs = [np.transpose(DS["data"][t][ri][d - 1][EI], (0, 2, 1))[:100].astype(np.float64) for t in range(10)]
        z = np.concatenate([x[:, 0] + 1j * x[:, 1] for x in xs])
        U[r, d] = feats(z).astype(np.float32) if len(z) else np.zeros((0, NT, 45), np.float32)
        YL[r, d] = np.concatenate([np.full(len(x), t) for t, x in enumerate(xs)]).astype(int)
del DS
SRC = {2024: "runs_exp104/ManyRx_s2024", 2025: "runs_exp107/ManyRx_s2025", 2023: "runs_exp102/snap1/ManyRx"}
R = {}
for k in range(4):
    te = list(range(8 * k, 8 * k + 8))
    tr = [(r, d) for r in range(32) if r not in te for d in (1, 2)]
    F, y = np.concatenate([U[u] for u in tr]), np.concatenate([YL[u] for u in tr])
    g = np.random.RandomState(113 + k).permutation(len(y))[:int(0.7 * len(y))]
    rd = inv_reader(F[g], y[g], 10)
    del F
    INV = {(r, d): rd(U[r, d]) for r in te for d in (1, 2, 3, 4)}
    for seed, folder in SRC.items():
        fs = [f for f in glob.glob(os.path.join(folder, f"probs_smallP_ManyRx_d64_noaug*_r{k}_s{seed}.npz")) if "_cfobt" not in f]
        fa, fb = [f for f in fs if "_cfob_" not in f], [f for f in fs if "_cfob_" in f]
        assert len(fb) == 1 and len(fa) <= 1, (seed, k, fs)
        B = np.load(fb[0])
        A = np.load(fa[0]) if fa else None
        names = [str(v) for v in B["cond_names"]]
        for ci, (cn, days) in enumerate((("CR", (1, 2)), ("CRD", (3, 4)))):
            m = B["cond"] == names.index(cn)
            order = [(r, d) for r in te for d in days]
            yb = B["label"][m].astype(int)
            assert np.array_equal(yb, np.concatenate([YL[u] for u in order])), ("labels differ", seed, k, cn)
            assert np.array_equal(B["unit"][m].astype(int), np.concatenate([np.full(len(YL[u]), u[0] * 10 + u[1]) for u in order])), ("units differ", seed, k, cn)
            inv, b = np.concatenate([INV[u] for u in order]), lg(B["probs"][m].astype(np.float64))
            acc = lambda v: float(100 * (v.argmax(1) == yb).mean())
            R.setdefault((seed, "INV", ci), []).append(acc(inv))
            R.setdefault((seed, "M", ci), []).append(acc(b))
            for a in WT:
                R.setdefault((seed, f"MF{a}", ci), []).append(acc(b + a * inv))
            if A is not None:
                assert np.array_equal(A["label"][A["cond"] == names.index(cn)].astype(int), yb)
                a_ = lg(A["probs"][A["cond"] == names.index(cn)].astype(np.float64))
                R.setdefault((seed, "B2", ci), []).append(acc(a_))
                R.setdefault((seed, "B2F1.0", ci), []).append(acc(a_ + inv))
g2 = lambda seed, key: (float(np.mean(R[seed, key, 0])), float(np.mean(R[seed, key, 1]))) if (seed, key, 0) in R else None
f2 = lambda v: f"{v[0]:.2f} / {v[1]:.2f}" if v else "—"
L += ["## WiSig ManyRx（4 折平均；CR / CRD）", "", "| 种子 | INV 单独 | B2 | B2 + M6 | (B2 + M6) ⊕ INV，a = 1 | B2 ⊕ INV | a = 0.5 | a = 2 |", "|---|---|---|---|---|---|---|---|"]
for seed in (2024, 2025, 2023):
    L.append(f"| {seed} | {f2(g2(seed, 'INV'))} | {f2(g2(seed, 'B2'))} | {f2(g2(seed, 'M'))} | {f2(g2(seed, 'MF1.0'))} | {f2(g2(seed, 'B2F1.0'))} | {f2(g2(seed, 'MF0.5'))} | {f2(g2(seed, 'MF2.0'))} |")
mb = np.mean([g2(s, "B2") for s in (2024, 2025)], 0)
mf = np.mean([g2(s, "MF1.0") for s in (2024, 2025)], 0)
mm = np.mean([g2(s, "M") for s in (2024, 2025)], 0)
v2 = "成立" if (mf[0] >= mb[0] - 0.5 and mf[1] >= mb[1] - 0.5) else "不成立"
L += ["", f"- 种子 2024、2025 平均：B2 {mb[0]:.2f} / {mb[1]:.2f}，B2 + M6 {mm[0]:.2f} / {mm[1]:.2f}，(B2 + M6) ⊕ INV {mf[0]:.2f} / {mf[1]:.2f}。",
      f"- Q2：合并后 − B2 = {mf[0] - mb[0]:+.2f} / {mf[1] - mb[1]:+.2f} → **{v2}**", "",
      "## 结论（按登记）", "",
      "- " + ("值得做进网络" if (v1 == "成立" and v2 == "成立") else "值得做，但提升比有线小" if (v1 == "部分成立" and v2 == "成立") else "不做")
      + f"（Q1 {v1}，Q2 {v2}）"]
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[L.index("## WiSig ManyRx（4 折平均；CR / CRD）"):]))
