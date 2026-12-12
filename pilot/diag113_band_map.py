"""diag113_band_map.py (2026-12-10, exploratory, model-free: no network, no criterion; user "深入到每个token的经历").
What does each of the backbone's 31 input tokens carry, and does it survive a change of receiver?
A token of TinyB is a linear map of 16 neighbouring bins of the window's 256-bin spectrum (stride 8: token j = bins
8j..8j+15, 1.56 MHz). Per token, features that do not depend on the carrier phase or on the window's timing:
  16 log-magnitudes minus their mean (shape inside the band), the band's level against the in-band mean, and the phase
  second differences of neighbouring bins (cos, sin; 14 pairs).
One linear discriminant (LDA, ridge) per token, trained on the training receivers; accuracy on held-out windows of the
training receivers ("same") and on the test receivers ("new"). Then three readouts of all tokens:
  joint  one LDA on all tokens' features together (the model's "pool, then one head" in spirit);
  sum    the tokens' log-posteriors added (every band votes on its own);
  top-k  the same with only the k tokens whose own evidence is strongest in that window.
Data: WiSig ManySig (4 folds, 9 training receivers, days 1-2; new = the 3 test receivers, days 1-2 and 3-4) and WiFi_RFFI
wired (one training receiver, authors' split with seed 0; new = the other 4 receivers), raw and with the CFO removed.
usage: python3 -E diag113_band_map.py <ManySig.pkl> <wifirffi 20240517 npz> <out.md>
"""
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


def feats(z):
    """complex windows (n, 256) -> (n, 31, 45) phase- and timing-free band features"""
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
    W = np.linalg.solve(S, mu.T)                      # (p, C)
    return W, -0.5 * (mu * W.T).sum(1)


def lda_logp(X, m):
    s = X @ m[0] + m[1]
    s = s - s.max(1, keepdims=True)
    return s - np.log(np.exp(s).sum(1, keepdims=True))


def study(train, sets, n_cls):
    """train (F, y); sets {name: (F, y)} -> dict of per-token accuracies and readouts"""
    Ftr, ytr = train
    models = [lda_fit(Ftr[:, j], ytr, n_cls) for j in range(NT)]
    joint = lda_fit(Ftr.reshape(len(Ftr), -1), ytr, n_cls, ridge=5e-2)
    res = {}
    for name, (F, y) in sets.items():
        LP = np.stack([lda_logp(F[:, j], models[j]) for j in range(NT)], 1)      # (n, 31, C)
        tok = (LP.argmax(2) == y[:, None]).mean(0) * 100
        conf = LP.max(2)                                                         # each token's own top log-posterior
        order = np.argsort(-conf, 1)
        LJ = lda_logp(F.reshape(len(F), -1), joint)
        r = dict(tok=tok, joint=float(100 * (LJ.argmax(1) == y).mean()), sum=float(100 * (LP.sum(1).argmax(1) == y).mean()),
                 fused=float(100 * ((LJ + LP.mean(1)).argmax(1) == y).mean()))   # added after the first look: both readouts together
        for k in (4, 8, 16):
            sel = np.take_along_axis(LP, order[:, :k, None], 1)
            r[f"top{k}"] = float(100 * (sel.sum(1).argmax(1) == y).mean())
        res[name] = r
    return res


def avg(rs):
    names = rs[0].keys()
    return {n: {k: (np.mean([r[n][k] for r in rs], 0) if k == "tok" else float(np.mean([r[n][k] for r in rs]))) for k in rs[0][n]} for n in names}


def report(title, R, cols):
    L = [f"## {title}", "", "| 读出方式 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for k, nm in (("joint", "全部 token 放在一起，一个分类器"), ("sum", "每个 token 各自判断，对数后验相加"), ("fused", "两种读出相加（各 token 的平均 + 合在一起的）"), ("top16", "同上，只用最有把握的 16 个"),
                  ("top8", "同上，只用最有把握的 8 个"), ("top4", "同上，只用最有把握的 4 个")):
        L.append(f"| {nm} | " + " | ".join(f"{R[c][k]:.1f}" for c in cols) + " |")
    L += ["", "单个 token 的准确率（token 0–30，对应 −12.5 到 +12.5 MHz；信号占 token 6–24 左右）：", "",
          "| token | 中心频率（MHz） | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for j in range(NT):
        L.append(f"| {j} | {(8 * j + 8 - 128) * 25 / 256:+.1f} | " + " | ".join(f"{R[c]['tok'][j]:.1f}" for c in cols) + " |")
    grp = {"带外（0–4、26–30）": [0, 1, 2, 3, 4, 26, 27, 28, 29, 30], "带边（5–7、23–25）": [5, 6, 7, 23, 24, 25], "带内（8–22）": list(range(8, 23)), "直流附近（14–16）": [14, 15, 16]}
    L += ["", "分组平均：", "", "| 位置 | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for g, idx in grp.items():
        L.append(f"| {g} | " + " | ".join(f"{R[c]['tok'][idx].mean():.1f}" for c in cols) + " |")
    return L + [""]


OUT = ["# 诊断 113（探索，不用网络）：每个 token 带了什么，换接收机后还在不在", ""]
# ---------------------------------------------------------------- WiSig ManySig
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(pkl, "rb"))
zrx = list(DS["rx_list"])
EI = list(DS["equalized_list"]).index(0)
U = {}
for ri, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
    for d in (1, 2, 3, 4):
        fs, ys = [], []
        for t in range(6):
            x = np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64)
            fs.append(feats(x[:, 0] + 1j * x[:, 1]))
            ys.append(np.full(len(x), t))
        U[ri, d] = (np.concatenate(fs), np.concatenate(ys))
del DS
rs = []
for k in range(4):
    te = list(range(3 * k, 3 * k + 3))
    F = np.concatenate([U[r, d][0] for r in range(12) if r not in te for d in (1, 2)])
    y = np.concatenate([U[r, d][1] for r in range(12) if r not in te for d in (1, 2)])
    g = np.random.RandomState(113 + k).permutation(len(y))
    tr, va = g[:int(0.7 * len(y))], g[int(0.7 * len(y)):]
    cat = lambda days: (np.concatenate([U[r, d][0] for r in te for d in days]), np.concatenate([U[r, d][1] for r in te for d in days]))
    rs.append(study((F[tr], y[tr]), {"训练接收机（留出窗口）": (F[va], y[va]), "新接收机，同两天": cat((1, 2)), "新接收机，后两天": cat((3, 4))}, 6))
OUT += report("WiSig ManySig（6 台设备，9 台训练接收机，4 折平均）", avg(rs), ["训练接收机（留出窗口）", "新接收机，同两天", "新接收机，后两天"])


# ---------------------------------------------------------------- WiFi_RFFI wired
def perm(n, seed=0):
    i = list(range(n))
    random.seed(seed)
    random.shuffle(i)
    return np.array(i)


Zf = np.load(npz)
X, RX, DEV, IDX = Zf["x"], Zf["rx"].astype(int), Zf["dev"].astype(int), Zf["idx"].astype(int)
DEVS = [4, 5, 6, 7, 8, 10, 11, 12, 13, 14]
CELL = {}
for mode in ("raw", "cfr"):
    C = {}
    for r in range(1, 6):
        for ci, dv in enumerate(DEVS):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]
            sel = sel[np.argsort(IDX[sel], kind="stable")]
            z = X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64)
            if mode == "cfr":
                w, _ = CS.feats(z)
                z = CS.derotate(z, w)
            C[r, ci] = (feats(z), perm(len(sel)))
    rs = []
    for r in range(1, 6):
        tr = (np.concatenate([C[r, ci][0][C[r, ci][1][:300]] for ci in range(10)]), np.repeat(np.arange(10), 300))
        same = (np.concatenate([C[r, ci][0][C[r, ci][1][400:]] for ci in range(10)]), np.repeat(np.arange(10), 100))
        new = (np.concatenate([C[t, ci][0][C[t, ci][1][50:]] for t in range(1, 6) if t != r for ci in range(10)]),
               np.concatenate([np.full(450, ci) for t in range(1, 6) if t != r for ci in range(10)]))
        per = {f"rx{t}": (np.concatenate([C[t, ci][0][C[t, ci][1][50:]] for ci in range(10)]), np.repeat(np.arange(10), 450)) for t in range(1, 6) if t != r}
        rr = study(tr, dict({"训练接收机（留出窗口）": same, "新接收机": new}, **per), 10)
        for t in range(1, 6):
            if t != r:
                CELL[mode, r, t] = {k: rr[f"rx{t}"][k] for k in ("joint", "sum", "fused")}
        rs.append({k: rr[k] for k in ("训练接收机（留出窗口）", "新接收机")})
    OUT += report(f"WiFi_RFFI 有线（10 台设备，一台训练接收机，5 台轮流平均；{'原始输入' if mode == 'raw' else '先去频偏'}）", avg(rs), ["训练接收机（留出窗口）", "新接收机"])
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
OUT += ["## WiFi_RFFI 有线：按格子（种子 0 的划分）", "", "| 输入 | 读出 | 20 格 | 图 8 的 8 格 |", "|---|---|---|---|"]
for mode, mn in (("raw", "原始输入"), ("cfr", "先去频偏")):
    for k, kn in (("joint", "合在一起"), ("sum", "各 token 相加"), ("fused", "两种相加")):
        c20 = np.mean([CELL[mode, r, t][k] for r in range(1, 6) for t in range(1, 6) if t != r])
        c8 = np.mean([CELL[mode, r, t][k] for r, t in FIG8])
        OUT.append(f"| {mn} | {kn} | {c20:.2f} | {c8:.2f} |")
OUT.append("")
open(out, "w", encoding="utf-8").write("\n".join(OUT) + "\n")
print("\n".join(OUT))
