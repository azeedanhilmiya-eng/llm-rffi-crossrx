"""diag111_cfo_evidence_models.py (2026-12-09/10, exploratory planning: model-free, nothing is trained, no criterion).
Question behind "can the switch be built into the model": M6's branch is trained on the window's own CFO plus Gaussian
drift noise of ONE scale tau (the median over devices). Would a branch that sees, for each device, the CFOs that device
actually shows on the OTHER training receivers (an empirical, per-device drift distribution) be better calibrated on new
receivers, i.e. vote confidently for a wrong device less often? CFO-only evidence, uniform prior, three models fitted on
the fold's training units (training receivers x days 1-2) and scored on the fold's test units (CR: days 1-2, CRD: 3-4):
  one tau    N(w; mu_c, tau^2 + s^2), tau^2 = tau_rx^2 + median_c tau_c^2 (dmc_h.fit: what M6's drift noise uses)
  per device N(w; mu_c, tau_rx^2 + tau_c[c]^2 + s^2)
  empirical  mean over the training units k of N(w; m_ck, s^2)           (m_ck = unit median of device c)
s = 0.6 kHz (the estimator's spread on clear windows). Reported per subset: CFO-only accuracy, mean log-likelihood of the
true device, share of windows with a confident (posterior > 0.8) wrong vote / right vote, and the per-device tau_c.
usage: python3 -E diag111_cfo_evidence_models.py <conditions_local.npz> <ManySig.pkl> <out.md>
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cfo_shrink as CS  # noqa: E402
import dmc_h as DH  # noqa: E402

cond_npz, pkl, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
S_MIN, SIG = 3.0, 0.6
L = ["# 诊断 111（探索，不依赖模型）：只看频偏时，三种漂移模型在新接收机上的表现", ""]


def gauss(w, mu, var):
    return np.exp(-0.5 * (w[:, None] - mu[None]) ** 2 / var[None]) / np.sqrt(2 * np.pi * var[None])


def score(name, folds, n_cls):
    """folds: list of (train (w, y, unit), test (w, y)) -> lines"""
    acc = {k: [] for k in ("one", "dev", "emp")}
    tc = []
    for (tw, ty, tu), (w, y) in folds:
        H = DH.fit(tw, ty, tu, n_cls)
        units = np.unique(tu)
        m = np.full((len(units), n_cls), np.nan)
        for a, u in enumerate(units):
            for c in range(n_cls):
                g = tw[(tu == u) & (ty == c)]
                if len(g) >= 5:
                    m[a, c] = np.median(g)
        tau1 = H["tau_rx"] ** 2 + np.median(H["tau_c"]) ** 2
        like = dict(one=gauss(w, H["mu"], np.full(n_cls, tau1 + SIG ** 2)),
                    dev=gauss(w, H["mu"], H["tau_rx"] ** 2 + H["tau_c"] ** 2 + SIG ** 2),
                    emp=np.stack([np.nanmean(np.exp(-0.5 * (w[:, None] - m[None, :, c]) ** 2 / SIG ** 2) / np.sqrt(2 * np.pi * SIG ** 2), 1)
                                  for c in range(n_cls)], 1))
        tc.append(H["tau_c"])
        for k, lk in like.items():
            p = (lk + 1e-300) / (lk + 1e-300).sum(1, keepdims=True)
            top = p.argmax(1)
            conf = p.max(1) > 0.8
            acc[k].append((float((top == y).mean()), float(np.log(p[np.arange(len(y)), y]).mean()),
                           float((conf & (top != y)).mean()), float((conf & (top == y)).mean()), len(y)))
    rows = []
    for k, nm in (("one", "一个 τ（M6 现在）"), ("dev", "每台设备自己的 τ"), ("emp", "经验分布（其他训练接收机上的实际频偏）")):
        a = np.array(acc[k])
        wgt = a[:, 4] / a[:, 4].sum()
        rows.append(f"| {nm} | {100 * (a[:, 0] * wgt).sum():.1f} | {(a[:, 1] * wgt).sum():.3f} | {100 * (a[:, 2] * wgt).sum():.1f} | {100 * (a[:, 3] * wgt).sum():.1f} |")
    tcm = np.median(np.array(tc), 0)
    return [f"## {name}", "", "| 漂移模型 | 只看频偏的准确率 | 真实设备的平均对数后验 | 很有把握却判错的窗口占比 | 很有把握且判对的占比 |", "|---|---|---|---|---|"] + rows + [
        "", "- 各设备的 τ_c（4 折中位数，kHz）：" + "，".join(f"{c}: {v:.2f}" for c, v in enumerate(tcm)) + f"；中位数 {np.median(tcm):.2f}", ""]


# ---------------------------------------------------------------- ManySig
MS_RX = ['1-1', '1-19', '2-1', '2-19', '3-19', '7-7', '7-14', '8-8', '14-7', '18-2', '19-2', '20-1']
DS = pickle.load(open(pkl, "rb"))
zrx = list(DS["rx_list"])
assert sorted(zrx) == sorted(MS_RX)
EI = list(DS["equalized_list"]).index(0)
MW = {}
for ri, nm in enumerate(MS_RX):
    zi = zrx.index(nm)
    for d in (1, 2, 3, 4):
        ws, ys = [], []
        for t in range(6):
            x = np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64)
            w_, s_ = CS.feats(x[:, 0] + 1j * x[:, 1])
            ws.append(w_[s_ >= S_MIN])
            ys.append(np.full(int((s_ >= S_MIN).sum()), t))
        MW[ri, d] = (np.concatenate(ws), np.concatenate(ys))
del DS
for cond, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    folds = []
    for k in range(4):
        te = list(range(3 * k, 3 * k + 3))
        tr = [(r, d) for r in range(12) if r not in te for d in (1, 2)]
        train = (np.concatenate([MW[u][0] for u in tr]), np.concatenate([MW[u][1] for u in tr]),
                 np.concatenate([np.full(len(MW[u][0]), u[0] * 10 + u[1]) for u in tr]))
        test = (np.concatenate([MW[r, d][0] for r in te for d in days]), np.concatenate([MW[r, d][1] for r in te for d in days]))
        folds.append((train, test))
    L += score(f"WiSig ManySig，{cond}（6 台设备，9 台训练接收机）", folds, 6)
# ---------------------------------------------------------------- ManyRx (diagnostic 103's per-window conditions; foreign packets out)
Z = np.load(cond_npz)
U, Y, W, SS = Z["unit"].astype(int), Z["label"].astype(int), Z["w"].astype(float), Z["s"].astype(float)
ok = (SS >= S_MIN) & ~Z["foreign"].astype(bool)
for cond, days in (("CR", (1, 2)), ("CRD", (3, 4))):
    folds = []
    for k in range(4):
        te = list(range(8 * k, 8 * k + 8))
        mtr = ok & ~np.isin(U // 10, te) & np.isin(U % 10, (1, 2))
        mte = ok & np.isin(U // 10, te) & np.isin(U % 10, days)
        folds.append(((W[mtr], Y[mtr], U[mtr]), (W[mte], Y[mte])))
    L += score(f"WiSig ManyRx，{cond}（10 台设备，24 台训练接收机）", folds, 10)
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
