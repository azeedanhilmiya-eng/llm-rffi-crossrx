"""diag103_analyze.py (2026-12-08, diagnostic 103). Joins the per-window conditions of diag103_conditions.py with the per-window
predictions of small_run runs (probs_<tag>.npz: probs, label, unit, cond) and splits the remaining errors by condition.
Rows of a probs file for condition c are the units of c in order (whole units: seen_d34, CR, CRD); labels are asserted equal.
Reference error rate (registered): the same model's error on aligned, snr0 >= 20 dB, non-foreign windows of the same condition.
Excess errors of a group g = n_g x (error rate of g - reference); groups partition the windows:
  foreign | no L-STF | weak | late or truncated | aligned, snr0 < 20 | aligned, snr0 >= 20 (by receiver model).
usage: python3 -E diag103_analyze.py <conditions.npz> <out.md> NAME=DIR:PATTERN ...   (PATTERN with {r} for the fold, e.g.
       "B2+M6=runs_exp102/snap1/ManyRx:probs_smallP_ManyRx_d64_noaug_osup_pk9sr{sr}_cfob_r{r}_s2023.npz")
"""
import os
import sys

import numpy as np

cpath, out = sys.argv[1:3]
SPECS = [s_.split("=", 1) for s_ in sys.argv[3:]]
CONDS = ("seen_same", "seen_d34", "CR", "CRD")
SR = {0: "1-10", 1: "6-40", 2: "3-20", 3: "3-20"}
RX_MODEL = np.array(["N210", "N210", "N210", "N210", "N210", "B210", "N210", "N210", "B210", "N210", "B210", "B210", "B210",
                     "N210", "B210", "B210", "N210", "N210", "N210", "N210", "N210", "N210", "N210", "X310", "X310", "X310",
                     "X310", "X310", "X310", "X310", "X310", "X310"])
STATES = ("aligned", "late", "truncated", "weak", "no L-STF")
C = np.load(cpath)
CU, CL = C["unit"].astype(int), C["label"].astype(int)
start = {}
for i, u in enumerate(CU):
    start.setdefault(int(u), i)
count = {int(u): int(n) for u, n in zip(*np.unique(CU, return_counts=True))}


def joined(name, d, pat):
    """-> dict(cond -> dict of arrays over all folds: correct, state, snr0, foreign, hw, unit)"""
    res = {c: {k: [] for k in ("correct", "state", "snr0", "foreign", "hw", "unit", "pred", "label")} for c in CONDS[1:]}
    for r in range(4):
        p = os.path.join(d, pat.format(r=r, sr=SR[r]))
        Z = np.load(p)
        for ci, c in enumerate(CONDS):
            if c == "seen_same":
                continue
            m = Z["cond"] == ci
            un, lab = Z["unit"][m].astype(int), Z["label"][m].astype(int)
            pred = Z["probs"][m].astype(np.float32).argmax(1)
            idx = []
            pos = 0
            while pos < len(un):
                u = int(un[pos])
                n = count[u]
                assert np.all(un[pos:pos + n] == u), f"{name} fold {r} {c}: unit {u} not contiguous"
                idx.append(np.arange(start[u], start[u] + n))
                pos += n
            idx = np.concatenate(idx)
            assert np.array_equal(CL[idx], lab), f"{name} fold {r} {c}: labels differ from the conditions file: stop"
            R = res[c]
            R["correct"].append(pred == lab), R["pred"].append(pred), R["label"].append(lab)
            R["state"].append(C["state"][idx].astype(int)), R["snr0"].append(C["snr0"][idx]), R["foreign"].append(C["foreign"][idx])
            R["hw"].append(RX_MODEL[CU[idx] // 10]), R["unit"].append(CU[idx])
    return {c: {k: np.concatenate(v) for k, v in R.items()} for c, R in res.items()}


def groups(R):
    f, st, s0, hw = R["foreign"], R["state"], R["snr0"], R["hw"]
    al = (~f) & (st == 0)
    G = [("外来包", f), ("无 L-STF", (~f) & (st == 4)), ("弱（snr0 < 10）", (~f) & (st == 3)),
         ("晚到 / 截断", (~f) & np.isin(st, (1, 2))), ("对齐，snr0 10–20", al & (s0 < 20))]
    G += [(f"对齐，snr0 ≥ 20，{h}", al & (s0 >= 20) & (hw == h)) for h in ("N210", "B210", "X310")]
    return G


L = ["# 诊断 103：按录制条件拆分剩余错误（WiSig ManyRx，种子 2023，4 折合并）", "",
     "参照错误率 = 同一模型在\"对齐、snr0 ≥ 20、非外来包\"窗口上的错误率；超额错误 = n ×（该组错误率 − 参照错误率）。", ""]
ALL = {}
for name, spec in SPECS:
    d, pat = spec.split(":", 1)
    ALL[name] = joined(name, d, pat)
for c in ("CR", "CRD", "seen_d34"):
    L += [f"## {c}", ""]
    head = "| 组 | 窗口占比 | " + " | ".join(f"{n} 准确率 / 占错误 / 超额占错误" for n in ALL) + " |"
    L += [head, "|---" * (2 + len(ALL)) + "|"]
    base = None
    for name, J in ALL.items():
        R = J[c]
        ref = (~R["foreign"]) & (R["state"] == 0) & (R["snr0"] >= 20)
        R["_ref"] = 1 - R["correct"][ref].mean()
        base = R if base is None else base
    for gi, (gname, _) in enumerate(groups(base)):
        cells = []
        for name, J in ALL.items():
            R = J[c]
            g = groups(R)[gi][1]
            E = (~R["correct"]).sum()
            n, e = g.sum(), (~R["correct"][g]).sum()
            exc = n * (e / max(n, 1) - R["_ref"])
            cells.append(f"{100 * (1 - e / max(n, 1)):.1f} / {100 * e / E:.0f} % / {100 * exc / E:+.0f} %")
        L.append(f"| {gname} | {100 * groups(base)[gi][1].mean():.1f} % | " + " | ".join(cells) + " |")
    L.append("| 合计 | 100 % | " + " | ".join(f"{100 * J[c]['correct'].mean():.2f}（参照错误率 {100 * J[c]['_ref']:.2f} %）" for J in ALL.values()) + " |")
    L += ["", "接收机型号 × 窗口状态（非外来包）的准确率，第一个模型：", "", "| 型号 | " + " | ".join(STATES) + " |", "|---" * 6 + "|"]
    R = base
    for h in ("N210", "B210", "X310"):
        row = []
        for s_ in range(5):
            g = (~R["foreign"]) & (R["hw"] == h) & (R["state"] == s_)
            row.append(f"{100 * R['correct'][g].mean():.1f}（{g.sum()}）" if g.sum() else "—")
        L.append(f"| {h} | " + " | ".join(row) + " |")
    L.append("")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
