"""exp102_summary.py (2026-12-08): experiment 102 (M6, drift-marginalised CFO branch) on WiSig ManyRx seed 2023, against the
registered criteria (千问实验记录.md, 实验 102 事先登记):
  adoption (WiSig part): B2 + M6 4-fold mean CR >= 93.11 and CRD >= 92.41; "improves": >= 93.61 / 92.91 (original B2).
Ablation: shrinkage-only backbones (fold 0: experiment 96; folds 1-3: experiment 102's shrink/). Per-transmitter CRD from the
probs files (labels in the files; original B2 / B0 per transmitter only if their probs are given).
usage: python3 -E exp102_summary.py <exp102 dir> <exp96 ManyRx dir> [<exp80w ManyRx dir with the original probs>]
"""
import json
import os
import sys

import numpy as np

d102, d96 = sys.argv[1:3]
d80 = sys.argv[3] if len(sys.argv) > 3 else None
CONDS = ("seen_same", "seen_d34", "CR", "CRD")
ORIGF = {"B0": [(93.42, 91.22), (85.69, 86.22), (93.71, 90.84), (89.68, 84.07)],
         "B2": [(96.10, 95.03), (87.30, 89.94), (97.46, 97.30), (93.60, 89.39)]}
SR = {0: "1-10", 1: "6-40", 2: "3-20", 3: "3-20"}


def nm(arm, r, extra=""):
    return (f"smallP_ManyRx_d64_noaug_osup_pk9sr{SR[r]}{extra}_r{r}_s2023" if arm == "B2"
            else f"smallT_ManyRx_d64_noaug{extra}_r{r}_s2023")


def path(kind, arm, r):
    if kind == "M6":
        return os.path.join(d102, "ManyRx", nm(arm, r, "_cfob") + ".json")
    if kind == "shrink":
        return os.path.join(d96 if r == 0 else os.path.join(d102, "shrink"), nm(arm, r) + ".json")
    return os.path.join(d80, nm(arm, r) + ".json") if d80 else ""


def cond(p):
    return list(json.load(open(p))["res"].values())[0]["cond"] if p and os.path.exists(p) else None


def per_tx(p, c):
    q = os.path.join(os.path.dirname(p), "probs_" + os.path.basename(p)[:-5] + ".npz") if p else ""
    if not q or not os.path.exists(q):
        return None
    Z = np.load(q)
    m = Z["cond"] == CONDS.index(c)
    y, pr = Z["label"][m].astype(int), Z["probs"][m].astype(np.float32).argmax(1)
    return np.array([100 * np.mean(pr[y == k] == k) for k in range(10)])


L = ["# 实验 102：频偏分支 M6（WiSig ManyRx，种子 2023）", ""]
for arm in ("B0", "B2"):
    L += [f"## {arm}", "", "| 折 | 原来 CR / CRD | 收缩骨干 CR / CRD | + M6 CR / CRD | + M6 seen_same / seen_d34 | M6 最好轮次 | M6 初值核对 |",
          "|---|---|---|---|---|---|---|"]
    M, S, O = [], [], []
    for r in range(4):
        cm, cs = cond(path("M6", arm, r)), cond(path("shrink", arm, r))
        o = ORIGF[arm][r]
        jm = json.load(open(path("M6", arm, r))) if cm else None
        f = lambda c_, k: "—" if c_ is None else f"{c_[k]['overall']['all']:.2f}"
        L.append(f"| {r} | {o[0]:.2f} / {o[1]:.2f} | {f(cs, 'CR')} / {f(cs, 'CRD')} | {f(cm, 'CR')} / {f(cm, 'CRD')} | "
                 f"{f(cm, 'seen_same')} / {f(cm, 'seen_d34')} | {jm['best_epoch'] if jm else '—'} | "
                 f"{jm['selfcheck']['exp102']['init_vs_backbone']:.1e} |" if jm else
                 f"| {r} | {o[0]:.2f} / {o[1]:.2f} | {f(cs, 'CR')} / {f(cs, 'CRD')} | — | — | — | — |")
        if cm:
            M.append((cm["CR"]["overall"]["all"], cm["CRD"]["overall"]["all"]))
            O.append(o)
            if cs:
                S.append((cs["CR"]["overall"]["all"], cs["CRD"]["overall"]["all"]))
    if M:
        m, o = np.mean(M, 0), np.mean(O, 0)
        L += ["", f"{len(M)} 折平均：原来 {o[0]:.2f} / {o[1]:.2f}；+ M6 {m[0]:.2f} / {m[1]:.2f}（差 {m[0] - o[0]:+.2f} / {m[1] - o[1]:+.2f}）"
              + (f"；收缩骨干 {np.mean(S, 0)[0]:.2f} / {np.mean(S, 0)[1]:.2f}（{len(S)} 折）" if S else "")]
        if arm == "B2" and len(M) == 4:
            ok = m[0] >= 93.11 and m[1] >= 92.41
            up = m[0] >= 93.61 and m[1] >= 92.91
            L += [f"采用判据（WiSig 部分，CR ≥ 93.11、CRD ≥ 92.41）：{'满足' if ok else '不满足'}；"
                  f"\"比原 B2 涨\"（≥ 93.61 / 92.91）：{'是' if up else '否'}"]
    for c in ("CR", "CRD"):
        rows = {}
        for kind in ("orig", "shrink", "M6"):
            v = [per_tx(path(kind, arm, r), c) for r in range(4)]
            if all(x is not None for x in v):
                rows[kind] = np.mean(v, 0)
        if rows:
            L += ["", f"{arm} {c} 逐发射机（4 折平均）：", "", "| 发射机 | " + " | ".join(rows) + " |", "|---" * (len(rows) + 1) + "|"]
            for k in range(10):
                L.append(f"| {k} | " + " | ".join(f"{rows[x][k]:.1f}" for x in rows) + " |")
    L.append("")
print("\n".join(L))
