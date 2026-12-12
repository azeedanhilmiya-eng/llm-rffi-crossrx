"""exp110_b2m7_table.py (2026-12-10; reported only, after the fact; user: "你觉得b2加m7可以吗，直接不要m6了").
The frozen M7 (m7_inv.py) next to the raw-input B2 (no CFO handling in the network) on WiFi_RFFI, beside the columns that
already exist. Nothing is tuned; the scenarios were all used before for M7 (wired: design data; corridor, office,
corridor -> office: once, diagnostic 115), so none of this is a blind test.
Raw-input B2 predictions: wired = experiment 108's single-receiver runs (x8w, downloaded 2026-12-10, same protocol as the
authors': the JSONs' protocol line and n_train = 3000); corridor / office = experiment 106. CFO-removal-only B2: accuracies
from experiment 108's JSONs (x8w / x8c / x8o, _cfr).
usage: python3 exp110_b2m7_table.py <wifi npz dir> <dir with the 25 wired raw probs> <exp110_m7.json>   (from pilot/baselines_run)
"""
import json, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402
N, WRAW, J110 = sys.argv[1:4]
R110 = json.load(open(J110))["wifi"]
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
CROSS = [(r, t) for r in range(1, 6) for t in range(1, 6) if r != t]


def perm(n, s):
    i = list(range(n)); random.seed(s); random.shuffle(i); return np.array(i)


def cells(path, devs):
    Z = np.load(path); X, RX, DEV, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int); C = {}
    for r in range(1, 6):
        for ci, dv in enumerate(devs):
            sel = np.nonzero((RX == r) & (DEV == dv))[0]; sel = sel[np.argsort(IDX[sel], kind="stable")]
            C[r, ci] = M7.band_features(X[sel, :, 0].astype(np.float64) + 1j * X[sel, :, 1].astype(np.float64))
    return C


def part(C, r, nd, s, train):
    F = []
    for ci in range(nd):
        n = len(C[r, ci]); p = perm(n, s)
        F.append(C[r, ci][p[:round(n * 0.6)] if train else p[round(n * 0.1):round(n * 0.1) + round(n * 0.9)]])
    return np.concatenate(F), np.concatenate([np.full(len(f), ci) for ci, f in enumerate(F)])


def ev(Ctr, Cte, nd, pats, key, same):
    out = {k: {} for k in list(pats) + ["M7"]}
    for s in range(5):
        for r in range(1, 6):
            m = M7.fit(*part(Ctr, r, nd, s, True), nd)
            Z = {k: np.load(p.format(r=r, s=s)) for k, p in pats.items()}
            for t in range(1, 6):
                if same and t == r:
                    continue
                F, y = part(Cte, t, nd, s, False); e = M7.evidence(F, m)
                out["M7"].setdefault((r, t), []).append((100 * (e.argmax(1) == y).mean(),) * 2)
                for k, z in Z.items():
                    assert np.array_equal(z[f"y_{key}{t}"].astype(int), y), ("labels differ", k, r, s, t)
                    p = z[f"{key}{t}"].astype(np.float64)
                    out[k].setdefault((r, t), []).append((100 * (p.argmax(1) == y).mean(), 100 * (M7.fuse(p, e).argmax(1) == y).mean()))
    return out


def jacc(pre, suf, cl):
    a = {}
    for r in range(1, 6):
        for s in range(5):
            j = json.load(open(f"runs_exp108/wifi/{pre}_P_tr{r}_pk9sr3-20_osup{suf}_s{s}.json"))
            for t in range(1, 6):
                if t != r:
                    a.setdefault((r, t), []).append(j["results"][str(t)]["acc"])
    return float(np.mean([np.mean(a[c]) for c in cl]))


cm = lambda o, cl: np.mean([np.mean(o[c], 0) for c in cl], 0)
D8, D10w, D10o = [1, 6, 7, 8, 9, 12, 13, 14], [4, 5, 6, 7, 8, 10, 11, 12, 13, 14], [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]
rows = []
W = cells(f"{N}/wifirffi_20240517_w256_first500.npz", D10w)
o = ev(W, W, 10, {"raw": WRAW + "/probs_x8w_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "m6": "runs_exp102/exp102w/probs_wr_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz",
                  "cfr": "runs_exp88/runs/exp88/probs_wr_P_tr{r}_pk9sr3-20_osup_cfr_s{s}.npz"}, "rx", True)
# the saved probabilities are float16: a window whose two largest values round to the same number can flip (4 of the 125
# cells differ from the JSON by 1-2 windows of 4,500); the 8-cell mean must agree within 0.01
assert abs(cm(o["raw"], FIG8)[0] - jacc("x8w", "", FIG8)) < 0.01, "the downloaded wired raw predictions do not reproduce experiment 108's accuracies"
rows.append(("有线 8 格", o, FIG8, "wired", jacc("x8w", "_cfr", FIG8))); rows.append(("有线 20 格", o, CROSS, "wired", jacc("x8w", "_cfr", CROSS)))
del W
WC = cells(f"{N}/wifirffi_20251109_w256_first500.npz", D8); WO8 = cells(f"{N}/wifirffi_20240609_w256_first500.npz", D8)
PC = {"raw": "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "m6": "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz"}
o = ev(WC, WC, 8, PC, "rx", True)
rows.append(("走廊 8 格", o, FIG8, "corridor", jacc("x8c", "_cfr", FIG8))); rows.append(("走廊 20 格", o, CROSS, "corridor", jacc("x8c", "_cfr", CROSS)))
ox = ev(WC, WO8, 8, PC, "x_rx", False)
del WC, WO8
WO = cells(f"{N}/wifirffi_20240609_w256_first500.npz", D10o)
o = ev(WO, WO, 10, {"raw": "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_s{s}.npz", "m6": "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_cfob_s{s}.npz"}, "rx", True)
rows.append(("办公室 8 格", o, FIG8, "office", jacc("x8o", "_cfr", FIG8))); rows.append(("办公室 20 格", o, CROSS, "office", jacc("x8o", "_cfr", CROSS)))
rows.append(("走廊 → 办公室 20 格", ox, CROSS, "corridor_to_office", None))
print("| 检验 | B2（原始输入） | B2 只去频偏 | M7 单独 | B2 + M7 | B2 + M6 | B2 + M6 + M7 | 再加 M6 多出 |\n|---|---|---|---|---|---|---|---|")
for nm, o, cl, sc, cfr in rows:
    r0, r1, m7 = cm(o["raw"], cl), cm(o["m6"], cl), cm(o["M7"], cl)[0]
    ref = float(np.mean([R110[sc][f"{c[0]}{c[1]}"]["net+M7"] for c in cl]))
    assert abs(ref - r1[1]) < 1e-6 and abs(float(np.mean([R110[sc][f"{c[0]}{c[1]}"]["M7_alone"] for c in cl])) - m7) < 1e-6, ("differs from experiment 110", nm)
    print(f"| {nm} | {r0[0]:.2f} | {'—' if cfr is None else f'{cfr:.2f}'} | {m7:.2f} | {r0[1]:.2f} | {r1[0]:.2f} | {r1[1]:.2f} | {r1[1] - r0[1]:+.2f} |")
o = rows[0][1]
if "cfr" in o:
    for nm, cl in (("有线 8 格", FIG8), ("有线 20 格", CROSS)):
        v = cm(o["cfr"], cl)
        print(f"- {nm}，B2 只去频偏（实验 88 的预测）：{v[0]:.2f}；旁边加 M7：{v[1]:.2f}")
