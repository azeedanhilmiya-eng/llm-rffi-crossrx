"""diag117_fusion_harm.py (2026-12-10; exploratory, after the fact; no criterion; user: "这几个缺点怎么办").
Why does the raw-input network help the fusion on some WiFi_RFFI scenarios and hurt it on others? Per scenario (single
training receiver, 5 seeds, the 8 cells testing Rx1 and Rx3), with the frozen M7 and the raw-input B2:
  help  = windows M7 alone gets wrong and B2 + M7 gets right;  harm = M7 alone right, B2 + M7 wrong;
  the network's own accuracy and its confidence (max softmax) on its wrong predictions; share of confidently wrong
  (max softmax >= 0.99) among all windows; same for M7 (max of its renormalised evidence).
usage: python3 -E diag117_fusion_harm.py <wifi npz dir> <exp112 results dir> <out.md>
"""
import os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m7_inv as M7  # noqa: E402
N, D112, out = sys.argv[1:4]
assert not os.path.exists(out)
FIG8 = [(2, 1), (3, 1), (4, 1), (5, 1), (1, 3), (2, 3), (4, 3), (5, 3)]
D8, D10w, D10o = [1, 6, 7, 8, 9, 12, 13, 14], [4, 5, 6, 7, 8, 10, 11, 12, 13, 14], [1, 2, 3, 6, 7, 8, 9, 12, 13, 14]
def perm(n, s):
    i = list(range(n)); random.seed(s); random.shuffle(i); return np.array(i)
def cells(day, devs):
    Z = np.load(os.path.join(N, f"wifirffi_{day}_w256_first500.npz")); X, RX, DEV, IDX = Z["x"], Z["rx"].astype(int), Z["dev"].astype(int), Z["idx"].astype(int); C = {}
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
SC = [("有线", "20240517", D10w, "runs_exp108/wifi/probs_x8w_P_tr{r}_pk9sr3-20_osup_s{s}.npz"),
      ("走廊", "20251109", D8, "runs_exp106/corridor/probs_wc_P_tr{r}_pk9sr3-20_osup_s{s}.npz"),
      ("办公室视距", "20240609", D10o, "runs_exp106/office/probs_wo_P_tr{r}_pk9sr3-20_osup_s{s}.npz"),
      ("办公室非视距（盲测）", "20240611", D10o, D112 + "/wn/probs_wn_P_tr{r}_pk9sr3-20_osup_s{s}.npz"),
      ("办公室移动（盲测）", "20240617", D10o, D112 + "/wm/probs_wm_P_tr{r}_pk9sr3-20_osup_s{s}.npz")]
L = ["# 诊断 117（探索，事后）：网络在融合里什么时候帮忙、什么时候拖累（8 格，5 个种子合并）", "",
     "| 场景 | 网络单独 | M7 单独 | 融合 | 网络救回 | 网络拖累 | 网络错时的置信度中位数 | 网络 ≥ 0.99 且错的比例 | M7 ≥ 0.99 且错的比例 |", "|---|---|---|---|---|---|---|---|---|"]
for nm, day, devs, pat in SC:
    C = cells(day, devs); nd = len(devs)
    st = dict(n=0, net=0, m7=0, fu=0, help=0, harm=0, conf_wrong=[], net_cw=0, m7_cw=0)
    for s in range(5):
        for r in range(1, 6):
            m = M7.fit(*part(C, r, nd, s, True), nd)
            z = np.load(pat.format(r=r, s=s))
            for t in (1, 3):
                if t == r:
                    continue
                F, y = part(C, t, nd, s, False)
                assert np.array_equal(z[f"y_rx{t}"].astype(int), y)
                p = z[f"rx{t}"].astype(np.float64); ev = M7.evidence(F, m)
                pn, pm, pf = p.argmax(1), ev.argmax(1), M7.fuse(p, ev).argmax(1)
                st["n"] += len(y); st["net"] += int((pn == y).sum()); st["m7"] += int((pm == y).sum()); st["fu"] += int((pf == y).sum())
                st["help"] += int(((pm != y) & (pf == y)).sum()); st["harm"] += int(((pm == y) & (pf != y)).sum())
                st["conf_wrong"].append(p.max(1)[pn != y])
                st["net_cw"] += int(((p.max(1) >= 0.99) & (pn != y)).sum()); st["m7_cw"] += int(((np.exp(ev).max(1) >= 0.99) & (pm != y)).sum())
    n = st["n"]; cw = np.concatenate(st["conf_wrong"])
    L.append(f"| {nm} | {100 * st['net'] / n:.2f} | {100 * st['m7'] / n:.2f} | {100 * st['fu'] / n:.2f} | {100 * st['help'] / n:.2f} % | {100 * st['harm'] / n:.2f} % | {np.median(cw):.3f} | {100 * st['net_cw'] / n:.2f} % | {100 * st['m7_cw'] / n:.2f} % |")
    print(L[-1], flush=True)
open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
