"""Experiment 16 report (pre-registered in 千问实验记录.md): frame-structure reading with the plain frequency LLM B.
Per packet: normal -> B; shifted (resync cls 1) -> B x B(re-synchronised); flagged (L-STF periodicity SNR < 10 dB) ->
x P; both -> B x B_rs x P. Inputs: fresh_B_r<r>.npz (qwen_lm_v11 --stage fresh on B), fresh_p_r<r>.npz (P, experiment
12), and the KD per-packet files for the comparison. usage: python3 fsr_report.py B_DIR P_DIR KD_DIR"""
import sys
import numpy as np
BD, PD, KD = sys.argv[1:4]
lg = lambda p: np.log(np.maximum(p.astype(float), 1e-30))
def lsm(z):
    z = z - z.max(1, keepdims=True); return z - np.log(np.exp(z).sum(1, keepdims=True))
SETS = ("seen_same", "seen_d34", "CR", "CRD", "CRf", "CRDf")
acc, per_rx = {}, {}
for r in range(4):
    b = np.load(f"{BD}/fresh_B_r{r}.npz"); p = np.load(f"{PD}/fresh_p_r{r}.npz")
    kz = np.load(f"{KD}/probs_lm_freq_sft_selacc_kd_r{r}_s2023.npz")
    for s in SETS:
        y = b[f"{s}_y"].astype(int)
        for f in ("y", "unit", "k"):
            assert np.array_equal(b[f"{s}_{f}"], p[f"{s}_{f}"]), (r, s, f)
        LB, LP = lg(b[f"{s}_probs"]), lsm(p[f"{s}_logits"].astype(float))
        ri = b[f"{s}_rs_idx"].astype(int); LR = np.zeros_like(LB); LR[ri] = lg(b[f"{s}_rs_probs"])
        sh = np.zeros(len(y), bool); sh[ri] = True
        fl = b[f"{s}_snr0"] < 10
        R = {"B": LB, "B+2": LB + np.where(sh[:, None], LR, 0), "B+3": LB + np.where(fl[:, None], LP, 0)}
        R["B+2+3"] = LB + np.where(sh[:, None], LR, 0) + np.where(fl[:, None], LP, 0)
        if s in ("seen_same", "seen_d34", "CR", "CRD"):
            m = kz["cond"] == list(kz["cond_names"]).index(s)
            assert np.array_equal(kz["label"][m].astype(int), y)
            R["KD"] = lg(kz["probs"][m])
        rx = b[f"{s}_unit"].astype(int) // 10
        for k, L in R.items():
            ok = L.argmax(1) == y
            acc.setdefault((s, k), []).append(100 * ok.mean())
            for q in np.unique(rx):
                per_rx.setdefault((s, k), []).append((r, q, int((rx == q).sum()), int(ok[rx == q].sum())))
def boot(s, a, b_, n=5000):
    A = {(x[0], x[1]): x for x in per_rx[(s, a)]}; Bx = {(x[0], x[1]): x for x in per_rx[(s, b_)]}
    keys = sorted(A); d = np.array([[A[k][2], A[k][3] - Bx[k][3]] for k in keys], float)
    g = 100 * d[:, 1].sum() / d[:, 0].sum(); rs = np.random.RandomState(0); bs = []
    for _ in range(n):
        i = rs.randint(0, len(d), len(d)); bs.append(100 * d[i, 1].sum() / d[i, 0].sum())
    return g, np.percentile(bs, 2.5), np.percentile(bs, 97.5), int((d[:, 1] > 0).sum()), int((d[:, 1] < 0).sum())
print("4-fold mean accuracy (per fold in brackets)")
for s in SETS:
    for k in ("B", "B+2", "B+3", "B+2+3", "KD"):
        if (s, k) in acc:
            v = acc[(s, k)]; print(f"  {s:9s} {k:6s} {np.mean(v):6.2f}  (" + " / ".join(f"{x:.2f}" for x in v) + ")")
print("paired by test receiver (32 rx; pooled): gain, 95% CI, rx better / worse")
for s in ("CR", "CRD", "CRf", "CRDf"):
    for a, b_ in (("B+2+3", "B"), ("B+2+3", "KD")):
        if (s, b_) in per_rx:
            g, lo, hi, nb, nw = boot(s, a, b_); print(f"  {s:4s} {a} - {b_}: {g:+.2f} [{lo:+.2f}, {hi:+.2f}]  {nb} better / {nw} worse")
