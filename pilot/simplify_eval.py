"""Exploratory, NOT pre-registered (2026-11-29, user: "我觉得目前模型不够优雅，而且有点混乱。我希望你能梳理一下"):
how much accuracy does each simplification of the full method cost? Inference only, on existing per-packet outputs.
Variants (all relative to the current full method, readings copied from headline_paug.py):
  cur      log pB(x) + 1[mis] log pB(x') + 1[SNR0 < 10 dB] log pP(x)                      (current)
  gate1    P only on windows the detector finds WITHOUT an L-STF run (cls 2) instead of SNR0 < 10 dB
  replace  misaligned (non-exempt) windows: read only the aligned window x' (no second reading of x)
  hardP    gated windows: P alone (B not added)
  noexempt replace, without the transmitter-aware exemption
  clean    replace + gate1 + hardP: "detect -> align -> route", every window read exactly once
  clean_cls  clean with the classification-head B (A2, exp 25; ManyRx seed 2023 only)
Paired bootstrap over test receivers (5000, RandomState(0)), as headline_paug.py. Seed-2023 ManyRx was used to design
the current method; seeds 2024 / 2025 and ManySig use the unaugmented P (P-aug pending, exp 38).
usage (in results/4090): python3 ../../simplify_eval.py
"""
import numpy as np

THR, TAU, FOLDS = 0.5, 10.0, [0, 1, 2, 3]
RUNS = {
    "ManyRx s2023 (P-aug)": ("fsrB/fresh_B_r{r}.npz", "night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz",
                             "night_1124/week_out/fresh/fresh_cls_r{r}.npz"),
    "ManyRx s2024 (old P)": ("fair_1123/s2024/fresh_B_r{r}.npz", "fair_1123/s2024/fresh_p_r{r}.npz", None),
    "ManyRx s2025 (old P)": ("fair_1123/s2025/fresh_B_r{r}.npz", "night_1124/p_s2025/fresh_p_r{r}.npz", None),
    "ManySig s2023 (old P)": ("fair_1123/manysig/fresh_B_r{r}.npz", "fair_1123/manysig/fresh_p_r{r}.npz", None),
    "ManySig s2024 (old P)": ("night_1124/manysig/fresh_B_s2024_r{r}.npz", "fair_1123/manysig/fresh_p_r{r}.npz", None),
    "ManySig s2025 (old P)": ("night_1124/manysig/fresh_B_s2025_r{r}.npz", "fair_1123/manysig/fresh_p_r{r}.npz", None),
}


def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def variants(B, f, Q, st, Bc=None):
    def parts(BB):
        LX = lg(BB[f"{st}_probs"])
        ri = BB[f"{st}_rs_idx"].astype(int)
        LR = np.zeros_like(LX)
        LR[ri] = lg(BB[f"{st}_rs_probs"])
        sh = np.zeros(len(LX), bool)
        sh[ri] = True
        skip = sh & (BB[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
        return LX, LR, sh, skip
    LX, LR, sh, skip = parts(B)
    LP = lsm(Q[f"{st}_logits"])
    snr = B[f"{st}_snr0"] < TAU
    none = B[f"{st}_cls"].astype(int) == 2
    mis = sh & ~skip
    out = {}
    out["cur"] = LX + np.where(mis[:, None], LR, 0) + np.where(snr[:, None], LP, 0)
    out["gate1"] = LX + np.where(mis[:, None], LR, 0) + np.where(none[:, None], LP, 0)
    rep = np.where(mis[:, None], LR, LX)
    out["replace"] = rep + np.where(snr[:, None], LP, 0)
    out["hardP"] = np.where(snr[:, None], LP, LX + np.where(mis[:, None], LR, 0))
    out["noexempt"] = np.where(sh[:, None], LR, LX) + np.where(snr[:, None], LP, 0)
    out["clean"] = np.where(none[:, None], LP, rep)
    passes = dict(cur=1 + mis.mean() + snr.mean(), clean=1.0)
    if Bc is not None:
        LXc, LRc, shc, skipc = parts(Bc)
        misc = shc & ~skipc
        out["clean_cls"] = np.where(none[:, None], LP, np.where(misc[:, None], LRc, LXc))
    return {k: v.argmax(1) for k, v in out.items()}, passes, dict(none=none.mean(), snr=snr.mean(), mis=mis.mean())


def boot(d):
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return 100 * d[:, 1].sum() / d[:, 0].sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


for name, (bp, qp, cp) in RUNS.items():
    print(f"\n== {name}")
    for st in ("CR", "CRD"):
        OK, RX, share = {}, [], []
        for r in FOLDS:
            B, Q = np.load(bp.format(r=r)), np.load(qp.format(r=r))
            Bc = np.load(cp.format(r=r)) if cp else None
            ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
            f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
            if Bc is not None:
                for fld in ("y", "unit", "k"):
                    assert np.array_equal(B[f"{st}_{fld}"], Bc[f"{st}_{fld}"])
            pred, passes, sh_ = variants(B, f, Q, st, Bc)
            y = B[f"{st}_y"].astype(int)
            for k, v in pred.items():
                OK.setdefault(k, []).append(v == y)
            RX.append(r * 100 + B[f"{st}_unit"].astype(int) // 10)
            share.append((sh_, passes))
        rx = np.concatenate(RX)
        us = np.unique(rx)
        cur = np.concatenate(OK["cur"])
        line = []
        for k in OK:
            o = np.concatenate(OK[k])
            acc = np.mean([100 * a.mean() for a in OK[k]])
            if k == "cur":
                line.append(f"cur {acc:.2f}")
                continue
            d = np.array([[(rx == u).sum(), o[rx == u].sum() - cur[rx == u].sum()] for u in us], float)
            g, lo, hi = boot(d)
            line.append(f"{k} {acc:.2f} ({g:+.2f} [{lo:+.2f},{hi:+.2f}])")
        print(f"  {st}: " + " | ".join(line))
        if st == "CR":
            sh_ = {k: np.mean([s[0][k] for s in share]) * 100 for k in ("mis", "snr", "none")}
            ps = np.mean([s[1]["cur"] for s in share])
            print(f"  windows: misaligned read twice {sh_['mis']:.1f} %, SNR0<10 {sh_['snr']:.1f} %, no L-STF {sh_['none']:.1f} %;"
                  f" passes/window current {ps:.2f}, clean 1.00")
