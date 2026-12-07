"""Experiment 39 evaluation (2026-11-29, written while experiment 38 was still running and before any experiment-39
output existed; pre-registered in 千问实验记录.md). Unified spectral reader U (qwen_run_v6.py --input freq: P's
architecture on B's centred-FFT input) in place of the generative spectral reader B inside the clean reading.
  clean(R) = every window read once: no L-STF run (cls 2) -> P-aug alone; misaligned and not exempt -> R on the aligned
  window only; else R on the window. exp38_eval.py's clean(), copied unchanged; R = B or U, the partner is always the
  SAME seed's P-aug (ManyRx s2023 = experiment 33, the others = experiment 38). f_t = late share of transmitter t on the
  validation split of the training receivers (detector fields, identical in U's and B's files: checked here again).
Criterion (registered, non-inferiority): clean(U) - clean(B) on ManyRx, seeds 2023-2025; per test receiver the
  packet-count difference is averaged over the 3 seeds, then a paired bootstrap over the 32 test receivers (5000
  resamples, RandomState(0)). PASS iff the lower end of the 95 % interval is above -0.5 points on BOTH CR and CRD.
  U = the validation-loss-best state (fresh_u_lossbest_*). PASS -> main method = clean(U), J1c / J2c re-reported with
  clean(U) (computed below in any case, verdicts printed only when the criterion passes); FAIL -> clean(B) stays.
Report only: U alone (as read) CR / CRD; the same comparison on ManySig (12 receivers); the validation-accuracy-best
  state of the same runs (fresh_u_accbest_*); clean(U) - clean(B) per seed.
usage (in results/4090): python3 ../../exp39_eval.py --out night_1130/exp39_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--U", default="night_1130/exp39/fresh/fresh_u_{sel}_{ds}_s{s}_r{r}.npz", help="fresh_u.py outputs")
ap.add_argument("--Q", default="night_1129/exp38/fresh/fresh_paug_{ds}_s{s}_r{r}.npz", help="exp-38 P-aug outputs")
ap.add_argument("--datasets", nargs="+", default=["ManyRx", "ManySig"])
ap.add_argument("--out", required=True)
a = ap.parse_args()
# 11-30 amendment (user, before any experiment-39 test output was downloaded or read): margin -0.5 -> -1.0, because
# seed-vs-seed noise of the same method (noise_floor_explore.py) makes -0.5 fail about half the time even when U = B.
# The originally registered margin is still evaluated and printed (MARGIN0).
THR, FOLDS, SEEDS, MARGIN, MARGIN0 = 0.5, [0, 1, 2, 3], [2023, 2024, 2025], -1.0, -0.5
BLS = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}
PATHS = {   # exp38_eval.py's table (B, baselines, P-aug of experiment 33)
    ("ManyRx", 2023): dict(B="fsrB/fresh_B_r{r}.npz", BL="night_1124/manyrx_s2023/{m}_s2023_r{r}.npz",
                           Q="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz"),
    ("ManyRx", 2024): dict(B="fair_1123/s2024/fresh_B_r{r}.npz", BL="fair_1123/s2024/{m}_s2024_r{r}.npz"),
    ("ManyRx", 2025): dict(B="fair_1123/s2025/fresh_B_r{r}.npz", BL="fair_1123/s2025/{m}_s2025_r{r}.npz"),
    ("ManySig", 2023): dict(B="fair_1123/manysig/fresh_B_r{r}.npz", BL="fair_1123/manysig/{m}_s2023_r{r}.npz"),
    ("ManySig", 2024): dict(B="night_1124/manysig/fresh_B_s2024_r{r}.npz", BL="night_1124/manysig/{m}_s2024_r{r}.npz"),
    ("ManySig", 2025): dict(B="night_1124/manysig/fresh_B_s2025_r{r}.npz", BL="night_1124/manysig/{m}_s2025_r{r}.npz"),
}


def qpath(ds, s):
    return PATHS[(ds, s)].get("Q", a.Q.replace("{ds}", ds).replace("{s}", str(s)))


def upath(ds, s, sel):
    return a.U.replace("{ds}", ds).replace("{s}", str(s)).replace("{sel}", sel)


# ---------------------------------------------------------------- readings: copied unchanged from exp38_eval.py
def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def clean(B, f, PP, st):   # 11-29 supplementary registration: every window read once (detect -> align -> route)
    LX = lg(B[f"{st}_probs"])
    ri = B[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    none = B[f"{st}_cls"].astype(int) == 2
    return np.where(none[:, None], lsm(PP[f"{st}_logits"]), np.where((sh & ~skip)[:, None], LR, LX)).argmax(1)


# ---------------------------------------------------------------- load
OK, RX, YS = {}, {}, {}
HAVE, MISSING = [], {}
for ds in a.datasets:
    for s in SEEDS:
        need = [PATHS[(ds, s)]["B"].format(r=r) for r in FOLDS] + [qpath(ds, s).format(r=r) for r in FOLDS] \
            + [upath(ds, s, sel).format(r=r) for sel in ("lossbest", "accbest") for r in FOLDS] \
            + [PATHS[(ds, s)]["BL"].format(m=m, r=r) for m in BLS.values() for r in FOLDS]
        miss = [p for p in need if not os.path.exists(p)]
        if miss:
            MISSING[f"{ds} s{s}"] = miss
            continue
        HAVE.append((ds, s))
        for r in FOLDS:
            B, Q = np.load(PATHS[(ds, s)]["B"].format(r=r)), np.load(qpath(ds, s).format(r=r))
            UL, UA = (np.load(upath(ds, s, sel).format(r=r)) for sel in ("lossbest", "accbest"))
            for nm, Z in (("U", UL), ("Uacc", UA)):   # detector fields and packets identical to B's file
                for st in ("seen_same", "CR", "CRD"):
                    for fld in ("y", "unit", "k", "cls", "D", "rs_idx"):
                        assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (ds, s, r, nm, st, fld)
            ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
            f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
            for st in ("CR", "CRD"):
                y = B[f"{st}_y"].astype(int)
                for fld in ("y", "unit", "k"):
                    assert np.array_equal(B[f"{st}_{fld}"], Q[f"{st}_{fld}"]), (ds, s, r, st, "Q", fld)
                key = (ds, s, st, r)
                YS[key] = y
                RX[key] = r * 100 + B[f"{st}_unit"].astype(int) // 10
                OK[key + ("clean(B)",)] = clean(B, f, Q, st) == y
                OK[key + ("clean(U)",)] = clean(UL, f, Q, st) == y
                OK[key + ("clean(Uacc)",)] = clean(UA, f, Q, st) == y
                OK[key + ("B",)] = B[f"{st}_probs"].argmax(1) == y
                OK[key + ("U",)] = UL[f"{st}_probs"].argmax(1) == y
                OK[key + ("Uacc",)] = UA[f"{st}_probs"].argmax(1) == y
                for name, m in BLS.items():
                    Z = np.load(PATHS[(ds, s)]["BL"].format(m=m, r=r))
                    for fld in ("y", "unit", "k"):
                        assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (ds, s, r, st, name, fld)
                    OK[key + (name,)] = Z[f"{st}_probs"].argmax(1) == y
for ds in a.datasets:   # the test packets must be identical across seeds (per-receiver averaging over seeds)
    ss = [s for s in SEEDS if (ds, s) in HAVE]
    for s in ss[1:]:
        for st in ("CR", "CRD"):
            for r in FOLDS:
                assert np.array_equal(YS[(ds, ss[0], st, r)], YS[(ds, s, st, r)]) and \
                    np.array_equal(RX[(ds, ss[0], st, r)], RX[(ds, s, st, r)]), ("test packets differ", ds, s, st, r)


# ---------------------------------------------------------------- statistics (exp38_eval.py's, unchanged)
def per_rx(ds, s, st, k1, k2):
    o1 = np.concatenate([OK[(ds, s, st, r, k1)] for r in FOLDS])
    o2 = np.concatenate([OK[(ds, s, st, r, k2)] for r in FOLDS])
    rx = np.concatenate([RX[(ds, s, st, r)] for r in FOLDS])
    us = np.unique(rx)
    return np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in us], float)


def boot_d(d):
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)))


def boot(ds, seeds, st, k1, k2):
    D = [per_rx(ds, s, st, k1, k2) for s in seeds]
    return boot_d(np.stack([D[0][:, 0], np.mean([d[:, 1] for d in D], 0)], 1))


def acc(ds, s, st, k):   # mean over folds of the per-fold accuracy
    return float(np.mean([100 * OK[(ds, s, st, r, k)].mean() for r in FOLDS]))


def fmt(c):
    return f"{c['gain']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]  rx +{c['better']}/-{c['worse']} of {c['n_rx']}"


KEYS = ["clean(U)", "clean(B)", "clean(Uacc)", "U", "Uacc", "B"] + list(BLS)
O = dict(args=vars(a), missing=MISSING, acc={}, cmp={}, verdict={})
lines = []
pr = lines.append
for ds, s in HAVE:
    pr(f"\n== {ds} seed {s}: accuracy (mean of 4 folds), CR / CRD")
    for k in KEYS:
        O["acc"][f"{ds}|{s}|{k}"] = [acc(ds, s, st, k) for st in ("CR", "CRD")]
        pr(f"  {k:12s} {O['acc'][f'{ds}|{s}|{k}'][0]:6.2f} / {O['acc'][f'{ds}|{s}|{k}'][1]:6.2f}")
    for k1, k2 in (("clean(U)", "clean(B)"), ("clean(Uacc)", "clean(B)"), ("U", "B")):
        for st in ("CR", "CRD"):
            c = boot(ds, [s], st, k1, k2)
            O["cmp"][f"{ds}|{s}|{st}|{k1}-{k2}"] = c
            pr(f"  {k1} - {k2} {st}: {fmt(c)}")
for ds in a.datasets:
    ss = [s for s in SEEDS if (ds, s) in HAVE]
    if len(ss) < 3:
        pr(f"\n== {ds}: only seeds {ss} complete; pooled comparisons need all 3")
        continue
    pr(f"\n== {ds}, 3 seeds pooled (per-receiver differences averaged over seeds)")
    for k in KEYS:
        m = [float(np.mean([O["acc"][f"{ds}|{s}|{k}"][i] for s in ss])) for i in (0, 1)]
        O["acc"][f"{ds}|mean|{k}"] = m
        pr(f"  {k:12s} {m[0]:6.2f} / {m[1]:6.2f}")
    for k1, k2 in [("clean(U)", "clean(B)"), ("clean(Uacc)", "clean(B)"), ("U", "B")] + [("clean(U)", b) for b in BLS]:
        for st in ("CR", "CRD"):
            c = boot(ds, ss, st, k1, k2)
            O["cmp"][f"{ds}|pooled|{st}|{k1}-{k2}"] = c
            pr(f"  {k1} - {k2} {st}: {fmt(c)}")
if all(("ManyRx", s) in HAVE for s in SEEDS):   # the registered criterion
    cr, crd = (O["cmp"][f"ManyRx|pooled|{st}|clean(U)-clean(B)"] for st in ("CR", "CRD"))
    ok = cr["ci"][0] > MARGIN and crd["ci"][0] > MARGIN
    ok0 = cr["ci"][0] > MARGIN0 and crd["ci"][0] > MARGIN0
    O["verdict"]["non_inferiority"] = dict(passed=bool(ok), margin=MARGIN, CR=cr, CRD=crd,
                                           original_margin=MARGIN0, passed_at_original_margin=bool(ok0))
    pr(f"\n== REGISTERED CRITERION (ManyRx, 3 seeds): clean(U) - clean(B), lower 95 % end > {MARGIN} on CR and CRD")
    pr(f"  CR  {fmt(cr)}\n  CRD {fmt(crd)}\n  -> {'PASS: main method becomes clean(U)' if ok else 'FAIL: clean(B) stays'}")
    pr(f"  (originally registered margin {MARGIN0}: {'pass' if ok0 else 'fail'}; amended 11-30 before results, see header)")
    if ok:   # J1c / J2c with clean(U), as registered for the case of a pass
        if all(("ManySig", s) in HAVE for s in SEEDS):
            j1 = {st: O["cmp"][f"ManySig|pooled|{st}|clean(U)-ASKNet"] for st in ("CR", "CRD")}
            O["verdict"]["J1c(U)"] = dict(passed=all(c["ci"][0] > 0 for c in j1.values()), **j1)
            pr(f"  J1c with clean(U) (ManySig vs ASKNet, 3 seeds): {'PASS' if O['verdict']['J1c(U)']['passed'] else 'FAIL'}")
        j2 = {f"{s}|{st}|{b}": boot("ManyRx", [s], st, "clean(U)", b) for s in (2024, 2025) for st in ("CR", "CRD")
              for b in BLS}
        O["verdict"]["J2c(U)"] = dict(passed=all(c["ci"][0] > 0 for c in j2.values()), cmp=j2)
        pr(f"  J2c with clean(U) (ManyRx s2024 / s2025 vs 4 baselines): {'PASS' if O['verdict']['J2c(U)']['passed'] else 'FAIL'}")
        for k, c in j2.items():
            pr(f"    {k}: {fmt(c)}")
for k, v in MISSING.items():
    pr(f"missing {k}: {len(v)} files, e.g. {v[0]}")
print("\n".join(lines))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(a.out.replace(".json", ".txt"), "w").write("\n".join(lines) + "\n")
