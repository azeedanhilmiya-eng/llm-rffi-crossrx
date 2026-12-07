"""Experiment 41 (registered 2026-11-30 19:30 in 千问实验记录.md before this code existed; user: "登记离线分析",
"写实验 41 代码"): offline analyses for the results section, from existing per-window files only (no training, no GPU).
All items are REPORT ONLY; the writing rules fixed in the registration are applied and printed.

Methods (fixed): ours = exp38_eval.full(); clean = exp38_eval.clean(); baselines = their own methods (exp-38 files).
Inputs: exp38_eval.PATHS (copied verbatim) + seed-2023-only files: random-init P-aug (exp 33), time-domain B (exp 24).
Statistics: exp38_eval per_rx / boot_d (paired bootstrap over test receivers, 5000, RandomState(0); several seeds:
per-receiver differences averaged over seeds). Accuracy per seed = mean over the 4 folds (exp38_eval.acc).
Items: A1 per-fold main tables (+ IB-RFF's reported rows, ibrff_reported.json) | A2 ablation: steps S0-S4 (3 seeds),
replacements R1-R3 (seed 2023) | A3 routing and ensemble controls | A4 sensitivity (tau, exemption level, P weight) |
A5 accuracy by frame state, all methods | A6 per receiver, ours vs ASKNet, by receiver model | A7 confusion matrices |
A8 per receiver, frequency- vs time-domain B (exp 24).
Correctness checks (registered; any failure stops before any analysis is printed):
  K1 3-seed means of ours / clean / 4 baselines = numbers.tex (exp 38), to 2 decimals;
  K2 S4 = ours (every prediction); S1 / S2 on ManyRx seed 2023 = exp 20 / exp 22 (91.98 / 90.51 and 91.98 / 90.49);
  K3 A4 at tau 10, level 0.5, weight 1 = ours (every prediction).
Extra checks (not registered, consistency only): reading() = full() copy; detector fields of every baseline file = B's;
frame-state table of B (seed 2023, ManyRx CR) = numbers.tex; receiver-model map reproduces \\noPre*; time-domain B
fold means = \\timeB.
usage (in results/4090): python3 ../../exp41_offline.py --out_dir night_1130/exp41 [--check_only]
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--out_dir", required=True)
ap.add_argument("--check_only", action="store_true")
a = ap.parse_args()
THR, TAU, FOLDS, SEEDS = 0.5, 10.0, [0, 1, 2, 3], [2023, 2024, 2025]
BLS = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}
QDEF = "night_1129/exp38/fresh/fresh_paug_{ds}_s{s}_r{r}.npz"
PATHS = {   # exp38_eval.py, verbatim
    ("ManyRx", 2023): dict(B="fsrB/fresh_B_r{r}.npz", BL="night_1124/manyrx_s2023/{m}_s2023_r{r}.npz",
                           P0="qwen_lm_v9/fresh/fresh_p_r{r}.npz",
                           Q="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz",       # experiment 33
                           QJ="night_1124/paug_out/qwen_Qwen3.5-0.8B_pretrained_saug_r{r}_s2023.json"),
    ("ManyRx", 2024): dict(B="fair_1123/s2024/fresh_B_r{r}.npz", BL="fair_1123/s2024/{m}_s2024_r{r}.npz",
                           P0="fair_1123/s2024/fresh_p_r{r}.npz"),
    ("ManyRx", 2025): dict(B="fair_1123/s2025/fresh_B_r{r}.npz", BL="fair_1123/s2025/{m}_s2025_r{r}.npz",
                           P0="night_1124/p_s2025/fresh_p_r{r}.npz"),
    ("ManySig", 2023): dict(B="fair_1123/manysig/fresh_B_r{r}.npz", BL="fair_1123/manysig/{m}_s2023_r{r}.npz",
                            P0="fair_1123/manysig/fresh_p_r{r}.npz"),
    ("ManySig", 2024): dict(B="night_1124/manysig/fresh_B_s2024_r{r}.npz", BL="night_1124/manysig/{m}_s2024_r{r}.npz",
                            P0="fair_1123/manysig/fresh_p_r{r}.npz"),
    ("ManySig", 2025): dict(B="night_1124/manysig/fresh_B_s2025_r{r}.npz", BL="night_1124/manysig/{m}_s2025_r{r}.npz",
                            P0="fair_1123/manysig/fresh_p_r{r}.npz"),
}
QRAND = "night_1124/paug_out/fresh/fresh_paug_random_r{r}.npz"       # exp 33, ManyRx seed 2023 only
BTIME = "night_1124/week_out/fresh/fresh_time_r{r}.npz"               # exp 24, ManyRx seed 2023 only
# receiver hardware model by global receiver index (= unit // 10), from diag_fan_errors.py RX_MODEL (checked there
# against manyrx_cache.npz on 11-10; checked here again by reproducing \noPreXthree / \noPreBtwo / \noPreNtwo)
RX_MODEL = ["N210", "N210", "N210", "N210", "N210", "B210", "N210", "N210", "B210", "N210", "B210", "B210", "B210",
            "N210", "B210", "B210", "N210", "N210", "N210", "N210", "N210", "N210", "N210", "X310", "X310", "X310",
            "X310", "X310", "X310", "X310", "X310", "X310"]
REF = {   # numbers.tex (experiment 38), 3-seed means, CR / CRD
    "ManyRx": {"ours": (92.87, 91.24), "clean": (92.60, 90.83), "FAN": (89.64, 87.60), "IB-RFF": (89.72, 87.89),
               "WaveMLP": (90.79, 88.14), "ASKNet": (91.20, 88.76), "B": (91.34, 89.58)},
    "ManySig": {"ours": (95.02, 93.42), "FAN": (90.78, 89.60), "IB-RFF": (92.16, 91.75), "WaveMLP": (93.43, 91.75),
                "ASKNet": (94.32, 93.50), "B": (93.81, 92.58)},
}
TAUS = [4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
LEVELS = [0.1, 0.3, 0.5, 0.7, 0.9, None]          # None = no exemption
WEIGHTS = [0.5, 1.0, 2.0]
NDRAW = 100
METHODS = ["ours", "clean", "FAN", "IB-RFF", "WaveMLP", "ASKNet"]


# ---------------------------------------------------------------- readings (lg / lsm / full / clean: exp38_eval verbatim)
def lg(p):
    return np.log(np.maximum(p.astype(np.float64), 1e-30))


def lsm(z):
    z = z.astype(np.float64)
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def full(B, f, PP, st):
    LX = lg(B[f"{st}_probs"])
    ri = B[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    fl = B[f"{st}_snr0"] < TAU
    return (LX + np.where((sh & ~skip)[:, None], LR, 0) + np.where(fl[:, None], lsm(PP[f"{st}_logits"]), 0)).argmax(1)


def clean(B, f, PP, st):
    LX = lg(B[f"{st}_probs"])
    ri = B[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    none = B[f"{st}_cls"].astype(int) == 2
    return np.where(none[:, None], lsm(PP[f"{st}_logits"]), np.where((sh & ~skip)[:, None], LR, LX)).argmax(1)


def reading(B, f, PP, st, thr=THR, tau=TAU, w=1.0, resync="add", pmask=None, bad_p_only=False):
    """full() with one part changed. Defaults reproduce full() exactly (checked, K2 / K3)."""
    LX = lg(B[f"{st}_probs"])
    ri = B[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = np.zeros(len(LX), bool) if thr is None else sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= thr)
    use = sh & ~skip
    if resync == "add":
        S = LX + np.where(use[:, None], LR, 0)
    elif resync == "replace":                       # R1: misaligned windows read only after alignment
        S = np.where(use[:, None], LR, LX)
    else:
        S = LX
    if PP is None:
        return S.argmax(1)
    fl = (B[f"{st}_snr0"] < tau) if pmask is None else pmask
    LP = lsm(PP[f"{st}_logits"])
    if bad_p_only:                                  # R3: bad windows read by P-aug alone
        return np.where(fl[:, None], LP, S).argmax(1)
    return (S + np.where(fl[:, None], w * LP if w != 1.0 else LP, 0)).argmax(1)


def f_of(B):
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    return np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])


def states(B, st):   # headline_paug.py line 53, plus the no-run subset (cls 2)
    c, D, fl = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < TAU
    return {"aligned": (c == 0) & ~fl, "late": (c == 1) & (D > 0) & ~fl, "truncated": (c == 1) & (D < 0) & ~fl,
            "bad": fl, "bad, no L-STF run": fl & (c == 2)}


# ---------------------------------------------------------------- load and compute every reading
OK, PRED, RX, Y, ST = {}, {}, {}, {}, {}
CHECK = {"reading_eq_full": True, "baseline_detector_fields": True}
for ds in ("ManyRx", "ManySig"):
    for s in SEEDS:
        P = PATHS[(ds, s)]
        for r in FOLDS:
            B = np.load(P["B"].format(r=r))
            Q = np.load(P.get("Q", QDEF.replace("{ds}", ds).replace("{s}", str(s))).format(r=r))
            P0 = np.load(P["P0"].format(r=r))
            f = f_of(B)
            for st in ("CR", "CRD"):
                y = B[f"{st}_y"].astype(int)
                for Z in (Q, P0):
                    for fld in ("y", "unit", "k"):
                        assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (ds, s, r, st, fld)
                key = (ds, s, st, r)
                Y[key], RX[key], ST[key] = y, B[f"{st}_unit"].astype(int) // 10, states(B, st)
                pr = {"ours": full(B, f, Q, st), "clean": clean(B, f, Q, st), "B": B[f"{st}_probs"].argmax(1),
                      "S1": reading(B, f, None, st, thr=None), "S2": reading(B, f, None, st),
                      "S3": reading(B, f, P0, st), "S4": reading(B, f, Q, st),
                      "P-aug alone": Q[f"{st}_logits"].argmax(1),
                      "ensemble (P-aug on all)": reading(B, f, Q, st, pmask=np.ones(len(y), bool))}
                if not np.array_equal(pr["S4"], pr["ours"]):
                    CHECK["reading_eq_full"] = False
                for t in TAUS:
                    pr[f"tau {t:g}"] = reading(B, f, Q, st, tau=t)
                for lv in LEVELS:
                    pr[f"level {lv}"] = reading(B, f, Q, st, thr=lv)
                for wt in WEIGHTS:
                    pr[f"weight {wt:g}"] = reading(B, f, Q, st, w=wt)
                if s == 2023:
                    pr["R1 aligned only"] = reading(B, f, Q, st, resync="replace")
                    pr["R3 bad: P-aug only"] = reading(B, f, Q, st, bad_p_only=True)
                    if ds == "ManyRx":
                        pr["R2 random-init P-aug"] = reading(B, f, np.load(QRAND.format(r=r)), st)
                        pr["time-domain B"] = np.load(BTIME.format(r=r))[f"{st}_probs"].argmax(1)
                for name, m in BLS.items():
                    Z = np.load(P["BL"].format(m=m, r=r))
                    for fld in ("y", "unit", "k", "cls", "D"):
                        if not np.array_equal(B[f"{st}_{fld}"].astype(np.int64), Z[f"{st}_{fld}"].astype(np.int64)):
                            CHECK["baseline_detector_fields"] = False
                    if not np.allclose(B[f"{st}_snr0"], Z[f"{st}_snr0"], atol=1e-3):
                        CHECK["baseline_detector_fields"] = False
                    pr[name] = Z[f"{st}_probs"].argmax(1)
                # routing control: P-aug on as many random windows as there are bad windows (expected correctness)
                nb, n = int((B[f"{st}_snr0"] < TAU).sum()), len(y)
                exp_ok = np.zeros(n)
                for i in range(NDRAW):
                    m = np.zeros(n, bool)
                    m[np.random.RandomState(1000 + i).choice(n, nb, replace=False)] = True
                    exp_ok += reading(B, f, Q, st, pmask=m) == y
                OK[key + ("routing control",)] = exp_ok / NDRAW
                for k, v in pr.items():
                    OK[key + (k,)] = (v == y).astype(float)
                    if k in ("ours", "ASKNet") and s == 2023 and r == 0 and st == "CRD":
                        PRED[(ds, k)] = (y, v)
# time-domain B shares B's windows (exp 24 files)
for r in FOLDS:
    Bt, Bf = np.load(BTIME.format(r=r)), np.load(PATHS[("ManyRx", 2023)]["B"].format(r=r))
    for st in ("CR", "CRD"):
        for fld in ("y", "unit", "k"):
            assert np.array_equal(Bt[f"{st}_{fld}"], Bf[f"{st}_{fld}"]), ("time B", r, st, fld)
for ds in ("ManyRx", "ManySig"):   # test packets identical across seeds
    for s in SEEDS[1:]:
        for st in ("CR", "CRD"):
            for r in FOLDS:
                assert np.array_equal(Y[(ds, 2023, st, r)], Y[(ds, s, st, r)]) and \
                    np.array_equal(RX[(ds, 2023, st, r)], RX[(ds, s, st, r)]), ("test packets differ", ds, s, st, r)


# ---------------------------------------------------------------- statistics (exp38_eval verbatim, float counts allowed)
def per_rx(ds, s, st, k1, k2):
    o1 = np.concatenate([OK[(ds, s, st, r, k1)] for r in FOLDS])
    o2 = np.concatenate([OK[(ds, s, st, r, k2)] for r in FOLDS])
    rx = np.concatenate([RX[(ds, s, st, r)] + 100 * r for r in FOLDS])
    us = np.unique(rx)
    return np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in us], float)


def boot_d(d):
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 1e-9).sum()), worse=int((d[:, 1] < -1e-9).sum()), n_rx=int(len(d)))


def boot(ds, seeds, st, k1, k2):
    D = [per_rx(ds, s, st, k1, k2) for s in seeds]
    return boot_d(np.stack([D[0][:, 0], np.mean([d[:, 1] for d in D], 0)], 1))


def acc_fold(ds, s, st, r, k):
    return float(100 * OK[(ds, s, st, r, k)].mean())


def acc(ds, s, st, k):
    return float(np.mean([acc_fold(ds, s, st, r, k) for r in FOLDS]))


def acc3(ds, st, k, seeds=SEEDS):
    return float(np.mean([acc(ds, s, st, k) for s in seeds]))


def fmt(c):
    return f"{c['gain']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] rx +{c['better']}/-{c['worse']}"


# ---------------------------------------------------------------- registered correctness checks
K = {}
k1 = [f"{ds} {k} {st}: {acc3(ds, st, k):.2f} vs {REF[ds][k][i]:.2f}" for ds in REF for k in REF[ds]
      for i, st in enumerate(("CR", "CRD")) if abs(round(acc3(ds, st, k), 2) - REF[ds][k][i]) > 1e-9]
K["K1 3-seed means = numbers.tex"] = dict(passed=not k1, mismatches=k1)
k2 = [f"S4 != ours {key}" for key in {kk[:4] for kk in OK} if not np.array_equal(OK[key + ("S4",)], OK[key + ("ours",)])]
for k, ref in (("S1", (91.98, 90.51)), ("S2", (91.98, 90.49))):
    for i, st in enumerate(("CR", "CRD")):
        v = acc("ManyRx", 2023, st, k)
        if abs(round(v, 2) - ref[i]) > 1e-9:
            k2.append(f"{k} {st} {v:.2f} vs {ref[i]}")
K["K2 S4 = ours; S1, S2 = exp 20 / 22"] = dict(passed=not k2, mismatches=k2)
k3 = [f"{d} != ours {key}" for key in {kk[:4] for kk in OK} for d in ("tau 10", "level 0.5", "weight 1")
      if not np.array_equal(OK[key + (d,)], OK[key + ("ours",)])]
K["K3 A4 defaults = ours"] = dict(passed=not k3, mismatches=k3)
# extra consistency checks
st23 = {t: np.concatenate([ST[("ManyRx", 2023, "CR", r)][t] for r in FOLDS]) for t in ("aligned", "late", "truncated", "bad")}
okB = np.concatenate([OK[("ManyRx", 2023, "CR", r, "B")] for r in FOLDS])
n_all = len(okB)
ex_states = {t: (round(100 * m.sum() / n_all, 1), round(100 * okB[m].mean(), 1)) for t, m in st23.items()}
ref_states = {"aligned": (71.6, 96.3), "late": (11.8, 91.5), "truncated": (9.1, 94.0), "bad": (7.5, 36.8)}
CHECK["frame-state table of B = numbers.tex"] = ex_states == ref_states
nopre = {}
for m in ("N210", "B210", "X310"):
    n = c2 = 0
    for st in ("CR", "CRD"):
        for r in FOLDS:
            Bf = np.load(PATHS[("ManyRx", 2023)]["B"].format(r=r))
            sel = np.array([RX_MODEL[g] == m for g in Bf[f"{st}_unit"].astype(int) // 10])
            n += sel.sum()
            c2 += (Bf[f"{st}_cls"].astype(int)[sel] == 2).sum()
    nopre[m] = round(100 * c2 / n, 1)
CHECK["receiver models reproduce noPre (11.3 / 7.1 / 2.4)"] = all(
    abs(nopre[m] - v) <= 0.1 + 1e-9 for m, v in {"X310": 11.3, "B210": 7.1, "N210": 2.4}.items())
CHECK["time-domain B = timeB (84.05 / 81.03)"] = (round(acc("ManyRx", 2023, "CR", "time-domain B"), 2),
                                                 round(acc("ManyRx", 2023, "CRD", "time-domain B"), 2)) == (84.05, 81.03)
os.makedirs(a.out_dir, exist_ok=True)
lines = []
out = lines.append
out("== correctness checks (registered)")
for k, v in K.items():
    out(f"  {k}: {'pass' if v['passed'] else 'FAIL ' + str(v['mismatches'][:6])}")
out("== consistency checks (extra)")
for k, v in CHECK.items():
    out(f"  {k}: {'pass' if v else 'FAIL'}")
if not CHECK["frame-state table of B = numbers.tex"]:
    out(f"    computed {ex_states}")
if not CHECK["receiver models reproduce noPre (11.3 / 7.1 / 2.4)"]:
    out(f"    computed {nopre}")
if a.check_only or not all(v["passed"] for v in K.values()):
    print("\n".join(lines))
    print("STOP" if not all(v["passed"] for v in K.values()) else "checks only")
    raise SystemExit(0 if all(v["passed"] for v in K.values()) else 1)

O = dict(checks=dict(registered=K, extra=CHECK), A1={}, A2={}, A3={}, A4={}, A5={}, A6={}, A7={}, A8={})
# ---------------------------------------------------------------- A1 per-fold tables
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        for k in METHODS + ["B"]:
            F = np.array([[acc_fold(ds, s, st, r, k) for r in FOLDS] for s in SEEDS])   # seeds x folds
            O["A1"][f"{ds}|{st}|{k}"] = dict(fold_mean_over_seeds=F.mean(0).tolist(), fold_std_over_seeds=F.std(0, ddof=1).tolist(),
                                             avg=float(F.mean(1).mean()), avg_std=float(F.mean(1).std(ddof=1)))
O["A1"]["reported"] = json.load(open(os.path.join(a.out_dir, "ibrff_reported.json")))
tex = []
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        cols = [[O["A1"][f"{ds}|{st}|{k}"]["fold_mean_over_seeds"][r] for k in METHODS] for r in FOLDS] + \
               [[O["A1"][f"{ds}|{st}|{k}"]["avg"] for k in METHODS]]
        rank = [sorted(range(len(METHODS)), key=lambda i: -c[i]) for c in cols]
        tex.append(f"% {ds} {st}: rows {METHODS}; columns fold 1-4, average (3-seed means; best bold, second underlined)")
        for i, k in enumerate(METHODS):
            cells = []
            for j, c in enumerate(cols):
                v = f"{c[i]:.2f}"
                cells.append(f"\\textbf{{{v}}}" if rank[j][0] == i else (f"\\underline{{{v}}}" if rank[j][1] == i else v))
            tex.append(f"{k} & " + " & ".join(cells) + " \\\\")
open(os.path.join(a.out_dir, "A1_tables.tex"), "w").write("\n".join(tex) + "\n")
# ---------------------------------------------------------------- A2 ablation
steps = [("S0 B", "B"), ("S1 + read twice, no exemption", "S1"), ("S2 + exemption", "S2"),
         ("S3 + old P on bad windows", "S3"), ("S4 P-aug instead of old P (= ours)", "S4")]
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        prev = None
        for lab, k in steps:
            e = dict(acc_3seed=acc3(ds, st, k), acc_per_seed={s: acc(ds, s, st, k) for s in SEEDS})
            if prev:
                e["gain_vs_previous_3seed"] = boot(ds, SEEDS, st, k, prev)
                e["gain_vs_previous_s2024+2025"] = boot(ds, [2024, 2025], st, k, prev)
            O["A2"][f"{ds}|{st}|{lab}"] = e
            prev = k
        reps = ["R1 aligned only", "R3 bad: P-aug only"] + (["R2 random-init P-aug"] if ds == "ManyRx" else [])
        for k in reps:
            O["A2"][f"{ds}|{st}|{k} (seed 2023)"] = dict(acc=acc(ds, 2023, st, k), ours=acc(ds, 2023, st, "ours"),
                                                          minus_ours=boot(ds, [2023], st, k, "ours"))
# ---------------------------------------------------------------- A3 controls
RULE = []
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        O["A3"][f"{ds}|{st}|ours - routing control"] = dict(three_seeds=boot(ds, SEEDS, st, "ours", "routing control"),
                                                           acc_control_3seed=acc3(ds, st, "routing control"))
        e = dict(three_seeds=boot(ds, SEEDS, st, "ensemble (P-aug on all)", "ours"),
                 s2024_2025=boot(ds, [2024, 2025], st, "ensemble (P-aug on all)", "ours"),
                 acc_ensemble_3seed=acc3(ds, st, "ensemble (P-aug on all)"))
        g = e["s2024_2025"]["gain"]
        e["writing_rule"] = ("P is a useful second view on every window; routing only saves ~92 % of P's passes" if g >= 0.3
                             else ("routing also more accurate" if g <= -0.1 else
                                   f"routing loses at most {max(g, 0):.2f} points and saves ~92 % of P's passes"))
        O["A3"][f"{ds}|{st}|ensemble - ours"] = e
        RULE.append(f"{ds} {st}: ensemble - ours (s2024+2025) {g:+.2f} -> {e['writing_rule']}")
# ---------------------------------------------------------------- A4 sensitivity
groups = [("ManyRx", [2024]), ("ManyRx", [2025]), ("ManySig", SEEDS)]
FLAG = []
for fam, vals, fmtv, dflt in (("tau", TAUS, lambda v: f"tau {v:g}", "tau 10"),
                              ("level", LEVELS, lambda v: f"level {v}", "level 0.5"),
                              ("weight", WEIGHTS, lambda v: f"weight {v:g}", "weight 1")):
    for v in vals:
        k = fmtv(v)
        for ds in ("ManyRx", "ManySig"):
            for st in ("CR", "CRD"):
                F = np.array([[acc_fold(ds, s, st, r, k) for r in FOLDS] for s in SEEDS])
                O["A4"][f"{ds}|{st}|{k}"] = dict(per_fold_3seed=F.mean(0).tolist(), per_seed=F.mean(1).tolist(),
                                                 mean=float(F.mean()))
        if k == dflt:
            continue
        for st in ("CR", "CRD"):
            d = np.mean([acc3(ds, st, k, ss) - acc3(ds, st, dflt, ss) for ds, ss in groups])
            O["A4"][f"held-out mean gain|{st}|{k}"] = float(d)
            if d >= 0.3:
                FLAG.append(f"{k} {st}: +{d:.2f} over {dflt} on the held-out groups -> report in the text")
# ---------------------------------------------------------------- A5 accuracy by frame state
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        for k in METHODS + ["B"]:
            res = {}
            for t in ("aligned", "late", "truncated", "bad", "bad, no L-STF run"):
                accs, shares = [], []
                for s in SEEDS:
                    m = np.concatenate([ST[(ds, s, st, r)][t] for r in FOLDS])
                    o = np.concatenate([OK[(ds, s, st, r, k)] for r in FOLDS])
                    accs.append(100 * o[m].mean())
                    shares.append(100 * (1 - o[m]).sum() / (1 - o).sum())
                res[t] = dict(acc=float(np.mean(accs)), share_of_errors=float(np.mean(shares)),
                              share_of_windows=float(100 * m.mean()))
            O["A5"][f"{ds}|{st}|{k}"] = res
# ---------------------------------------------------------------- A6 per receiver
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        rows = []
        for r in FOLDS:
            for g in np.unique(RX[(ds, 2023, st, r)]):
                sel = RX[(ds, 2023, st, r)] == g
                a_o = float(np.mean([100 * OK[(ds, s, st, r, "ours")][sel].mean() for s in SEEDS]))
                a_k = float(np.mean([100 * OK[(ds, s, st, r, "ASKNet")][sel].mean() for s in SEEDS]))
                rows.append(dict(fold=r, rx=int(g), model=RX_MODEL[g] if ds == "ManyRx" else None, n=int(sel.sum()),
                                 ours=a_o, ASKNet=a_k))
        O["A6"][f"{ds}|{st}"] = rows
        if ds == "ManyRx":
            O["A6"][f"{ds}|{st}|by model"] = {m: dict(n_rx=sum(x["model"] == m for x in rows),
                                                      better=sum(x["model"] == m and x["ours"] > x["ASKNet"] for x in rows),
                                                      worse=sum(x["model"] == m and x["ours"] < x["ASKNet"] for x in rows))
                                             for m in ("N210", "B210", "X310")}
# ---------------------------------------------------------------- A7 confusion matrices (seed 2023, CRD, first fold)
for (ds, k), (y, p) in PRED.items():
    K_ = int(y.max()) + 1
    Cm = np.zeros((K_, K_), int)
    np.add.at(Cm, (y, p), 1)
    O["A7"][f"{ds}|CRD|fold 1|{k}"] = dict(counts=Cm.tolist(), row_normalized=(Cm / Cm.sum(1, keepdims=True)).round(4).tolist())
# ---------------------------------------------------------------- A8 frequency vs time domain per receiver (exp 24)
for st in ("CR", "CRD"):
    rows = []
    for r in FOLDS:
        for g in np.unique(RX[("ManyRx", 2023, st, r)]):
            sel = RX[("ManyRx", 2023, st, r)] == g
            rows.append(dict(fold=r, rx=int(g), model=RX_MODEL[g], freq=float(100 * OK[("ManyRx", 2023, st, r, "B")][sel].mean()),
                             time=float(100 * OK[("ManyRx", 2023, st, r, "time-domain B")][sel].mean())))
    O["A8"][st] = dict(rows=rows, freq_better=sum(x["freq"] > x["time"] for x in rows),
                       time_better=sum(x["freq"] < x["time"] for x in rows), boot=boot("ManyRx", [2023], st, "B", "time-domain B"))

# ---------------------------------------------------------------- printout
out("\n== A1 per-fold accuracy (3-seed mean; fold 1..4 | avg +- seed std)")
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        out(f"  {ds} {st}")
        for k in METHODS:
            e = O["A1"][f"{ds}|{st}|{k}"]
            out(f"    {k:8s} " + " ".join(f"{v:6.2f}" for v in e["fold_mean_over_seeds"]) + f" | {e['avg']:6.2f} +- {e['avg_std']:.2f}")
out("\n== A2 ablation (3-seed accuracy; gain vs previous step, 3 seeds pooled)")
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        out(f"  {ds} {st}")
        for lab, k in steps:
            e = O["A2"][f"{ds}|{st}|{lab}"]
            out(f"    {lab:38s} {e['acc_3seed']:6.2f}" + (f"   {fmt(e['gain_vs_previous_3seed'])}" if "gain_vs_previous_3seed" in e else ""))
        for k in ["R1 aligned only", "R3 bad: P-aug only"] + (["R2 random-init P-aug"] if ds == "ManyRx" else []):
            e = O["A2"][f"{ds}|{st}|{k} (seed 2023)"]
            out(f"    {k + ' (s2023)':38s} {e['acc']:6.2f}   minus ours {fmt(e['minus_ours'])}")
out("\n== A3 controls")
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        e = O["A3"][f"{ds}|{st}|ours - routing control"]
        out(f"  {ds} {st} ours - routing control (3 seeds): {fmt(e['three_seeds'])}")
        e = O["A3"][f"{ds}|{st}|ensemble - ours"]
        out(f"  {ds} {st} ensemble - ours: 3 seeds {fmt(e['three_seeds'])} | s2024+2025 {fmt(e['s2024_2025'])}")
for x in RULE:
    out("  rule: " + x)
out("\n== A4 sensitivity (3-seed mean accuracy, CR / CRD)")
for ds in ("ManyRx", "ManySig"):
    for fam in (TAUS, LEVELS, WEIGHTS):
        ks = [f"tau {v:g}" for v in fam] if fam is TAUS else ([f"level {v}" for v in fam] if fam is LEVELS else [f"weight {v:g}" for v in fam])
        out(f"  {ds}: " + "  ".join(f"{k}: {O['A4'][f'{ds}|CR|{k}']['mean']:.2f}/{O['A4'][f'{ds}|CRD|{k}']['mean']:.2f}" for k in ks))
out("  flags (held-out gain >= 0.3): " + (str(FLAG) if FLAG else "none"))
out("\n== A5 accuracy by frame state (3-seed mean; acc / share of errors)")
for ds in ("ManyRx", "ManySig"):
    for st in ("CR", "CRD"):
        out(f"  {ds} {st} windows: " + " ".join(f"{t} {O['A5'][f'{ds}|{st}|ours'][t]['share_of_windows']:.1f}%" for t in O["A5"][f"{ds}|{st}|ours"]))
        for k in METHODS + ["B"]:
            out(f"    {k:8s} " + "  ".join(f"{t[:9]} {v['acc']:5.1f}/{v['share_of_errors']:4.1f}" for t, v in O["A5"][f"{ds}|{st}|{k}"].items()))
out("\n== A6 ours vs ASKNet per receiver (ManyRx, 3-seed mean): better / worse by model")
for st in ("CR", "CRD"):
    out(f"  {st}: " + "  ".join(f"{m} {v['better']}/{v['worse']} of {v['n_rx']}" for m, v in O["A6"][f"ManyRx|{st}|by model"].items()))
out("\n== A7 confusion matrices written to the json (ManyRx / ManySig, CRD, fold 1, seed 2023; ours and ASKNet)")
out("\n== A8 frequency- vs time-domain B per receiver (seed 2023)")
for st in ("CR", "CRD"):
    e = O["A8"][st]
    out(f"  {st}: frequency better on {e['freq_better']} / time better on {e['time_better']} of {len(e['rows'])} receivers; "
        f"B - time B {fmt(e['boot'])}")
json.dump(O, open(os.path.join(a.out_dir, "exp41.json"), "w"), indent=1, default=float)
open(os.path.join(a.out_dir, "exp41.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("->", a.out_dir)
