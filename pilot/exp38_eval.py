"""Experiment 38 evaluation (2026-11-29, user: "先写评估脚本"; pre-registered in 千问实验记录.md before any exp-38 output
existed). Full method = B +2t + P-aug on windows with periodicity SNR < 10 dB, the readings of headline_paug.py
(lg / lsm / full copied unchanged), per seed with the SAME seed's B and P-aug.
  J1 (ManySig, seeds 2023-2025): ours - ASKNet's own method; per test receiver the packet-count difference is averaged
     over the 3 seeds (the test packets are identical across seeds: checked), then a paired bootstrap over the 12 test
     receivers (5000 resamples, RandomState(0)). PASS iff the 95 % interval is above 0 for BOTH CR and CRD.
  J2 (ManyRx, seeds 2024 and 2025 separately): ours - each of the 4 baselines' own methods (same seed), paired
     bootstrap over the 32 test receivers. PASS iff all 2 seeds x 4 baselines x {CR, CRD} intervals are above 0.
Supplementary registration (11-29, before any exp-38 output was downloaded): the MAIN method is "clean" (every window
read once: no L-STF run (cls 2) -> P-aug alone; misaligned and not exempt -> B on the aligned window only; else B on the
window), judged by J1c / J2c = J1 / J2 with "clean" in place of "ours". J1 / J2 stay as registered for the two-reading
version "ours" and are reported too.
Report only (not judged): accuracies per seed and 3-seed means; all other comparisons; the same J1 pooling against the
other baselines and on ManyRx; hard windows; P-aug alone; ours with P-aug - ours with the old P (on ManySig the old P is
the seed-2023 P for every seed, so seeds are not matched); noise probes from the P-aug training json.
--pipeline_test: the old P replaces P-aug everywhere (P-aug files are not read). It checks the pipeline against numbers
already in the log (exp 19 / 22: ManyRx 3 seeds 92.63 / 90.99, ManySig 3 seeds 94.77 / 93.38); it is NOT an exp-38 result.
usage (in results/4090): python3 ../../exp38_eval.py [--pipeline_test] --out night_1129/exp38_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--Q", default="night_1129/exp38/fresh/fresh_paug_{ds}_s{s}_r{r}.npz", help="exp-38 P-aug per-packet outputs")
ap.add_argument("--QJ", default="night_1129/exp38/{ds}/qwen_Qwen3.5-0.8B_pretrained_saug_r{r}_s{s}.json", help="P-aug training json")
ap.add_argument("--datasets", nargs="+", default=["ManySig", "ManyRx"])
ap.add_argument("--pipeline_test", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU, FOLDS, SEEDS = 0.5, 10.0, [0, 1, 2, 3], [2023, 2024, 2025]
BLS = {"FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp", "ASKNet": "asknet"}
# per-packet inputs that already exist (relative to results/4090); P0 = the old (unaugmented) P used so far
PATHS = {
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


def qpath(ds, s, key):
    if key in PATHS[(ds, s)]:
        return PATHS[(ds, s)][key]
    return (a.Q if key == "Q" else a.QJ).replace("{ds}", ds).replace("{s}", str(s))


# ---------------------------------------------------------------- readings: copied unchanged from headline_paug.py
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


def plus2t(B, f, st):   # full() without the P term (= B +2t)
    LX = lg(B[f"{st}_probs"])
    ri = B[f"{st}_rs_idx"].astype(int)
    LR = np.zeros_like(LX)
    LR[ri] = lg(B[f"{st}_rs_probs"])
    sh = np.zeros(len(LX), bool)
    sh[ri] = True
    skip = sh & (B[f"{st}_D"].astype(int) > 0) & (f[LX.argmax(1)] >= THR)
    return (LX + np.where((sh & ~skip)[:, None], LR, 0)).argmax(1)


# ---------------------------------------------------------------- load
OK, RX, HARD, YS = {}, {}, {}, {}
HAVE, MISSING = [], {}
for ds in a.datasets:
    for s in SEEDS:
        qp = PATHS[(ds, s)]["P0"] if a.pipeline_test else qpath(ds, s, "Q")
        need = [PATHS[(ds, s)]["B"].format(r=r) for r in FOLDS] + [qp.format(r=r) for r in FOLDS] \
            + [PATHS[(ds, s)]["P0"].format(r=r) for r in FOLDS] \
            + [PATHS[(ds, s)]["BL"].format(m=m, r=r) for m in BLS.values() for r in FOLDS]
        miss = [p for p in need if not os.path.exists(p)]
        if miss:
            MISSING[f"{ds} s{s}"] = miss
            continue
        HAVE.append((ds, s))
        for r in FOLDS:
            B = np.load(PATHS[(ds, s)]["B"].format(r=r))
            Q, P0 = np.load(qp.format(r=r)), np.load(PATHS[(ds, s)]["P0"].format(r=r))
            ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
            f = np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])
            for st in ("CR", "CRD"):
                y = B[f"{st}_y"].astype(int)
                for nm, Z in (("Q", Q), ("P0", P0)):
                    for fld in ("y", "unit", "k"):
                        assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (ds, s, r, st, nm, fld)
                key = (ds, s, st, r)
                YS[key], HARD[key] = y, B[f"{st}_snr0"] < TAU
                RX[key] = r * 100 + B[f"{st}_unit"].astype(int) // 10
                OK[key + ("ours",)] = full(B, f, Q, st) == y
                OK[key + ("clean",)] = clean(B, f, Q, st) == y
                OK[key + ("ours_P0",)] = full(B, f, P0, st) == y
                OK[key + ("B+2t",)] = plus2t(B, f, st) == y
                OK[key + ("B",)] = B[f"{st}_probs"].argmax(1) == y
                OK[key + ("Q alone",)] = Q[f"{st}_logits"].argmax(1) == y
                for name, m in BLS.items():
                    Z = np.load(PATHS[(ds, s)]["BL"].format(m=m, r=r))
                    for fld in ("y", "unit", "k"):
                        assert np.array_equal(B[f"{st}_{fld}"], Z[f"{st}_{fld}"]), (ds, s, r, st, name, fld)
                    OK[key + (name,)] = Z[f"{st}_probs"].argmax(1) == y
# the test packets must be identical across seeds (J1 averages per receiver over seeds)
for ds in a.datasets:
    ss = [s for s in SEEDS if (ds, s) in HAVE]
    for s in ss[1:]:
        for st in ("CR", "CRD"):
            for r in FOLDS:
                assert np.array_equal(YS[(ds, ss[0], st, r)], YS[(ds, s, st, r)]) and \
                    np.array_equal(RX[(ds, ss[0], st, r)], RX[(ds, s, st, r)]), ("test packets differ", ds, s, st, r)


# ---------------------------------------------------------------- statistics
def per_rx(ds, s, st, k1, k2):
    o1 = np.concatenate([OK[(ds, s, st, r, k1)] for r in FOLDS])
    o2 = np.concatenate([OK[(ds, s, st, r, k2)] for r in FOLDS])
    rx = np.concatenate([RX[(ds, s, st, r)] for r in FOLDS])
    us = np.unique(rx)
    return np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in us], float)


def boot_d(d):   # same statistic and resampling as headline_paug.py's boot()
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)))


def boot(ds, seeds, st, k1, k2):   # one seed: headline_paug.py's boot; several: differences averaged over seeds
    D = [per_rx(ds, s, st, k1, k2) for s in seeds]
    return boot_d(np.stack([D[0][:, 0], np.mean([d[:, 1] for d in D], 0)], 1))


def acc(ds, s, st, k, mask=None):   # mean over folds of the per-fold accuracy (as headline_paug.py)
    v = []
    for r in FOLDS:
        o = OK[(ds, s, st, r, k)]
        m = np.ones(len(o), bool) if mask is None else HARD[(ds, s, st, r)]
        v.append(100 * o[m].mean())
    return float(np.mean(v))


def word(c):
    return "显著更好" if c["ci"][0] > 0 else ("显著更差" if c["ci"][1] < 0 else "打平")


def fmt(c):
    return f"{c['gain']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}]  rx +{c['better']}/-{c['worse']} of {c['n_rx']}"


KEYS = ["clean", "ours", "ours_P0", "B+2t", "B", "Q alone"] + list(BLS)
O = dict(args=vars(a), pipeline_test=a.pipeline_test, missing=MISSING, acc={}, hard={}, cmp={}, pooled={}, probes={},
         verdict={})
lines = []
pr = lines.append
if a.pipeline_test:
    pr("!!! PIPELINE TEST: the old P stands in for P-aug ('ours' = B +2t + old P). Not an exp-38 result. !!!")
for ds, s in HAVE:
    for st in ("CR", "CRD"):
        for k in KEYS:
            O["acc"][f"{ds}|s{s}|{st}|{k}"] = acc(ds, s, st, k)
        for k in ("clean", "ours", "ours_P0", "B+2t", "Q alone"):
            O["hard"][f"{ds}|s{s}|{st}|{k}"] = acc(ds, s, st, k, mask=True)
        for name in BLS:
            O["cmp"][f"{ds}|s{s}|{st}|ours - {name}"] = boot(ds, [s], st, "ours", name)
            O["cmp"][f"{ds}|s{s}|{st}|clean - {name}"] = boot(ds, [s], st, "clean", name)
        O["cmp"][f"{ds}|s{s}|{st}|ours - ours_P0"] = boot(ds, [s], st, "ours", "ours_P0")
        O["cmp"][f"{ds}|s{s}|{st}|clean - ours"] = boot(ds, [s], st, "clean", "ours")
    # noise probes of the P-aug training runs (report only)
    if not a.pipeline_test:
        js = [qpath(ds, s, "QJ").format(r=r) for r in FOLDS]
        if all(os.path.exists(j) for j in js):
            E = [json.load(open(j))["res"][f"r{r}_s{s}"] for r, j in zip(FOLDS, js)]
            O["probes"][f"{ds}|s{s}"] = {p: float(np.mean([e["probes"]["CR"][p]["all"] for e in E]))
                                         for p in ("clean", "noise_0.1", "noise_0.2", "noise_0.4")}
for ds in a.datasets:
    ss = [s for s in SEEDS if (ds, s) in HAVE]
    if len(ss) < 2:
        continue
    for st in ("CR", "CRD"):
        for name in BLS:
            O["pooled"][f"{ds}|{'+'.join(map(str, ss))}|{st}|ours - {name}"] = boot(ds, ss, st, "ours", name)
            O["pooled"][f"{ds}|{'+'.join(map(str, ss))}|{st}|clean - {name}"] = boot(ds, ss, st, "clean", name)
        O["pooled"][f"{ds}|{'+'.join(map(str, ss))}|{st}|ours - ours_P0"] = boot(ds, ss, st, "ours", "ours_P0")
        O["pooled"][f"{ds}|{'+'.join(map(str, ss))}|{st}|clean - ours"] = boot(ds, ss, st, "clean", "ours")
        for k in KEYS:
            O["acc"][f"{ds}|mean{len(ss)}|{st}|{k}"] = float(np.mean([O["acc"][f"{ds}|s{s}|{st}|{k}"] for s in ss]))

# ---------------------------------------------------------------- verdicts (as registered)
if all(("ManySig", s) in HAVE for s in SEEDS):
    c = {st: O["pooled"][f"ManySig|2023+2024+2025|{st}|ours - ASKNet"] for st in ("CR", "CRD")}
    O["verdict"]["J1"] = dict(passed=bool(c["CR"]["ci"][0] > 0 and c["CRD"]["ci"][0] > 0),
                              CR=word(c["CR"]), CRD=word(c["CRD"]))
else:
    O["verdict"]["J1"] = "数据不全，不判"
if all(("ManyRx", s) in HAVE for s in (2024, 2025)):
    fails = [f"s{s} {st} {name}: {word(O['cmp'][f'ManyRx|s{s}|{st}|ours - {name}'])}"
             for s in (2024, 2025) for st in ("CR", "CRD") for name in BLS
             if O["cmp"][f"ManyRx|s{s}|{st}|ours - {name}"]["ci"][0] <= 0]
    O["verdict"]["J2"] = dict(passed=not fails, not_above_zero=fails)
else:
    O["verdict"]["J2"] = "数据不全，不判"
# supplementary registration (11-29): the same two criteria for the main method "clean" (they take precedence)
if all(("ManySig", s) in HAVE for s in SEEDS):
    c = {st: O["pooled"][f"ManySig|2023+2024+2025|{st}|clean - ASKNet"] for st in ("CR", "CRD")}
    O["verdict"]["J1c"] = dict(passed=bool(c["CR"]["ci"][0] > 0 and c["CRD"]["ci"][0] > 0),
                               CR=word(c["CR"]), CRD=word(c["CRD"]))
else:
    O["verdict"]["J1c"] = "数据不全，不判"
if all(("ManyRx", s) in HAVE for s in (2024, 2025)):
    fails = [f"s{s} {st} {name}: {word(O['cmp'][f'ManyRx|s{s}|{st}|clean - {name}'])}"
             for s in (2024, 2025) for st in ("CR", "CRD") for name in BLS
             if O["cmp"][f"ManyRx|s{s}|{st}|clean - {name}"]["ci"][0] <= 0]
    O["verdict"]["J2c"] = dict(passed=not fails, not_above_zero=fails)
else:
    O["verdict"]["J2c"] = "数据不全，不判"

# ---------------------------------------------------------------- printout
for k, v in MISSING.items():
    pr(f"missing {k}: {len(v)} files, e.g. {v[0]}")
for ds in a.datasets:
    ss = [s for s in SEEDS if (ds, s) in HAVE]
    if not ss:
        continue
    pr(f"\n===== {ds}  seeds {ss}  (accuracy, mean over 4 folds)")
    cols = [(f"s{s}", f"s{s}") for s in ss] + ([(f"mean{len(ss)}", f"mean of {len(ss)}")] if len(ss) > 1 else [])
    for st in ("CR", "CRD"):
        pr(f"  {st}: " + " | ".join(f"{lab}: " + " ".join(f"{k} {O['acc'][f'{ds}|{c}|{st}|{k}']:.2f}" for k in KEYS)
                                     for c, lab in cols))
        pr(f"  {st} hard windows (snr0 < {TAU:.0f} dB): " + " | ".join(
            f"s{s}: " + " ".join(f"{k} {O['hard'][f'{ds}|s{s}|{st}|{k}']:.1f}" for k in ("clean", "ours", "ours_P0", "B+2t", "Q alone"))
            for s in ss))
        for m, others in (("clean", list(BLS) + ["ours"]), ("ours", list(BLS) + ["ours_P0"])):
            for s in ss:
                for name in others:
                    key = f"{ds}|s{s}|{st}|{m} - {name}"
                    pr(f"    s{s} {m} - {name:8s} {fmt(O['cmp'][key])}  {word(O['cmp'][key])}")
            if len(ss) > 1:
                for name in others:
                    key = f"{ds}|{'+'.join(map(str, ss))}|{st}|{m} - {name}"
                    pr(f"    pooled {'+'.join(map(str, ss))} {m} - {name:8s} {fmt(O['pooled'][key])}  {word(O['pooled'][key])}")
    for s in ss:
        if f"{ds}|s{s}" in O["probes"]:
            pr(f"  P-aug probes s{s} (CR, all): " + " ".join(f"{k} {v:.2f}" for k, v in O["probes"][f"{ds}|s{s}"].items()))
pr(f"\nMAIN (supplementary registration 11-29, method 'clean'):")
pr(f"J1c (ManySig, 3 seeds pooled, clean - ASKNet, CR and CRD above 0): {O['verdict']['J1c']}")
pr(f"J2c (ManyRx s2024 and s2025, clean - each baseline, all above 0): {O['verdict']['J2c']}")
pr(f"ORIGINAL registration (two-reading version 'ours'):")
pr(f"J1 (ManySig, 3 seeds pooled, ours - ASKNet, CR and CRD above 0): {O['verdict']['J1']}")
pr(f"J2 (ManyRx s2024 and s2025, ours - each baseline, all above 0): {O['verdict']['J2']}")
if a.pipeline_test:
    pr("!!! PIPELINE TEST: verdict lines above are NOT exp-38 verdicts. !!!")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1, ensure_ascii=False)
print("\n".join(lines))
print("->", a.out)
