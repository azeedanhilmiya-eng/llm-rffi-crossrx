"""Experiment 42 evaluation (criteria registered 2026-12-01 in 千问实验记录.md before any exp-42 output existed; this
script was written after the run, before any A0 / A1 per-packet file was read; the A0 log lines - P alone over ALL
windows for every a - had been seen). User: "不要丢掉我们的帧检测模块。你按照你自己的想法先做吧".
The frame-state-aware complete reading is exp38_eval.full() copied unchanged (detector + B read twice + P on bad
windows); only the P-aug file inside it is replaced.

A0 (registered criterion H-A0): on bad windows (snr0 < 10 dB, detector fields from B's files) the accuracy of P(a*)
minus P(a = 1), ManyRx, seeds 2023-2025 x folds 0-3 (pretrained init); per test receiver the packet-count difference is
averaged over seeds, then a paired bootstrap over the 32 receivers (5000 resamples, RandomState(0)). H-A0 holds iff the
95 % lower bound is > 0 for CR AND CRD.
  Deviation (fixed before this script read any A0 per-packet file): seed 2024 fold 0 stopped at the registered a = 1
  check (CRD 78.120 vs reference 78.095, 4 packets > 3), so test receivers 0-7 have seeds 2023 and 2025 only.
  Main = per receiver the average over the seeds available; sensitivity = seeds 2023 and 2025 for all 32 receivers.
  H-A0 is declared only if BOTH versions pass.
  Report only: P alone over all windows; complete reading with P(a*) - complete reading with the original P-aug file;
  Delta(a) = P(a) - P(1) on bad windows for every a; the a* chosen; the shuffled-init control (seed 2023, 4 folds).
A1 (fold 0, seed 2023; registered continue rule, not a conclusion): (i) bad-window accuracy with CR and CRD pooled,
  arm >= P-aug + 2.0; (ii) complete reading with the arm's P - with P-aug >= -0.2 for CR and for CRD. Both -> expand
  (to be registered separately). Report: accuracy by frame state, training facts from the arm's json.
B1 (descriptive, no criterion): relative weight change per component and layer, pretrained / shuffled / random init.
usage (in results/4090): python3 ../../exp42_eval.py --out day_1201/exp42/exp42_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--a0", default="day_1201/exp42/a0")
ap.add_argument("--a1", default="day_1201/exp42/a1")
ap.add_argument("--b1", default="day_1201/exp42/b1/wdelta.json")
ap.add_argument("--arms", nargs="+", default=["frz", "lpft"])
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU, FOLDS, SEEDS = 0.5, 10.0, [0, 1, 2, 3], [2023, 2024, 2025]
ALPHAS = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5]
SETS = ("CR", "CRD")
# per-packet inputs that already exist (relative to results/4090), as exp38_eval.py PATHS (ManyRx)
B_PATH = {2023: "fsrB/fresh_B_r{r}.npz", 2024: "fair_1123/s2024/fresh_B_r{r}.npz", 2025: "fair_1123/s2025/fresh_B_r{r}.npz"}
Q_PATH = {2023: "night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz",            # experiment 33
          2024: "night_1129/exp38/fresh/fresh_paug_ManyRx_s2024_r{r}.npz",            # experiment 38
          2025: "night_1129/exp38/fresh/fresh_paug_ManyRx_s2025_r{r}.npz"}


# ---------------------------------------------------------------- readings: copied unchanged from exp38_eval.py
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


def f_of(B):   # exemption fractions from the training receivers' validation windows (as exp38_eval.py)
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    return np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])


def states(B, st):   # exp41_offline.py
    c, D, fl = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < TAU
    return {"aligned": (c == 0) & ~fl, "late": (c == 1) & (D > 0) & ~fl, "truncated": (c == 1) & (D < 0) & ~fl,
            "bad": fl, "bad, no L-STF run": fl & (c == 2)}


def same_order(B, Z, st, tag):
    for fld in ("y", "unit", "k"):
        assert np.array_equal(B[f"{st}_{fld}"].astype(int), Z[f"{st}_{fld}"].astype(int)), (tag, st, fld)


# ---------------------------------------------------------------- statistics (exp38_eval.py boot_d)
def boot_d(d):
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 1e-9).sum()), worse=int((d[:, 1] < -1e-9).sum()), n_rx=int(len(d)))


def rx_table(ok1, ok2, rx, mask):   # per receiver: [windows in mask, correct(ok1) - correct(ok2)]
    return {int(u): (int((mask & (rx == u)).sum()), int((ok1 & mask & (rx == u)).sum()) - int((ok2 & mask & (rx == u)).sum()))
            for u in np.unique(rx)}


def pool(tabs):   # tabs: {seed: {rx: (n, d)}} -> array [[n, mean d over the seeds that have this rx]]
    rxs = sorted(set().union(*[set(t) for t in tabs.values()]))
    rows = []
    for u in rxs:
        v = [t[u] for t in tabs.values() if u in t]
        ns = {n for n, _ in v}
        assert len(ns) == 1, f"window count of receiver {u} differs across seeds: {ns}"
        rows.append([v[0][0], float(np.mean([d for _, d in v]))])
    return np.array(rows, float)


O = dict(args=vars(a), deviation="seed 2024 fold 0 has no A0 output (registered a = 1 check failed on CRD by 1 packet); "
                                  "main = seeds available per receiver, sensitivity = seeds 2023 + 2025",
         missing=[], a0={}, a1={}, b1={})
TXT = []


def out(s=""):
    print(s)
    TXT.append(s)


# ---------------------------------------------------------------- A0
Bc, Fc = {}, {}


def getB(s, r):
    if (s, r) not in Bc:
        Bc[(s, r)] = np.load(B_PATH[s].format(r=r))
        Fc[(s, r)] = f_of(Bc[(s, r)])
    return Bc[(s, r)], Fc[(s, r)]


A0 = {}   # (kind, s, r) -> dict
for kind, seeds in (("pretrained", SEEDS), ("shuffled", [2023])):
    for s in seeds:
        for r in FOLDS:
            jf = os.path.join(a.a0, f"wise_{kind}_s{s}_r{r}.json")
            npzs = {al: os.path.join(a.a0, f"wise_{kind}_s{s}_r{r}_a{al:g}.npz") for al in ALPHAS}
            if not os.path.exists(jf) or not all(os.path.exists(p) for p in npzs.values()):
                O["missing"].append(f"A0 {kind} s{s} r{r}")
                continue
            J = json.load(open(jf))
            ast = float(J["a_star"])
            B, f = getB(s, r)
            Q = np.load(Q_PATH[s].format(r=r)) if kind == "pretrained" else None
            P = {al: np.load(p) for al, p in npzs.items()}
            e = dict(a_star=ast, json=J)
            for st in SETS:
                y = B[f"{st}_y"].astype(int)
                for al in ALPHAS:
                    same_order(B, P[al], st, f"{kind} s{s} r{r} a{al:g}")
                if Q is not None:
                    same_order(B, Q, st, f"P-aug s{s} r{r}")
                rx = r * 100 + B[f"{st}_unit"].astype(int) // 10
                e[st] = dict(y=y, rx=rx, hard=B[f"{st}_snr0"] < TAU, states=states(B, st),
                             okP={al: P[al][f"{st}_logits"].argmax(1) == y for al in ALPHAS},
                             okF_star=full(B, f, P[ast], st) == y, okF_1=full(B, f, P[1.0], st) == y,
                             okF_Q=(full(B, f, Q, st) == y) if Q is not None else None)
            A0[(kind, s, r)] = e


def a0_stat(kind, seeds, st, which, mask_kind="hard", al=None):
    """which: 'P' -> P(a*) [or P(al)] - P(1); 'F' -> complete reading with P(a*) - with the original P-aug file;
    'F1' -> complete reading with P(a*) - with P(1)."""
    tabs = {}
    for s in seeds:
        t = {}
        for r in FOLDS:
            e = A0.get((kind, s, r))
            if e is None:
                continue
            E = e[st]
            m = E["hard"] if mask_kind == "hard" else np.ones(len(E["y"]), bool)
            if which == "P":
                t.update(rx_table(E["okP"][e["a_star"] if al is None else al], E["okP"][1.0], E["rx"], m))
            elif which == "F":
                t.update(rx_table(E["okF_star"], E["okF_Q"], E["rx"], m))
            else:
                t.update(rx_table(E["okF_star"], E["okF_1"], E["rx"], m))
        if t:
            tabs[s] = t
    return boot_d(pool(tabs))


def fmt(c):
    return f"{c['gain']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}] ({c['better']}+/{c['worse']}-/{c['n_rx']})"


out("== A0 weight interpolation, ManyRx, pretrained init (seeds 2023-2025; s2024 r0 missing)")
out("   a* per checkpoint: " + ", ".join(f"s{s} r{r} {A0[('pretrained', s, r)]['a_star']:g}"
                                       for s in SEEDS for r in FOLDS if ("pretrained", s, r) in A0))
# hard masks must not depend on the seed (detector fields)
for r in FOLDS:
    hs = [A0[("pretrained", s, r)] for s in SEEDS if ("pretrained", s, r) in A0]
    for e in hs[1:]:
        for st in SETS:
            assert np.array_equal(hs[0][st]["hard"], e[st]["hard"]) and np.array_equal(hs[0][st]["rx"], e[st]["rx"]), \
                ("bad-window mask differs across seeds", r, st)
VERS = {"main (seeds available per receiver)": SEEDS, "sensitivity (seeds 2023 + 2025)": [2023, 2025]}
O["a0"]["criterion"] = {}
verdict = {}
for vn, seeds in VERS.items():
    out(f"-- registered criterion, {vn}: bad windows, P(a*) - P(a=1), pp [95% CI] (receivers +/-/n)")
    ok = True
    for st in SETS:
        c = a0_stat("pretrained", seeds, st, "P")
        O["a0"]["criterion"][f"{vn}|{st}"] = c
        ok &= c["ci"][0] > 0
        out(f"   {st}: {fmt(c)}")
    verdict[vn] = ok
O["a0"]["H_A0"] = bool(all(verdict.values()))
out(f"   H-A0 {'HOLDS' if O['a0']['H_A0'] else 'NOT established'} (needs CR and CRD lower bounds > 0 in both versions: "
    + ", ".join(f"{k.split(' ')[0]} {'pass' if v else 'fail'}" for k, v in verdict.items()) + ")")
out("-- report only (main version)")
O["a0"]["report"] = {}
for st in SETS:
    for lab, which, mk in (("P alone, all windows, P(a*) - P(1)", "P", "all"),
                           ("complete reading with P(a*) - with original P-aug, all windows", "F", "all"),
                           ("complete reading with P(a*) - with original P-aug, bad windows", "F", "hard")):
        c = a0_stat("pretrained", SEEDS, st, which, mk)
        O["a0"]["report"][f"{lab}|{st}"] = c
        out(f"   {st} {lab}: {fmt(c)}")
out("-- Delta(a) = P(a) - P(1) on bad windows, main version (pp)")
O["a0"]["curve"] = {}
for kind, seeds in (("pretrained", SEEDS), ("shuffled", [2023])):
    for st in SETS:
        row = {f"{al:g}": a0_stat(kind, seeds, st, "P", "hard", al=al)["gain"] for al in ALPHAS[1:]}
        O["a0"]["curve"][f"{kind}|{st}"] = row
        out(f"   {kind:10s} {st:3s}: " + "  ".join(f"a={k} {v:+.2f}" for k, v in row.items()))
out("-- shuffled-init control (seed 2023, 4 folds; report only)")
O["a0"]["shuffled"] = {}
for st in SETS:
    for lab, which, mk in (("bad windows, P(a*) - P(1)", "P", "hard"), ("all windows, P(a*) - P(1)", "P", "all"),
                           ("complete reading P(a*) - P(1), all windows", "F1", "all")):
        c = a0_stat("shuffled", [2023], st, which, mk)
        O["a0"]["shuffled"][f"{lab}|{st}"] = c
        out(f"   {st} {lab}: {fmt(c)}")
out("   a*: " + ", ".join(f"r{r} {A0[('shuffled', 2023, r)]['a_star']:g}" for r in FOLDS if ("shuffled", 2023, r) in A0))

# ---------------------------------------------------------------- A1
out("\n== A1 fine-tuning arms, fold 0, seed 2023 (control: experiment-33 P-aug fold 0)")
B, f = getB(2023, 0)
Q = np.load(Q_PATH[2023].format(r=0))
for st in SETS:
    same_order(B, Q, st, "P-aug r0")
for arm in a.arms:
    tag = f"qwen_Qwen3.5-0.8B_pretrained_{arm}_saug_r0_s2023"
    pf, jf = os.path.join(a.a1, "fresh", f"fresh_{arm}_r0.npz"), os.path.join(a.a1, tag + ".json")
    if not (os.path.exists(pf) and os.path.exists(jf)):
        O["missing"].append(f"A1 {arm}")
        out(f"-- {arm}: output not available yet")
        continue
    Z, J = np.load(pf), json.load(open(jf))
    res = dict(states={})
    hard_ok = {"arm": [], "P-aug": []}
    for st in SETS:
        same_order(B, Z, st, f"{arm} r0")
        y = B[f"{st}_y"].astype(int)
        hd = B[f"{st}_snr0"] < TAU
        okZ, okQ = Z[f"{st}_logits"].argmax(1) == y, Q[f"{st}_logits"].argmax(1) == y
        hard_ok["arm"].append(okZ[hd])
        hard_ok["P-aug"].append(okQ[hd])
        fZ, fQ = full(B, f, Z, st) == y, full(B, f, Q, st) == y
        res[f"{st}|complete reading"] = dict(arm=float(100 * fZ.mean()), paug=float(100 * fQ.mean()),
                                             diff=float(100 * (fZ.mean() - fQ.mean())))
        res[f"{st}|P alone"] = dict(arm=float(100 * okZ.mean()), paug=float(100 * okQ.mean()))
        for t, m in states(B, st).items():
            res["states"][f"{st}|{t}"] = dict(share=float(100 * m.mean()), P_arm=float(100 * okZ[m].mean()),
                                              P_paug=float(100 * okQ[m].mean()), full_arm=float(100 * fZ[m].mean()),
                                              full_paug=float(100 * fQ[m].mean()))
    ha, hq = np.concatenate(hard_ok["arm"]), np.concatenate(hard_ok["P-aug"])
    res["bad pooled"] = dict(arm=float(100 * ha.mean()), paug=float(100 * hq.mean()), diff=float(100 * (ha.mean() - hq.mean())),
                             n=int(len(ha)))
    c1 = res["bad pooled"]["diff"] >= 2.0
    c2 = all(res[f"{st}|complete reading"]["diff"] >= -0.2 for st in SETS)
    res.update(rule_i=bool(c1), rule_ii=bool(c2), expand=bool(c1 and c2))
    v7 = J.get("v7", {})
    res["train"] = {k: J.get(k) for k in ("trainable_params", "n_trainable", "epochs", "best_epoch", "time_s", "eval")
                    if k in J}
    res["train"]["v7"] = v7
    O["a1"][arm] = res
    out(f"-- {arm}: (i) bad windows CR+CRD pooled (n={res['bad pooled']['n']}): arm {res['bad pooled']['arm']:.2f} vs "
        f"P-aug {res['bad pooled']['paug']:.2f} -> {res['bad pooled']['diff']:+.2f} pp (needs >= +2.0): "
        f"{'pass' if c1 else 'fail'}")
    out(f"   (ii) complete reading: " + "; ".join(
        f"{st} {res[f'{st}|complete reading']['arm']:.2f} vs {res[f'{st}|complete reading']['paug']:.2f} "
        f"({res[f'{st}|complete reading']['diff']:+.2f})" for st in SETS) + f" (needs >= -0.2 each): {'pass' if c2 else 'fail'}")
    out(f"   -> {'EXPAND (register first)' if res['expand'] else 'do not expand'}")
    out("   P alone: " + "; ".join(f"{st} {res[f'{st}|P alone']['arm']:.2f} vs P-aug {res[f'{st}|P alone']['paug']:.2f}"
                                 for st in SETS))
    for st in SETS:
        out(f"   by state {st} (share | P arm / P-aug | complete arm / P-aug): " + "; ".join(
            f"{t} {v['share']:.1f}% | {v['P_arm']:.1f}/{v['P_paug']:.1f} | {v['full_arm']:.1f}/{v['full_paug']:.1f}"
            for k, v in res["states"].items() if k.startswith(st + "|") for t in [k.split("|")[1]]))

# ---------------------------------------------------------------- B1
out("\n== B1 relative weight change (descriptive)")
if os.path.exists(a.b1):
    W = json.load(open(a.b1))["res"]
    comps = ["full_attn", "deltanet", "mlp", "norm", "other"]
    for kind in ("pretrained", "shuffled", "random"):
        per = {c: [] for c in comps}
        layer_rows = {}
        for r in FOLDS:
            plc = W[f"r{r}|{kind}"]["per_layer_component"]
            for key, v in plc.items():
                L, c = key.split("|")
                if v is not None:
                    per[c].append(v)
                    layer_rows.setdefault((int(L), c), []).append(v)
        O["b1"][kind] = dict(median_rel={f"r{r}": W[f"r{r}|{kind}"]["median_rel"] for r in FOLDS},
                             component_mean={c: float(np.mean(v)) if v else None for c, v in per.items()},
                             layer={f"{L}|{c}": float(np.mean(v)) for (L, c), v in sorted(layer_rows.items())})
        out(f"   {kind:10s} mean over layers and folds: " + "  ".join(
            f"{c} {np.mean(v):.3f}" for c, v in per.items() if v))
    for c in ("full_attn", "deltanet", "mlp"):
        rows = sorted({int(k.split("|")[0]) for k in O["b1"]["pretrained"]["layer"] if k.endswith("|" + c)})
        out(f"   {c} by layer (pretrained / shuffled): " + "  ".join(
            f"L{L} {O['b1']['pretrained']['layer'][f'{L}|{c}']:.2f}/{O['b1']['shuffled']['layer'][f'{L}|{c}']:.2f}"
            for L in rows))
else:
    O["missing"].append("B1 wdelta.json")
    out("   wdelta.json not available")

out(f"\nmissing: {O['missing']}")
json.dump(O, open(a.out, "w"), indent=1, default=lambda x: None)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(TXT) + "\n")
