"""Experiment 44 evaluation (pre-registered in 千问实验记录.md, 2026-12-02 14:00; this script was written before any
experiment-44 output existed; user "写代码"). ManyRx, seed 2023; P alone = argmax of the reader's logits; the complete
reading = exp38_eval.full() (frame detector and B unchanged, only P replaced); bad windows = snr0 < 10 dB.
Controls (existing): pretrained = experiment 33 P-aug, shuffled = experiment 35 E5, folds 0-3.
A  keep deltanet / keep first_half on 4 folds (fold 0 from experiment 43, folds 1-3 from experiment 44): accuracy of P
   alone on the new receivers per test receiver (32; RX = fold * 100 + unit // 10), CR and CRD separately, all windows;
   R = mean over receivers of (variant - shuffled) / mean over receivers of (pretrained - shuffled); 95 % interval from
   a paired bootstrap over receivers (5000, RandomState(0)), numerator and denominator recomputed on every draw.
   Verdict per variant: the lower bounds for CR and CRD both >= 0.5 -> "recovers at least half on 4 folds", else "not
   confirmed". Folds 1-3 alone (24 receivers) are reported; if their point estimate is < 0.5 the conclusion must say
   "carried mainly by the pilot fold". Report only: window-pooled differences (e5_eval.py's bootstrap) of P alone and of
   the complete reading against both controls, all and bad windows; seen_same / seen_d34 and training facts.
   keep deltanet_first_half is judged the same way once its folds 1-3 exist (extension triggered by B).
B  fold 0, R exactly as exp43_eval.py (P alone, CR + CRD windows pooled). Verdict: deltanet_first_half >= 0.5 and
   deltanet_second_half < 0.5 -> "support" (extend deltanet_first_half to folds 1-3, already registered); both < 0.5 ->
   "half of the DeltaNet layers is not enough"; deltanet_second_half >= 0.5 -> "contradicts the guess". R differences
   below about 0.4 are not interpreted.
C  mech_p3.py output (fold 0): heads (6 full-attention layers x 8) with PI5 > 1.5 on good windows. Groups by fold-0 R:
   recovered = pretrained, keep deltanet, keep first_half and the B variants with R >= 0.5; not recovered = shuffled,
   keep full_attn, keep second_half, keep mlp and the B variants with R < 0.5 (models missing from the file are left out
   and listed). Verdict: the smallest count among the recovered > the largest among the others -> "support", else "not
   supported". Report: max PI5, the hidden-state period contrast per layer, the self-check differences, mech_p3's CR
   accuracy against the fresh file of the same checkpoint.
Self-test (always): e5_eval.py's pretrained - shuffled numbers (e35/exp35_E5.json) are reproduced exactly.
--pipeline_test: variant files replaced by controls (deltanet, deltanet_first_half := pretrained; first_half,
   deltanet_second_half := shuffled) and C read from experiment 30's mech1124/p_r0.npz (recovered := pre, other := rand);
   expected R = 1 / 0 exactly and C "support". Not an experiment-44 result.
usage (in results/4090): python3 ../../exp44_eval.py --out day_1202/exp44/exp44_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="day_1202/exp44")
ap.add_argument("--dir43", default="day_1201/exp43")
ap.add_argument("--out", required=True)
ap.add_argument("--pipeline_test", action="store_true")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
THR, TAU, SETS, NB = 0.5, 10.0, ("CR", "CRD"), 5000
PRE, SHUF = "night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz", "e35/fresh/fresh_shuf_r{r}.npz"
K43 = ["mlp", "deltanet", "full_attn", "first_half", "second_half"]
KB = ["deltanet_first_half", "deltanet_second_half"]
TAGJ = "qwen_Qwen3.5-0.8B_shuffled_keep-{k}_saug_r{r}_s2023.json"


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


def f_of(B):
    ys, cs, Ds = B["seen_same_y"].astype(int), B["seen_same_cls"].astype(int), B["seen_same_D"].astype(int)
    return np.array([np.mean((cs[ys == t] == 1) & (Ds[ys == t] > 0)) for t in range(int(ys.max()) + 1)])


BS = {r: np.load(f"fsrB/fresh_B_r{r}.npz") for r in range(4)}
FS = {r: f_of(BS[r]) for r in range(4)}


def fresh_path(k, r):
    if k == "pre":
        return PRE.format(r=r)
    if k == "shuf":
        return SHUF.format(r=r)
    if a.pipeline_test and k in ("deltanet", "first_half") + tuple(KB):
        return {"deltanet": PRE, "first_half": SHUF, "deltanet_first_half": PRE, "deltanet_second_half": SHUF}[k].format(r=r)
    d = a.dir43 if (r == 0 and k in K43) else a.dir
    return os.path.join(d, "fresh", f"fresh_keep-{k}_r{r}.npz")


def json_path(k, r):
    return os.path.join(a.dir43 if (r == 0 and k in K43) else a.dir, TAGJ.format(k=k, r=r))


def per_window(k, r):
    """dict per set: ok_P, ok_F (complete reading), bad, rx for model k on fold r"""
    B, Z = BS[r], np.load(fresh_path(k, r))
    out = {}
    for st in SETS:
        for fld in ("y", "unit", "k"):
            assert np.array_equal(B[f"{st}_{fld}"].astype(int), Z[f"{st}_{fld}"].astype(int)), (k, r, st, fld)
        y = B[f"{st}_y"].astype(int)
        out[st] = dict(ok_P=Z[f"{st}_logits"].argmax(1) == y, ok_F=full(B, FS[r], Z, st) == y, bad=B[f"{st}_snr0"] < TAU,
                       rx=r * 100 + B[f"{st}_unit"].astype(int) // 10)
    return out


def cat(W, folds, st, key, mask=None):
    return np.concatenate([W[r][st][key][W[r][st][mask]] if mask else W[r][st][key] for r in folds])


def per_rx(ok, rx):
    u = np.unique(rx)
    return u, np.array([100 * ok[rx == v].mean() for v in u])


def r_boot(num, den):
    rs = np.random.RandomState(0)
    n = len(num)
    bs = []
    for _ in range(NB):
        i = rs.randint(0, n, n)
        bs.append(num[i].mean() / den[i].mean())
    return dict(R=float(num.mean() / den.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                num=float(num.mean()), den=float(den.mean()), n_rx=int(n))


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


O = dict(args=vars(a), selftest={}, A={}, B={}, C={}, missing=[])
L = []
W = {"pre": {r: per_window("pre", r) for r in range(4)}, "shuf": {r: per_window("shuf", r) for r in range(4)}}
# ---------------------------------------------------------------- self-test: e5_eval.py's pre - shuffled, exactly
E5 = json.load(open("e35/exp35_E5.json"))["cmp"]
for st in SETS:
    got = boot_e5(cat(W["pre"], range(4), st, "ok_P"), cat(W["shuf"], range(4), st, "ok_P"), cat(W["pre"], range(4), st, "rx"))
    ref = E5[f"{st}|all|pre-shuf"]
    assert abs(got["gain"] - ref["gain"]) < 1e-9 and np.allclose(got["ci"], ref["ci"], atol=1e-9), (st, got, ref)
    O["selftest"][st] = got
L.append(f"self-test: e5_eval pre - shuffled reproduced exactly: CR {O['selftest']['CR']['gain']:+.2f} "
         f"{[round(x, 2) for x in O['selftest']['CR']['ci']]}, CRD {O['selftest']['CRD']['gain']:+.2f} "
         f"{[round(x, 2) for x in O['selftest']['CRD']['ci']]}")


def train_facts(k, r):
    jf = json_path(k, r)
    if a.pipeline_test or not os.path.exists(jf):
        return None
    J = json.load(open(jf))
    h = J["history"]
    cond = list(J["res"].values())[0]["cond"]
    return dict(epochs=len(h), best_epoch=min(h, key=lambda e: e["val_loss"])["epoch"], minutes=round(sum(e["sec"] for e in h) / 60, 1),
                v8=J.get("v8"), json_acc={c: round(cond[c]["overall"]["all"], 3) for c in ("seen_same", "seen_d34", "CR", "CRD") if c in cond})


# ---------------------------------------------------------------- A: 4 folds
L.append("== A: P alone on the new receivers, R = mean_rx(variant - shuffled) / mean_rx(pretrained - shuffled), 95 % CI")
for k in ["deltanet", "first_half", "deltanet_first_half"]:
    miss = [r for r in range(4) if not os.path.exists(fresh_path(k, r))]
    if miss:
        O["missing"].append(f"A {k} folds {miss}")
        continue
    W[k] = {r: per_window(k, r) for r in range(4)}
    res = {}
    for folds, tag in ((range(4), "4 folds"), (range(1, 4), "folds 1-3")):
        for st in SETS:
            u, av = per_rx(cat(W[k], folds, st, "ok_P"), cat(W[k], folds, st, "rx"))
            u2, ap_ = per_rx(cat(W["pre"], folds, st, "ok_P"), cat(W["pre"], folds, st, "rx"))
            u3, as_ = per_rx(cat(W["shuf"], folds, st, "ok_P"), cat(W["shuf"], folds, st, "rx"))
            assert np.array_equal(u, u2) and np.array_equal(u, u3)
            res[f"{tag}|{st}"] = r_boot(av - as_, ap_ - as_)
    ok = all(res[f"4 folds|{st}"]["ci"][0] >= 0.5 for st in SETS)
    rep = {}
    for st in SETS:
        for sub in ("all", "bad"):
            for kind in ("P", "F"):
                key = "ok_" + kind
                o1 = cat(W[k], range(4), st, key, None if sub == "all" else "bad")
                rx = cat(W[k], range(4), st, "rx", None if sub == "all" else "bad")
                for c in ("pre", "shuf"):
                    rep[f"{kind}|{st}|{sub}|var-{c}"] = boot_e5(o1, cat(W[c], range(4), st, key, None if sub == "all" else "bad"), rx)
                rep[f"{kind}|{st}|{sub}|acc"] = {m: float(100 * cat(W[m], range(4), st, key, None if sub == "all" else "bad").mean())
                                                 for m in ("pre", "shuf", k)}
    flag = any(res[f"folds 1-3|{st}"]["R"] < 0.5 for st in SETS)
    O["A"][k] = dict(R=res, verdict="recovers at least half on 4 folds" if ok else "not confirmed on 4 folds",
                     flag_pilot_fold=flag, report=rep, train={r: train_facts(k, r) for r in range(4)})
    for tag in ("4 folds", "folds 1-3"):
        L.append(f"  keep {k:20s} {tag:9s} " + "  ".join(
            f"{st} R {res[f'{tag}|{st}']['R']:.2f} [{res[f'{tag}|{st}']['ci'][0]:.2f}, {res[f'{tag}|{st}']['ci'][1]:.2f}]"
            f" (num {res[f'{tag}|{st}']['num']:+.2f} / den {res[f'{tag}|{st}']['den']:+.2f}, {res[f'{tag}|{st}']['n_rx']} rx)" for st in SETS))
    L.append(f"    verdict: {O['A'][k]['verdict']}" + ("; folds 1-3 point estimate < 0.5: say 'carried mainly by the pilot fold'" if flag else ""))
    for st in SETS:
        for sub in ("all", "bad"):
            for kind, nm in (("P", "P alone"), ("F", "complete")):
                acc = rep[f"{kind}|{st}|{sub}|acc"]
                L.append(f"    {nm:8s} {st:3s} {sub:3s}: pre {acc['pre']:.2f} shuf {acc['shuf']:.2f} var {acc[k]:.2f} | var-pre "
                         f"{rep[f'{kind}|{st}|{sub}|var-pre']['gain']:+.2f} {[round(x, 2) for x in rep[f'{kind}|{st}|{sub}|var-pre']['ci']]}"
                         f" var-shuf {rep[f'{kind}|{st}|{sub}|var-shuf']['gain']:+.2f} {[round(x, 2) for x in rep[f'{kind}|{st}|{sub}|var-shuf']['ci']]}")
    for r in range(4):
        if O["A"][k]["train"][r]:
            L.append(f"    train r{r}: {O['A'][k]['train'][r]}")


# ---------------------------------------------------------------- B: fold 0, R as exp43_eval.py
def scores0(k):
    Wk = W[k][0] if k in W else per_window(k, 0)
    s = {}
    for nm, key in (("P", "ok_P"), ("complete", "ok_F")):
        for st in SETS:
            s[f"{nm}|{st}|all"] = float(100 * Wk[st][key].mean())
            s[f"{nm}|{st}|bad"] = float(100 * Wk[st][key][Wk[st]["bad"]].mean())
        s[f"{nm}|pooled|all"] = float(100 * np.concatenate([Wk[st][key] for st in SETS]).mean())
        s[f"{nm}|pooled|bad"] = float(100 * np.concatenate([Wk[st][key][Wk[st]["bad"]] for st in SETS]).mean())
    return s


S0 = {"pretrained": scores0("pre"), "shuffled": scores0("shuf")}
for k in K43 + KB:
    if os.path.exists(fresh_path(k, 0)):
        S0[f"keep {k}"] = scores0(k)
    else:
        O["missing"].append(f"B/C fold 0 {k}")
R0 = {}
for name, s in S0.items():
    for key in ("P|pooled|all", "P|pooled|bad"):
        s[f"R|{key}"] = float((s[key] - S0["shuffled"][key]) / (S0["pretrained"][key] - S0["shuffled"][key]))
    R0[name] = s["R|P|pooled|all"]
L.append("== B (fold 0): P alone CR+CRD pooled, R as experiment 43; complete reading CR / CRD / bad")
for name, s in S0.items():
    L.append(f"  {name:28s} {s['P|pooled|all']:6.2f} R {s['R|P|pooled|all']:5.2f} | bad {s['P|pooled|bad']:6.2f} R {s['R|P|pooled|bad']:5.2f}"
             f" | complete {s['complete|CR|all']:.2f} / {s['complete|CRD|all']:.2f} / {s['complete|pooled|bad']:.2f}"
             + (f" | train {train_facts(name[5:], 0)}" if name[5:] in KB else ""))
if all(f"keep {k}" in R0 for k in KB):
    r1, r2 = R0["keep deltanet_first_half"], R0["keep deltanet_second_half"]
    vb = ("support: the structure sits mainly in the DeltaNet layers of the first half -> extend deltanet_first_half to folds 1-3 "
          "(registered)" if r1 >= 0.5 and r2 < 0.5 else
          "contradicts the guess (second-half DeltaNet >= 0.5)" if r2 >= 0.5 else "half of the DeltaNet layers is not enough")
    O["B"] = dict(R_first=r1, R_second=r2, verdict=vb)
    L.append(f"  verdict B: {vb} (R first {r1:.2f}, second {r2:.2f}; differences < ~0.4 not interpreted)")
O["B"]["scores"] = S0

# ---------------------------------------------------------------- C: periodic attention (fold 0)
NAMES = ["pretrained", "shuffled"] + [f"keep-{k}" for k in K43 + KB]
rec = {"pretrained", "keep-deltanet", "keep-first_half"} | {f"keep-{k}" for k in KB if R0.get(f"keep {k}", -9) >= 0.5}
notrec = {"shuffled", "keep-full_attn", "keep-second_half", "keep-mlp"} | {f"keep-{k}" for k in KB if f"keep {k}" in R0 and R0[f"keep {k}"] < 0.5}
mf = "mech1124/p_r0.npz" if a.pipeline_test else os.path.join(a.dir, "mech", "mech44_r0.npz")
if os.path.exists(mf):
    M = np.load(mf)
    info = json.loads(str(M["info"]))
    get = (lambda n, key: M[("pre" if n in rec else "rand") + "_" + key]) if a.pipeline_test else (lambda n, key: M[f"{n}_{key}"])
    have = [n for n in NAMES if a.pipeline_test or f"{n}_attn_good" in M.files]
    C = {}
    for n in have:
        at, hg = get(n, "attn_good"), get(n, "hid_good")
        pi5 = at[..., 5] / np.maximum((at[..., 4] + at[..., 6]) / 2, 1e-12)
        C[n] = dict(heads_pi5_gt_1p5=int((pi5 > 1.5).sum()), pi5_max=float(pi5.max()),
                    hid_contrast5=[round(float(v), 4) for v in hg[:, 5] - (hg[:, 4] + hg[:, 6]) / 2])
        if not a.pipeline_test:
            fr = {"pretrained": PRE.format(r=0), "shuffled": SHUF.format(r=0)}.get(n, fresh_path(n[5:], 0))
            if os.path.exists(fr):
                Z = np.load(fr)
                C[n]["cr_fresh"] = float(100 * (Z["CR_logits"].argmax(1) == Z["CR_y"]).mean())
                C[n]["cr_mech"] = info["models"][n]["cr_acc"]
    bad_ck = [n for n in have if "cr_mech" in C[n] and abs(C[n]["cr_mech"] - C[n]["cr_fresh"]) > 0.1]   # wrong load: left out
    have = [n for n in have if n not in bad_ck]
    O["C_cr_mismatch_left_out"] = bad_ck
    g1, g2 = [n for n in have if n in rec], [n for n in have if n in notrec]
    vc = None
    if g1 and g2:
        vc = ("support: every model that recovered the gap learned to look back by periods"
              if min(C[n]["heads_pi5_gt_1p5"] for n in g1) > max(C[n]["heads_pi5_gt_1p5"] for n in g2)
              else "not supported: periodic look-back heads do not separate the two groups")
    O["C"] = dict(file=mf, models=C, recovered=g1, not_recovered=g2, left_out=[n for n in NAMES if n not in have], verdict=vc)
    sc = os.path.join(a.dir, "mech", "selfcheck_p_r0.npz")
    if os.path.exists(sc):
        O["C"]["selfcheck"] = json.loads(str(np.load(sc)["info"])).get("ref")
    L.append("== C (fold 0): heads with PI5 > 1.5 (of 48, good windows), max PI5, hidden period contrast (input tokens; max over "
             "decoder layers 1-24 and where)")
    for n in have:
        c = C[n]
        hc = np.array(c["hid_contrast5"])
        L.append(f"  {n:26s} {'recovered' if n in rec else 'not' if n in notrec else '?':9s} heads {c['heads_pi5_gt_1p5']:2d}  max PI5 "
                 f"{c['pi5_max']:7.2f}  contrast input {hc[0]:+.3f}, max {hc[1:].max():+.3f} after layer {int(hc[1:].argmax()) + 1}"
                 + (f"  CR mech {c['cr_mech']:.2f} / fresh {c['cr_fresh']:.2f}" if "cr_mech" in c else ""))
    L.append(f"  verdict C: {vc}; left out: {O['C']['left_out']}")
else:
    O["missing"].append(f"C {mf}")
L.append(f"missing: {O['missing']}")
if a.pipeline_test:
    L.insert(0, "PIPELINE TEST (variant files replaced by controls; C from experiment 30): NOT an experiment-44 result")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
