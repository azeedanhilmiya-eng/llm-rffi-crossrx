"""Experiment 66 evaluation (stage A), written before any experiment-66 output existed (pre-registered in 千问实验记录.md,
2026-12-04 18:25). ManyRx, seed 2023, 4 folds, window-pooled; paired bootstrap over 32 receivers (5000, RandomState(0)).
Candidates (small_run16.py, arm O, posterior-weighted orbit): OPM (mix), OPMS (mix + per-branch CE), OPW (feat + per-branch CE).
References: OPSR and TAR (experiment 63; TAR is an internal check only).
  P1 CR after zero-padded shifts of 8 and 16 (fold mean) >= own clean CR (fold mean) - 1.0.
  P2 (a) cand - OPSR all windows, CR and CRD points >= -0.3; (b) hard windows (weak + no L-STF) >= -1.0;
     (c) aligned windows, cand - TAR >= -0.1.
  P3 (a) normalised weight entropy H(w) / log 9, mean on no-L-STF windows minus mean on aligned windows > 0 with lower
     bound > 0 (CR and CRD); (b) CR windows with cls 1 and |D| <= 20: Pearson correlation of E_w[s] with D <= -0.5.
usage (in results/4090): python3 ../../exp66_eval.py --dir day_1204/exp66 --out day_1204/exp66/exp66_eval.json
"""
import argparse
import json
import math
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ref", default="day_1204/exp63/ManyRx")
ap.add_argument("--states", default="fsrB")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
CN, SETS = ["seen_same", "seen_d34", "CR", "CRD"], ("CR", "CRD")
S5 = ["aligned", "late", "truncated", "weak", "no L-STF"]
SH = np.arange(-20, 21, 5)
CAND = {"OPM": ("smallO_ManyRx_d64_noaug_m20s5_wmix_reg", dict(orbit_weight="mix", orbit_loss="none")),
        "OPMS": ("smallO_ManyRx_d64_noaug_m20s5_osup_wmix_reg", dict(orbit_weight="mix", orbit_loss="sup")),
        "OPW": ("smallO_ManyRx_d64_noaug_m20s5_osup_wfeat_reg", dict(orbit_weight="feat", orbit_loss="sup"))}
REF = {"OPSR": "smallO_ManyRx_d64_noaug_m20s5_osup_reg", "TAR": "smallT_ManyRx_d64_saug_reg"}
COMMON = dict(arm="O", orbit_max=20, orbit_step=5, wd=1e-4, label_smooth=0.1, dataset="ManyRx", seed=2023)


def boot_diff(o1, o2, rx):
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return [float(100 * d[:, 1].sum() / d[:, 0].sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_ent(H, st, rx):
    """pooled mean H on no-L-STF windows minus pooled mean H on aligned windows, receivers resampled"""
    us = np.unique(rx)
    t = np.array([[H[(rx == u) & (st == 4)].sum(), ((rx == u) & (st == 4)).sum(), H[(rx == u) & (st == 0)].sum(), ((rx == u) & (st == 0)).sum()]
                  for u in us], float)
    f = lambda T: T[:, 0].sum() / T[:, 1].sum() - T[:, 2].sum() / T[:, 3].sum()  # noqa: E731
    rs = np.random.RandomState(0)
    bs = [f(t[rs.randint(0, len(t), len(t))]) for _ in range(5000)]
    return [float(f(t)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


present = [c for c, (t, _) in CAND.items() if all(os.path.exists(os.path.join(a.dir, "ManyRx", f"{t}_r{r}_s2023.json")) for r in range(4))]
OK, W, RX, ST, DD, CL, info = {}, {}, {}, {}, {}, {}, {}
for r in range(4):
    B = np.load(os.path.join(a.states, f"fresh_B_r{r}.npz"))
    for i, st in enumerate(CN):
        if st not in SETS:
            continue
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, D, s0 = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"]
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2)))))
        DD.setdefault(st, []).append(D)
        CL.setdefault(st, []).append(cls)
        for m, (d_, t_) in [(c, (os.path.join(a.dir, "ManyRx"), CAND[c][0])) for c in present] + [(k, (a.ref, v)) for k, v in REF.items()]:
            Z = np.load(os.path.join(d_, f"probs_{t_}_r{r}_s2023.npz"))
            mm = Z["cond"] == i
            assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (m, r, st)
            OK.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
            if m in CAND:
                w = Z["orbit_w"][mm].astype(np.float64)
                assert w.shape[1] == len(SH) and np.allclose(w.sum(1), 1, atol=5e-3), (m, r, st)
                W.setdefault((m, st), []).append(w / w.sum(1, keepdims=True))
    for m in present + list(REF):
        t_ = CAND[m][0] if m in CAND else REF[m]
        d_ = os.path.join(a.dir, "ManyRx") if m in CAND else a.ref
        J = json.load(open(os.path.join(d_, f"{t_}_r{r}_s2023.json")))
        A_ = J["args"]
        assert A_["round"] == r and A_["seed"] == 2023 and not A_["max_steps"], (m, r)
        if m in CAND:
            for k, v in {**COMMON, **CAND[m][1]}.items():
                assert A_.get(k) == v, (m, r, k, A_.get(k))
            assert not A_.get("shift_aug") and J["selfcheck"]["exp66"]["orbit_weight"] == CAND[m][1]["orbit_weight"], (m, r)
        c = J["res"][f"r{r}_s2023"]["cond"]
        info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), clean=c["CR"]["overall"]["all"], z8=J["cr_shift"]["zshift8"], z16=J["cr_shift"]["zshift16"])
cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
OK, W, RX, ST, DD, CL = cat(OK), cat(W), cat(RX), cat(ST), cat(DD), cat(CL)
O = dict(present=present, acc={}, shift={}, diff={}, weights={}, verdict={}, info=info)
L = [f"=== experiment 66 stage A (ManyRx seed 2023, 4 folds); candidates with 4 folds: {present}",
     "   model  CR all (aligned / late / truncated / weak / no L-STF)        CRD all   | CR clean / shift 8 / shift 16 (fold means)"]
for m in present + list(REF):
    O["acc"][m] = {st: [float(100 * OK[(m, st)].mean())] + [float(100 * OK[(m, st)][ST[st] == s].mean()) for s in range(5)] for st in SETS}
    O["shift"][m] = {k: float(np.mean([info[f"{m}|r{r}"][k] for r in range(4)])) for k in ("clean", "z8", "z16")}
    q, s_ = O["acc"][m], O["shift"][m]
    L.append(f"   {m:5s}  {q['CR'][0]:6.2f} ({' / '.join(f'{v:.1f}' for v in q['CR'][1:])})  {q['CRD'][0]:6.2f}"
             f"   | {s_['clean']:.2f} / {s_['z8']:.2f} / {s_['z16']:.2f}  epochs {[info[f'{m}|r{r}']['epochs'] for r in range(4)]}")
for m in present:
    d = O["diff"][m] = {}
    for sub, sel, ref in (("all", None, "OPSR"), ("hard", (3, 4), "OPSR"), ("aligned", (0,), "TAR")):
        for st in SETS:
            msk = np.ones(len(ST[st]), bool) if sel is None else np.isin(ST[st], sel)
            d[f"{sub}|{st}"] = boot_diff(OK[(m, st)][msk], OK[(ref, st)][msk], RX[st][msk])
    wt = O["weights"][m] = {}
    for st in SETS:
        w = W[(m, st)]
        Hn = -(w * np.log(np.maximum(w, 1e-12))).sum(1) / math.log(len(SH))
        wt[f"entropy_by_state|{st}"] = [float(Hn[ST[st] == s].mean()) for s in range(5)]
        wt[f"maxw_by_state|{st}"] = [float(w.max(1)[ST[st] == s].mean()) for s in range(5)]
        wt[f"ent_noLSTF_minus_aligned|{st}"] = boot_ent(Hn, ST[st], RX[st])
    w, msk = W[(m, "CR")], (CL["CR"] == 1) & (np.abs(DD["CR"]) <= 20)
    es = w[msk] @ SH
    wt["corr_Es_D|CR"] = float(np.corrcoef(es, DD["CR"][msk])[0, 1]) if es.std() > 0 else 0.0
    wt["n_corr"] = int(msk.sum())
    s_ = O["shift"][m]
    p1 = bool(s_["z8"] >= s_["clean"] - 1.0 and s_["z16"] >= s_["clean"] - 1.0)
    p2 = bool(all(d[f"all|{st}"][0] >= -0.3 and d[f"hard|{st}"][0] >= -1.0 and d[f"aligned|{st}"][0] >= -0.1 for st in SETS))
    p3a = bool(all(wt[f"ent_noLSTF_minus_aligned|{st}"][0] > 0 and wt[f"ent_noLSTF_minus_aligned|{st}"][1] > 0 for st in SETS))
    p3b = bool(wt["corr_Es_D|CR"] <= -0.5)
    O["verdict"][m] = dict(P1=p1, P2=p2, P3a=p3a, P3b=p3b, all=bool(p1 and p2 and p3a and p3b))
    fm = lambda v: f"{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]"  # noqa: E731
    L.append(f"--- {m}")
    for sub, ref in (("all", "OPSR"), ("hard", "OPSR"), ("aligned", "TAR")):
        L.append(f"   {m} - {ref} {sub:7s} CR {fm(d[f'{sub}|CR'])}  CRD {fm(d[f'{sub}|CRD'])}")
    for st in SETS:
        L.append(f"   weight entropy / log 9 by state ({st}): " + " / ".join(f"{v:.3f}" for v in wt[f'entropy_by_state|{st}'])
                 + f"; max weight: " + " / ".join(f"{v:.3f}" for v in wt[f'maxw_by_state|{st}'])
                 + f"; no L-STF - aligned {fm(wt[f'ent_noLSTF_minus_aligned|{st}'])}")
    L.append(f"   corr(E_w[s], D) on CR cls-1 windows with |D| <= 20 (n {wt['n_corr']}): {wt['corr_Es_D|CR']:+.3f}")
    L.append(f"   P1 {p1}  P2 {p2}  P3a {p3a}  P3b {p3b}")
v = O["verdict"]
ok = [m for m in present if v[m]["all"]]
if "OPM" in ok:
    reading = "OPM passes P1-P3: the principle is supported on ManyRx seed 2023 -> stage B"
elif ok:
    reading = f"OPM does not pass, but {ok} pass: the faithful implementation fails, the variant holds -> stage B for the variant"
else:
    reading = "no candidate passes all of P1-P3"
if present and not any(v[m]["P1"] for m in present):
    reading += "; no candidate passes P1: posterior weighting did not repair shift robustness (prediction 1 rejected)"
for m in present:
    if not (v[m]["P3a"] and v[m]["P3b"]):
        reading += f"; {m}: weights do not follow the acquisition state (prediction 3 rejected for {m})"
O["reading"] = reading
L.append("=== readings (registered)")
L.append("   " + reading)
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
