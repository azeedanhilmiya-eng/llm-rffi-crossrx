"""Experiment 33 verdict (pre-registered in 千问实验记录.md, 2026-11-25): time-domain P with the shift augmentation,
pretrained vs random initialisation, ManyRx seed 2023, 4 folds. Numpy only.
Hard windows = resync class 2 (no L-STF) or (class 1 and L-STF periodicity SNR < 10 dB); classes / SNR from B seed 2023's
per-packet outputs (same packets, asserted).
Criterion "pretraining keeps an advantage the augmentation cannot give": hard-window accuracy, pretrained - random
>= 5 points, CR and CRD 95 % intervals above 0 (paired bootstrap over the 32 test receivers, 5000 resamples, seed 0).
Reported: overall / aligned / bad (SNR < 10) accuracies; json accuracies (seen_same, seen_d34, CR, CRD); noise probes;
the same gap without augmentation (experiment 30: CR overall and 400 bad windows per fold; P per-packet for pretrained).
usage (in results/4090): python3 ../../exp33_eval.py --out night_1124/exp33_verdict.json
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--B", default="fsrB/fresh_B_r{r}.npz")
ap.add_argument("--P0", default="qwen_lm_v9/fresh/fresh_p_r{r}.npz", help="pretrained P without augmentation")
ap.add_argument("--pre", default="night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz")
ap.add_argument("--rand", default="night_1124/paug_out/fresh/fresh_paug_random_r{r}.npz")
ap.add_argument("--json", default="night_1124/paug_out/qwen_Qwen3.5-0.8B_{init}_saug_r{r}_s2023.json")
ap.add_argument("--mech", default="mech1124/p_r{r}.npz")
ap.add_argument("--out", required=True)
a = ap.parse_args()
OK, RX, MASK = {}, {}, {}
for r in a.folds:
    B = np.load(a.B.format(r=r))
    Z = {"P (no aug)": np.load(a.P0.format(r=r)), "pre": np.load(a.pre.format(r=r)), "rand": np.load(a.rand.format(r=r))}
    for st in ("CR", "CRD"):
        for k, z in Z.items():
            for fld in ("y", "unit", "k"):
                assert np.array_equal(B[f"{st}_{fld}"], z[f"{st}_{fld}"]), (r, st, k, fld)
        y = B[f"{st}_y"].astype(int)
        c = B[f"{st}_cls"].astype(int)
        fl = B[f"{st}_snr0"] < 10
        MASK[(st, r)] = {"hard": (c == 2) | ((c == 1) & fl), "bad": fl, "aligned": (c == 0) & ~fl, "all": np.ones(len(y), bool)}
        for k, z in Z.items():
            OK[(st, r, k)] = z[f"{st}_logits"].argmax(1) == y
        RX[(st, r)] = r * 100 + B[f"{st}_unit"].astype(int) // 10


def boot(st, sub, k1, k2):
    o1 = np.concatenate([OK[(st, r, k1)][MASK[(st, r)][sub]] for r in a.folds])
    o2 = np.concatenate([OK[(st, r, k2)][MASK[(st, r)][sub]] for r in a.folds])
    rx = np.concatenate([RX[(st, r)][MASK[(st, r)][sub]] for r in a.folds])
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                better=int((d[:, 1] > 0).sum()), worse=int((d[:, 1] < 0).sum()), n_rx=int(len(d)), n_pkts=int(d[:, 0].sum()))


O = dict(folds=a.folds, acc={}, cmp={}, json={}, probes={}, no_aug={})
print(f"== experiment 33, folds {a.folds}")
for st in ("CR", "CRD"):
    for k in ("P (no aug)", "pre", "rand"):
        for sub in ("all", "hard", "bad", "aligned"):
            pf = {r: float(100 * OK[(st, r, k)][MASK[(st, r)][sub]].mean()) for r in a.folds}
            pooled = float(100 * np.concatenate([OK[(st, r, k)][MASK[(st, r)][sub]] for r in a.folds]).mean())
            O["acc"][f"{st}|{k}|{sub}"] = dict(per_fold=pf, fold_mean=float(np.mean(list(pf.values()))), pooled=pooled)
    print(f"  {st}: (pooled over folds)")
    for k in ("P (no aug)", "pre", "rand"):
        print(f"    {k:11s} " + "  ".join(f"{sub} {O['acc'][f'{st}|{k}|{sub}']['pooled']:6.2f}" for sub in ("all", "hard", "bad", "aligned"))
              + "   hard per fold " + " / ".join(f"{v:.1f}" for v in O["acc"][f"{st}|{k}|hard"]["per_fold"].values()))
    for sub in ("hard", "all", "aligned"):
        v = O["cmp"][f"{st}|{sub}|pre - rand"] = boot(st, sub, "pre", "rand")
        print(f"    pre - rand on {sub:7s}: {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]  rx +{v['better']}/-{v['worse']} of {v['n_rx']} ({v['n_pkts']} packets)")
    v = O["cmp"][f"{st}|hard|pre - P(no aug)"] = boot(st, "hard", "pre", "P (no aug)")
    print(f"    augmentation on pretrained P, hard: {v['gain']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]")
ok = all(O["cmp"][f"{st}|hard|pre - rand"]["gain"] >= 5 and O["cmp"][f"{st}|hard|pre - rand"]["ci"][0] > 0 for st in ("CR", "CRD"))
O["verdict"] = "pass" if (ok and len(a.folds) == 4) else ("fail" if len(a.folds) == 4 else "incomplete")
print(f"  verdict (pretrained - random on hard windows >= 5, CR and CRD CI > 0): {O['verdict']}")
for init in ("pretrained", "random"):
    rows = {}
    for r in a.folds:
        J = json.load(open(a.json.format(init=init, r=r)))["res"][f"r{r}_s2023"]
        for c in ("seen_same", "seen_d34", "CR", "CRD"):
            rows.setdefault(c, []).append(J["cond"][c]["overall"]["all"])
        for pk, pv in J["probes"]["CR"].items():
            rows.setdefault(f"probe CR {pk}", []).append(pv["all"])
    O["json"][init] = {k: dict(per_fold=v, mean=float(np.mean(v))) for k, v in rows.items() if not k.startswith("probe")}
    O["probes"][init] = {k[9:]: float(np.mean(v)) for k, v in rows.items() if k.startswith("probe")}
    print(f"  {init:10s} json: " + "  ".join(f"{c} {O['json'][init][c]['mean']:.2f}" for c in ("seen_same", "seen_d34", "CR", "CRD")))
print("  noise probes on CR (4-fold mean), pretrained / random:")
for pk in ("clean", "noise_0.1", "noise_0.2", "noise_0.4", "fshift_+2kHz", "tshift_+2", "tilt_+3dB", "iq_1dB_5deg", "phase_random"):
    if pk in O["probes"]["pretrained"]:
        print(f"    {pk:14s} {O['probes']['pretrained'][pk]:6.2f} / {O['probes']['random'][pk]:6.2f}")
cr_pre, cr_rand, bad_pre, bad_rand = [], [], [], []
for r in a.folds:
    I = json.loads(str(np.load(a.mech.format(r=r), allow_pickle=True)["info"]))
    cr_pre.append(I["pre"]["cr_acc"]); cr_rand.append(I["rand"]["cr_acc"])
    bad_pre.append(I["pre"]["acc_bad"]); bad_rand.append(I["rand"]["acc_bad"])
O["no_aug"] = dict(cr_pre=cr_pre, cr_rand=cr_rand, bad400_pre=bad_pre, bad400_rand=bad_rand)
print(f"  without augmentation (exp 30, CR): overall pre {np.mean(cr_pre):.2f} rand {np.mean(cr_rand):.2f};"
      f" 400 bad windows per fold pre {np.mean(bad_pre):.2f} rand {np.mean(bad_rand):.2f} (gap {np.mean(bad_pre) - np.mean(bad_rand):+.2f})")
json.dump(O, open(a.out, "w"), indent=1)
print(f"-> {a.out}")
