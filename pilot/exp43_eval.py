"""Experiment 43 evaluation (B2 component transplant, fold-0 pilot; registered 2026-12-01 19:30 in 千问实验记录.md
before the code existed; this script was written before any exp-43 output existed). User: "做吧，我打开了".
Variants: one group of the decoder keeps the pretrained weights, every other tensor is E5's shuffled start
(qwen_run_v8.py --init shuffled --keep_pretrained GROUP); ManyRx, seed 2023, fold 0. Controls (existing, same seed,
split, head init and augmentation stream): pretrained = experiment-33 P-aug fold 0, shuffled = E5 fold 0.
  Primary (descriptive): P alone on the new receivers, CR and CRD pooled, all windows, and the recovered fraction
    R = (acc_variant - acc_shuffled) / (acc_pretrained - acc_shuffled).
  Report only: CR / CRD separately; bad windows (snr0 < 10 dB) P alone; the complete reading (exp38_eval.full(), frame
    detector and B unchanged, only P replaced) on all windows and on bad windows; training facts from the json.
  Next step (registered): a variant with R >= 0.5 is expanded to 4 folds (registered separately before running); if all
    five are below 0.5 the result is reported as "no single group recovers half of the gap". Differences in R below about
    0.4 are not interpreted (one fold, one seed).
usage (in results/4090): python3 ../../exp43_eval.py --out day_1201/exp43/exp43_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="day_1201/exp43")
ap.add_argument("--out", required=True)
a = ap.parse_args()
THR, TAU, SETS = 0.5, 10.0, ("CR", "CRD")
KEEPS = ["mlp", "deltanet", "full_attn", "first_half", "second_half"]
B_PATH = "fsrB/fresh_B_r0.npz"                                               # B, seed 2023, fold 0
PRE = "night_1124/paug_out/fresh/fresh_paug_pretrained_r0.npz"              # experiment 33 P-aug, fold 0
SHUF = "e35/fresh/fresh_shuf_r0.npz"                                         # experiment 35 E5, fold 0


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


B = np.load(B_PATH)
F = f_of(B)
Y = {st: B[f"{st}_y"].astype(int) for st in SETS}
HARD = {st: B[f"{st}_snr0"] < TAU for st in SETS}


def scores(Z, tag):
    for st in SETS:
        for fld in ("y", "unit", "k"):
            assert np.array_equal(B[f"{st}_{fld}"].astype(int), Z[f"{st}_{fld}"].astype(int)), (tag, st, fld)
    okP = {st: Z[f"{st}_logits"].argmax(1) == Y[st] for st in SETS}
    okF = {st: full(B, F, Z, st) == Y[st] for st in SETS}
    s = {}
    for nm, ok in (("P", okP), ("complete", okF)):
        for st in SETS:
            s[f"{nm}|{st}|all"] = float(100 * ok[st].mean())
            s[f"{nm}|{st}|bad"] = float(100 * ok[st][HARD[st]].mean())
        s[f"{nm}|pooled|all"] = float(100 * np.concatenate([ok[st] for st in SETS]).mean())
        s[f"{nm}|pooled|bad"] = float(100 * np.concatenate([ok[st][HARD[st]] for st in SETS]).mean())
    return s


O = dict(args=vars(a), rows={}, missing=[])
O["rows"]["pretrained (exp 33)"] = scores(np.load(PRE), "pretrained")
O["rows"]["shuffled (E5)"] = scores(np.load(SHUF), "shuffled")
pre, shf = O["rows"]["pretrained (exp 33)"], O["rows"]["shuffled (E5)"]
for k in KEEPS:
    pf = os.path.join(a.dir, "fresh", f"fresh_keep-{k}_r0.npz")
    jf = os.path.join(a.dir, f"qwen_Qwen3.5-0.8B_shuffled_keep-{k}_saug_r0_s2023.json")
    if not (os.path.exists(pf) and os.path.exists(jf)):
        O["missing"].append(k)
        continue
    s = scores(np.load(pf), k)
    J = json.load(open(jf))
    h = J["history"]
    cond = J["res"]["r0_s2023"]["cond"]
    s["train"] = dict(epochs=len(h), best_epoch=min(h, key=lambda e: e["val_loss"])["epoch"],
                      minutes=round(sum(e["sec"] for e in h) / 60, 1), v8=J.get("v8"),
                      json_acc={c: cond[c]["overall"]["all"] for c in ("seen_same", "seen_d34", "CR", "CRD") if c in cond})
    O["rows"][f"keep {k}"] = s
for name, s in O["rows"].items():
    for key in ("P|pooled|all", "P|pooled|bad", "P|CR|all", "P|CRD|all"):
        gap = pre[key] - shf[key]
        s[f"R|{key}"] = float((s[key] - shf[key]) / gap) if abs(gap) > 1e-9 else None
    if name.startswith("keep "):
        s["next"] = "expand to 4 folds (register first)" if s["R|P|pooled|all"] >= 0.5 else "-"

lines = ["== Experiment 43 (B2), ManyRx seed 2023 fold 0: P alone on new receivers (%), recovered fraction R",
         f"{'':22s} {'CR+CRD':>7s} {'R':>6s} | {'CR':>6s} {'CRD':>6s} | {'bad':>6s} {'R bad':>6s} | "
         f"{'full CR':>7s} {'full CRD':>8s} {'full bad':>8s} | next"]
for name, s in O["rows"].items():
    lines.append(f"{name:22s} {s['P|pooled|all']:7.2f} {s['R|P|pooled|all']:6.2f} | {s['P|CR|all']:6.2f} "
                 f"{s['P|CRD|all']:6.2f} | {s['P|pooled|bad']:6.2f} {s['R|P|pooled|bad']:6.2f} | "
                 f"{s['complete|CR|all']:7.2f} {s['complete|CRD|all']:8.2f} {s['complete|pooled|bad']:8.2f} | "
                 f"{s.get('next', '')}")
for name, s in O["rows"].items():
    if "train" in s:
        lines.append(f"   {name}: {s['train']}")
ic = os.path.join(a.dir, "init_check.json")
if os.path.exists(ic):
    C = json.load(open(ic))
    O["init_check"] = C
    lines.append("   init check: " + "; ".join(f"{k} kept {v.get('frac_params_kept', 0):.3f} of the decoder parameters "
                                              f"({v['n_kept']} tensors)" for k, v in C["keeps"].items() if k != "none"))
lines.append(f"missing: {O['missing']}")
print("\n".join(lines))
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(lines) + "\n")
