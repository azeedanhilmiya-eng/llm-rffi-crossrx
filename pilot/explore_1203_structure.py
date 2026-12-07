"""Exploration, NOT pre-registered (2026-12-03; user: "既然我在大模型上发现了某一层起作用，那能不能设计模块来起到类似作用呢").
Only existing files are read; nothing is trained, no server access. Purpose: hints about WHAT the pretrained structure of
P (experiments 33 / 35 E5 / 43 / 44) changes, to choose hypotheses for a later, registered experiment.
ManyRx, seed 2023, P alone = argmax of the reader's logits.
Part 1 (fold 0, mech44_r0.npz of experiment 44 C, 400 good windows): cosine similarity between the hidden states of
        token i and token i - k after every layer; "non-period" lags = 1-4 and 6-9 (5 tokens = 2 L-STF periods and
        10 tokens = 4 periods are left out). Groups by fold-0 R as in experiment 44 C.
Part 2 (4 folds pooled): accuracy of P alone by window state (frame detector fields of fsrB/fresh_B_r*.npz:
        bad = snr0 < 10 dB; otherwise aligned / late (D > 0) / truncated), all transmitters, tx 9 alone, the others.
Part 3 (4 folds pooled): errors split by the carrier-frequency-offset gap between the true and the predicted
        transmitter. Offsets relative to the per-receiver, per-day median (experiment 35 E9, day 1, kHz):
        tx 0 +15.1, 7 +14.0, 8 +14.7 | 9 +2.3, 5 +0.1, 3 -0.4, 6 -1.2 | 4 -3.8, 2 -6.3, 1 -8.3.
        "far" = one of {0, 7, 8} confused with one of the other seven (gap > 11 kHz); "near" = every other error.
usage (in results/4090): python3 ../../explore_1203_structure.py > day_1203/explore_structure.txt
"""
import json
import os

import numpy as np

SETS = ("CR", "CRD")
P = {"pre": "night_1124/paug_out/fresh/fresh_paug_pretrained_r{r}.npz", "shuf": "e35/fresh/fresh_shuf_r{r}.npz",
     "rand": "night_1124/paug_out/fresh/fresh_paug_random_r{r}.npz"}
K4 = ["pre", "shuf", "rand", "deltanet_first_half", "deltanet", "first_half"]   # readers with 4 folds
NAME = {"pre": "pretrained", "shuf": "shuffled", "rand": "random init", "deltanet_first_half": "keep deltanet_first_half",
        "deltanet": "keep deltanet", "first_half": "keep first_half"}


def path(k, r):
    if k in P:
        return P[k].format(r=r)
    d = "day_1201/exp43" if (r == 0 and k in ("deltanet", "first_half")) else "day_1202/exp44"
    return os.path.join(d, "fresh", f"fresh_keep-{k}_r{r}.npz")


# ---------------------------------------------------------------- Part 1
M = np.load("day_1202/exp44/mech/mech44_r0.npz")
R0 = {"pretrained": 1.00, "shuffled": 0.00, "keep-mlp": -0.47, "keep-deltanet": 1.21, "keep-full_attn": 0.16,
      "keep-first_half": 1.11, "keep-second_half": 0.04, "keep-deltanet_first_half": 1.16,
      "keep-deltanet_second_half": 0.01}   # exp44_eval.json, B scores, R|P|pooled|all
J = json.load(open("day_1202/exp44/exp44_eval.json"))["B"]["scores"]
for n, v in R0.items():
    key = n.replace("keep-", "keep ")
    assert abs(J[key]["R|P|pooled|all"] - v) < 0.006, (n, J[key]["R|P|pooled|all"])
REC = [n for n in R0 if R0[n] >= 0.5]
NOT = [n for n in R0 if R0[n] < 0.5]
NP = [1, 2, 3, 4, 6, 7, 8, 9]
LAY = [0, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]
print("== Part 1 (fold 0, good windows): similarity of token i and i - k after each layer (0 = input tokens)")
print("   mean over the non-period lags 1-4, 6-9; layers " + " ".join(f"{x:5d}" for x in LAY))
for n in sorted(R0, key=lambda x: -R0[x]):
    hg = M[f"{n}_hid_good"]
    print(f"   {n:26s} R {R0[n]:5.2f} | " + " ".join(f"{hg[L, NP].mean():5.2f}" for L in LAY))
print("   lag 1 only")
for n in sorted(R0, key=lambda x: -R0[x]):
    hg = M[f"{n}_hid_good"]
    print(f"   {n:26s} R {R0[n]:5.2f} | " + " ".join(f"{hg[L, 1]:5.2f}" for L in LAY))
print("   separation (smallest of the recovered - largest of the not recovered), per layer 1..12, non-period mean:")
print("   " + " ".join(f"L{L}:{min(M[f'{n}_hid_good'][L, NP].mean() for n in REC) - max(M[f'{n}_hid_good'][L, NP].mean() for n in NOT):+.3f}"
                      for L in range(1, 13)))
print("   same on the bad windows (hid_bad):")
print("   " + " ".join(f"L{L}:{min(M[f'{n}_hid_bad'][L, NP].mean() for n in REC) - max(M[f'{n}_hid_bad'][L, NP].mean() for n in NOT):+.3f}"
                      for L in range(1, 13)))
print("   layer 1, non-period mean, good / bad windows:")
for n in sorted(R0, key=lambda x: -R0[x]):
    print(f"   {n:26s} {'recovered' if n in REC else 'not':9s} {M[f'{n}_hid_good'][1, NP].mean():.3f} / {M[f'{n}_hid_bad'][1, NP].mean():.3f}")

# ---------------------------------------------------------------- Parts 2 and 3
FAR = {0, 7, 8}
for st in SETS:
    Y, C, BAD, D, PR = [], [], [], [], {k: [] for k in K4}
    for r in range(4):
        B = np.load(f"fsrB/fresh_B_r{r}.npz")
        Y.append(B[f"{st}_y"].astype(int))
        C.append(B[f"{st}_cls"].astype(int))
        BAD.append(B[f"{st}_snr0"] < 10.0)
        D.append(B[f"{st}_D"].astype(int))
        for k in K4:
            Z = np.load(path(k, r))
            for fld in ("y", "unit", "k"):
                assert np.array_equal(B[f"{st}_{fld}"].astype(int), Z[f"{st}_{fld}"].astype(int)), (k, r, st, fld)
            PR[k].append(Z[f"{st}_logits"].argmax(1))
    y, cls, bad, dd = (np.concatenate(v) for v in (Y, C, BAD, D))
    PR = {k: np.concatenate(v) for k, v in PR.items()}
    state = np.where(bad, 3, np.where(cls == 0, 0, np.where(dd > 0, 1, 2)))
    nm = ["aligned", "late", "truncated", "bad"]
    print(f"\n== Part 2 ({st}, 4 folds, {len(y)} windows; share " + ", ".join(f"{nm[s]} {100 * np.mean(state == s):.1f} %" for s in range(4)) + ")")
    for label, mask in (("all transmitters", np.ones(len(y), bool)), ("tx 9 only", y == 9), ("all but tx 9", y != 9)):
        print(f"   {label}: windows per state " + ", ".join(f"{nm[s]} {int((mask & (state == s)).sum())}" for s in range(4)))
        for k in K4:
            ok = PR[k] == y
            print(f"     {NAME[k]:26s}" + "  ".join(f"{100 * ok[mask & (state == s)].mean():6.2f}" for s in range(4)) + f"  | all {100 * ok[mask].mean():6.2f}")
    print(f"== Part 3 ({st}): errors in % of all windows, far (CFO gap > 11 kHz) / near; per-transmitter accuracy tx 0..9")
    far_y = np.isin(y, list(FAR))
    for k in K4:
        p = PR[k]
        err = p != y
        far = err & (far_y != np.isin(p, list(FAR)))
        print(f"     {NAME[k]:26s} far {100 * far.mean():5.2f}  near {100 * (err & ~far).mean():5.2f} | " + " ".join(f"{100 * (p[y == t] == t).mean():5.1f}" for t in range(10)))
