"""Experiment 46 (M1) evaluation, written before any experiment-46 output existed (pre-registered in 千问实验记录.md,
2026-12-03). ManyRx, seed 2023, 4 folds; network argmax on CR and CRD.
J1 (input choice): NC - NB, window-pooled difference with a paired bootstrap over the 32 test receivers (e5_eval.py's
   boot_e5, 5000 draws, RandomState(0)). Both > 0 with lower bounds > 0 -> C; both < 0 with upper bounds < 0 -> B;
   otherwise -> B.
J2 (input usable): the chosen arm's 4-fold accuracy >= ASKNet's own method (night_1124/manyrx_s2023) - 0.5, CR and CRD.
Report only: each arm vs ASKNet and ASKNet + shift augmentation (experiment 28, seed 2023); accuracy by window state
(fsrB cls / D / snr0); zero-padded CR shifts from the training jsons; seen_same / seen_d34; epochs; parameters.
Checks: labels and units of every probs file equal fsrB's (assert).
usage (in results/4090): python3 ../../exp46_eval.py --dir day_1203/exp46 --out day_1203/exp46/exp46_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
SETS = ("CR", "CRD")
CN = ["seen_same", "seen_d34", "CR", "CRD"]
TAG = "small{arm}_w48_saug_r{r}_s2023"
REF = {"ASKNet": "night_1124/manyrx_s2023/asknet_s2023_r{r}.npz", "ASKNet-aug": "night_1124/aug/asknetaug_s2023_r{r}.npz"}
S5 = ["aligned", "late", "truncated", "weak (STF found)", "no L-STF"]


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


ok = {}      # (model, set) -> concatenated correctness over folds
RXS, ST = {}, {}
info = {}
for r in range(4):
    B = np.load(f"fsrB/fresh_B_r{r}.npz")
    for st in SETS:
        y = B[f"{st}_y"].astype(int)
        unit = B[f"{st}_unit"].astype(int)
        cls, D, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
        RXS.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(D > 0, 1, 2)))))
        for arm in ("B", "C"):
            Z = np.load(os.path.join(a.dir, "probs_" + TAG.format(arm=arm, r=r) + ".npz"))
            m = Z["cond"] == CN.index(st)
            assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), unit), (arm, r, st)
            ok.setdefault((f"N{arm}", st), []).append(Z["probs"][m].astype(np.float32).argmax(1) == y)
        for nm, f in REF.items():
            Zr = np.load(f.format(r=r))
            assert np.array_equal(Zr[f"{st}_y"].astype(int), y) and np.array_equal(Zr[f"{st}_unit"].astype(int), unit)
            ok.setdefault((nm, st), []).append(Zr[f"{st}_probs"].argmax(1) == y)
    for arm in ("B", "C"):
        J = json.load(open(os.path.join(a.dir, TAG.format(arm=arm, r=r) + ".json")))
        e = J["res"][f"r{r}_s2023"]["cond"]
        info[(arm, r)] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], params=J["params"],
                              acc={c: round(e[c]["overall"]["all"], 2) for c in CN}, cr_shift=J["cr_shift"],
                              selfcheck=J["selfcheck"])
ok = {k: np.concatenate(v) for k, v in ok.items()}
RXS = {k: np.concatenate(v) for k, v in RXS.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
MODELS = ["NB", "NC", "ASKNet", "ASKNet-aug"]
L, O = [], dict(acc={}, diff={}, state={}, info={f"{k[0]}|r{k[1]}": v for k, v in info.items()})
L.append("== accuracy (4 folds pooled, network argmax), CR / CRD")
for mdl in MODELS:
    O["acc"][mdl] = {st: float(100 * ok[(mdl, st)].mean()) for st in SETS}
    L.append(f"   {mdl:10s} {O['acc'][mdl]['CR']:6.2f} / {O['acc'][mdl]['CRD']:6.2f}")
L.append("== paired differences (window-pooled, bootstrap over 32 receivers)")
for m1, m2 in (("NC", "NB"), ("NB", "ASKNet"), ("NC", "ASKNet"), ("NB", "ASKNet-aug"), ("NC", "ASKNet-aug")):
    O["diff"][f"{m1}-{m2}"] = {st: boot_e5(ok[(m1, st)], ok[(m2, st)], RXS[st]) for st in SETS}
    L.append(f"   {m1:3s} - {m2:10s} " + "  ".join(
        f"{st} {O['diff'][f'{m1}-{m2}'][st]['gain']:+.2f} [{O['diff'][f'{m1}-{m2}'][st]['ci'][0]:+.2f}, {O['diff'][f'{m1}-{m2}'][st]['ci'][1]:+.2f}]" for st in SETS))
d = O["diff"]["NC-NB"]
if all(d[st]["gain"] > 0 and d[st]["ci"][0] > 0 for st in SETS):
    j1 = "C"
elif all(d[st]["gain"] < 0 and d[st]["ci"][1] < 0 for st in SETS):
    j1 = "B"
else:
    j1 = "B (tie or mixed)"
arm = "N" + j1[0]
j2 = all(O["acc"][arm][st] >= O["acc"]["ASKNet"][st] - 0.5 for st in SETS)
O["verdict"] = dict(J1=j1, J2=j2)
L.append(f"== J1: M2 uses input {j1}")
L.append(f"== J2: {arm} {O['acc'][arm]['CR']:.2f} / {O['acc'][arm]['CRD']:.2f} vs ASKNet {O['acc']['ASKNet']['CR']:.2f} / "
         f"{O['acc']['ASKNet']['CRD']:.2f} - 0.5 -> {'holds: go to M2' if j2 else 'fails: discuss the input before M2'}")
L.append("== by window state (4 folds pooled): " + ", ".join(S5))
for st in SETS:
    L.append(f"   {st}: n " + ", ".join(str(int((ST[st] == s).sum())) for s in range(5)))
    for mdl in MODELS:
        O["state"][f"{mdl}|{st}"] = [float(100 * ok[(mdl, st)][ST[st] == s].mean()) for s in range(5)]
        L.append(f"     {mdl:10s} " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{mdl}|{st}"]))
L.append("== per fold (training json): epochs / best, params, seen_same seen_d34 CR CRD, CR zero-padded shift 8 / 16")
for (arm_, r), v in sorted(info.items()):
    L.append(f"   N{arm_} r{r}: {v['epochs']} / {v['best_epoch']}, {v['params']}, " + " ".join(f"{v['acc'][c]:.2f}" for c in CN)
             + f", {v['cr_shift']['zshift8']:.2f} / {v['cr_shift']['zshift16']:.2f}, self-check {v['selfcheck']}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
