"""Experiment 75 evaluation (OPSR vs the four external baselines on ManySig, seeds 2023-2025), written before any
experiment-75 output existed (pre-registered in 千问实验记录.md, 2026-12-04 23:12). OPSR: day_1204/exp64/ManySig (2023),
night_1204/exp72/ManySig (2024, 2025). Baselines: fair_1123/manysig/<m>_s2023_r<r>.npz and the experiment-75 exports
(--bl_dir, <m>_s<seed>_r<r>.npz). All windows of CR and CRD; paired bootstrap over the 12 receivers (5000, RandomState(0)),
three seeds pooled per receiver.
  validity: every export's bl_fsr checks passed (recorded in its info; the CR check of a fold whose CR checkpoint the CRD run
            overwrote is report-only, as for seed 2023); OPSR's all-window CR >= 80 in every seed.
  C1: OPSR - each baseline, CR and CRD points > 0 and lower bounds > 0, for all four baselines.
usage (in results/4090): python3 ../../exp75_eval.py --bl_dir night_1204/exp75/fair_manysig --out night_1204/exp75/exp75_eval.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from night1204_lib import SETS, Setting, boot, fm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bl_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--base", default=".")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
BLS = {"ASKNet": "asknet", "WaveMLP": "wavemlp", "IB-RFF": "ibrff", "FAN": "fan"}
SEEDS = (2023, 2024, 2025)
O = dict(acc={}, diff={}, pooled={}, checks={})
L = ["=== experiment 75: ManySig, OPSR vs four external baselines, seeds 2023-2025 (accuracy all / hard, CR | CRD)"]
OK, RX, ST = {}, {}, {}
chk_ok = True
for seed in SEEDS:
    S = Setting(a.base, "ManySig", seed).load("OPSR")
    ok = {("OPSR", st): S.OK["OPSR"][st] for st in SETS}
    for nm, m in BLS.items():
        for st in SETS:
            ok[(nm, st)] = []
        for r in range(4):
            p = os.path.join(a.base, "fair_1123/manysig" if seed == 2023 else a.bl_dir, f"{m}_s{seed}_r{r}.npz")
            W = np.load(p)
            info = json.loads(str(W["info"]))
            c = info.get("checks", {})
            over = bool(info.get("cr_checkpoint_overwritten", False))
            good = all(c[k]["diff_pkts"] <= c[k]["allowed"] for k in ("CR", "CRD") if k in c and not (over and k == "CR"))
            O["checks"][f"{nm}|s{seed}|r{r}"] = dict(passed=bool(good), cr_overwritten=over, **{k: c[k] for k in ("CR", "CRD") if k in c})
            chk_ok &= good
            for st in SETS:
                i, y, unit = S.W[(r, st)]
                assert np.array_equal(W[f"{st}_y"].astype(int), y) and np.array_equal(W[f"{st}_unit"].astype(int), unit), (nm, seed, r, st)
                ok[(nm, st)].append(W[f"{st}_probs"].argmax(1) == y)
        for st in SETS:
            ok[(nm, st)] = np.concatenate(ok[(nm, st)])
    models = ["OPSR", *BLS]
    L.append(f"--- seed {seed}")
    for mdl in models:
        q = O["acc"][f"s{seed}|{mdl}"] = {st: [float(100 * ok[(mdl, st)].mean()), float(100 * ok[(mdl, st)][np.isin(S.ST[st], (3, 4))].mean())] for st in SETS}
        L.append(f"   {mdl:8s} CR {q['CR'][0]:6.2f} / {q['CR'][1]:6.2f}   CRD {q['CRD'][0]:6.2f} / {q['CRD'][1]:6.2f}")
    for nm in BLS:
        for st in SETS:
            O["diff"][f"s{seed}|OPSR-{nm}|all|{st}"] = boot(ok[("OPSR", st)], ok[(nm, st)], S.RX[st])
        L.append(f"   OPSR - {nm:8s} all CR {fm(O['diff'][f's{seed}|OPSR-{nm}|all|CR'])}  CRD {fm(O['diff'][f's{seed}|OPSR-{nm}|all|CRD'])}")
    for k, v in ok.items():
        OK.setdefault(k, []).append(v)
    for st in SETS:
        RX.setdefault(st, []).append(S.RX[st])
        ST.setdefault(st, []).append(S.ST[st])
OK = {k: np.concatenate(v) for k, v in OK.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
L.append("--- seeds 2023-2025 pooled: OPSR - baseline (all windows | hard windows)")
for nm in BLS:
    for sub, sel in (("all", None), ("hard", (3, 4))):
        for st in SETS:
            msk = np.ones(len(ST[st]), bool) if sel is None else np.isin(ST[st], sel)
            O["pooled"][f"OPSR-{nm}|{sub}|{st}"] = boot(OK[("OPSR", st)][msk], OK[(nm, st)][msk], RX[st][msk])
    P = O["pooled"]
    L.append(f"   - {nm:8s} all CR {fm(P[f'OPSR-{nm}|all|CR'])} CRD {fm(P[f'OPSR-{nm}|all|CRD'])} | hard CR {fm(P[f'OPSR-{nm}|hard|CR'])} CRD {fm(P[f'OPSR-{nm}|hard|CRD'])}")
valid = bool(chk_ok) and all(O["acc"][f"s{s}|OPSR"]["CR"][0] >= 80 for s in SEEDS)
c1 = all(O["pooled"][f"OPSR-{nm}|all|{st}"][0] > 0 and O["pooled"][f"OPSR-{nm}|all|{st}"][1] > 0 for nm in BLS for st in SETS)
fails = [f"{nm} {st}" for nm in BLS for st in SETS if not (O["pooled"][f"OPSR-{nm}|all|{st}"][0] > 0 and O["pooled"][f"OPSR-{nm}|all|{st}"][1] > 0)]
if not valid:
    reading = "validity guard failed: criteria not evaluated (result invalid)"
elif c1:
    reading = "C1 holds: on ManySig, over three seeds, OPSR is better than all four external baselines on CR and CRD"
else:
    reading = "C1 does not hold: not better (or not resolvably) than " + ", ".join(fails)
O["verdict"] = dict(valid=bool(valid), checks=bool(chk_ok), C1=bool(c1), reading=reading)
L += ["=== readings (registered)", f"   valid {valid} (bl_fsr checks {bool(chk_ok)}); C1 {c1}", "   " + reading]
print("\n".join(L))
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
