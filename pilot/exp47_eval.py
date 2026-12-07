"""Experiment 47 (M1b) evaluation, written before any experiment-47 output existed (pre-registered in 千问实验记录.md,
2026-12-03, with the supplement of the same day). Seed 2023, 4 folds, network argmax on CR and CRD.
Arms: NB (ManyRx: experiment 46's files; ManySig: experiment 47), NA (input), NR (training).
Aligned windows = frame detector cls == 0 and snr0 >= 10 dB (fields of the B per-packet files).
Criterion per arm X in {NA, NR} (ManyRx): X - NB on the aligned windows > 0 with the lower bound > 0 for CR and CRD
  (window-pooled difference, paired bootstrap over the 32 test receivers, e5_eval.py's boot_e5) AND X - NB on all
  windows >= -0.3 (point estimate) for CR and CRD -> "fixes the aligned windows".
Guard (ManySig, independent confirmation): X - NB on all windows >= -0.5 (point estimate) for CR and CRD; otherwise
  "effective on ManyRx only, not adopted".
Decision: one arm passes both -> M2 builds on it; both -> the larger mean aligned gain (CR, CRD); none -> M2 builds on NB.
Report only: accuracy by window state, differences to ASKNet's own method and the ASKNet - 0.5 line, the distribution
over test receivers (min, 10th percentile, median; receivers better / worse than NB), the lowest per-transmitter
accuracy, epochs and parameters. No per-cell (receiver x transmitter) listing.
Change of 2026-12-03 18:15 (user: one dataset first; before any ManySig run): ManySig is optional - a model is
evaluated on a dataset only if all 4 folds of its files exist; the ManySig guard of an arm is "pending" when its or
NB's ManySig files are missing; an arm that passes on ManyRx with the guard pending is reported as such.
usage (in results/4090): python3 ../../exp47_eval.py --dir day_1203/exp47 --out day_1203/exp47/exp47_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--dir46", default="day_1203/exp46")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
SETS = ("CR", "CRD")
CN = ["seen_same", "seen_d34", "CR", "CRD"]
S5 = ["aligned", "late", "truncated", "weak (STF found)", "no L-STF"]
DS = {"ManyRx": dict(B="fsrB/fresh_B_r{r}.npz", ASK="night_1124/manyrx_s2023/asknet_s2023_r{r}.npz"),
      "ManySig": dict(B="fair_1123/manysig/fresh_B_r{r}.npz", ASK="fair_1123/manysig/asknet_s2023_r{r}.npz")}


def run_files(ds, arm, r):
    if ds == "ManyRx" and arm == "B":
        base = os.path.join(a.dir46, f"smallB_w48_saug_r{r}_s2023")
        return os.path.join(a.dir46, f"probs_smallB_w48_saug_r{r}_s2023.npz"), base + ".json"
    tag = f"small{arm}_{ds}_w48_saug_r{r}_s2023"
    return os.path.join(a.dir, ds, f"probs_{tag}.npz"), os.path.join(a.dir, ds, tag + ".json")


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


def have(ds, arm):
    return all(os.path.exists(f) for r in range(4) for f in run_files(ds, arm, r))


L, O = [], {}
D = {}
ARMS = {ds: [arm for arm in ("B", "A", "R") if have(ds, arm)] for ds in DS}
assert ARMS["ManyRx"] == ["B", "A", "R"], f"ManyRx files missing: {ARMS['ManyRx']}"
DSUSE = ["ManyRx"] + (["ManySig"] if "B" in ARMS["ManySig"] and len(ARMS["ManySig"]) > 1 else [])
L.append(f"datasets evaluated: {DSUSE}; ManySig arms present: {ARMS['ManySig']}")
for ds in DSUSE:
    P = DS[ds]
    ok, RX, ST, Y, info = {}, {}, {}, {}, {}
    for r in range(4):
        B = np.load(P["B"].format(r=r))
        A = np.load(P["ASK"].format(r=r))
        for st in SETS:
            y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
            cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
            RX.setdefault(st, []).append(r * 100 + unit // 10)
            Y.setdefault(st, []).append(y)
            ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
            assert np.array_equal(A[f"{st}_y"].astype(int), y) and np.array_equal(A[f"{st}_unit"].astype(int), unit)
            ok.setdefault(("ASKNet", st), []).append(A[f"{st}_probs"].argmax(1) == y)
            for arm in ARMS[ds]:
                Z = np.load(run_files(ds, arm, r)[0])
                m = Z["cond"] == CN.index(st)
                assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), unit), (ds, arm, r, st)
                ok.setdefault((f"N{arm}", st), []).append(Z["probs"][m].astype(np.float32).argmax(1) == y)
        for arm in ARMS[ds]:
            J = json.load(open(run_files(ds, arm, r)[1]))
            e = J["res"][f"r{r}_s2023"]["cond"]
            info[f"N{arm}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], params=J["params"],
                                         acc={c: round(e[c]["overall"]["all"], 2) for c in CN})
    cat = lambda d_: {k: np.concatenate(v) for k, v in d_.items()}
    D[ds] = dict(ok=cat(ok), rx=cat(RX), st=cat(ST), y=cat(Y), info=info)

for ds in DSUSE:
    MODELS = [f"N{arm}" for arm in ARMS[ds]] + ["ASKNet"]
    d = D[ds]
    o = O.setdefault(ds, dict(acc={}, state={}, diff={}, rxdist={}, info=d["info"]))
    L.append(f"=== {ds}: accuracy (4 folds pooled), all / " + " / ".join(S5))
    for st in SETS:
        for mdl in MODELS:
            okm = d["ok"][(mdl, st)]
            o["acc"][f"{mdl}|{st}"] = float(100 * okm.mean())
            o["state"][f"{mdl}|{st}"] = [float(100 * okm[d["st"][st] == s].mean()) for s in range(5)]
            L.append(f"   {st:3s} {mdl:6s} {100 * okm.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in o["state"][f"{mdl}|{st}"]))
    L.append(f"   differences (window-pooled, bootstrap over {len(np.unique(d['rx']['CR']))} receivers)")
    for m1, m2 in [(f"N{x}", y) for x in ("A", "R") if x in ARMS[ds] for y in ("NB",)] + [(m, "ASKNet") for m in MODELS[:-1]]:
        for sub in ("all", "aligned"):
            for st in SETS:
                msk = np.ones(len(d["y"][st]), bool) if sub == "all" else d["st"][st] == 0
                o["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(d["ok"][(m1, st)][msk], d["ok"][(m2, st)][msk], d["rx"][st][msk])
            L.append(f"   {m1} - {m2:6s} {sub:7s} " + "  ".join(f"{st} {fmt(o['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
    L.append("   distribution over test receivers: min / 10th percentile / median accuracy; receivers better / worse than NB; lowest transmitter")
    for st in SETS:
        rx, y = d["rx"][st], d["y"][st]
        per = {mdl: np.array([100 * d["ok"][(mdl, st)][rx == u].mean() for u in np.unique(rx)]) for mdl in MODELS}
        for mdl in MODELS:
            ptx = min(100 * d["ok"][(mdl, st)][y == t].mean() for t in np.unique(y))
            o["rxdist"][f"{mdl}|{st}"] = dict(min=float(per[mdl].min()), p10=float(np.percentile(per[mdl], 10)), median=float(np.median(per[mdl])),
                                             better=int((per[mdl] > per["NB"]).sum()), worse=int((per[mdl] < per["NB"]).sum()), tx_min=float(ptx))
            q = o["rxdist"][f"{mdl}|{st}"]
            L.append(f"   {st:3s} {mdl:6s} {q['min']:6.2f} / {q['p10']:6.2f} / {q['median']:6.2f}; {q['better']:2d} / {q['worse']:2d}; {q['tx_min']:6.2f}")
    L.append("   line 'not lower than ASKNet - 0.5': " + "; ".join(
        f"{mdl} " + ("yes" if all(o["acc"][f"{mdl}|{st}"] >= o["acc"][f"ASKNet|{st}"] - 0.5 for st in SETS) else "no") for mdl in MODELS[:-1]))
    L.append("   training: " + "; ".join(f"{k} {v['epochs']}/{v['best_epoch']} ep, {v['params']} par" for k, v in sorted(d["info"].items())))

V = {}
L.append("=== verdicts (registered)")
for X in ("NA", "NR"):
    dr = O["ManyRx"]["diff"]
    al = all(dr[f"{X}-NB|aligned|{st}"]["gain"] > 0 and dr[f"{X}-NB|aligned|{st}"]["ci"][0] > 0 for st in SETS)
    ov = all(dr[f"{X}-NB|all|{st}"]["gain"] >= -0.3 for st in SETS)
    if "ManySig" in O and f"{X}-NB|all|CR" in O["ManySig"]["diff"]:
        gd = all(O["ManySig"]["diff"][f"{X}-NB|all|{st}"]["gain"] >= -0.5 for st in SETS)
    else:
        gd = None
    V[X] = dict(aligned=al, overall=ov, fixes=al and ov, guard=gd,
                mean_aligned_gain=float(np.mean([dr[f"{X}-NB|aligned|{st}"]["gain"] for st in SETS])))
    L.append(f"   {X}: ManyRx aligned gain significant {al}; ManyRx overall >= -0.3 {ov} -> fixes the aligned windows: {al and ov}; "
             f"ManySig guard (overall >= -0.5) {'pending (ManySig not run yet)' if gd is None else gd}"
             + ("  [effective on ManyRx only, not adopted]" if (al and ov and gd is False) else ""))
cands = [X for X in ("NA", "NR") if V[X]["fixes"] and V[X]["guard"] is not False]
if not cands:
    dec = "M2 builds on NB (not fixed)"
else:
    best_ = max(cands, key=lambda X: V[X]["mean_aligned_gain"])
    dec = f"M2 builds on {best_}" if V[best_]["guard"] else f"{best_} passes on ManyRx -> run ManySig (NB and {best_}) for the guard before adopting it"
V["decision"] = dec
L.append(f"   decision: {dec}")
O["verdict"] = V
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
