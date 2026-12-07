"""Experiment 48 evaluation (diagnosis), written before any experiment-48 output existed (pre-registered in
千问实验记录.md, 2026-12-03). Seed 2023, 4 folds, each model read alone (argmax), CR and CRD.
Models: NB (with shift augmentation; ManyRx experiment 46, ManySig experiment 47), NB0 (NB without the augmentation),
TB (tiny B), big B (0.8B spectral reader, no augmentation; ManyRx fsrB, ManySig fair_1123), ASKNet (report only).
Aligned windows = cls == 0 and snr0 >= 10 dB; late = cls == 1, D > 0, snr0 >= 10 dB (fields of the B files).
Readings (ManyRx; differences window-pooled, paired bootstrap over the test receivers, e5_eval.py's boot_e5):
  P1   NB0 - NB on aligned windows > 0 with the lower bound > 0 for CR and CRD, and on late windows CR point < 0.
  P2a  TB - big B on all windows, CRD point >= -0.5.
  P2b  TB - NB0 on aligned windows, CRD > 0 with the lower bound > 0.
ManySig: the same differences, report only.
Change of 2026-12-03 18:15 (user: one dataset first; before any experiment-48 run): ManyRx only; ManySig is
evaluated only if all its files exist.
usage (in results/4090): python3 ../../exp48_eval.py --dir day_1203/exp48 --out day_1203/exp48/exp48_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--dir46", default="day_1203/exp46")
ap.add_argument("--dir47", default="day_1203/exp47")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
SETS = ("CR", "CRD")
CN = ["seen_same", "seen_d34", "CR", "CRD"]
S5 = ["aligned", "late", "truncated", "weak (STF found)", "no L-STF"]
DS = {"ManyRx": dict(B="fsrB/fresh_B_r{r}.npz", ASK="night_1124/manyrx_s2023/asknet_s2023_r{r}.npz"),
      "ManySig": dict(B="fair_1123/manysig/fresh_B_r{r}.npz", ASK="fair_1123/manysig/asknet_s2023_r{r}.npz")}


def probs_file(ds, mdl, r):
    if mdl == "NB":
        return (os.path.join(a.dir46, f"probs_smallB_w48_saug_r{r}_s2023.npz") if ds == "ManyRx"
                else os.path.join(a.dir47, ds, f"probs_smallB_{ds}_w48_saug_r{r}_s2023.npz"))
    tag = {"NB0": f"smallB_{ds}_w48_noaug_r{r}_s2023", "TB": f"smallT_{ds}_d64_noaug_r{r}_s2023"}[mdl]
    return os.path.join(a.dir, ds, f"probs_{tag}.npz")


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


MODELS = ["NB", "NB0", "TB", "bigB", "ASKNet"]
L, O = [], {}
DSUSE = [ds for ds in DS if all(os.path.exists(probs_file(ds, m, r)) for m in ("NB", "NB0", "TB") for r in range(4))]
assert "ManyRx" in DSUSE, "ManyRx files missing"
L.append(f"datasets evaluated: {DSUSE}")
for ds in DSUSE:
    P = DS[ds]
    ok, RX, ST, info = {}, {}, {}, {}
    for r in range(4):
        B = np.load(P["B"].format(r=r))
        A = np.load(P["ASK"].format(r=r))
        for st in SETS:
            y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
            cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
            RX.setdefault(st, []).append(r * 100 + unit // 10)
            ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
            ok.setdefault(("bigB", st), []).append(B[f"{st}_probs"].argmax(1) == y)
            assert np.array_equal(A[f"{st}_y"].astype(int), y) and np.array_equal(A[f"{st}_unit"].astype(int), unit)
            ok.setdefault(("ASKNet", st), []).append(A[f"{st}_probs"].argmax(1) == y)
            for mdl in ("NB", "NB0", "TB"):
                Z = np.load(probs_file(ds, mdl, r))
                m = Z["cond"] == CN.index(st)
                assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), unit), (ds, mdl, r, st)
                ok.setdefault((mdl, st), []).append(Z["probs"][m].astype(np.float32).argmax(1) == y)
        for mdl in ("NB0", "TB"):
            J = json.load(open(probs_file(ds, mdl, r).replace("probs_", "")[:-4] + ".json"))
            e = J["res"][f"r{r}_s2023"]["cond"]
            info[f"{mdl}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], params=J["params"],
                                       acc={c: round(e[c]["overall"]["all"], 2) for c in CN})
    ok = {k: np.concatenate(v) for k, v in ok.items()}
    RX = {k: np.concatenate(v) for k, v in RX.items()}
    ST = {k: np.concatenate(v) for k, v in ST.items()}
    o = O.setdefault(ds, dict(acc={}, state={}, diff={}, rxdist={}, info=info))
    L.append(f"=== {ds}: accuracy (4 folds pooled), all | " + " / ".join(S5))
    for st in SETS:
        for mdl in MODELS:
            okm = ok[(mdl, st)]
            o["acc"][f"{mdl}|{st}"] = float(100 * okm.mean())
            o["state"][f"{mdl}|{st}"] = [float(100 * okm[ST[st] == s].mean()) for s in range(5)]
            per = np.array([100 * okm[RX[st] == u].mean() for u in np.unique(RX[st])])
            o["rxdist"][f"{mdl}|{st}"] = dict(min=float(per.min()), p10=float(np.percentile(per, 10)), median=float(np.median(per)))
            L.append(f"   {st:3s} {mdl:6s} {100 * okm.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in o["state"][f"{mdl}|{st}"])
                     + f" | receivers min {per.min():.1f} p10 {np.percentile(per, 10):.1f} median {np.median(per):.1f}")
    L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers)")
    for m1, m2 in (("NB0", "NB"), ("TB", "bigB"), ("TB", "NB0"), ("TB", "NB"), ("NB0", "ASKNet"), ("TB", "ASKNet")):
        for sub, sid in (("all", None), ("aligned", 0), ("late", 1)):
            for st in SETS:
                msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
                o["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
            L.append(f"   {m1:3s} - {m2:6s} {sub:7s} " + "  ".join(
                f"{st} {o['diff'][f'{m1}-{m2}|{sub}|{st}']['gain']:+.2f} [{o['diff'][f'{m1}-{m2}|{sub}|{st}']['ci'][0]:+.2f}, "
                f"{o['diff'][f'{m1}-{m2}|{sub}|{st}']['ci'][1]:+.2f}]" for st in SETS))
    L.append("   training: " + "; ".join(f"{k} {v['epochs']}/{v['best_epoch']} ep, {v['params']} par" for k, v in sorted(info.items())))

d = O["ManyRx"]["diff"]
p1 = (all(d[f"NB0-NB|aligned|{st}"]["gain"] > 0 and d[f"NB0-NB|aligned|{st}"]["ci"][0] > 0 for st in SETS)
      and d["NB0-NB|late|CR"]["gain"] < 0)
p2a = d["TB-bigB|all|CRD"]["gain"] >= -0.5
p2b = d["TB-NB0|aligned|CRD"]["gain"] > 0 and d["TB-NB0|aligned|CRD"]["ci"][0] > 0
O["verdict"] = dict(P1=p1, P2a=p2a, P2b=p2b)
L.append("=== readings (registered, ManyRx)")
L.append(f"   P1  (augmentation cost on aligned windows): {'holds' if p1 else 'not supported'}")
L.append(f"   P2a (no need for 0.8B on cross-day: TB - big B CRD >= -0.5): {'holds' if p2a else 'not supported'}")
L.append(f"   P2b (B-style input + structure helps cross-day aligned windows: TB - NB0): {'holds' if p2b else 'not supported'}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
