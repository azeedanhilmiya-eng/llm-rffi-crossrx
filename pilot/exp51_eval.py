"""Experiment 51 evaluation, written before any experiment-51 output existed (pre-registered in 千问实验记录.md,
2026-12-03 22:00): TA and T0 on ManySig, seed 2023, 4 folds (3 test receivers each), each model read alone (argmax).
References (existing files, fair_1123/manysig): the four baselines' own methods (ASKNet, FAN, IB-RFF, WaveMLP), big B.
Aligned = cls == 0 and snr0 >= 10 dB; late = cls == 1, D > 0, snr0 >= 10 dB (fields of the B files), as before.
Differences: window-pooled, paired bootstrap over the 12 test receivers, e5_eval.py's boot_e5 (5000, RandomState(0)).
  K1  for CR and for CRD separately: TA - (the baseline own method with the highest pooled accuracy) point >= -0.5.
  K2  TA - T0 on all windows: CR and CRD > 0 with the lower bounds > 0.
Report only: accuracy by window state, receiver distribution, TA minus each baseline and big B, CR under zero-padded
shifts of 8 / 16 samples (mean over folds), epochs, minutes.
usage (in results/4090): python3 ../../exp51_eval.py --dir day_1203/exp51 --out day_1203/exp51/exp51_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--ref", default="fair_1123/manysig")
ap.add_argument("--out", required=True)
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
SETS = ("CR", "CRD")
CN = ["seen_same", "seen_d34", "CR", "CRD"]
S5 = ["aligned", "late", "truncated", "weak (STF found)", "no L-STF"]
OURS = {"TA": "smallT_ManySig_d64_saug", "T0": "smallT_ManySig_d64_noaug"}
BASE = {"ASKNet": "asknet", "FAN": "fan", "IB-RFF": "ibrff", "WaveMLP": "wavemlp"}


def boot_e5(o1, o2, rx):   # e5_eval.py's paired bootstrap (window-pooled difference), unchanged
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


MODELS = list(OURS) + list(BASE) + ["bigB"]
ok, RX, ST, info = {}, {}, {}, {}
for r in range(4):
    B = np.load(os.path.join(a.ref, f"fresh_B_r{r}.npz"))
    for st in SETS:
        y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
        cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
        RX.setdefault(st, []).append(r * 100 + unit // 10)
        ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
        ok.setdefault(("bigB", st), []).append(B[f"{st}_probs"].argmax(1) == y)
        for name, f in BASE.items():
            Z = np.load(os.path.join(a.ref, f"{f}_s2023_r{r}.npz"))
            assert np.array_equal(Z[f"{st}_y"].astype(int), y) and np.array_equal(Z[f"{st}_unit"].astype(int), unit), (name, r, st)
            ok.setdefault((name, st), []).append(Z[f"{st}_probs"].argmax(1) == y)
        for name, tag in OURS.items():
            Z = np.load(os.path.join(a.dir, "ManySig", f"probs_{tag}_r{r}_s2023.npz"))
            m = Z["cond"] == CN.index(st)
            assert np.array_equal(Z["label"][m].astype(int), y) and np.array_equal(Z["unit"][m].astype(int), unit), (name, r, st)
            ok.setdefault((name, st), []).append(Z["probs"][m].astype(np.float32).argmax(1) == y)
    for name, tag in OURS.items():
        J = json.load(open(os.path.join(a.dir, "ManySig", f"{tag}_r{r}_s2023.json")))
        info[f"{name}|r{r}"] = dict(epochs=len(J["history"]), best_epoch=J["best_epoch"], params=J["params"],
                                    minutes=round(sum(h["sec"] for h in J["history"]) / 60, 1), cr_shift=J.get("cr_shift"),
                                    acc={c: round(J["res"][f"r{r}_s2023"]["cond"][c]["overall"]["all"], 2) for c in CN})
ok = {k: np.concatenate(v) for k, v in ok.items()}
RX = {k: np.concatenate(v) for k, v in RX.items()}
ST = {k: np.concatenate(v) for k, v in ST.items()}
O = dict(acc={}, state={}, diff={}, rxdist={}, info=info, shift={})
L = [f"=== ManySig: accuracy (4 folds pooled), all | " + " / ".join(S5) + "   windows: "
     + "; ".join(f"{st} " + " ".join(str(int((ST[st] == s).sum())) for s in range(5)) for st in SETS)]
for st in SETS:
    for mdl in MODELS:
        okm = ok[(mdl, st)]
        O["acc"][f"{mdl}|{st}"] = float(100 * okm.mean())
        O["state"][f"{mdl}|{st}"] = [float(100 * okm[ST[st] == s].mean()) if (ST[st] == s).any() else float("nan") for s in range(5)]
        per = np.array([100 * okm[RX[st] == u].mean() for u in np.unique(RX[st])])
        O["rxdist"][f"{mdl}|{st}"] = dict(min=float(per.min()), median=float(np.median(per)))
        L.append(f"   {st:3s} {mdl:8s} {100 * okm.mean():6.2f} | " + "  ".join(f"{v:6.2f}" for v in O["state"][f"{mdl}|{st}"])
                 + f" | receivers min {per.min():.1f} median {np.median(per):.1f}")
best = {st: max(BASE, key=lambda m: O["acc"][f"{m}|{st}"]) for st in SETS}
L.append(f"   strongest baseline own method: CR {best['CR']}, CRD {best['CRD']}")
L.append(f"   differences (bootstrap over {len(np.unique(RX['CR']))} receivers)")
for m1, m2 in [("TA", "T0")] + [("TA", b) for b in list(BASE) + ["bigB"]] + [("T0", b) for b in ("ASKNet", "bigB")]:
    for sub, sid in (("all", None), ("aligned", 0), ("late", 1)):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sid is None else ST[st] == sid
            O["diff"][f"{m1}-{m2}|{sub}|{st}"] = boot_e5(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
        L.append(f"   {m1:3s} - {m2:8s} {sub:7s} " + "  ".join(f"{st} {fmt(O['diff'][f'{m1}-{m2}|{sub}|{st}'])}" for st in SETS))
L.append("   CR under zero-padded shifts of 8 / 16 samples (mean over folds; report only):")
for name in OURS:
    vals = [info[f"{name}|r{r}"]["cr_shift"] for r in range(4)]
    O["shift"][name] = {k: float(np.mean([v[k] for v in vals])) for k in ("zshift8", "zshift16")}
    L.append(f"      {name:3s} {O['shift'][name]['zshift8']:6.2f} / {O['shift'][name]['zshift16']:6.2f}")
L.append("   training (epochs / best epoch, minutes; per-fold CR / CRD): " + "; ".join(
    f"{k} {v['epochs']}/{v['best_epoch']}, {v['minutes']}, {v['acc']['CR']} / {v['acc']['CRD']}" for k, v in sorted(info.items())))
gap = {st: O["acc"][f"TA|{st}"] - O["acc"][f"{best[st]}|{st}"] for st in SETS}
k1 = all(gap[st] >= -0.5 for st in SETS)
k2 = all(O["diff"][f"TA-T0|all|{st}"]["gain"] > 0 and O["diff"][f"TA-T0|all|{st}"]["ci"][0] > 0 for st in SETS)
O["verdict"] = dict(K1=k1, K2=k2, gap=gap, strongest=best)
L.append("=== readings (registered, ManySig)")
L.append(f"   K1 (TA - strongest baseline own method >= -0.5 on CR and CRD): {'holds' if k1 else 'not supported'} "
         f"(CR vs {best['CR']} {gap['CR']:+.2f}, CRD vs {best['CRD']} {gap['CRD']:+.2f})")
L.append(f"   K2 (TA - T0 > 0 with lower bounds > 0 on CR and CRD): {'holds' if k2 else 'not supported'}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
