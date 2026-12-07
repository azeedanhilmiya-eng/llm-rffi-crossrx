"""Experiment 64 evaluation, written before any experiment-64 output existed (pre-registered in 千问实验记录.md,
2026-12-04 14:59). TAR vs OPSR (small_run15.py, the same arguments as experiment 63) on ManySig seed 2023 and ManyRx seeds
2024 / 2025, 4 folds each. Window-pooled; paired bootstrap over receivers (boot_e5, 5000, RandomState(0)).
Hard windows = state 'weak' (snr0 < 10, STF found) or 'no L-STF' (cls 2); states as in experiment 63.
  H1 (main), OPSR - TAR on hard windows: (a) ManyRx 2024 and 2025 each: CR and CRD points > 0; (b) ManyRx 2024 + 2025
     pooled (32 receivers, each receiver's windows of both seeds resampled together): CR and CRD lower bounds > 0;
     (c) ManySig: CR and CRD points > 0.  confirmed if (a), (b), (c); 'ManyRx only' if (a), (b) but not (c); else not confirmed.
  H2, OPSR - TAR on all windows, CR and CRD points >= -0.3 in each of the three settings.
Report only: per-state accuracy, aligned windows, zero-padded shifts, ManyRx three seeds pooled (with experiment 63's 2023),
  ManySig TAR vs TA (experiment 51).
usage (in results/4090): python3 ../../exp64_eval.py --dir day_1204/exp64 --out day_1204/exp64/exp64_eval.json
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--exp63", default="day_1204/exp63/ManyRx")
ap.add_argument("--exp51", default="day_1203/exp51/ManySig")
a = ap.parse_args()
assert not os.path.exists(a.out), f"{a.out} exists: not overwritten"
CN, SETS = ["seen_same", "seen_d34", "CR", "CRD"], ("CR", "CRD")
S5 = ["aligned", "late", "truncated", "weak", "no L-STF"]
HARD = (3, 4)
BDIR = {"ManyRx": "fsrB", "ManySig": "fair_1123/manysig"}
REG = dict(wd=1e-4, label_smooth=0.1)
ARMS = {"TAR": ("smallT_{ds}_d64_saug_reg", dict(arm="T", shift_aug=True, **REG)),
        "OPSR": ("smallO_{ds}_d64_noaug_m20s5_osup_reg", dict(arm="O", shift_aug=False, orbit_max=20, orbit_step=5, orbit_loss="sup", **REG)),
        "TA": ("smallT_{ds}_d64_saug", dict(arm="T", shift_aug=True))}


def boot(o1, o2, rx):
    d = np.array([[(rx == u).sum(), o1[rx == u].sum() - o2[rx == u].sum()] for u in np.unique(rx)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])


fmt = lambda d: f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"  # noqa: E731


def collect(ds, seed, dirs):
    """dirs {arm: directory} -> ok {(arm, set)}, RX {set}, ST {set}, info"""
    ok, RX, ST, info = {}, {}, {}, {}
    for r in range(4):
        B = np.load(os.path.join(BDIR[ds], f"fresh_B_r{r}.npz"))
        for i, st in enumerate(CN):
            if st not in SETS:
                continue
            y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
            cls, Dv, s0 = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"]
            RX.setdefault(st, []).append(r * 100 + unit // 10)
            ST.setdefault(st, []).append(np.where(cls == 2, 4, np.where(s0 < 10, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2)))))
            for m, d_ in dirs.items():
                Z = np.load(os.path.join(d_, f"probs_{ARMS[m][0].format(ds=ds)}_r{r}_s{seed}.npz"))
                mm = Z["cond"] == i
                assert np.array_equal(Z["label"][mm].astype(int), y) and np.array_equal(Z["unit"][mm].astype(int), unit), (ds, seed, m, r, st)
                ok.setdefault((m, st), []).append(Z["probs"][mm].astype(np.float32).argmax(1) == y)
        for m, d_ in dirs.items():
            J = json.load(open(os.path.join(d_, f"{ARMS[m][0].format(ds=ds)}_r{r}_s{seed}.json")))
            A_ = J["args"]
            assert A_["round"] == r and A_["seed"] == seed and A_["dataset"] == ds and not A_["max_steps"] and not A_.get("eval_from"), (ds, seed, m, r)
            for k, v in ARMS[m][1].items():
                got = A_.get(k)
                assert (bool(got) == v) if k == "shift_aug" else (got == v), (ds, seed, m, r, k, got)
            info[f"{m}|r{r}"] = dict(epochs=len(J["history"]), cr=J["res"][f"r{r}_s{seed}"]["cond"]["CR"]["overall"]["all"], shift=J["cr_shift"])
    cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
    return cat(ok), cat(RX), cat(ST), info


def diffs(ok, RX, ST, m1="OPSR", m2="TAR"):
    out = {}
    for sub, sel in (("all", None), ("hard", HARD), ("aligned", (0,))):
        for st in SETS:
            msk = np.ones(len(RX[st]), bool) if sel is None else np.isin(ST[st], sel)
            out[f"{sub}|{st}"] = boot(ok[(m1, st)][msk], ok[(m2, st)][msk], RX[st][msk])
    return out


D = a.dir
SET = {"ManySig s2023": ("ManySig", 2023, {"TAR": f"{D}/ManySig", "OPSR": f"{D}/ManySig", "TA": a.exp51}),
       "ManyRx s2024": ("ManyRx", 2024, {"TAR": f"{D}/ManyRx", "OPSR": f"{D}/ManyRx"}),
       "ManyRx s2025": ("ManyRx", 2025, {"TAR": f"{D}/ManyRx", "OPSR": f"{D}/ManyRx"}),
       "ManyRx s2023 (exp 63)": ("ManyRx", 2023, {"TAR": a.exp63, "OPSR": a.exp63})}
O = dict(acc={}, state={}, count={}, diff={}, shift={}, epochs={}, pooled={})
L = ["=== experiment 64: OPSR - TAR (hard = weak + no L-STF); accuracy all | " + " / ".join(S5)]
C = {}
for name, (ds, seed, dirs) in SET.items():
    ok, RX, ST, info = collect(ds, seed, dirs)
    C[name] = (ok, RX, ST)
    O["count"][name] = {st: [int((ST[st] == s).sum()) for s in range(5)] for st in SETS}
    L.append(f"--- {name} ({len(np.unique(RX['CR']))} receivers; windows CR {O['count'][name]['CR']}, CRD {O['count'][name]['CRD']})")
    for m in dirs:
        for st in SETS:
            O["acc"][f"{name}|{m}|{st}"] = float(100 * ok[(m, st)].mean())
            O["state"][f"{name}|{m}|{st}"] = [float(100 * ok[(m, st)][ST[st] == s].mean()) for s in range(5)]
        O["shift"][f"{name}|{m}"] = {k: float(np.mean([info[f"{m}|r{r}"]["shift"][k] for r in range(4)])) for k in ("zshift8", "zshift16")}
        O["epochs"][f"{name}|{m}"] = [info[f"{m}|r{r}"]["epochs"] for r in range(4)]
        L.append(f"   {m:4s} CR {O['acc'][f'{name}|{m}|CR']:6.2f} ({' / '.join(f'{v:.1f}' for v in O['state'][f'{name}|{m}|CR'])})"
                 f"  CRD {O['acc'][f'{name}|{m}|CRD']:6.2f} ({' / '.join(f'{v:.1f}' for v in O['state'][f'{name}|{m}|CRD'])})"
                 f"  | CR shift 8 / 16 {O['shift'][f'{name}|{m}']['zshift8']:.2f} / {O['shift'][f'{name}|{m}']['zshift16']:.2f}  | epochs {O['epochs'][f'{name}|{m}']}")
    O["diff"][name] = diffs(ok, RX, ST)
    for sub in ("all", "hard", "aligned"):
        L.append(f"   OPSR - TAR {sub:7s} " + "  ".join(f"{st} {fmt(O['diff'][name][f'{sub}|{st}'])}" for st in SETS))
    if "TA" in dirs:
        O["diff"][name + " TAR-TA"] = diffs(ok, RX, ST, "TAR", "TA")
        L.append("   TAR  - TA  all     " + "  ".join(f"{st} {fmt(O['diff'][name + ' TAR-TA'][f'all|{st}'])}" for st in SETS))


def pool(names):
    ok, RX, ST = {}, {}, {}
    for n in names:
        o, rx, s = C[n]
        for k, v in o.items():
            ok.setdefault(k, []).append(v)
        for st in SETS:
            RX.setdefault(st, []).append(rx[st])
            ST.setdefault(st, []).append(s[st])
    cat = lambda D_: {k: np.concatenate(v) for k, v in D_.items()}  # noqa: E731
    return diffs(cat(ok), cat(RX), cat(ST))


for key, names in (("ManyRx 2024+2025", ["ManyRx s2024", "ManyRx s2025"]),
                   ("ManyRx 2023+2024+2025 (report only)", ["ManyRx s2023 (exp 63)", "ManyRx s2024", "ManyRx s2025"])):
    O["pooled"][key] = pool(names)
    L.append(f"--- pooled {key} (32 receivers, each receiver's windows of all seeds resampled together)")
    for sub in ("all", "hard", "aligned"):
        L.append(f"   OPSR - TAR {sub:7s} " + "  ".join(f"{st} {fmt(O['pooled'][key][f'{sub}|{st}'])}" for st in SETS))
d, p = O["diff"], O["pooled"]["ManyRx 2024+2025"]
ha = all(d[n][f"hard|{st}"]["gain"] > 0 for n in ("ManyRx s2024", "ManyRx s2025") for st in SETS)
hb = all(p[f"hard|{st}"]["ci"][0] > 0 for st in SETS)
hc = all(d["ManySig s2023"][f"hard|{st}"]["gain"] > 0 for st in SETS)
h1 = "confirmed" if (ha and hb and hc) else ("ManyRx only" if (ha and hb) else "not confirmed")
h2 = bool(all(d[n][f"all|{st}"]["gain"] >= -0.3 for n in ("ManySig s2023", "ManyRx s2024", "ManyRx s2025") for st in SETS))
O["verdict"] = dict(H1a=bool(ha), H1b=bool(hb), H1c=bool(hc), H1=h1, H2=h2)
L.append("=== readings (registered)")
L.append(f"   H1 hard windows: (a) ManyRx 2024, 2025 points > 0: {ha}; (b) pooled lower bounds > 0: {hb}; (c) ManySig points > 0: {hc} -> {h1}")
L.append(f"   H2 all windows, OPSR - TAR points >= -0.3 in all three settings: {h2}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
