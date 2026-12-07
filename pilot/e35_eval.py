"""Experiment 35 E1-E4 and E6-E8 (pre-registered in 千问实验记录.md, 2026-11-26). Numpy only.
Reads spec35_{B,Brand,Baug}_r{f}.npz (qwen_lm_v19.py --spec_set e35) and pm35_r{f}.npz (p_mech35.py) from --dir.
E1 (seen_same): |acc(cshift_8) - acc(zshift_8)| <= 5 and cshift accuracy non-increasing over tau 1..16 (0.5-point
   tolerance). E2: none - smoothgain <= 5 and none - roughgain >= 20. E3: none - smoothphase <= 10. Each holds when it
   holds in >= 3 folds AND on the 4-fold mean; H-B (model B) = E1 and E2 and E3. E4: first tau with a drop > 5.
E6: CE increase at eps 0.01 (mean of draws - base): random >= 2 x pretrained in >= 3 folds (pairs P and P-aug).
E7: per fold, random's CR accuracy with outband only > pretrained's, OR (none - smoothgain) drop of random minus that
   of pretrained >= 5 points; H-P3 when >= 3 folds (pairs P and P-aug).
E8: per state (input tokens, 24 layers, final pooled output): receiver spread / transmitter separation and
   leave-one-receiver-out nearest-centroid accuracy on the CR draw (as the 11-26 feature-geometry check).
usage (in results/4090): python3 ../../e35_eval.py --dir e35 --out e35/exp35.json [--folds 0 1 2 3]
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3])
ap.add_argument("--out", required=True)
a = ap.parse_args()
O = dict(folds=a.folds, B={}, P={})
TAUS = [1, 2, 4, 8, 16]


def acc_of(z, s, c):
    return float(100 * (z[f"{s}_{c}_probs"].astype(np.float32).argmax(1) == z[f"{s}_y"].astype(int)).mean())


# ---------------------------------------------------------------- E1-E4
A = {}
for m in ("B", "Brand", "Baug"):
    for r in a.folds:
        f = os.path.join(a.dir, f"spec35_{m}_r{r}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        I = json.loads(str(z["info"]))
        for s in I["spec_sets"]:
            for c in ["none"] + [f"cshift_{t}" for t in TAUS] + [f"zshift_{t}" for t in (4, 8, 16)] + ["smoothgain", "roughgain", "smoothphase", "randphase"]:
                A[(m, r, s, c)] = acc_of(z, s, c)
        A[(m, r, "check")] = (I.get("cr_acc_full"), I.get("cr_acc_json"))
if A:
    print("== E1-E4 (seen_same unless noted); accuracies are fold means")
for m in ("B", "Brand", "Baug"):
    F = [r for r in a.folds if (m, r, "seen_same", "none") in A]
    if not F:
        continue
    g = lambda c, s="seen_same": np.array([A[(m, r, s, c)] for r in F])
    none = g("none")
    e1f = [abs(A[(m, r, "seen_same", "cshift_8")] - A[(m, r, "seen_same", "zshift_8")]) <= 5 and
           all(A[(m, r, "seen_same", f"cshift_{TAUS[i + 1]}")] <= A[(m, r, "seen_same", f"cshift_{TAUS[i]}")] + 0.5 for i in range(4)) for r in F]
    cm = [g(f"cshift_{t}").mean() for t in TAUS]
    e1m = abs(g("cshift_8").mean() - g("zshift_8").mean()) <= 5 and all(cm[i + 1] <= cm[i] + 0.5 for i in range(4))
    e2f = list((none - g("smoothgain") <= 5) & (none - g("roughgain") >= 20))
    e2m = (none - g("smoothgain")).mean() <= 5 and (none - g("roughgain")).mean() >= 20
    e3f = list(none - g("smoothphase") <= 10)
    e3m = (none - g("smoothphase")).mean() <= 10
    ok = lambda ff, mm: sum(ff) >= 3 and mm and len(F) == 4
    tau5 = next((t for t, v in zip(TAUS, cm) if none.mean() - v > 5), None)
    R = dict(folds=F, acc={c: float(g(c).mean()) for c in ["none"] + [f"cshift_{t}" for t in TAUS] + [f"zshift_{t}" for t in (4, 8, 16)]
                           + ["smoothgain", "roughgain", "smoothphase", "randphase"]},
             acc_CR={c: float(g(c, "CR").mean()) for c in ["none", "cshift_8", "zshift_8", "smoothgain", "roughgain", "smoothphase", "randphase"]},
             E1=dict(per_fold=e1f, mean=bool(e1m), holds=bool(ok(e1f, e1m))), E2=dict(per_fold=[bool(x) for x in e2f], mean=bool(e2m), holds=bool(ok(e2f, e2m))),
             E3=dict(per_fold=[bool(x) for x in e3f], mean=bool(e3m), holds=bool(ok(e3f, e3m))), E4_first_tau_drop5=tau5,
             checks={r: A[(m, r, "check")] for r in F})
    R["H-B"] = bool(R["E1"]["holds"] and R["E2"]["holds"] and R["E3"]["holds"])
    O["B"][m] = R
    print(f"  {m:6s} folds {F}: none {none.mean():.2f} | cshift " + " ".join(f"{t}:{v:.1f}" for t, v in zip(TAUS, cm))
          + f" | zshift 4:{g('zshift_4').mean():.1f} 8:{g('zshift_8').mean():.1f} 16:{g('zshift_16').mean():.1f}"
          + f" | smoothgain {g('smoothgain').mean():.1f} roughgain {g('roughgain').mean():.1f} smoothphase {g('smoothphase').mean():.1f} randphase {g('randphase').mean():.1f}")
    print(f"         E1 {R['E1']['holds']} {e1f}  E2 {R['E2']['holds']} {R['E2']['per_fold']}  E3 {R['E3']['holds']} {R['E3']['per_fold']}"
          f"  E4 first tau with drop > 5: {tau5}  -> H-B {R['H-B']}   (CR: none {R['acc_CR']['none']:.1f} smoothgain {R['acc_CR']['smoothgain']:.1f}"
          f" roughgain {R['acc_CR']['roughgain']:.1f})")


# ---------------------------------------------------------------- E6-E8
def geom(Z, y, rx):
    Z = Z.astype(np.float64)
    Z = (Z - Z.mean(0)) / (Z.std() + 1e-12)
    txs, rxs = np.unique(y), np.unique(rx)
    ct = {t: Z[y == t].mean(0) for t in txs}
    ctr = {(t, x): Z[(y == t) & (rx == x)].mean(0) for t in txs for x in rxs if ((y == t) & (rx == x)).sum() > 5}
    s_rx = np.mean([np.linalg.norm(ctr[k] - ct[k[0]]) for k in ctr])
    s_tx = np.mean([np.linalg.norm(ct[p] - ct[q]) for p in txs for q in txs if p < q])
    ok = []
    for x in rxs:
        msk = rx == x
        C = np.stack([Z[(y == t) & ~msk].mean(0) for t in txs])
        ok.append(txs[((Z[msk][:, None, :] - C[None]) ** 2).sum(-1).argmin(1)] == y[msk])
    return float(s_rx / s_tx), float(100 * np.concatenate(ok).mean())


PM = {}
for r in a.folds:
    f = os.path.join(a.dir, f"pm35_r{r}.npz")
    if os.path.exists(f):
        PM[r] = np.load(f, allow_pickle=True)
if PM:
    print("== E6-E8")
    I0 = json.loads(str(PM[min(PM)]["info"]))
    names = list(I0["models"].keys())
    lt = I0["layer_types"]
    E = {n: {} for n in names}
    for r, z in PM.items():
        I = json.loads(str(z["info"]))
        y, rx = z["cr_y"].astype(int), z["cr_unit"].astype(int) // 10
        for n in names:
            Mi = I["models"][n]
            base = Mi["E6"]["0"][0]["ce"]
            E[n].setdefault("E6", {})[r] = {e: float(np.mean([d["ce"] for d in v]) - base) for e, v in Mi["E6"].items() if e != "0"}
            E[n].setdefault("E7", {})[r] = {k: v["acc"] for k, v in Mi["E7"].items()}
            E[n].setdefault("check", {})[r] = (Mi.get("cr_acc_full"), Mi.get("cr_acc_json"))
            k = 0
            while f"{n}_h{k:02d}" in z.files:
                E[n].setdefault("E8", {}).setdefault(k, {})[r] = geom(z[f"{n}_h{k:02d}"], y, rx)
                k += 1
    F = sorted(PM)
    for pre, rnd in (("P-pre", "P-rand"), ("Paug-pre", "Paug-rand")):
        if pre not in E or rnd not in E:
            continue
        d6 = {r: (E[pre]["E6"][r]["0.01"], E[rnd]["E6"][r]["0.01"]) for r in F}
        e6 = sum(v[1] >= 2 * v[0] for v in d6.values())
        e7f = {}
        for r in F:
            a_ = E[rnd]["E7"][r]["CR|outband"] > E[pre]["E7"][r]["CR|outband"]
            drop = lambda n: E[n]["E7"][r]["CR|none"] - E[n]["E7"][r]["CR|smoothgain"]
            e7f[r] = bool(a_ or (drop(rnd) - drop(pre) >= 5))
        O["P"][f"{pre} vs {rnd}"] = dict(E6_ce_increase_eps0p01=d6, E6_holds=bool(e6 >= 3 and len(F) == 4), E7_per_fold=e7f,
                                       E7_holds=bool(sum(e7f.values()) >= 3 and len(F) == 4))
        print(f"  {pre} vs {rnd}: E6 CE increase at eps 0.01 per fold " + "  ".join(f"r{r} {v[0]:.3f}/{v[1]:.3f}" for r, v in d6.items())
              + f" -> H-P2 {O['P'][f'{pre} vs {rnd}']['E6_holds']}")
        for n in (pre, rnd):
            e = E[n]["E7"]
            print(f"     {n:9s} E7 CR (fold mean): " + " ".join(f"{c} {np.mean([e[r][f'CR|{c}'] for r in F]):.1f}" for c in ("none", "inband", "outband", "low32", "smoothgain", "roughgain"))
                  + "   seen: " + " ".join(f"{c} {np.mean([e[r][f'seen|{c}'] for r in F]):.1f}" for c in ("none", "outband", "smoothgain")))
        print(f"     E7 per fold {e7f} -> H-P3 {O['P'][f'{pre} vs {rnd}']['E7_holds']}")
    print("  E8 receiver spread / tx separation per state (fold mean); state 0 = input tokens, 1..24 = layers, 25 = final pooled")
    for n in names:
        if "E8" not in E[n]:
            continue
        ks = sorted(E[n]["E8"])
        O["P"].setdefault("E8", {})[n] = {k: dict(ratio=float(np.mean([E[n]["E8"][k][r][0] for r in F])), loro=float(np.mean([E[n]["E8"][k][r][1] for r in F]))) for k in ks}
        print(f"     {n:9s} " + " ".join(f"{O['P']['E8'][n][k]['ratio']:.2f}" for k in ks))
    print("     layer types (1..24): " + "".join("F" if t == "full_attention" else "l" for t in lt))
    O["P"]["checks"] = {n: E[n]["check"] for n in names}
json.dump(O, open(a.out, "w"), indent=1, default=str)
print(f"-> {a.out}")
