"""Experiment 55 part A evaluation, written before any experiment-55 output existed (pre-registered in
千问实验记录.md, 2026-12-03 ~23:28). Input: diag55_r1.npz (TA fold 1 under each intervention) and the B file of fold 1
(window states). Aligned windows = state 0. Differences: paired bootstrap over (receiver x transmitter) cells, 5000,
RandomState(0), window-pooled.
  E1  receivers 8, 10, 11 pooled, aligned windows: kill7 - clean >= +5 with lower bound > 0, on CR and on CRD
      -> the causal explanation holds and part B runs.
      E1 false and both point estimates < +2 -> part B does not run. In between -> report, decide with the user.
Report only: dose (att8, att16, kill7); receivers 12/14 and 15 under kill7; the reverse construction on the N210
receivers 9, 13 (kill54 - clean, kill754 - kill54); the same on all windows.
usage (in results/4090): python3 ../../exp55a_eval.py --dir day_1203/exp55 --out day_1203/exp55/exp55a_eval.json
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
GROUPS = {"rx 8/10/11": (8, 10, 11), "rx 12/14": (12, 14), "rx 15": (15,), "rx 9/13 (N210)": (9, 13)}


def boot_cells(o1, o2, cell):   # paired bootstrap over cells of the window-pooled difference o1 - o2 (percentage points)
    d = np.array([[(cell == u).sum(), o1[cell == u].sum() - o2[cell == u].sum()] for u in np.unique(cell)], float)
    rs = np.random.RandomState(0)
    bs = [100 * d[i, 1].sum() / d[i, 0].sum() for i in (rs.randint(0, len(d), len(d)) for _ in range(5000))]
    return dict(gain=float(100 * d[:, 1].sum() / d[:, 0].sum()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], cells=int(len(d)))


def fmt(d):
    return f"{d['gain']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}]"


Z = np.load(os.path.join(a.dir, "A", "diag55_r1.npz"))
J = json.load(open(os.path.join(a.dir, "A", "diag55_r1.json")))
B = np.load("fsrB/fresh_B_r1.npz")
CONDS = J["conds"]
O, L = dict(acc={}, diff={}), []
for st in SETS:
    y, unit = B[f"{st}_y"].astype(int), B[f"{st}_unit"].astype(int)
    assert np.array_equal(Z[f"y__{st}"].astype(int), y) and np.array_equal(Z[f"unit__{st}"].astype(int), unit), st
    cls, Dv, bad = B[f"{st}_cls"].astype(int), B[f"{st}_D"].astype(int), B[f"{st}_snr0"] < 10
    state = np.where(cls == 2, 4, np.where(bad, 3, np.where(cls == 0, 0, np.where(Dv > 0, 1, 2))))
    rx = unit // 10
    cell = rx * 16 + y
    ok = {c: Z[f"TA__{st}__{c}"].astype(int) == y for c in CONDS}
    L.append(f"=== {st}: TA fold 1, accuracy aligned windows / all windows")
    for g, ids in GROUPS.items():
        m = np.isin(rx, ids)
        for sub, mm in (("aligned", m & (state == 0)), ("all", m)):
            for c in CONDS:
                O["acc"][f"{st}|{g}|{sub}|{c}"] = float(100 * ok[c][mm].mean())
        L.append(f"   {g:15s} n {int((m & (state == 0)).sum()):5d} / {int(m.sum()):5d} | " + "  ".join(
            f"{c} {O['acc'][f'{st}|{g}|aligned|{c}']:.1f} / {O['acc'][f'{st}|{g}|all|{c}']:.1f}" for c in CONDS))
    for g, c1, c2 in (("rx 8/10/11", "kill7", "clean"), ("rx 8/10/11", "att16", "clean"), ("rx 8/10/11", "att8", "clean"),
                      ("rx 8/10/11", "kill754", "clean"), ("rx 8/10/11", "kill3254", "clean"),
                      ("rx 12/14", "kill7", "clean"), ("rx 15", "kill7", "clean"),
                      ("rx 9/13 (N210)", "kill7", "clean"), ("rx 9/13 (N210)", "kill54", "clean"), ("rx 9/13 (N210)", "kill754", "kill54"),
                      ("rx 9/13 (N210)", "kill754", "clean")):
        m = np.isin(rx, GROUPS[g])
        for sub, mm in (("aligned", m & (state == 0)), ("all", m)):
            O["diff"][f"{st}|{g}|{c1}-{c2}|{sub}"] = boot_cells(ok[c1][mm], ok[c2][mm], cell[mm])
        L.append(f"   {g:15s} {c1:7s} - {c2:6s} aligned {fmt(O['diff'][f'{st}|{g}|{c1}-{c2}|aligned'])}  all {fmt(O['diff'][f'{st}|{g}|{c1}-{c2}|all'])}"
                 f"  ({O['diff'][f'{st}|{g}|{c1}-{c2}|aligned']['cells']} cells)")
    # report only (added 2026-12-03 before any run): windows dominated by the narrowband emission (>= 50 % of the power in bins 48-63)
    if os.path.exists("day_1203/mech/spur.npz"):
        Fm, Sp = np.load("day_1203/mech/feat.npz"), np.load("day_1203/mech/spur.npz")
        f1 = Fm[f"{st}_fold"] == 1
        assert np.array_equal(Fm[f"{st}_y"][f1], y) and np.array_equal(Fm[f"{st}_unit"][f1], unit)
        dom = Sp[f"{st}_share7"][f1] >= 0.5
        b210 = np.isin(rx, (8, 10, 11, 12, 14, 15))
        O["acc"][f"{st}|dominated"] = {c: float(100 * ok[c][dom].mean()) for c in CONDS}
        O["acc"][f"{st}|B210 not dominated"] = {c: float(100 * ok[c][b210 & ~dom].mean()) for c in CONDS}
        L.append(f"   dominated windows (n {int(dom.sum())}), all states: " + "  ".join(f"{c} {O['acc'][f'{st}|dominated'][c]:.1f}" for c in CONDS))
        L.append(f"   B210 windows not dominated (n {int((b210 & ~dom).sum())}): " + "  ".join(f"{c} {O['acc'][f'{st}|B210 not dominated'][c]:.1f}" for c in CONDS))
e = [O["diff"][f"{st}|rx 8/10/11|kill7-clean|aligned"] for st in SETS]
e1 = all(v["gain"] >= 5 and v["ci"][0] > 0 for v in e)
low = all(v["gain"] < 2 for v in e)
dec = "E1 holds: part B runs" if e1 else "E1 fails, both below +2: part B does not run" if low else "in between: report, decide with the user"
O["verdict"] = dict(E1=e1, decision=dec)
L.append("=== reading (registered)")
L.append(f"   E1 (rx 8/10/11, aligned, kill7 - clean >= +5 with lower bound > 0 on CR and CRD): {e1}  (CR {fmt(e[0])}, CRD {fmt(e[1])})")
L.append(f"   -> {dec}")
print("\n".join(L))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(O, open(a.out, "w"), indent=1)
open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(L) + "\n")
