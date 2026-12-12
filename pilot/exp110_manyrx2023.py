"""exp110_manyrx2023.py (2026-12-10, supplement to experiment 110 part A): ManyRx seed 2023 with M7 next to B0 and B2.
exp110_m7.py looked for seed 2023 only in runs_exp102/snap1/ManyRx (the B2 + M6 runs); the plain B0 / B2 runs of that seed
are local as well (results/4090/night_1205/exp80w/ManyRx; their accuracies are the official 2023 numbers of experiment 107's
table). Same procedure as exp110_m7.py: M7 (m7_inv.py, frozen) fitted on the network's own training split, which is
reproduced and asserted against the run's saved "seen_same" labels and units. B2 + M6 is recomputed as a cross-check
against exp110_m7.json. M2 strengths of seed 2023 (experiment 86's table): folds 0-3 = 1-10, 6-40, 3-20, 3-20.
usage: python3 -E exp110_manyrx2023.py <ManyRx.pkl.zip> <exp110_m7.json> <out.json>   (run from pilot/baselines_run)
"""
import json, os, pickle, sys, zipfile
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m7_inv as M7  # noqa: E402
import resync_eval as RSE  # noqa: E402
mr_zip, j110, out = sys.argv[1:4]
assert not os.path.exists(out), f"{out} exists: not overwritten"
SEED, STR = 2023, {0: "1-10", 1: "6-40", 2: "3-20", 3: "3-20"}
P80 = "results/4090/night_1205/exp80w/ManyRx"
FILES = {"B0": P80 + "/probs_smallT_ManyRx_d64_noaug_r{k}_s2023.npz", "B2": P80 + "/probs_smallP_ManyRx_d64_noaug_osup_pk9sr{s}_r{k}_s2023.npz",
         "B2+M6": "runs_exp102/snap1/ManyRx/probs_smallP_ManyRx_d64_noaug_osup_pk9sr{s}_cfob_r{k}_s2023.npz"}
acc = lambda s, y: float(100 * (s.argmax(1) == y).mean())
DS = pickle.load(zipfile.ZipFile(mr_zip).open("ManyRx.pkl"))
names, n_tx, n_rx, per = list(RSE.RX_NAMES), 10, 32, 8
zrx = list(DS["rx_list"])
assert sorted(zrx) == sorted(names), "receiver names differ: stop"
EI = list(DS["equalized_list"]).index(0)
U, YL = {}, {}
for r, nm in enumerate(names):
    zi = zrx.index(nm)
    for d in (1, 2, 3, 4):
        xs = [np.transpose(DS["data"][t][zi][d - 1][EI], (0, 2, 1))[:100].astype(np.float64) for t in range(n_tx)]
        z = np.concatenate([x[:, 0] + 1j * x[:, 1] for x in xs])
        YL[r, d] = np.concatenate([np.full(len(x), t) for t, x in enumerate(xs)]).astype(int)
        U[r, d] = M7.band_features(z) if len(z) else np.zeros((0, M7.NT, 75), np.float32)
del DS
RES = {}
for k in range(4):
    te = list(range(per * k, per * k + per))
    tr = [(r, d) for r in range(n_rx) if r not in te for d in (1, 2)]
    y_all = np.concatenate([YL[u] for u in tr])
    u_all = np.concatenate([np.full(len(YL[u]), u[0] * 10 + u[1]) for u in tr])
    p = np.random.RandomState(SEED).permutation(len(y_all))
    n_va = int(np.ceil(0.3 * len(y_all)))
    vidx, tidx = p[:n_va], p[n_va:]
    runs = {b: np.load(f.format(k=k, s=STR[k])) for b, f in FILES.items()}
    for b, z in runs.items():
        nc = [str(v) for v in z["cond_names"]]
        ms = z["cond"] == nc.index("seen_same")
        assert np.array_equal(z["label"][ms].astype(int), y_all[vidx]) and np.array_equal(z["unit"][ms].astype(int), u_all[vidx]), ("the training split is not reproduced", b, k)
    model = M7.fit(np.concatenate([U[u] for u in tr])[tidx], y_all[tidx], n_tx)
    for cn, days in (("CR", (1, 2)), ("CRD", (3, 4))):
        order = [(r, d) for r in te for d in days]
        y = np.concatenate([YL[u] for u in order])
        ev = M7.evidence(np.concatenate([U[u] for u in order]), model)
        o = RES.setdefault(cn, {})
        o.setdefault("M7_alone", []).append(acc(ev, y))
        for b, z in runs.items():
            nc = [str(v) for v in z["cond_names"]]
            m = z["cond"] == nc.index(cn)
            assert np.array_equal(z["label"][m].astype(int), y), ("labels differ", b, k, cn)
            pr = z["probs"][m].astype(np.float64)
            o.setdefault(b, []).append(acc(pr, y))
            o.setdefault(b + "+M7", []).append(acc(M7.fuse(pr, ev), y))
    print("fold", k, "done", flush=True)
M = {cn: {b: float(np.mean(v)) for b, v in o.items()} for cn, o in RES.items()}
ref = json.load(open(j110))["wisig"]["ManyRx_2023"]
for cn in ("CR", "CRD"):
    for b in ("B2+M6", "B2+M6+M7", "M7_alone"):
        assert abs(M[cn][b] - ref[cn][b]) < 1e-9, ("differs from exp110_m7.json", cn, b, M[cn][b], ref[cn][b])
json.dump({"folds": RES, "mean": M, "cross_check": "B2+M6, B2+M6+M7 and M7_alone equal exp110_m7.json"}, open(out, "w"), indent=1)
KS = ("B0", "B0+M7", "B2", "B2+M7", "B2+M6", "B2+M6+M7", "M7_alone")
print("| ManyRx 2023 | " + " | ".join(KS) + " |\n|---|" + "---|" * len(KS))
for k in range(4):
    print(f"| 第 {k} 折 | " + " | ".join(f"{RES['CR'][b][k]:.2f} / {RES['CRD'][b][k]:.2f}" for b in KS) + " |")
print("| **4 折平均** | " + " | ".join(f"{M['CR'][b]:.2f} / {M['CRD'][b]:.2f}" for b in KS) + " |")
